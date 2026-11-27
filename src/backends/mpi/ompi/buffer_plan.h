#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_BUFFER_PLAN_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_BUFFER_PLAN_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "runtime.h"
#include "transport_path.h"

namespace infini::ccl {

namespace detail {

using HostBuffer = std::unique_ptr<void, decltype(&std::free)>;

inline HostBuffer AllocateHostBuffer(std::size_t bytes) {
  return HostBuffer(std::malloc(bytes), &std::free);
}

inline bool BuffersOverlap(const void *send_buff, std::size_t send_bytes,
                           const void *recv_buff, std::size_t recv_bytes) {
  if (!send_buff || !recv_buff || send_bytes == 0 || recv_bytes == 0) {
    return false;
  }

  const auto send_address = reinterpret_cast<std::uintptr_t>(send_buff);
  const auto recv_address = reinterpret_cast<std::uintptr_t>(recv_buff);
  // Compare distances rather than computing potentially overflowing ends.
  return send_address <= recv_address
             ? recv_address - send_address < send_bytes
             : send_address - recv_address < recv_bytes;
}

template <Device::Type kDev>
bool IsDeviceBuffer(const void *ptr) {
  return ptr != nullptr && GetMemorySpace<kDev>(ptr) == MemorySpace::kDevice;
}

}  // namespace detail

template <Device::Type kDev>
class MpiBufferPlan {
 public:
  using Rt = Runtime<kDev>;

  enum class Mode {
    kPair,
    kAlias,
  };

  ReturnStatus Prepare(const void *send_buff, void *recv_buff,
                       std::size_t send_bytes, std::size_t recv_bytes,
                       bool allow_direct, void *stream, Mode mode) {
    const bool send_active = send_bytes != 0;
    const bool recv_active = recv_bytes != 0;
    if (!send_active && !recv_active) {
      return ReturnStatus::kSuccess;
    }

    user_recv_buff_ = recv_buff;
    recv_bytes_ = recv_bytes;

    const bool send_device =
        send_active && detail::IsDeviceBuffer<kDev>(send_buff);
    const bool recv_device =
        recv_active && detail::IsDeviceBuffer<kDev>(recv_buff);
    user_recv_is_device_ = recv_device;

    if (mode == Mode::kPair) {
      return PreparePair(send_buff, recv_buff, send_bytes, recv_bytes,
                         allow_direct, stream, send_active, recv_active,
                         send_device, recv_device);
    }

    return PrepareAlias(recv_buff, recv_bytes, allow_direct, stream,
                        send_active, recv_device);
  }

  ReturnStatus Commit() {
    if (!host_recv_buff_) {
      return ReturnStatus::kSuccess;
    }

    if (user_recv_is_device_) {
      CHECK_STATUS(Rt, Rt::Memcpy(user_recv_buff_, host_recv_buff_.get(),
                                  recv_bytes_, Rt::MemcpyHostToDevice));
    } else {
      std::memcpy(user_recv_buff_, host_recv_buff_.get(), recv_bytes_);
    }
    return ReturnStatus::kSuccess;
  }

  const void *send_buff() const { return mpi_send_buff_; }

  void *recv_buff() const { return mpi_recv_buff_; }

  bool direct() const { return direct_; }

  bool staged() const { return host_send_buff_ || host_recv_buff_; }

  MpiTransportPath path() const {
    if (direct_) {
      return MpiTransportPath::kDirect;
    }
    if (host_send_buff_ || host_recv_buff_) {
      return MpiTransportPath::kStaged;
    }
    return MpiTransportPath::kHostAlias;
  }

 private:
  ReturnStatus PreparePair(const void *send_buff, void *recv_buff,
                           std::size_t send_bytes, std::size_t recv_bytes,
                           bool allow_direct, void *stream, bool send_active,
                           bool recv_active, bool send_device,
                           bool recv_device) {
    const bool force_pair_stage =
        detail::BuffersOverlap(send_buff, send_bytes, recv_buff, recv_bytes);
    direct_ = allow_direct && !force_pair_stage &&
              (!send_active || send_device) && (!recv_active || recv_device);
    if (direct_) {
      if (send_device) {
        CHECK_STATUS(Rt, Rt::StreamSynchronize(
                             static_cast<typename Rt::Stream>(stream)));
      }

      mpi_send_buff_ = send_buff;
      mpi_recv_buff_ = recv_buff;
      return ReturnStatus::kSuccess;
    }

    ReturnStatus status = AllocatePairBuffers(send_bytes, recv_bytes,
                                              send_device || force_pair_stage,
                                              recv_device || force_pair_stage);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    if (send_device) {
      CHECK_STATUS(
          Rt, Rt::StreamSynchronize(static_cast<typename Rt::Stream>(stream)));
    }

    mpi_send_buff_ = host_send_buff_ ? host_send_buff_.get() : send_buff;
    mpi_recv_buff_ = host_recv_buff_ ? host_recv_buff_.get() : recv_buff;
    return CopySendBuffer(send_buff, send_bytes, send_device);
  }

  ReturnStatus AllocatePairBuffers(std::size_t send_bytes,
                                   std::size_t recv_bytes, bool stage_send,
                                   bool stage_recv) {
    if (stage_send) {
      host_send_buff_ = detail::AllocateHostBuffer(send_bytes);
      if (!host_send_buff_) {
        return ReturnStatus::kSystemError;
      }
    }

    if (stage_recv) {
      host_recv_buff_ = detail::AllocateHostBuffer(recv_bytes);
      if (!host_recv_buff_) {
        return ReturnStatus::kSystemError;
      }
    }

    return ReturnStatus::kSuccess;
  }

  ReturnStatus CopySendBuffer(const void *send_buff, std::size_t send_bytes,
                              bool send_device) {
    if (!host_send_buff_) {
      return ReturnStatus::kSuccess;
    }

    if (send_device) {
      CHECK_STATUS(Rt, Rt::Memcpy(host_send_buff_.get(), send_buff, send_bytes,
                                  Rt::MemcpyDeviceToHost));
    } else {
      std::memcpy(host_send_buff_.get(), send_buff, send_bytes);
    }

    return ReturnStatus::kSuccess;
  }

  ReturnStatus PrepareAlias(void *recv_buff, std::size_t recv_bytes,
                            bool allow_direct, void *stream, bool send_active,
                            bool recv_device) {
    direct_ = allow_direct && recv_device && !send_active;
    if (direct_) {
      CHECK_STATUS(
          Rt, Rt::StreamSynchronize(static_cast<typename Rt::Stream>(stream)));
      mpi_recv_buff_ = recv_buff;
      return ReturnStatus::kSuccess;
    }

    if (recv_device) {
      CHECK_STATUS(
          Rt, Rt::StreamSynchronize(static_cast<typename Rt::Stream>(stream)));
      host_recv_buff_ = detail::AllocateHostBuffer(recv_bytes);
      if (!host_recv_buff_) {
        return ReturnStatus::kSystemError;
      }

      mpi_recv_buff_ = host_recv_buff_.get();
    } else {
      mpi_recv_buff_ = recv_buff;
    }

    return ReturnStatus::kSuccess;
  }

  void *user_recv_buff_ = nullptr;

  const void *mpi_send_buff_ = nullptr;

  void *mpi_recv_buff_ = nullptr;

  detail::HostBuffer host_send_buff_{nullptr, &std::free};

  detail::HostBuffer host_recv_buff_{nullptr, &std::free};

  std::size_t recv_bytes_ = 0;

  bool user_recv_is_device_ = false;

  bool direct_ = false;
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_BUFFER_PLAN_H_
