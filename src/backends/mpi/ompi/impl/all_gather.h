#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>

#include "backends/mpi/ompi/buffer_plan.h"
#include "backends/mpi/ompi/checks.h"
#include "backends/mpi/ompi/comm_instance.h"
#include "backends/mpi/ompi/transport_logging.h"
#include "backends/mpi/ompi/type_map.h"
#include "base/all_gather.h"
#include "communicator.h"
#include "logging.h"

namespace infini::ccl {

namespace detail {

struct AllGatherLayout {
  size_t send_bytes = 0;

  size_t recv_bytes = 0;

  size_t chunk_capacity = 0;

  size_t chunk_recv_bytes = 0;
};

inline ReturnStatus BuildAllGatherLayout(size_t count, DataType data_type,
                                         int size, AllGatherLayout *layout) {
  if (size <= 0) {
    LOG("Invalid communicator size for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  const size_t type_size = kDataTypeToSize.at(data_type);
  if (count > std::numeric_limits<size_t>::max() / type_size) {
    LOG("Send byte size overflow for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  const size_t send_bytes = count * type_size;
  const size_t world_size = static_cast<size_t>(size);
  if (send_bytes > std::numeric_limits<size_t>::max() / world_size) {
    LOG("Receive byte size overflow for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  constexpr size_t kMaxMpiCount =
      static_cast<size_t>(std::numeric_limits<int>::max());
  const size_t chunk_capacity = std::min(count, kMaxMpiCount);
  const size_t chunk_bytes = chunk_capacity * type_size;

  layout->send_bytes = send_bytes;
  layout->recv_bytes = send_bytes * world_size;
  layout->chunk_capacity = chunk_capacity;
  layout->chunk_recv_bytes = chunk_bytes * world_size;
  return ReturnStatus::kSuccess;
}

template <Device::Type kDev>
ReturnStatus RunStagedChunkedAllGather(const void *send_buff, void *recv_buff,
                                       size_t count, DataType data_type,
                                       const AllGatherLayout &layout,
                                       int world_size, OmpiInstance *inst,
                                       void *stream) {
  using Rt = Runtime<kDev>;

  const size_t type_size = kDataTypeToSize.at(data_type);
  const bool send_device = detail::IsDeviceBuffer<kDev>(send_buff);
  const bool recv_device = detail::IsDeviceBuffer<kDev>(recv_buff);
  auto host_sendbuf = detail::AllocateHostBuffer(layout.send_bytes);
  auto host_recvbuf = detail::AllocateHostBuffer(layout.chunk_recv_bytes);
  if (!host_sendbuf || !host_recvbuf) {
    LOG("Failed to allocate host buffers for chunked `AllGather`.");
    return ReturnStatus::kSystemError;
  }

  if (send_device) {
    CHECK_STATUS(
        Rt, Rt::StreamSynchronize(static_cast<typename Rt::Stream>(stream)));
    CHECK_STATUS(Rt, Rt::Memcpy(host_sendbuf.get(), send_buff,
                                layout.send_bytes, Rt::MemcpyDeviceToHost));
  } else {
    std::memcpy(host_sendbuf.get(), send_buff, layout.send_bytes);
  }

  const MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
  size_t offset = 0;
  while (offset < count) {
    const size_t chunk = std::min(count - offset, layout.chunk_capacity);
    const size_t chunk_bytes = chunk * type_size;
    INFINI_CHECK_MPI(MPI_Allgather(
        static_cast<const char *>(host_sendbuf.get()) + offset * type_size,
        static_cast<int>(chunk), mpi_type, host_recvbuf.get(),
        static_cast<int>(chunk), mpi_type, inst->handle));

    for (size_t rank = 0; rank < static_cast<size_t>(world_size); ++rank) {
      char *dst = static_cast<char *>(recv_buff) + rank * layout.send_bytes +
                  offset * type_size;
      const char *src =
          static_cast<const char *>(host_recvbuf.get()) + rank * chunk_bytes;
      if (recv_device) {
        CHECK_STATUS(Rt,
                     Rt::Memcpy(dst, src, chunk_bytes, Rt::MemcpyHostToDevice));
      } else {
        std::memcpy(dst, src, chunk_bytes);
      }
    }
    offset += chunk;
  }

  return ReturnStatus::kSuccess;
}

template <Device::Type kDev>
ReturnStatus RunDirectChunkedAllGather(const void *send_buff, void *recv_buff,
                                       size_t count, DataType data_type,
                                       const AllGatherLayout &layout,
                                       int world_size, OmpiInstance *inst,
                                       void *stream) {
  using Rt = Runtime<kDev>;

  struct ChunkRecvBuffDeleter {
    void operator()(void *ptr) const { Rt::Free(ptr); }
  };

  void *chunk_recv_buff = nullptr;
  CHECK_STATUS(Rt, Rt::Malloc(&chunk_recv_buff, layout.chunk_recv_bytes));
  std::unique_ptr<void, ChunkRecvBuffDeleter> chunk_recv_guard(chunk_recv_buff);

  CHECK_STATUS(Rt,
               Rt::StreamSynchronize(static_cast<typename Rt::Stream>(stream)));

  const size_t type_size = kDataTypeToSize.at(data_type);
  const MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
  size_t offset = 0;
  while (offset < count) {
    const size_t chunk = std::min(count - offset, layout.chunk_capacity);
    const size_t chunk_bytes = chunk * type_size;
    INFINI_CHECK_MPI(
        MPI_Allgather(static_cast<const char *>(send_buff) + offset * type_size,
                      static_cast<int>(chunk), mpi_type, chunk_recv_buff,
                      static_cast<int>(chunk), mpi_type, inst->handle));

    for (size_t rank = 0; rank < static_cast<size_t>(world_size); ++rank) {
      char *dst = static_cast<char *>(recv_buff) + rank * layout.send_bytes +
                  offset * type_size;
      const char *src =
          static_cast<const char *>(chunk_recv_buff) + rank * chunk_bytes;
      CHECK_STATUS(Rt,
                   Rt::Memcpy(dst, src, chunk_bytes, Rt::MemcpyDeviceToDevice));
    }
    offset += chunk;
  }

  // The runtime D2D copies use the default stream.
  CHECK_STATUS(
      Rt, Rt::StreamSynchronize(static_cast<typename Rt::Stream>(nullptr)));
  return ReturnStatus::kSuccess;
}

template <Device::Type kDev>
ReturnStatus RunChunkedAllGather(const void *send_buff, void *recv_buff,
                                 size_t count, DataType data_type,
                                 const AllGatherLayout &layout, int world_size,
                                 Communicator *comm, OmpiInstance *inst,
                                 void *stream) {
  if constexpr (MpiDeviceTraits<kDev>::kDirectChunkingCapable) {
    const bool use_direct =
        MpiDeviceAwareUsable(inst->device_support) &&
        HasNativeMpiType(data_type) &&
        detail::IsDeviceBuffer<kDev>(send_buff) &&
        detail::IsDeviceBuffer<kDev>(recv_buff) &&
        !detail::BuffersOverlap(send_buff, layout.send_bytes, recv_buff,
                                layout.recv_bytes);
    LogMpiTransportPathOnce(
        comm, "AllGather",
        use_direct ? MpiTransportPath::kDirect : MpiTransportPath::kStaged);
    if (use_direct) {
      return RunDirectChunkedAllGather<kDev>(send_buff, recv_buff, count,
                                             data_type, layout, world_size,
                                             inst, stream);
    }
  } else {
    LogMpiTransportPathOnce(comm, "AllGather", MpiTransportPath::kStaged);
  }

  return RunStagedChunkedAllGather<kDev>(send_buff, recv_buff, count, data_type,
                                         layout, world_size, inst, stream);
}

}  // namespace detail

template <Device::Type device_type>
class AllGatherImpl<BackendType::kOmpi, device_type> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff,
                            size_t count, DataType data_type,
                            Communicator *comm, void *stream) {
    constexpr Device::Type kDevType = device_type;
    auto *inst =
        comm ? static_cast<OmpiInstance *>(comm->inter_comm()) : nullptr;
    if (!inst || inst->handle == MPI_COMM_NULL) {
      LOG("Invalid `OpenMPI` communicator instance for `AllGather`.");
      return ReturnStatus::kInternalError;
    }

    detail::AllGatherLayout layout;
    ReturnStatus status =
        detail::BuildAllGatherLayout(count, data_type, comm->size(), &layout);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    if (count > layout.chunk_capacity) {
      return detail::RunChunkedAllGather<kDevType>(
          send_buff, recv_buff, count, data_type, layout, comm->size(), comm,
          inst, stream);
    }

    const bool allow_direct = MpiDeviceAwareUsable(inst->device_support) &&
                              HasNativeMpiType(data_type);
    MpiBufferPlan<kDevType> plan;
    status = plan.Prepare(send_buff, recv_buff, layout.send_bytes,
                          layout.recv_bytes, allow_direct, stream,
                          MpiBufferPlan<kDevType>::Mode::kPair);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    if (layout.send_bytes != 0) {
      LogMpiTransportPathOnce(comm, "AllGather", plan.path());
    }

    const MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
    const int mpi_count = static_cast<int>(count);
    INFINI_CHECK_MPI(MPI_Allgather(plan.send_buff(), mpi_count, mpi_type,
                                   plan.recv_buff(), mpi_count, mpi_type,
                                   inst->handle));

    return plan.Commit();
  }
};

template <>
struct BackendEnabled<AllGather, BackendType::kOmpi> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
