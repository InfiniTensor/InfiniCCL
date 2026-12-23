#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_API_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_API_H_

#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>

#include <cstddef>
#include <cstdint>

#include "backends/ccl/common/api.h"
#include "backends/ccl/hccl/ascend/average.h"
#include "backends/ccl/hccl/checks.h"
#include "backends/ccl/hccl/reduction_op.h"
#include "devices/ascend/checks.h"
#include "logging.h"
#include "return_status_impl.h"
#include "runtime.h"

namespace infini::ccl {

template <Device::Type device>
struct HcclApi {
  static constexpr BackendType kBackendType = BackendType::kHccl;
  static constexpr Device::Type kDeviceType = device;

  using Comm = HcclComm;
  using UniqueId = HcclRootInfo;
  using Result = HcclResult;
  using DataType = HcclDataType;
  using RedOp = HcclReductionOp;
  using Stream = typename Runtime<device>::Stream;

 private:
  // HCCL requires a real stream. Keep one per thread, and recreate it when
  // the thread switches devices.
  struct DefaultStream {
    Stream stream = nullptr;

    int device_id = -1;

    void Destroy() {
      if (stream != nullptr) {
        int current_device = 0;
        INFINI_CHECK_ACL(aclrtGetDevice(&current_device));
        INFINI_CHECK_ACL(aclrtSetDevice(device_id));
        INFINI_CHECK_ACL(aclrtDestroyStream(stream));
        INFINI_CHECK_ACL(aclrtSetDevice(current_device));
        stream = nullptr;
      }
    }

    ~DefaultStream() { Destroy(); }
  };

  static Stream GetDefaultStream() {
    thread_local DefaultStream default_stream;

    int device_id = 0;
    INFINI_CHECK_ACL(aclrtGetDevice(&device_id));

    if (default_stream.device_id != device_id) {
      default_stream.Destroy();
      INFINI_CHECK_ACL(aclrtCreateStream(&default_stream.stream));
      default_stream.device_id = device_id;
    }
    return default_stream.stream;
  }

  template <typename Operation>
  static Result WithStream(Stream stream, Operation operation) {
    const bool use_default_stream = stream == nullptr;
    if (use_default_stream) {
      stream = GetDefaultStream();
    }

    Result result = operation(stream);
    // Preserve synchronous null-stream behavior; explicit streams stay async.
    if (use_default_stream && result == HCCL_SUCCESS) {
      INFINI_CHECK_ACL(aclrtSynchronizeStream(stream));
    }
    return result;
  }

  template <typename Operation>
  static Result WithReduction(void* recv_buff, size_t count, DataType dtype,
                              RedOp op, Comm comm, Stream stream,
                              Operation operation) {
    uint32_t nranks = 1;
    if (op.average) {
      if (!HcclAverageSupported(dtype)) {
        return HCCL_E_NOT_SUPPORT;
      }
      INFINI_CHECK_HCCL(HcclGetRankSize(comm, &nranks));
      if (nranks == 0) {
        return HCCL_E_PARA;
      }
    }

    return WithStream(stream, [&](Stream resolved) {
      HcclAveragePlan* average = nullptr;
      if (op.average && count != 0 && nranks > 1) {
        // Prepare before SUM so preparation errors cannot modify the result.
        Result result = PrepareHcclAverage(recv_buff, count, dtype, nranks,
                                           resolved, &average);
        if (result != HCCL_SUCCESS) {
          return result;
        }
      }
      Result result = operation(op.native_op, resolved);
      return result == HCCL_SUCCESS && average != nullptr
                 ? RunHcclAverage(average)
                 : result;
    });
  }

 public:
  static ReturnStatus Check(Result result) {
    if (result == HCCL_E_NOT_SUPPORT) {
      return ReturnStatus::kNotSupported;
    }
    if (result != HCCL_SUCCESS) {
      LOG(HcclGetErrorString(result));
      return ReturnStatus::kSystemError;
    }
    return ReturnStatus::kSuccess;
  }

  static Result GetUniqueId(UniqueId* id) {
    INFINI_CHECK_ACL(Runtime<device>::Initialize());
    // HCCL root-info creation requires a current device.
    int device_id = 0;
    if (Runtime<device>::GetDevice(&device_id) != ACL_SUCCESS) {
      INFINI_CHECK_ACL(Runtime<device>::SetDevice(0));
    }
    return HcclGetRootInfo(id);
  }

  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
    return HcclCommInitRootInfo(nranks, &id, rank, comm);
  }

  static Result CommDestroy(Comm comm) { return HcclCommDestroy(comm); }

  static Result AllReduce(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, RedOp op, Comm comm,
                          Stream stream) {
    return WithReduction(recv_buff, count, data_type, op, comm, stream,
                         [&](HcclReduceOp native_op, Stream resolved) {
                           return HcclAllReduce(const_cast<void*>(send_buff),
                                                recv_buff, count, data_type,
                                                native_op, comm, resolved);
                         });
  }

  // HCCL broadcasts a single buffer. Only the root may need to populate it.
  static ReturnStatus Broadcast(const void* send_buff, void* recv_buff,
                                size_t count, DataType data_type, int root,
                                Comm comm, Stream stream, size_t copy_bytes) {
    Stream resolved = stream ? stream : GetDefaultStream();
    bool copy_pending = false;
    if (copy_bytes != 0) {
      // ACL restricts asynchronous D2D copies to 64-byte aligned addresses.
      // A sliced root buffer must still participate in the collective.
      constexpr size_t kAsyncAlignment = 64;
      const auto src = reinterpret_cast<std::uintptr_t>(send_buff);
      const auto dst = reinterpret_cast<std::uintptr_t>(recv_buff);
      aclError copied;
      if (src % kAsyncAlignment == 0 && dst % kAsyncAlignment == 0) {
        copied = aclrtMemcpyAsync(recv_buff, copy_bytes, send_buff, copy_bytes,
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, resolved);
        copy_pending = true;
      } else {
        auto status = Runtime<device>::Check(aclrtSynchronizeStream(resolved));
        if (status != ReturnStatus::kSuccess) {
          return status;
        }
        copied = Runtime<device>::Memcpy(recv_buff, send_buff, copy_bytes,
                                         ACL_MEMCPY_DEVICE_TO_DEVICE);
      }
      auto status = Runtime<device>::Check(copied);
      if (status != ReturnStatus::kSuccess) {
        return status;
      }
    }
    Result result = HcclBroadcast(recv_buff, count, data_type, root, comm,
                                  resolved);
    // A failed broadcast may still leave a submitted root copy. Drain it
    // before returning an error. Normal explicit streams remain asynchronous.
    if ((!stream && result == HCCL_SUCCESS) ||
        (copy_pending && result != HCCL_SUCCESS)) {
      auto status = Runtime<device>::Check(aclrtSynchronizeStream(resolved));
      if (status != ReturnStatus::kSuccess) {
        return status;
      }
    }
    // The destination may already have changed. Do not report a recoverable
    // capability miss after copy submission.
    if (copy_bytes != 0 && result == HCCL_E_NOT_SUPPORT) {
      return ReturnStatus::kSystemError;
    }
    return Check(result);
  }

  static Result AllGather(const void* send_buff, void* recv_buff,
                          size_t send_count, DataType data_type, Comm comm,
                          Stream stream) {
    return WithStream(stream, [&](Stream resolved) {
      return HcclAllGather(const_cast<void*>(send_buff), recv_buff, send_count,
                           data_type, comm, resolved);
    });
  }

  static Result ReduceScatter(const void* send_buff, void* recv_buff,
                              size_t recv_count, DataType data_type, RedOp op,
                              Comm comm, Stream stream) {
    return WithReduction(recv_buff, recv_count, data_type, op, comm, stream,
                         [&](HcclReduceOp native_op, Stream resolved) {
                           return HcclReduceScatter(
                               const_cast<void*>(send_buff), recv_buff,
                               recv_count, data_type, native_op, comm,
                               resolved);
                         });
  }

  static Result Send(const void* send_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return WithStream(stream, [&](Stream resolved) {
      return HcclSend(const_cast<void*>(send_buff), count, data_type, peer,
                      comm, resolved);
    });
  }

  static Result Recv(void* recv_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return WithStream(stream, [&](Stream resolved) {
      return HcclRecv(recv_buff, count, data_type, peer, comm, resolved);
    });
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_API_H_
