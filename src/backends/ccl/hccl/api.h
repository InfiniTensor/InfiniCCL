#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_API_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_API_H_

#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "backends/ccl/common/api.h"
#include "backends/ccl/hccl/ascend/average.h"
#include "backends/ccl/hccl/capabilities.h"
#include "backends/ccl/hccl/checks.h"
#include "backends/ccl/hccl/reduction_op.h"
#include "devices/ascend/checks.h"
#include "logging.h"
#include "return_status_impl.h"
#include "runtime.h"

#ifndef INFINICCL_MARS

namespace infini::ccl {

template <Device::Type device>
struct HcclApi {
  static constexpr BackendType kBackendType = BackendType::kHccl;
  static constexpr Device::Type kDeviceType = device;

  static constexpr bool kHasNativeGather =
      hccl::capabilities::kHasNativeGather<device>;
  static constexpr bool kHasNativeScatter =
      hccl::capabilities::kHasNativeScatter<device>;
  static constexpr bool kHasNativeAllToAll =
      hccl::capabilities::kHasNativeAllToAll<device>;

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

  struct GroupState {
    bool active = false;

    bool needs_default_stream_sync = false;
  };

  static GroupState& GetGroupState() {
    thread_local GroupState state;
    return state;
  }

  template <typename Operation>
  static Result WithStream(Stream stream, Operation operation) {
    const bool use_default_stream = stream == nullptr;
    GroupState& group_state = GetGroupState();
    if (use_default_stream) {
      stream = GetDefaultStream();
      if (group_state.active) {
        group_state.needs_default_stream_sync = true;
      }
    }

    Result result = operation(stream);
    // Preserve synchronous null-stream behavior; explicit streams stay async.
    if (use_default_stream && !group_state.active && result == HCCL_SUCCESS) {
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
      if (op.average && recv_buff != nullptr && count != 0 && nranks > 1) {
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

  static Result Broadcast(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, int root, Comm comm,
                          Stream stream) {
    return WithStream(stream, [&](Stream resolved) {
      // HCCL Broadcast is in-place. Preserve the common two-buffer contract.
      if (send_buff != nullptr && send_buff != recv_buff && count != 0) {
        const size_t type_size =
            CclTypeMap<BackendType::kHccl, device>::DataTypeSize(data_type);
        if (count > std::numeric_limits<size_t>::max() / type_size) {
          return HCCL_E_PARA;
        }
        const size_t bytes = count * type_size;
        INFINI_CHECK_ACL(aclrtMemcpyAsync(recv_buff, bytes, send_buff, bytes,
                                          ACL_MEMCPY_DEVICE_TO_DEVICE,
                                          resolved));
      }
      return HcclBroadcast(recv_buff, count, data_type, root, comm, resolved);
    });
  }

  static Result Reduce(const void* send_buff, void* recv_buff, size_t count,
                       DataType data_type, RedOp op, int root, Comm comm,
                       Stream stream) {
    // HCCL validates `recv_buff` on every rank even though only the root
    // receives a meaningful result. Reuse the send buffer on non-root ranks.
    void* effective_recv_buff =
        recv_buff != nullptr ? recv_buff : const_cast<void*>(send_buff);
    return WithReduction(
        recv_buff, count, data_type, op, comm, stream,
        [&](HcclReduceOp native_op, Stream resolved) {
          return HcclReduce(const_cast<void*>(send_buff), effective_recv_buff,
                            count, data_type, native_op, root, comm, resolved);
        });
  }

  static ReturnStatus Gather(const void* send_buff, void* recv_buff,
                             size_t count, DataType data_type, int root,
                             Comm comm, Stream stream) {
    if constexpr (hccl::capabilities::kHasGather<device>) {
      return Check(WithStream(stream, [&](Stream resolved) {
        return HcclGather(const_cast<void*>(send_buff), recv_buff, count,
                          data_type, root, comm, resolved);
      }));
    } else {
      LOG("Native HCCL `Gather` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
  }

  static ReturnStatus Scatter(const void* send_buff, void* recv_buff,
                              size_t count, DataType data_type, int root,
                              Comm comm, Stream stream) {
    if constexpr (hccl::capabilities::kHasScatter<device>) {
      return Check(WithStream(stream, [&](Stream resolved) {
        return HcclScatter(const_cast<void*>(send_buff), recv_buff, count,
                           data_type, root, comm, resolved);
      }));
    } else {
      LOG("Native HCCL `Scatter` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
  }

  static ReturnStatus AllToAll(const void* send_buff, void* recv_buff,
                               size_t count, DataType data_type, Comm comm,
                               Stream stream) {
    if constexpr (hccl::capabilities::kHasAllToAll<device>) {
      return Check(WithStream(stream, [&](Stream resolved) {
        return HcclAlltoAll(const_cast<void*>(send_buff), count, data_type,
                            recv_buff, count, data_type, comm, resolved);
      }));
    } else {
      LOG("Native HCCL `AllToAll` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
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

  static Result GroupStart() {
    const Result result = HcclGroupStart();
    if (result == HCCL_SUCCESS) {
      GroupState& group_state = GetGroupState();
      group_state.active = true;
      group_state.needs_default_stream_sync = false;
    }
    return result;
  }

  static Result GroupEnd() {
    GroupState& group_state = GetGroupState();
    const bool sync_default_stream = group_state.needs_default_stream_sync;
    const Result result = HcclGroupEnd();
    group_state.active = false;
    group_state.needs_default_stream_sync = false;
    if (sync_default_stream && result == HCCL_SUCCESS) {
      INFINI_CHECK_ACL(aclrtSynchronizeStream(GetDefaultStream()));
    }
    return result;
  }
};

#endif  // INFINICCL_MARS
}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_API_H_
