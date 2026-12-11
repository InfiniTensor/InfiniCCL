#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_API_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_API_H_

#include <cncl.h>

#include <cstddef>

#include "backends/ccl/cncl/capabilities.h"
#include "backends/ccl/common/api.h"
#include "devices/cambricon/checks.h"
#include "logging.h"
#include "return_status_impl.h"
#include "runtime.h"

namespace infini::ccl {

template <Device::Type device>
struct CnclApi {
  static constexpr BackendType kBackendType = BackendType::kCncl;
  static constexpr Device::Type kDeviceType = device;

  static constexpr bool kHasNativeAllToAll =
      cncl::capabilities::kHasNativeAllToAll<device>;
  static constexpr bool kHasNativeScatter =
      cncl::capabilities::kHasNativeScatter<device>;
  static constexpr bool kHasNativeGather =
      cncl::capabilities::kHasNativeGather<device>;

  using Comm = cnclComm_t;
  using UniqueId = cnclCliqueId;
  using Result = cnclResult_t;
  using DataType = cnclDataType_t;
  using RedOp = cnclReduceOp_t;
  using Stream = typename Runtime<device>::Stream;

 private:
  // CNCL collectives accept a `nullptr` queue and run synchronously, but
  // `cnclSend` and `cnclRecv` reject it with `CNCL_RET_ERR_UNSUPPORTED` (up
  // to CNCL 1.30.8: "Only support cnclSend/cnclRecv for async mode"). Keep a
  // per-thread default queue so the null-stream point-to-point path has a
  // real queue to enqueue on, and recreate it when the thread switches
  // devices.
  struct DefaultQueue {
    Stream queue = nullptr;
    int device_id = -1;

    ~DefaultQueue() {
      if (queue != nullptr) {
        INFINI_CHECK_CNRT(cnrtQueueDestroy(queue));
      }
    }

    void SetDevice(int new_device_id) {
      if (queue != nullptr) {
        INFINI_CHECK_CNRT(cnrtQueueDestroy(queue));
      }
      INFINI_CHECK_CNRT(cnrtQueueCreate(&queue));
      device_id = new_device_id;
    }
  };

  static Stream GetDefaultQueue() {
    thread_local DefaultQueue default_queue;

    int device_id = 0;
    INFINI_CHECK_CNRT(cnrtGetDevice(&device_id));
    if (default_queue.device_id != device_id) {
      default_queue.SetDevice(device_id);
    }
    return default_queue.queue;
  }

  // Deferred synchronization bookkeeping for the default queue. Inside a
  // `cnclGroupStart`/`cnclGroupEnd` pair, a point-to-point op on the default
  // queue only marks the group for a single sync at `GroupEnd()` instead of
  // synchronizing after every op, so grouped `Send`/`Recv` (and the fallbacks
  // built on them) can overlap instead of completing one op at a time.
  struct GroupState {
    bool active = false;

    bool needs_default_queue_sync = false;
  };

  static GroupState& GetGroupState() {
    thread_local GroupState state;
    return state;
  }

  using PointToPointOp = Result (*)(void*, size_t, DataType, int, Comm, Stream);

  static Result PointToPoint(PointToPointOp operation, void* buffer,
                             size_t count, DataType data_type, int peer,
                             Comm comm, Stream stream) {
    // Up to CNCL 1.30.8, a `nullptr` queue argument is unsupported by
    // `cnclSend`/`cnclRecv`. Route the null-stream path through the fallback
    // queue. Synchronize it to preserve the synchronous behavior of the
    // `nullptr` path — immediately outside a group, or once at `GroupEnd()`
    // inside one — while explicit queues stay async. Future CNCL versions may
    // remove this compatibility path.
    const bool is_default_queue = stream == nullptr;
    GroupState& group_state = GetGroupState();

    if (is_default_queue) {
      stream = GetDefaultQueue();
      if (group_state.active) {
        group_state.needs_default_queue_sync = true;
      }
    }

    Result result = operation(buffer, count, data_type, peer, comm, stream);
    // Preserve synchronous null-stream behavior; explicit queues stay async.
    if (is_default_queue && !group_state.active && result == CNCL_RET_SUCCESS) {
      INFINI_CHECK_CNRT(cnrtQueueSync(stream));
    }
    return result;
  }

 public:
  static ReturnStatus Check(Result result) {
    if (result == CNCL_RET_ERR_UNSUPPORTED) {
      return ReturnStatus::kNotSupported;
    }
    if (result != CNCL_RET_SUCCESS) {
      LOG(cnclGetErrorStr(result));
      return ReturnStatus::kSystemError;
    }
    return ReturnStatus::kSuccess;
  }

  static Result GetUniqueId(UniqueId* id) { return cnclGetCliqueId(id); }

  static Result InitComms(Comm* comms, int num_comm, const int* dev_list,
                          const int* rank_list, int nrank,
                          UniqueId* clique_id) {
    return cnclInitComms(comms, num_comm, dev_list, rank_list, nrank,
                         clique_id);
  }

  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
    using Rt = Runtime<device>;

    int device_id = 0;
    INFINI_CHECK_CNRT(Rt::GetDevice(&device_id));
    return InitComms(comm, 1, &device_id, &rank, nranks, &id);
  }

  static Result CommDestroy(Comm comm) { return cnclFreeComm(comm); }

  static ReturnStatus Scatter(const void* send_buff, void* recv_buff,
                              size_t count, DataType data_type, int root,
                              Comm comm, Stream stream) {
    if constexpr (cncl::capabilities::kHasScatter<device>) {
      return Check(cnclScatter(send_buff, recv_buff, count, data_type, root,
                               comm, stream));
    } else {
      LOG("Native CNCL `Scatter` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
  }

  static Result Broadcast(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, int root, Comm comm,
                          Stream stream) {
    // Up to CNCL 1.30.8, `send_buffer` must not be `nullptr` on any rank, even
    // though only the root's payload is meaningful. Framework semantics allow
    // non-root ranks to pass `nullptr`; alias the receive buffer so CNCL
    // performs an in-place broadcast, overwriting it with the root's data.
    if (send_buff == nullptr) {
      send_buff = recv_buff;
    }
    return cnclBroadcast(send_buff, recv_buff, count, data_type, root, comm,
                         stream);
  }

  static Result AllReduce(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, RedOp op, Comm comm,
                          Stream stream) {
    return cnclAllReduce(send_buff, recv_buff, count, data_type, op, comm,
                         stream);
  }

  static Result Reduce(const void* send_buff, void* recv_buff, size_t count,
                       DataType data_type, RedOp op, int root, Comm comm,
                       Stream stream) {
    // Up to CNCL 1.30.8, `recv_buffer` must not be `nullptr` on any rank, even
    // though only the root's result is meaningful. Framework semantics allow
    // non-root ranks to pass `nullptr`; alias the send buffer so CNCL performs
    // an in-place reduce. The non-root result is scratch and ignored.
    if (recv_buff == nullptr) {
      recv_buff = const_cast<void*>(send_buff);
    }
    return cnclReduce(send_buff, recv_buff, count, data_type, op, root, comm,
                      stream);
  }

  static ReturnStatus Gather(const void* send_buff, void* recv_buff,
                             size_t count, DataType data_type, int root,
                             Comm comm, Stream stream) {
    if constexpr (cncl::capabilities::kHasGather<device>) {
      return Check(cnclGather(send_buff, recv_buff, count, data_type, root,
                              comm, stream));
    } else {
      LOG("Native CNCL `Gather` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
  }

  static Result AllGather(const void* send_buff, void* recv_buff,
                          size_t send_count, DataType data_type, Comm comm,
                          Stream stream) {
    return cnclAllGather(send_buff, recv_buff, send_count, data_type, comm,
                         stream);
  }

  static ReturnStatus AllToAll(const void* send_buff, void* recv_buff,
                               size_t count, DataType data_type, Comm comm,
                               Stream stream) {
    if constexpr (cncl::capabilities::kHasAllToAll<device>) {
      return Check(
          cnclAlltoAll(send_buff, recv_buff, count, data_type, comm, stream));
    } else {
      LOG("Native CNCL `AllToAll` is unavailable.");
      return ReturnStatus::kNotSupported;
    }
  }

  static Result ReduceScatter(const void* send_buff, void* recv_buff,
                              size_t recv_count, DataType data_type, RedOp op,
                              Comm comm, Stream stream) {
    return cnclReduceScatter(send_buff, recv_buff, recv_count, data_type, op,
                             comm, stream);
  }

  static Result Send(const void* send_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return PointToPoint(cnclSend, const_cast<void*>(send_buff), count,
                        data_type, peer, comm, stream);
  }

  static Result Recv(void* recv_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return PointToPoint(cnclRecv, recv_buff, count, data_type, peer, comm,
                        stream);
  }

  static Result GroupStart() {
    const Result result = cnclGroupStart();

    if (result == CNCL_RET_SUCCESS) {
      GroupState& group_state = GetGroupState();
      group_state.active = true;
      group_state.needs_default_queue_sync = false;
    }

    return result;
  }

  static Result GroupEnd() {
    GroupState& group_state = GetGroupState();
    const bool sync_default_queue = group_state.needs_default_queue_sync;

    const Result result = cnclGroupEnd();
    group_state.active = false;
    group_state.needs_default_queue_sync = false;

    if (sync_default_queue && result == CNCL_RET_SUCCESS) {
      INFINI_CHECK_CNRT(cnrtQueueSync(GetDefaultQueue()));
    }

    return result;
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_API_H_
