#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_API_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_API_H_

#include <cncl.h>

#include <cstddef>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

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

  using UniqueId = cnclCliqueId;
  using Result = cnclResult_t;
  using DataType = cnclDataType_t;
  using RedOp = cnclReduceOp_t;
  using Stream = typename Runtime<device>::Stream;

  struct CollectiveOrder {
    cnclComm_t handle{};
    std::mutex mutex;
    Stream stream = nullptr;
    std::deque<cnrtNotifier_t> pending;
    bool failed = false;
    bool close_attempted = false;
    Result close_status = CNCL_RET_SUCCESS;
  };
  using Comm = CollectiveOrder*;

 private:
  // CNCL does not support a `nullptr` queue argument, so we need to manage a
  // default queue for synchronous operations.
  struct DefaultQueue {
    Stream queue = nullptr;
    int device_id = -1;

    // The runtime may already be shutting down during TLS destruction.
    static void Report(const char* op, cnrtRet_t status) noexcept {
      std::fprintf(stderr, "[InfiniCCL ERROR] CNCL default queue %s: CNRT %d\n",
                   op, static_cast<int>(status));
    }

    cnrtRet_t Release(int current) noexcept {
      const bool switched = current != device_id;
      if (switched) {
        const auto status = cnrtSetDevice(device_id);
        if (status != cnrtSuccess) return status;
      }

      const auto destroyed = cnrtQueueDestroy(queue);
      // Restore before checking the destroy status, including on failure.
      const auto restored = switched ? cnrtSetDevice(current) : cnrtSuccess;
      if (destroyed == cnrtSuccess) {
        queue = nullptr;
        device_id = -1;
      }
      if (restored != cnrtSuccess) {
        if (destroyed != cnrtSuccess) Report("destroy", destroyed);
        return restored;
      }
      return destroyed;
    }

    ~DefaultQueue() noexcept {
      if (queue == nullptr) return;
      int current = -1;
      auto status = cnrtGetDevice(&current);
      if (status == cnrtSuccess) status = Release(current);
      if (status != cnrtSuccess) Report("cleanup", status);
    }

    cnrtRet_t SetDevice(int new_device_id) {
      if (queue != nullptr) {
        const auto status = Release(new_device_id);
        if (status != cnrtSuccess) return status;
      }
      Stream created = nullptr;
      const auto status = cnrtQueueCreate(&created);
      if (status != cnrtSuccess) return status;
      queue = created;
      device_id = new_device_id;
      return cnrtSuccess;
    }
  };

  static Stream GetDefaultQueue() {
    thread_local DefaultQueue default_queue;

    int device_id = 0;
    if (cnrtGetDevice(&device_id) != cnrtSuccess) return nullptr;
    if (default_queue.device_id != device_id &&
        default_queue.SetDevice(device_id) != cnrtSuccess)
      return nullptr;
    return default_queue.queue;
  }

  template <typename Operation, typename... Args>
  static Result Submit(Comm comm, Stream stream, Operation operation, Args... args) {
    if (!comm) return CNCL_RET_ERR_NULL_POINTER;
    {
      // Do not hold the ordering lock across a blocking point-to-point call.
      std::lock_guard<std::mutex> lock(comm->mutex);
      if (comm->failed || comm->close_attempted) return CNCL_RET_ERR_MLU_RUNTIME;
    }
    // Up to CNCL 1.30.8, a `nullptr` queue argument is unsupported.
    // Synchronize the fallback queue to preserve the synchronous behavior of
    // the `nullptr` path; explicit queues stay async. Future CNCL versions may
    // remove this compatibility path.
    const bool is_default_queue = stream == nullptr;
    if (is_default_queue) {
      stream = GetDefaultQueue();
      if (!stream) return CNCL_RET_ERR_MLU_RUNTIME;
    }

    Result result = operation(args..., comm->handle, stream);
    if (is_default_queue && cnrtQueueSync(stream) != cnrtSuccess &&
        result == CNCL_RET_SUCCESS)
      result = CNCL_RET_ERR_MLU_RUNTIME;
    if (result != CNCL_RET_SUCCESS) {
      std::lock_guard<std::mutex> lock(comm->mutex);
      comm->failed = true;
    }
    return result;
  }

  template <typename Operation, typename... Args>
  static Result SubmitCollective(Comm comm, Stream stream, Operation operation,
                                 Args... args) {
    if (!comm) return CNCL_RET_ERR_NULL_POINTER;
    const bool synchronous = stream == nullptr;
    if (synchronous) stream = GetDefaultQueue();
    if (!stream) return CNCL_RET_ERR_MLU_RUNTIME;
    std::lock_guard<std::mutex> lock(comm->mutex);
    if (comm->failed || comm->close_attempted) return CNCL_RET_ERR_MLU_RUNTIME;

    // The successor's signal only completes after its cross-queue wait.
    // Query that successor before retiring the notifier the wait consumes.
    while (comm->pending.size() > 1) {
      const auto state = cnrtQueryNotifier(comm->pending[1]);
      if (state == cnrtErrorBusy || state == cnrtErrorNotReady) break;
      if (state != cnrtSuccess) {
        comm->failed = true;
        return CNCL_RET_ERR_MLU_RUNTIME;
      }
      if (cnrtNotifierDestroy(comm->pending.front()) != cnrtSuccess) {
        comm->failed = true;
        return CNCL_RET_ERR_MLU_RUNTIME;
      }
      comm->pending.pop_front();
    }
    const auto tail = comm->pending.empty() ? nullptr : comm->pending.back();
    cnrtNotifier_t next = nullptr;
    if (cnrtNotifierCreateWithFlags(&next, CNRT_NOTIFIER_DISABLE_TIMING) != cnrtSuccess)
      return CNCL_RET_ERR_MLU_RUNTIME;
    try {
      comm->pending.push_back(next);
    } catch (const std::bad_alloc&) {
      (void)cnrtNotifierDestroy(next);
      return CNCL_RET_ERR_SYS_MALLOC;
    }
    if (tail != nullptr && comm->stream != stream &&
        cnrtQueueWaitNotifier(tail, stream, 0) != cnrtSuccess) {
      comm->pending.pop_back();
      (void)cnrtNotifierDestroy(next);
      comm->failed = true;
      return CNCL_RET_ERR_MLU_RUNTIME;
    }
    const auto submitted = operation(args..., comm->handle, stream);
    if (submitted != CNCL_RET_SUCCESS || cnrtPlaceNotifier(next, stream) != cnrtSuccess) {
      // Work may already reference caller buffers even if notification failed.
      // The internal queue is invisible to callers, so drain it before return.
      comm->failed = true;
      if (synchronous && cnrtQueueSync(stream) != cnrtSuccess)
        LOG("CNCL default queue drain failed after collective failure.");
      comm->pending.pop_back();
      (void)cnrtNotifierDestroy(next);
      return submitted == CNCL_RET_SUCCESS ? CNCL_RET_ERR_MLU_RUNTIME : submitted;
    }
    comm->stream = stream;
    if (synchronous && cnrtQueueSync(stream) != cnrtSuccess) {
      comm->failed = true;
      return CNCL_RET_ERR_MLU_RUNTIME;
    }
    return submitted;
  }

 public:
  static ReturnStatus Check(Result result) {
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
    if (num_comm <= 0 || comms == nullptr) return CNCL_RET_ERR_INTERNAL;
    try {
      std::vector<std::unique_ptr<CollectiveOrder>> owners;
      std::vector<cnclComm_t> native(num_comm);
      owners.reserve(num_comm);
      for (int i = 0; i < num_comm; ++i) {
        owners.emplace_back(std::make_unique<CollectiveOrder>());
      }
      const auto result =
          cnclInitComms(native.data(), num_comm, dev_list, rank_list, nrank, clique_id);
      if (result != CNCL_RET_SUCCESS) return result;
      // Validate the whole group before publishing any wrapper.
      for (auto handle : native) {
        if (handle != nullptr) continue;
        for (auto initialized : native) {
          if (initialized) (void)cnclFreeComm(initialized);
        }
        return CNCL_RET_ERR_INTERNAL;
      }
      for (int i = 0; i < num_comm; ++i) {
        owners[i]->handle = native[i];
        comms[i] = owners[i].release();
      }
      return result;
    } catch (const std::bad_alloc&) {
      return CNCL_RET_ERR_SYS_MALLOC;
    }
  }

  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
    using Rt = Runtime<device>;

    int device_id = 0;
    if (Rt::GetDevice(&device_id) != cnrtSuccess) return CNCL_RET_ERR_MLU_RUNTIME;
    return InitComms(comm, 1, &device_id, &rank, nranks, &id);
  }

  static Result CommDestroy(Comm comm) {
    if (comm == nullptr) return CNCL_RET_ERR_NULL_POINTER;
    {
      std::lock_guard<std::mutex> lock(comm->mutex);
      if (comm->close_attempted) return comm->close_status;
      comm->close_attempted = true;
      // A failed submission does not prove that outstanding communication or
      // waits stopped using their resources. Preserve ownership on failure.
      if (comm->failed || (!comm->pending.empty() &&
                           cnrtWaitNotifier(comm->pending.back()) != cnrtSuccess)) {
        comm->close_status = CNCL_RET_ERR_MLU_RUNTIME;
        return comm->close_status;
      }
      while (!comm->pending.empty()) {
        if (cnrtNotifierDestroy(comm->pending.front()) != cnrtSuccess) {
          comm->close_status = CNCL_RET_ERR_MLU_RUNTIME;
          return comm->close_status;
        }
        comm->pending.pop_front();
      }
      comm->close_status = cnclFreeComm(comm->handle);
      if (comm->close_status != CNCL_RET_SUCCESS) return comm->close_status;
    }
    delete comm;
    return CNCL_RET_SUCCESS;
  }

  static Result AllReduce(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, RedOp op, Comm comm,
                          Stream stream) {
    return SubmitCollective(comm, stream, cnclAllReduce, send_buff, recv_buff,
                            count, data_type, op);
  }

  static Result AllGather(const void* send_buff, void* recv_buff,
                          size_t send_count, DataType data_type, Comm comm,
                          Stream stream) {
    return SubmitCollective(comm, stream, cnclAllGather, send_buff, recv_buff,
                            send_count, data_type);
  }

  static Result Broadcast(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, int root, Comm comm,
                          Stream stream) {
    // Broadcast::Execute permits a null source only on non-root ranks.
    // Use CNCL's in-place form there rather than passing a null buffer.
    const void* source = send_buff ? send_buff : recv_buff;
    return SubmitCollective(comm, stream, cnclBroadcast, source, recv_buff,
                            count, data_type, root);
  }

  static Result ReduceScatter(const void* send_buff, void* recv_buff,
                              size_t recv_count, DataType data_type, RedOp op,
                              Comm comm, Stream stream) {
    return SubmitCollective(comm, stream, cnclReduceScatter, send_buff,
                            recv_buff, recv_count, data_type, op);
  }

  static Result Send(const void* send_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return Submit(comm, stream, cnclSend, const_cast<void*>(send_buff), count,
                  data_type, peer);
  }

  static Result Recv(void* recv_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return Submit(comm, stream, cnclRecv, recv_buff, count, data_type, peer);
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_API_H_
