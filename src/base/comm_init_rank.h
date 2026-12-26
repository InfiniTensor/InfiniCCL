#ifndef INFINI_CCL_BASE_COMM_INIT_RANK_H_
#define INFINI_CCL_BASE_COMM_INIT_RANK_H_

#include <memory>

#include "comm.h"
#include "communicator.h"
#include "logging.h"
#include "operation.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <BackendType backend_type, Device::Type device_type>
struct CommInitRankImpl;

class CommInitRank : public Operation<CommInitRank> {
 public:
  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Execute(void **comm_handle, int nranks,
                              infinicclUniqueId id, int rank) {
    // Zero is reserved for the original implicit grouping policy.
    return Initialize<backend_type, device_type>(comm_handle, nranks, id, rank,
                                                 0);
  }

  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Execute(void **comm_handle, int nranks,
                              infinicclUniqueId id, int rank, int process_size) {
    if (process_size <= 0 || process_size > nranks || rank < 0 ||
        rank >= nranks) {
      return ReturnStatus::kInvalidArgument;
    }
    return Initialize<backend_type, device_type>(comm_handle, nranks, id, rank,
                                                 process_size);
  }

 private:
  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Initialize(void **comm_handle, int nranks,
                                 const infinicclUniqueId &id, int rank,
                                 int process_size) {
    if (!comm_handle) {
      LOG("Invalid communicator handle for `CommInitRank`.");
      return ReturnStatus::kInvalidArgument;
    }

    constexpr Device::Type kDev =
        ListGetBest<DevicePriority>(ActiveDevices<CommInitRank>{});
    using Rt = Runtime<kDev>;

    int current_dev = 0;
    CHECK_STATUS(Rt, Rt::GetDevice(&current_dev));

    auto *comm = static_cast<Communicator *>(*comm_handle);
    if (comm && comm->intra_comm()) {
      return ReturnStatus::kInvalidArgument;
    }

    // Publish a new handle only after the backend accepts the entire group.
    std::unique_ptr<Communicator> pending;
    if (!comm) {
      pending = std::make_unique<Communicator>(kDev, current_dev);
      comm = pending.get();
    }
    const int previous_dev = comm->device_id();
    comm->set_device_id(current_dev);
    auto status = CommInitRankImpl<backend_type, device_type>::Apply(
        comm, nranks, id, rank, process_size);
    if (status != ReturnStatus::kSuccess) {
      comm->set_device_id(previous_dev);
    } else if (pending) {
      *comm_handle = pending.release();
    }
    return status;
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_COMM_INIT_RANK_H_
