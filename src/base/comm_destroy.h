#ifndef INFINI_CCL_BASE_COMM_DESTROY_H_
#define INFINI_CCL_BASE_COMM_DESTROY_H_

#include "communicator.h"
#include "logging.h"
#include "operation.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <BackendType backend_type, Device::Type device_type>
struct CommDestroyImpl;

class CommDestroy : public Operation<CommDestroy> {
 public:
  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Execute(void *comm_handle) {
    if (!comm_handle) {
      // TODO(lzm): change to use `glog`.
      LOG("Invalid communicator handle for `CommDestroy`.");
      return ReturnStatus::kInvalidArgument;
    }

    auto *comm = static_cast<Communicator *>(comm_handle);
    const bool had_intra = comm->intra_comm() != nullptr;
    auto status =
        CommDestroyImpl<backend_type, device_type>::Apply(comm_handle);

    // A detached CCL slot has been consumed, even on a vendor error.
    // A failed preflight leaves ownership with the caller.
    if (status == ReturnStatus::kSuccess ||
        (had_intra && !comm->intra_comm())) {
      delete comm;
    }

    return status;
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_COMM_DESTROY_H_
