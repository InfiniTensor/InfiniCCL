#ifndef INFINI_CCL_BASE_DIRECT_REQUIRES_FULL_PEER_DEVICE_VISIBILITY_H_
#define INFINI_CCL_BASE_DIRECT_REQUIRES_FULL_PEER_DEVICE_VISIBILITY_H_

#include "backend.h"
#include "operation.h"
#include "return_status_impl.h"

namespace infini::ccl {

// Capability query, answerable before any communicator exists: nonzero
// when a backend compiled into this library requires every rank to see
// all peer devices for point-to-point communication (ranks cannot narrow
// their visible-device set via vendor visibility env vars). Build-time
// property — folds over every backend compiled into this library; backends
// that are not enabled have no visible specialization, so the primary
// template (false) applies.
class RequiresFullPeerDeviceVisibility
    : public DirectOperation<RequiresFullPeerDeviceVisibility> {
 public:
  template <typename Tag = void>
  static ReturnStatus Execute(int *requires_full_visibility) {
    if (requires_full_visibility == nullptr) {
      return ReturnStatus::kInvalidArgument;
    }
    *requires_full_visibility = AnyRequiresFullVisibility(AllBackendTypes{});
    return ReturnStatus::kSuccess;
  }

 private:
  template <auto... backends>
  static constexpr bool AnyRequiresFullVisibility(List<backends...>) {
    return (RequiresFullPeerVisibility<backends>::value || ...);
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_DIRECT_REQUIRES_FULL_PEER_DEVICE_VISIBILITY_H_
