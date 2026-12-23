#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_COMM_DESTROY_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_COMM_DESTROY_H_

#include "backends/ccl/common/impl/comm_destroy.h"

namespace infini::ccl {

template <Device::Type device>
class CommDestroyImpl<BackendType::kCncl, device> {
 public:
  static ReturnStatus Apply(void* comm) {
    using Api = CclApi<BackendType::kCncl, device>;
    using CommInstance = CclCommInstance<Api>;
    auto* owner = static_cast<Communicator*>(comm);
    if (owner == nullptr) return ReturnStatus::kInvalidArgument;
    if (auto* intra = static_cast<CommInstance*>(owner->intra_comm())) {
      if (intra->handle != typename Api::Comm{}) {
        const auto status = Api::Check(Api::CommDestroy(intra->handle));
        if (status != ReturnStatus::kSuccess) return status;
        intra->handle = {};
      }
    }
    owner->set_intra_comm(nullptr);
    return ReturnStatus::kSuccess;
  }
};

template <>
struct BackendEnabled<CommDestroy, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_COMM_DESTROY_H_
