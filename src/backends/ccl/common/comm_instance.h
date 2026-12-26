#ifndef INFINI_CCL_BACKENDS_CCL_COMMON_COMM_INSTANCE_H_
#define INFINI_CCL_BACKENDS_CCL_COMMON_COMM_INSTANCE_H_

#include <utility>

#include "backends/ccl/common/api.h"
#include "communicator.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <typename Api>
struct CclCommInstance : public BackendCommInstance {
  using Comm = typename Api::Comm;

  Comm handle{};

  CclCommInstance() { type = Api::kBackendType; }

  ~CclCommInstance() override { (void)Destroy(); }

  ReturnStatus Destroy() {
    if (handle == Comm{}) {
      return ReturnStatus::kSuccess;
    }

    // A failed destroy may already have consumed the backend handle.
    return Api::Check(Api::CommDestroy(std::exchange(handle, Comm{})));
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_COMMON_COMM_INSTANCE_H_
