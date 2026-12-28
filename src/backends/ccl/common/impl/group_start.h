#ifndef INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_START_H_
#define INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_START_H_

#include "backends/ccl/common/api.h"
#include "base/group_start.h"

namespace infini::ccl {

template <BackendType backend, Device::Type device>
class CclGroupStartImpl {
 public:
  static ReturnStatus Apply() {
    using Api = CclApi<backend, device>;
    return Api::Check(Api::GroupStart());
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_START_H_
