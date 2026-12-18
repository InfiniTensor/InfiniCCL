#ifndef INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_END_H_
#define INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_END_H_

#include "backends/ccl/common/api.h"
#include "base/group_end.h"

namespace infini::ccl {

template <BackendType backend, Device::Type device>
class CclGroupEndImpl {
 public:
  static ReturnStatus Apply() {
    using Api = CclApi<backend, device>;
    return Api::Check(Api::GroupEnd());
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_GROUP_END_H_
