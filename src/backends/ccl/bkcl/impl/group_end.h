#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_GROUP_END_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_GROUP_END_H_

#include "backends/ccl/common/impl/group_end.h"

namespace infini::ccl {

template <Device::Type device>
class GroupEndImpl<BackendType::kBkcl, device>
    : public CclGroupEndImpl<BackendType::kBkcl, device> {};

template <>
struct BackendEnabled<GroupEnd, BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_GROUP_END_H_
