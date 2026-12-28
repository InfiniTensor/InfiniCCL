#ifndef INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_END_H_
#define INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_END_H_

#include "backends/ccl/common/impl/group_end.h"

namespace infini::ccl {

template <Device::Type device>
class GroupEndImpl<BackendType::kMccl, device>
    : public CclGroupEndImpl<BackendType::kMccl, device> {};

template <>
struct BackendEnabled<GroupEnd, BackendType::kMccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_END_H_
