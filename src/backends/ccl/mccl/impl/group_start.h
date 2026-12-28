#ifndef INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_START_H_
#define INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_START_H_

#include "backends/ccl/common/impl/group_start.h"

namespace infini::ccl {

template <Device::Type device>
class GroupStartImpl<BackendType::kMccl, device>
    : public CclGroupStartImpl<BackendType::kMccl, device> {};

template <>
struct BackendEnabled<GroupStart, BackendType::kMccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_MCCL_IMPL_GROUP_START_H_
