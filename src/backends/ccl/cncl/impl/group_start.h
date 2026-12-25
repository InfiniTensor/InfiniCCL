#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_GROUP_START_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_GROUP_START_H_

#include "backends/ccl/common/impl/group_start.h"

namespace infini::ccl {

template <Device::Type device>
class GroupStartImpl<BackendType::kCncl, device>
    : public CclGroupStartImpl<BackendType::kCncl, device> {};

template <>
struct BackendEnabled<GroupStart, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_GROUP_START_H_
