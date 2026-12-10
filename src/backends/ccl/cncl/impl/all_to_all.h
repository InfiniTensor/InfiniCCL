#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_ALL_TO_ALL_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_ALL_TO_ALL_H_

#include "backends/ccl/common/impl/all_to_all.h"

namespace infini::ccl {

template <Device::Type device>
class AllToAllImpl<BackendType::kCncl, device>
    : public CclAllToAllImpl<BackendType::kCncl, device> {};

template <>
struct BackendEnabled<AllToAll, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_ALL_TO_ALL_H_
