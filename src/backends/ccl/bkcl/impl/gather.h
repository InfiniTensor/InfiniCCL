#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Gather_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Gather_H_

#include "backends/ccl/common/impl/gather.h"

namespace infini::ccl {

template <Device::Type device>
class GatherImpl<BackendType::kBkcl, device>
    : public CclGatherImpl<BackendType::kBkcl, device> {};

template <>
struct BackendEnabled<Gather, BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Gather_H_
