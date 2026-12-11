#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_SCATTER_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_SCATTER_H_

#include "backends/ccl/common/impl/scatter.h"

namespace infini::ccl {

template <Device::Type device>
class ScatterImpl<BackendType::kCncl, device>
    : public CclScatterImpl<BackendType::kCncl, device> {};

template <>
struct BackendEnabled<Scatter, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_SCATTER_H_
