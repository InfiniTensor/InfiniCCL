#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Scatter_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Scatter_H_

#include "backends/ccl/common/impl/scatter.h"

namespace infini::ccl {

template <Device::Type device>
class ScatterImpl<BackendType::kBkcl, device>
    : public CclScatterImpl<BackendType::kBkcl, device> {};

template <>
struct BackendEnabled<Scatter, BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Scatter_H_
