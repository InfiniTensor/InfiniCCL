#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Reduce_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Reduce_H_

#include "backends/ccl/common/impl/reduce.h"

namespace infini::ccl {

template <Device::Type device>
class ReduceImpl<BackendType::kBkcl, device>
    : public CclReduceImpl<BackendType::kBkcl, device> {};

template <>
struct BackendEnabled<Reduce, BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_Reduce_H_
