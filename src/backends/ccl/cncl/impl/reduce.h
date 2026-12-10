#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_REDUCE_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_REDUCE_H_

#include "backends/ccl/common/impl/reduce.h"

namespace infini::ccl {

template <Device::Type device>
class ReduceImpl<BackendType::kCncl, device>
    : public CclReduceImpl<BackendType::kCncl, device> {};

template <>
struct BackendEnabled<Reduce, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_REDUCE_H_
