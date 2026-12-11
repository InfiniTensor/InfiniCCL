#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_REDUCE_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_REDUCE_H_

#include "backends/ccl/common/impl/reduce.h"
#include "base/reduce.h"

namespace infini::ccl {

template <Device::Type device>
class ReduceImpl<BackendType::kHccl, device>
    : public CclReduceImpl<BackendType::kHccl, device> {};

template <>
struct BackendEnabled<Reduce, BackendType::kHccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_REDUCE_H_
