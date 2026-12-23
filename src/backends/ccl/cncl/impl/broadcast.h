#ifndef INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_BROADCAST_H_
#define INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_BROADCAST_H_

#include "backends/ccl/common/impl/broadcast.h"
#include "base/broadcast.h"

namespace infini::ccl {

template <Device::Type device>
class BroadcastImpl<BackendType::kCncl, device>
    : public CclBroadcastImpl<BackendType::kCncl, device> {};

template <>
struct BackendEnabled<Broadcast, BackendType::kCncl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_CNCL_IMPL_BROADCAST_H_
