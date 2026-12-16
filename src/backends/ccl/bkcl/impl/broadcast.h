#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_BROADCAST_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_BROADCAST_H_

#include "backends/ccl/common/impl/broadcast.h"
#include "base/broadcast.h"

namespace infini::ccl {

template <Device::Type device>
class BroadcastImpl<BackendType::kBkcl, device>
    : public CclBroadcastImpl<BackendType::kBkcl, device> {};

template <>
struct BackendEnabled<Broadcast, BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_IMPL_BROADCAST_H_
