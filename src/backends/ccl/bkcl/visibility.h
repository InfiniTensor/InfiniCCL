#ifndef INFINI_CCL_BACKENDS_CCL_BKCL_VISIBILITY_H_
#define INFINI_CCL_BACKENDS_CCL_BKCL_VISIBILITY_H_

#include "backend.h"

namespace infini::ccl {

// BKCL p2p requires every rank to see all peer devices — ranks cannot
// narrow their visible-device set (XPU_VISIBLE_DEVICES et al.).
template <>
struct RequiresFullPeerDeviceVisibility<BackendType::kBkcl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_BKCL_VISIBILITY_H_
