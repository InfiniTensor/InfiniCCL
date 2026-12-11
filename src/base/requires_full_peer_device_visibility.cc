#include <cstddef>

#include "backend.h"
#include "backends/ccl/bkcl/visibility.h"
#include "comm.h"
#include "return_status_impl.h"
#include "runtime.h"

namespace infini::ccl {
namespace {

// Fold over every backend compiled into this library; backends that are
// not enabled have no visible specialization, so the primary template
// (false) applies — the query is a build-time property of this library.
template <auto... backends>
constexpr bool AnyRequiresFullVisibility(List<backends...>) {
  return (RequiresFullPeerDeviceVisibility<backends>::value || ...);
}

}  // namespace
}  // namespace infini::ccl

extern "C" int infinicclRequiresFullPeerDeviceVisibility(void) {
  return static_cast<int>(
      infini::ccl::AnyRequiresFullVisibility(infini::ccl::AllBackendTypes{}));
}
