#pragma once

// Stand in for the CMake probes for unrelated optional collectives.
#include "device.h"

namespace infini::ccl::cncl::capabilities {
template <Device::Type> constexpr bool kHasGather = false;
template <Device::Type> constexpr bool kHasScatter = false;
template <Device::Type> constexpr bool kHasAllToAll = false;
template <Device::Type> constexpr bool kHasNativeGather = false;
template <Device::Type> constexpr bool kHasNativeScatter = false;
template <Device::Type> constexpr bool kHasNativeAllToAll = false;
}  // namespace infini::ccl::cncl::capabilities
