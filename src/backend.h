#ifndef INFINI_CCL_BACKEND_H_
#define INFINI_CCL_BACKEND_H_

#include <cstdint>

#include "traits.h"

namespace infini::ccl {

enum class BackendType : int8_t {
  kOmpi = 0,
  kGloo = 1,
  kNccl = 2,
  kMccl = 3,
  kRccl = 4,
  kCncl = 5,
  kHccl = 6,
  kBkcl = 7,
  kCount
};

using AllBackendTypes =
    List<BackendType::kOmpi, BackendType::kGloo, BackendType::kNccl,
         BackendType::kMccl, BackendType::kRccl, BackendType::kCncl,
         BackendType::kHccl, BackendType::kBkcl>;

template <typename Key, BackendType>
struct BackendEnabled : std::false_type {};

// Deferred computation of active backends for a specific operation Key.
template <typename Key>
struct ActiveBackendsImpl {
  struct Filter {
    template <auto kBackend>
    std::enable_if_t<
        BackendEnabled<Key, static_cast<BackendType>(kBackend)>::value>
    operator()(ValueTag<kBackend>) const {}
  };

  using type = typename FilterList<Filter, std::tuple<>, AllBackendTypes>::type;
};

template <typename Key>
using ActiveBackends = typename ActiveBackendsImpl<Key>::type;

// True when the backend's point-to-point path requires every rank to see
// all peer devices, so ranks cannot narrow their visible-device set via
// vendor visibility env vars (`XPU_VISIBLE_DEVICES` et al.). The public
// query is the `RequiresFullPeerDeviceVisibility` direct operation; the
// trait name drops `Device` to leave that class name free for it.
template <BackendType backend_type>
struct RequiresFullPeerVisibility : std::false_type {};

// Priority trait for backend selection.
template <BackendType backend_type>
struct BackendPriority {
  static constexpr int value = 0;
};

template <>
struct BackendPriority<BackendType::kOmpi> {
  static constexpr int value = 1;
};

template <>
struct BackendPriority<BackendType::kNccl> {
  static constexpr int value = 10;
};

template <>
struct BackendPriority<BackendType::kMccl> {
  static constexpr int value = 10;
};

template <>
struct BackendPriority<BackendType::kCncl> {
  static constexpr int value = 10;
};

template <>
struct BackendPriority<BackendType::kHccl> {
  static constexpr int value = 10;
};

template <>
struct BackendPriority<BackendType::kBkcl> {
  static constexpr int value = 10;
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKEND_H_
