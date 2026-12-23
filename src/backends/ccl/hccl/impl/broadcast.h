#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_BROADCAST_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_BROADCAST_H_

#include <cstdint>
#include <limits>

#include "backends/ccl/common/comm_instance.h"
#include "base/broadcast.h"

namespace infini::ccl {

template <Device::Type device>
class BroadcastImpl<BackendType::kHccl, device> {
 public:
  static ReturnStatus Apply(const void* send_buff, void* recv_buff,
                            size_t count, DataType data_type, int root,
                            Communicator* comm, void* stream) {
    using Api = CclApi<BackendType::kHccl, device>;
    using TypeMap = CclTypeMap<BackendType::kHccl, device>;
    if (!comm || comm->intra_comm_backend() != BackendType::kHccl) {
      return ReturnStatus::kInternalError;
    }
    if (comm->device_type() != device) {
      return ReturnStatus::kInvalidArgument;
    }
    auto* intra = static_cast<CclCommInstance<Api>*>(comm->intra_comm());
    if (!intra || !intra->handle) {
      return ReturnStatus::kInternalError;
    }
    typename Api::DataType native_type{};
    if (!TypeMap::ToBackendDataType(data_type, &native_type)) {
      return ReturnStatus::kNotSupported;
    }
    const size_t width = kDataTypeToSize.at(data_type);
    if (count > std::numeric_limits<size_t>::max() / width) {
      return ReturnStatus::kInvalidArgument;
    }
    size_t copy_bytes = 0;
    if (comm->rank() == root && send_buff != recv_buff) {
      const auto src = reinterpret_cast<std::uintptr_t>(send_buff);
      const auto dst = reinterpret_cast<std::uintptr_t>(recv_buff);
      copy_bytes = count * width;
      if ((src > dst ? src - dst : dst - src) < copy_bytes) {
        return ReturnStatus::kInvalidArgument;
      }
    }
    return Api::Broadcast(
        send_buff, recv_buff, count, native_type, root, intra->handle,
        reinterpret_cast<typename Api::Stream>(stream), copy_bytes);
  }
};

template <>
struct BackendEnabled<Broadcast, BackendType::kHccl> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_IMPL_BROADCAST_H_
