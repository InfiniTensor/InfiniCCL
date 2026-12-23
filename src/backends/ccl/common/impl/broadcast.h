#ifndef INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_BROADCAST_H_
#define INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_BROADCAST_H_

#include <limits>

#include "backends/ccl/common/api.h"
#include "backends/ccl/common/comm_instance.h"
#include "base/broadcast.h"
#include "communicator.h"
#include "data_type_impl.h"

namespace infini::ccl {

template <BackendType backend, Device::Type device>
class CclBroadcastImpl {
 public:
  static ReturnStatus Apply(const void* send_buff, void* recv_buff,
                            size_t count, DataType data_type, int root,
                            Communicator* comm, void* stream) {
    using Api = CclApi<backend, device>;
    using TypeMap = CclTypeMap<backend, device>;
    using CommInstance = CclCommInstance<Api>;

    if (!comm || comm->intra_comm_backend() != backend ||
        comm->device_type() != device) {
      return ReturnStatus::kInternalError;
    }

    auto* intra = static_cast<CommInstance*>(comm->intra_comm());
    if (!intra || !intra->handle) {
      return ReturnStatus::kInternalError;
    }

    typename Api::DataType ccl_type{};
    if (!TypeMap::ToBackendDataType(data_type, &ccl_type)) {
      return ReturnStatus::kNotSupported;
    }

    if (count > std::numeric_limits<size_t>::max() / kDataTypeToSize.at(data_type)) {
      return ReturnStatus::kInvalidArgument;
    }
    return Api::Check(Api::Broadcast(
        send_buff, recv_buff, count, ccl_type, root, intra->handle,
        reinterpret_cast<typename Api::Stream>(stream)));
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_COMMON_IMPL_BROADCAST_H_
