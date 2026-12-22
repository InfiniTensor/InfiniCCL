#ifndef INFINI_CCL_BACKENDS_CCL_NCCL_NVIDIA_API_H_
#define INFINI_CCL_BACKENDS_CCL_NCCL_NVIDIA_API_H_

#include <memory>

#include "backends/ccl/nccl/api.h"
#include "devices/nvidia/runtime_.h"

namespace infini::ccl {

template <>
struct NcclDataTypeTraits<Device::Type::kNvidia> {
#if defined(__CUDA_BF16_TYPES_EXIST__)
  static constexpr ncclDataType_t kBFloat16 = ncclBfloat16;
#else
  static constexpr ncclDataType_t kBFloat16 = ncclNumTypes;
#endif
};

template <>
struct CclApi<BackendType::kNccl, Device::Type::kNvidia>
    : NcclApi<Device::Type::kNvidia> {
  struct PeerPair;
  struct Comm {
    ncclComm_t native{};
    std::shared_ptr<PeerPair> pair;
    int rank{};
    operator ncclComm_t() const { return native; }
  };

  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank);
  static Result AllReduce(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, RedOp op, const Comm& comm,
                          Stream stream);
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_NCCL_NVIDIA_API_H_
