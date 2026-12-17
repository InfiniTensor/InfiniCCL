#ifndef INFINI_CCL_BACKENDS_CCL_NCCL_HYGON_API_H_
#define INFINI_CCL_BACKENDS_CCL_NCCL_HYGON_API_H_

#include "backends/ccl/nccl/api.h"
#include "devices/hygon/runtime_.h"

namespace infini::ccl {
#ifdef INFINICCL_TP8
namespace hygon {
ncclResult_t Init(ncclComm_t*, int, ncclUniqueId, int);
ncclResult_t Destroy(ncclComm_t);
ncclResult_t AllReduce(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t,
                       ncclComm_t, hipStream_t);
}  // namespace hygon
#endif

template <>
struct NcclDataTypeTraits<Device::Type::kHygon> {
#if defined(RCCL_BFLOAT16) && RCCL_BFLOAT16
  static constexpr ncclDataType_t kBFloat16 = ncclBfloat16;
#else
  static constexpr ncclDataType_t kBFloat16 = ncclNumTypes;
#endif
};

template <>
struct CclApi<BackendType::kNccl, Device::Type::kHygon>
    : NcclApi<Device::Type::kHygon> {
#ifdef INFINICCL_TP8
  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
    return hygon::Init(comm, nranks, id, rank);
  }
  static Result CommDestroy(Comm comm) { return hygon::Destroy(comm); }
  static Result AllReduce(const void* send, void* receive, size_t count,
                          DataType dtype, RedOp op, Comm comm, Stream stream) {
    return hygon::AllReduce(send, receive, count, dtype, op, comm, stream);
  }
#endif
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_NCCL_HYGON_API_H_
