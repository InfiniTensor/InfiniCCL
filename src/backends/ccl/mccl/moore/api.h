#ifndef INFINI_CCL_BACKENDS_CCL_MCCL_MOORE_API_H_
#define INFINI_CCL_BACKENDS_CCL_MCCL_MOORE_API_H_

#include "backends/ccl/mccl/api.h"
#include "devices/moore/runtime_.h"

namespace infini::ccl {
struct McclMooreComm;

template <>
struct McclDataTypeTraits<Device::Type::kMoore> {
#if defined(MARCH_TYPE) && MARCH_TYPE >= 220
  static constexpr mcclDataType_t kBFloat16 = mcclBfloat16;
#else
  static constexpr mcclDataType_t kBFloat16 = mcclNumTypes;
#endif
};

template <>
struct CclApi<BackendType::kMccl, Device::Type::kMoore>
    : McclApi<Device::Type::kMoore> {
  using Comm = McclMooreComm*;
  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank);
  static Result CommDestroy(Comm comm);
  static Result AllReduce(const void* send, void* receive, size_t count,
                          DataType dtype, RedOp op, Comm comm, Stream stream);
  static Result Broadcast(const void* send, void* receive, size_t count,
                          DataType dtype, int root, Comm comm, Stream stream);
  static Result Reduce(const void* send, void* receive, size_t count,
                       DataType dtype, RedOp op, int root, Comm comm,
                       Stream stream);
  static Result AllGather(const void* send, void* receive, size_t count,
                          DataType dtype, Comm comm, Stream stream);
  static Result ReduceScatter(const void* send, void* receive, size_t count,
                              DataType dtype, RedOp op, Comm comm,
                              Stream stream);
  static ReturnStatus Gather(const void* send, void* receive, size_t count,
                             DataType dtype, int root, Comm comm,
                             Stream stream);
  static ReturnStatus Scatter(const void* send, void* receive, size_t count,
                              DataType dtype, int root, Comm comm,
                              Stream stream);
  static ReturnStatus AllToAll(const void* send, void* receive, size_t count,
                               DataType dtype, Comm comm, Stream stream);
  static Result Send(const void* send, size_t count, DataType dtype, int peer,
                     Comm comm, Stream stream);
  static Result Recv(void* receive, size_t count, DataType dtype, int peer,
                     Comm comm, Stream stream);
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_MCCL_MOORE_API_H_
