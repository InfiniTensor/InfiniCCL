#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_MARS_API_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_MARS_API_H_

#include <hccl.h>

#include <cstddef>

#include "backends/ccl/common/api.h"
#include "backends/ccl/hccl/capabilities.h"
#include "backends/ccl/hccl/mars/all_reduce.h"
#include "devices/mars/runtime_.h"
#include "logging.h"
#include "return_status_impl.h"
#include "runtime.h"

namespace infini::ccl {

template <>
struct CclApi<BackendType::kHccl, Device::Type::kMars> {
  static constexpr BackendType kBackendType = BackendType::kHccl;

  static constexpr Device::Type kDeviceType = Device::Type::kMars;

  static constexpr bool kHasNativeAllToAll =
      hccl::capabilities::kHasNativeAllToAll<kDeviceType>;

  static constexpr bool kHasNativeScatter =
      hccl::capabilities::kHasNativeScatter<kDeviceType>;

  static constexpr bool kHasNativeGather =
      hccl::capabilities::kHasNativeGather<kDeviceType>;

  using Comm = hcclComm_t;

  using UniqueId = hcclUniqueId;

  using Result = hcclResult_t;

  using DataType = hcclDataType_t;

  using RedOp = hcclRedOp_t;

  using Stream = typename Runtime<kDeviceType>::Stream;

  static ReturnStatus Check(Result result) {
    if (result != hcclSuccess) {
      LOG(hcclGetErrorString(result));
      return ReturnStatus::kSystemError;
    }
    return ReturnStatus::kSuccess;
  }

  static Result GetUniqueId(UniqueId* id) { return hcclGetUniqueId(id); }

  static Result CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
    return hcclCommInitRank(comm, nranks, id, rank);
  }

  static Result CommDestroy(Comm comm) { return hcclCommDestroy(comm); }

  // Dependent calls defer lookup of optional HPCC APIs until the common
  // implementation selects the native path at compile time.
  template <typename DType>
  static ReturnStatus Scatter(const void* send_buff, void* recv_buff,
                              size_t count, DType data_type, int root,
                              Comm comm, Stream stream) {
    return Check(hcclScatter(send_buff, recv_buff, count, data_type, root, comm,
                             stream));
  }

  static Result Broadcast(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, int root, Comm comm,
                          Stream stream) {
    return hcclBroadcast(send_buff, recv_buff, count, data_type, root, comm,
                         stream);
  }

  static Result AllReduce(const void* send_buff, void* recv_buff, size_t count,
                          DataType data_type, RedOp op, Comm comm,
                          Stream stream) {
    return hccl::mars::AllReduce(send_buff, recv_buff, count, data_type, op,
                                 comm, stream);
  }

  template <typename DType>
  static ReturnStatus Gather(const void* send_buff, void* recv_buff,
                             size_t count, DType data_type, int root, Comm comm,
                             Stream stream) {
    return Check(
        hcclGather(send_buff, recv_buff, count, data_type, root, comm, stream));
  }

  static Result AllGather(const void* send_buff, void* recv_buff,
                          size_t send_count, DataType data_type, Comm comm,
                          Stream stream) {
    return hcclAllGather(send_buff, recv_buff, send_count, data_type, comm,
                         stream);
  }

  template <typename DType>
  static ReturnStatus AllToAll(const void* send_buff, void* recv_buff,
                               size_t count, DType data_type, Comm comm,
                               Stream stream) {
    return Check(
        hcclAllToAll(send_buff, recv_buff, count, data_type, comm, stream));
  }

  static Result ReduceScatter(const void* send_buff, void* recv_buff,
                              size_t recv_count, DataType data_type, RedOp op,
                              Comm comm, Stream stream) {
    return hcclReduceScatter(send_buff, recv_buff, recv_count, data_type, op,
                             comm, stream);
  }

  static Result Send(const void* send_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return hcclSend(send_buff, count, data_type, peer, comm, stream);
  }

  static Result Recv(void* recv_buff, size_t count, DataType data_type,
                     int peer, Comm comm, Stream stream) {
    return hcclRecv(recv_buff, count, data_type, peer, comm, stream);
  }

  static Result GroupStart() { return hcclGroupStart(); }

  static Result GroupEnd() { return hcclGroupEnd(); }

  static Result Reduce(const void* send_buff, void* recv_buff, size_t count,
                       DataType data_type, RedOp op, int root, Comm comm,
                       Stream stream) {
    return hcclReduce(send_buff, recv_buff, count, data_type, op, root, comm,
                      stream);
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_MARS_API_H_
