#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_

#include <limits>
#include <sstream>

#include "backends/mpi/ompi/buffer_plan.h"
#include "backends/mpi/ompi/checks.h"
#include "backends/mpi/ompi/comm_instance.h"
#include "backends/mpi/ompi/type_map.h"
#include "base/all_gather.h"
#include "communicator.h"
#include "logging.h"

namespace infini::ccl {

namespace detail {

struct AllGatherLayout {
  size_t send_bytes = 0;

  size_t recv_bytes = 0;

  int mpi_count = 0;
};

inline ReturnStatus BuildAllGatherLayout(size_t count, DataType data_type,
                                         int size, AllGatherLayout *layout) {
  if (size <= 0 ||
      count > static_cast<size_t>(std::numeric_limits<int>::max())) {
    LOG("Invalid communicator size or MPI count for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  const size_t type_size = kDataTypeToSize.at(data_type);
  if (count > std::numeric_limits<size_t>::max() / type_size) {
    LOG("Send byte size overflow for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  const size_t send_bytes = count * type_size;
  const size_t rank_count = static_cast<size_t>(size);
  if (send_bytes > std::numeric_limits<size_t>::max() / rank_count) {
    LOG("Receive byte size overflow for `AllGather`.");
    return ReturnStatus::kInvalidArgument;
  }

  layout->send_bytes = send_bytes;
  layout->recv_bytes = send_bytes * rank_count;
  layout->mpi_count = static_cast<int>(count);
  return ReturnStatus::kSuccess;
}

}  // namespace detail

template <Device::Type device_type>
class AllGatherImpl<BackendType::kOmpi, device_type> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff,
                            size_t count, DataType data_type,
                            Communicator *comm, void *stream) {
    constexpr Device::Type kDevType = device_type;

    auto *inst =
        comm ? static_cast<OmpiInstance *>(comm->inter_comm()) : nullptr;

    if (!inst || inst->handle == MPI_COMM_NULL) {
      LOG("Invalid `OpenMPI` communicator instance for `AllGather`.");
      return ReturnStatus::kInternalError;
    }

    detail::AllGatherLayout layout;
    ReturnStatus status =
        detail::BuildAllGatherLayout(count, data_type, comm->size(), &layout);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    const bool allow_direct = MpiDeviceAwareUsable(inst->device_support) &&
                              HasNativeMpiType(data_type);
    MpiBufferPlan<kDevType> plan;
    status = plan.Prepare(send_buff, recv_buff, layout.send_bytes,
                          layout.recv_bytes, allow_direct, stream,
                          MpiBufferPlan<kDevType>::Mode::kPair);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
    INFINI_CHECK_MPI(MPI_Allgather(plan.send_buff(), layout.mpi_count, mpi_type,
                                   plan.recv_buff(), layout.mpi_count, mpi_type,
                                   inst->handle));

    return plan.Commit();
  }
};

template <>
struct BackendEnabled<AllGather, BackendType::kOmpi> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
