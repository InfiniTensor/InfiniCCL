#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_REDUCE_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_REDUCE_H_

#include <algorithm>
#include <limits>

#include "backends/mpi/ompi/buffer_plan.h"
#include "backends/mpi/ompi/checks.h"
#include "backends/mpi/ompi/comm_instance.h"
#include "backends/mpi/ompi/reduce_types.h"
#include "backends/mpi/ompi/transport_logging.h"
#include "backends/mpi/ompi/type_map.h"
#include "base/all_reduce.h"
#include "communicator.h"
#include "logging.h"

namespace infini::ccl {

template <Device::Type device_type>
class AllReduceImpl<BackendType::kOmpi, device_type> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff,
                            size_t count, DataType data_type,
                            ReductionOpType op, Communicator *comm,
                            void *stream) {
    constexpr Device::Type kDev = device_type;

    auto *inst =
        comm ? static_cast<OmpiInstance *>(comm->inter_comm()) : nullptr;

    if (!inst || inst->handle == MPI_COMM_NULL) {
      LOG("Invalid `OpenMPI` communicator instance for `AllReduce`.");
      return ReturnStatus::kInternalError;
    }

    const size_t type_size = kDataTypeToSize.at(data_type);
    if (count > std::numeric_limits<size_t>::max() / type_size) {
      LOG("Byte size overflow for `AllReduce`.");
      return ReturnStatus::kInvalidArgument;
    }

    const size_t total_bytes = count * type_size;
    const bool allow_direct = MpiDeviceAwareUsable(inst->device_support) &&
                              HasNativeMpiType(data_type) &&
                              HasNativeMpiReduction(data_type) &&
                              op != ReductionOpType::kAvg;

    MpiBufferPlan<kDev> plan;
    ReturnStatus status =
        plan.Prepare(send_buff, recv_buff, total_bytes, total_bytes,
                     allow_direct, stream, MpiBufferPlan<kDev>::Mode::kPair);
    if (status != ReturnStatus::kSuccess) {
      return status;
    }

    if (total_bytes != 0) {
      LogMpiTransportPathOnce(comm, "AllReduce", plan.path());
    }

    const MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
    const MPI_Op mpi_op = RedOpToOmpiOp(op);
    constexpr size_t kMaxMpiCount =
        static_cast<size_t>(std::numeric_limits<int>::max());
    size_t offset = 0;
    while (offset < count) {
      const size_t chunk = std::min(count - offset, kMaxMpiCount);
      const auto *send_ptr =
          static_cast<const char *>(plan.send_buff()) + offset * type_size;
      auto *recv_ptr =
          static_cast<char *>(plan.recv_buff()) + offset * type_size;
      INFINI_CHECK_MPI(MPI_Allreduce(send_ptr, recv_ptr,
                                     static_cast<int>(chunk), mpi_type, mpi_op,
                                     inst->handle));
      offset += chunk;
    }

    if (op == ReductionOpType::kAvg) {
      const float scale = 1.0f / static_cast<float>(comm->size());
      status = ScaleHostBuffer<kDev>(plan.recv_buff(), count, data_type, scale);
      if (status != ReturnStatus::kSuccess) {
        return status;
      }
    }

    return plan.Commit();
  }
};

template <>
struct BackendEnabled<AllReduce, BackendType::kOmpi> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_REDUCE_H_
