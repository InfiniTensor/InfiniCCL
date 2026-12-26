#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_REDUCE_SCATTER_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_REDUCE_SCATTER_H_

#include <limits>
#include <type_traits>

#include "backends/mpi/ompi/checks.h"
#include "backends/mpi/ompi/comm_instance.h"
#include "backends/mpi/ompi/staging_buffer.h"
#include "backends/mpi/ompi/type_map.h"
#include "base/reduce_scatter.h"
#include "communicator.h"
#include "dispatcher.h"
#include "logging.h"

namespace infini::ccl {

template <Device::Type device_type>
class ReduceScatterImpl<BackendType::kOmpi, device_type> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff,
                            size_t recv_count, DataType data_type,
                            ReductionOpType op, Communicator *comm,
                            void *stream) {
    constexpr Device::Type kDev =
        ListGetBest<DevicePriority>(ActiveDevices<ReduceScatter>{});
    using Rt = Runtime<kDev>;

    auto *inst = static_cast<OmpiInstance *>(comm->inter_comm());

    if (!inst || inst->handle == MPI_COMM_NULL) {
      LOG("Invalid OpenMPI communicator instance for `ReduceScatter`.");
      return ReturnStatus::kInternalError;
    }

    if (comm->rank() < 0 || comm->rank() >= comm->size() ||
        recv_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
      LOG("Invalid rank, world size or MPI count for `ReduceScatter`.");
      return ReturnStatus::kInvalidArgument;
    }

    MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
    if (mpi_type == MPI_BYTE) {
      // Byte-wise arithmetic cannot reduce half-precision values. Preserve
      // empty collective participation with a valid arithmetic datatype.
      if (recv_count != 0) {
        return ReturnStatus::kNotSupported;
      }
      mpi_type = MPI_UINT8_T;
    }
    MPI_Op mpi_op = RedOpToOmpiOp(op);

    const size_t world_size = static_cast<size_t>(comm->size());
    const size_t type_size = kDataTypeToSize.at(data_type);
    if (recv_count > std::numeric_limits<size_t>::max() / type_size /
                         world_size) {
      LOG("`ReduceScatter` send byte size overflow.");
      return ReturnStatus::kInvalidArgument;
    }
    const size_t recv_bytes = recv_count * type_size;
    const size_t send_bytes = recv_bytes * world_size;
    OmpiStagingBuffer send(send_bytes);
    OmpiStagingBuffer recv(recv_bytes);
    void *host_sendbuf = send.data();
    void *host_recvbuf = recv.data();
    if (!host_sendbuf || !host_recvbuf) {
      LOG("Failed to allocate host buffers for `ReduceScatter` staging.");
      return ReturnStatus::kSystemError;
    }

    // `Memcpy` takes no stream. Wait for the producer before reading input.
    CHECK_STATUS(Rt, Rt::StreamSynchronize(static_cast<Rt::Stream>(stream)));
    CHECK_STATUS(Rt, Rt::Memcpy(host_sendbuf, send_buff, send_bytes,
                                Rt::MemcpyDeviceToHost));

    const int mpi_recv_count = static_cast<int>(recv_count);
    INFINI_CHECK_MPI(MPI_Reduce_scatter_block(host_sendbuf, host_recvbuf,
                                              mpi_recv_count, mpi_type, mpi_op,
                                              inst->handle));

    if (op == ReductionOpType::kAvg) {
      const int divisor = comm->size();
      float scale = 1.0f / static_cast<float>(divisor);

      DispatchFunc<kDev, AllTypes>(data_type, [&](auto dtype) {
        using T = typename decltype(dtype)::type;

        T *typed_buf = static_cast<T *>(host_recvbuf);

        // Simply do the averaging on the CPU before the H2D copy.
        for (size_t i = 0; i < recv_count; ++i) {
          if constexpr (std::is_integral_v<T> || std::is_same_v<T, double>) {
            // A float reciprocal can turn an exact integer quotient into
            // a smaller value after truncation, and narrows FP64 averages.
            // Keep the divisor signed for negative sums and wider than int8.
            typed_buf[i] /= divisor;
          } else if constexpr (SupportsOpValue<T, decltype(scale),
                                               MulAssignOp>) {
            typed_buf[i] *= scale;
          } else {
            float f_val = ToFloat<kDev>(typed_buf[i]) * scale;
            typed_buf[i] = CastTo<kDev, T>(f_val);
          }
        }
      });
    }

    CHECK_STATUS(Rt, Rt::Memcpy(recv_buff, host_recvbuf, recv_bytes,
                                Rt::MemcpyHostToDevice));

    return ReturnStatus::kSuccess;
  }
};

template <>
struct BackendEnabled<ReduceScatter, BackendType::kOmpi> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_REDUCE_SCATTER_H_
