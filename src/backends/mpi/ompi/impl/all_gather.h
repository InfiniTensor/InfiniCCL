#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_

#include <algorithm>
#include <limits>

#include "backends/mpi/ompi/checks.h"
#include "backends/mpi/ompi/comm_instance.h"
#include "backends/mpi/ompi/staging_buffer.h"
#include "backends/mpi/ompi/type_map.h"
#include "base/all_gather.h"
#include "communicator.h"
#include "dispatcher.h"
#include "logging.h"

namespace infini::ccl {

template <Device::Type device_type>
class AllGatherImpl<BackendType::kOmpi, device_type> {
 public:
  static ReturnStatus Apply(const void *send_buff, void *recv_buff,
                            size_t count, DataType data_type,
                            Communicator *comm, void *stream) {
    constexpr Device::Type kDev =
        ListGetBest<DevicePriority>(ActiveDevices<AllGather>{});
    using Rt = Runtime<kDev>;

    auto *inst = static_cast<OmpiInstance *>(comm->inter_comm());

    if (!inst || inst->handle == MPI_COMM_NULL) {
      LOG("Invalid OpenMPI communicator instance for `AllGather`.");
      return ReturnStatus::kInternalError;
    }

    MPI_Datatype mpi_type = DataTypeToOmpiType(data_type);
    size_t type_size = kDataTypeToSize.at(data_type);
    if (comm->rank() < 0 || comm->rank() >= comm->size() ||
        count > std::numeric_limits<size_t>::max() / type_size) {
      LOG("Invalid `AllGather` rank, size or send byte size overflow.");
      return ReturnStatus::kInvalidArgument;
    }
    const size_t world_size = static_cast<size_t>(comm->size());
    const size_t send_bytes = count * type_size;
    if (send_bytes > std::numeric_limits<size_t>::max() / world_size) {
      LOG("`AllGather` receive byte size overflow.");
      return ReturnStatus::kInvalidArgument;
    }
    // Half types map to `MPI_BYTE`. Express both the count and the chunk
    // offsets in units of the MPI datatype.
    const size_t units = mpi_type == MPI_BYTE ? send_bytes : count;
    const size_t unit_bytes = mpi_type == MPI_BYTE ? 1 : type_size;
    constexpr size_t kMaxMpiCount =
        static_cast<size_t>(std::numeric_limits<int>::max());
    const size_t chunk_capacity = std::min(units, kMaxMpiCount);
    const size_t recv_bytes = chunk_capacity * unit_bytes * world_size;

    OmpiStagingBuffer send(send_bytes);
    OmpiStagingBuffer recv(recv_bytes);
    void *host_sendbuf = send.data();
    void *host_recvbuf = recv.data();
    if (!host_sendbuf || !host_recvbuf) {
      LOG("Failed to allocate host buffers for `AllGather` staging.");
      return ReturnStatus::kSystemError;
    }

    // `Memcpy` takes no stream. Wait for the producer before reading input.
    CHECK_STATUS(Rt, Rt::StreamSynchronize(static_cast<Rt::Stream>(stream)));
    CHECK_STATUS(Rt, Rt::Memcpy(host_sendbuf, send_buff, send_bytes,
                                Rt::MemcpyDeviceToHost));

    if (units <= kMaxMpiCount) {
      const int mpi_count = static_cast<int>(units);
      INFINI_CHECK_MPI(MPI_Allgather(host_sendbuf, mpi_count, mpi_type,
                                     host_recvbuf, mpi_count, mpi_type,
                                     inst->handle));
      CHECK_STATUS(Rt, Rt::Memcpy(recv_buff, host_recvbuf, recv_bytes,
                                  Rt::MemcpyHostToDevice));
    } else {
      size_t offset = 0;
      while (offset < units) {
        const size_t chunk = std::min(units - offset, kMaxMpiCount);
        const size_t chunk_bytes = chunk * unit_bytes;
        INFINI_CHECK_MPI(MPI_Allgather(
            static_cast<const char *>(host_sendbuf) + offset * unit_bytes,
            static_cast<int>(chunk), mpi_type, host_recvbuf,
            static_cast<int>(chunk), mpi_type, inst->handle));

        // Each round gathers rank-local chunks. Restore the full rank-major
        // layout rather than concatenating the rounds.
        for (size_t rank = 0; rank < world_size; ++rank) {
          CHECK_STATUS(Rt,
                       Rt::Memcpy(static_cast<char *>(recv_buff) +
                                      rank * send_bytes + offset * unit_bytes,
                                  static_cast<const char *>(host_recvbuf) +
                                      rank * chunk_bytes,
                                  chunk_bytes, Rt::MemcpyHostToDevice));
        }
        offset += chunk;
      }
    }

    return ReturnStatus::kSuccess;
  }
};

template <>
struct BackendEnabled<AllGather, BackendType::kOmpi> : std::true_type {};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_IMPL_ALL_GATHER_H_
