#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "backends/mpi/ompi/checks.h"
#include "communicator.h"
#include "device.h"
#include "transport_path.h"

namespace infini::ccl {

struct MpiTransportPathRecord {
  int rank = 0;

  Device::Type device_type = Device::Type::kCpu;

  int device_id = 0;

  std::string operation;

  MpiTransportPath path = MpiTransportPath::kStaged;
};

// Collects transport-path records and prints them as one rank-ordered block
// from `Flush()`, which runs before `MPI_Finalize()` while the world
// communicator is still usable.
class MpiTransportPathLog {
 public:
  static bool Enabled() {
    static const bool enabled = [] {
      const char *value = std::getenv("INFINICCL_MPI_TRANSPORT_LOG");
      return value != nullptr && std::string(value) == "1";
    }();
    return enabled;
  }

  static MpiTransportPathLog &Instance() {
    static MpiTransportPathLog log;
    return log;
  }

  MpiTransportPathLog(const MpiTransportPathLog &) = delete;

  MpiTransportPathLog &operator=(const MpiTransportPathLog &) = delete;

  void Append(const Communicator *comm, const char *operation,
              MpiTransportPath path) {
    if (!Enabled()) {
      return;
    }

    const Device::Type device_type = comm->device_type();
    const int device_id = comm->device_id();
    const int rank = comm->rank();

    const std::string key =
        std::to_string(reinterpret_cast<std::uintptr_t>(comm)) + ":" +
        std::to_string(rank) + ":" +
        std::to_string(static_cast<int>(device_type)) + ":" +
        std::to_string(device_id) + ":" + operation + ":" +
        MpiTransportPathName(path);

    std::lock_guard<std::mutex> lock(mutex_);
    if (!keys_.insert(key).second) {
      return;
    }

    MpiTransportPathRecord record;
    record.rank = rank;
    record.device_type = device_type;
    record.device_id = device_id;
    record.operation = operation;
    record.path = path;
    records_.push_back(record);
  }

  // Collective: every rank must call `Flush()` on the same communicator.
  void Flush() {
    if (!Enabled()) {
      return;
    }

    int initialized = 0;
    INFINI_CHECK_MPI(MPI_Initialized(&initialized));

    int finalized = 0;
    INFINI_CHECK_MPI(MPI_Finalized(&finalized));

    // There is no safe cross-rank output path after MPI has finalized.
    if (!initialized || finalized) {
      ClearRecords();
      return;
    }

    int rank = 0;
    int size = 1;
    INFINI_CHECK_MPI(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    INFINI_CHECK_MPI(MPI_Comm_size(MPI_COMM_WORLD, &size));

    // The empty-table decision must be collective. Ranks without records still
    // participate in the gather.
    int has_records = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      has_records = records_.empty() ? 0 : 1;
    }

    int any_records = 0;
    INFINI_CHECK_MPI(MPI_Allreduce(&has_records, &any_records, 1, MPI_INT,
                                   MPI_LOR, MPI_COMM_WORLD));
    if (!any_records) {
      return;
    }

    std::string local_block = SerializeRecords();
    const int local_size = static_cast<int>(local_block.size());

    std::vector<int> block_sizes;
    if (rank == 0) {
      block_sizes.resize(size);
    }

    INFINI_CHECK_MPI(MPI_Gather(&local_size, 1, MPI_INT,
                                rank == 0 ? block_sizes.data() : nullptr, 1,
                                MPI_INT, 0, MPI_COMM_WORLD));

    std::vector<int> displacements;
    std::vector<char> gathered_blocks;
    if (rank == 0) {
      displacements.resize(size);
      int total_size = 0;
      for (int current_rank = 0; current_rank < size; ++current_rank) {
        displacements[current_rank] = total_size;
        total_size += block_sizes[current_rank];
      }
      gathered_blocks.resize(total_size > 0 ? total_size : 1);
    }

    const char *local_data = local_block.empty() ? "" : local_block.data();
    INFINI_CHECK_MPI(MPI_Gatherv(local_data, local_size, MPI_BYTE,
                                 rank == 0 ? gathered_blocks.data() : nullptr,
                                 rank == 0 ? block_sizes.data() : nullptr,
                                 rank == 0 ? displacements.data() : nullptr,
                                 MPI_BYTE, 0, MPI_COMM_WORLD));

    if (rank == 0 && any_records) {
      std::cout << "\n=== MPI Transport Paths ===\n";
      const int total_size =
          displacements.empty() ? 0 : displacements.back() + block_sizes.back();
      std::cout.write(gathered_blocks.data(), total_size);
      std::cout.flush();
    }

    ClearRecords();
  }

 private:
  MpiTransportPathLog() = default;

  std::string SerializeRecords() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::string block;
    for (const MpiTransportPathRecord &record : records_) {
      block += "[Rank " + std::to_string(record.rank) + "] GPU: " +
               std::string(Device::StringFromType(record.device_type)) +
               " | Device " + std::to_string(record.device_id) +
               " | Operation: " + record.operation +
               " | Path: " + MpiTransportPathName(record.path) + "\n";
    }
    return block;
  }

  void ClearRecords() {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.clear();
    keys_.clear();
  }

  std::mutex mutex_;

  std::set<std::string> keys_;

  std::vector<MpiTransportPathRecord> records_;
};

inline void LogMpiTransportPathOnce(const Communicator *comm,
                                    const char *operation,
                                    MpiTransportPath path) {
  if (!MpiTransportPathLog::Enabled()) {
    return;
  }

  MpiTransportPathLog::Instance().Append(comm, operation, path);
}

inline void FlushMpiTransportPaths() {
  MpiTransportPathLog::Instance().Flush();
}

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_
