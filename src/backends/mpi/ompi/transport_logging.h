#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_

#include <cstdint>
#include <mutex>
#include <set>
#include <string>

#include "communicator.h"
#include "device.h"
#include "logging.h"
#include "transport_path.h"

namespace infini::ccl {

inline void LogMpiTransportPathOnce(const Communicator *comm,
                                    const char *operation,
                                    MpiTransportPath path) {
  const Device::Type device_type = comm->device_type();
  const int device_id = comm->device_id();
  const int rank = comm->rank();
  static std::mutex mutex;
  static std::set<std::string> logged_operations;

  const std::string key =
      std::to_string(reinterpret_cast<std::uintptr_t>(comm)) + ":" +
      std::to_string(rank) + ":" +
      std::to_string(static_cast<int>(device_type)) + ":" +
      std::to_string(device_id) + ":" + operation + ":" +
      MpiTransportPathName(path);
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!logged_operations.insert(key).second) {
      return;
    }
  }

  std::string message = "Rank " + std::to_string(rank) + " device " +
                        std::string(Device::StringFromType(device_type)) +
                        " device_id " + std::to_string(device_id) +
                        " operation " + operation + " path " +
                        MpiTransportPathName(path) + ".";
  LOG(message.c_str(), Logger::LogLevel::kInfo);
}

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_LOGGING_H_
