#include "hccl_comm_name.h"

#include <cstring>

#ifdef INFINICCL_WITH_HCCL
#include "backends/ccl/common/comm_instance.h"
#include "backends/ccl/hccl/ascend/api.h"
#include "backends/ccl/hccl/ascend/type_map.h"
#include "communicator.h"

namespace {
using namespace infini::ccl;
using Api = CclApi<BackendType::kHccl, Device::Type::kAscend>;
using Instance = CclCommInstance<Api>;

Instance* HcclInstance(infinicclComm_t comm) {
  return dynamic_cast<Instance*>(static_cast<Communicator*>(comm)->intra_comm());
}
}  // namespace
#endif

infinicclResult_t infinicclGetHcclCommName(infinicclComm_t comm, char* name,
                                        size_t capacity) {
  if (!comm || !name || capacity == 0) return infinicclInvalidArgument;
  name[0] = '\0';
#ifdef INFINICCL_WITH_HCCL
  auto* instance = HcclInstance(comm);
  if (!instance || !HcclGetCommName) return infinicclNotSupported;
  char group[COMM_NAME_MAX_LENGTH]{};
  const auto status = Api::Check(HcclGetCommName(instance->handle, group));
  if (status != ReturnStatus::kSuccess) {
    return static_cast<infinicclResult_t>(status);
  }
  const auto length = strnlen(group, sizeof(group));
  if (!length || length == sizeof(group)) return infinicclInternalError;
  if (length >= capacity) return infinicclInvalidArgument;
  std::memcpy(name, group, length + 1);
  return infinicclSuccess;
#else
  return infinicclNotSupported;
#endif
}

infinicclResult_t infinicclHcclAllToAllV(
    const void* input, const uint64_t* send_counts,
    const uint64_t* send_offsets, void* output, const uint64_t* recv_counts,
    const uint64_t* recv_offsets, infinicclDataType_t dtype,
    infinicclComm_t comm, void* stream) {
  if (!comm || !input || !output || !send_counts || !send_offsets ||
      !recv_counts || !recv_offsets || !stream) {
    return infinicclInvalidArgument;
  }
#ifdef INFINICCL_WITH_HCCL
  auto* instance = HcclInstance(comm);
  if (!instance) return infinicclNotSupported;
  HcclDataType type;
  if (!DataTypeToHcclType(static_cast<DataType>(dtype), &type)) {
    return infinicclInvalidArgument;
  }
  return static_cast<infinicclResult_t>(Api::Check(HcclAlltoAllV(
      input, send_counts, send_offsets, type, output, recv_counts,
      recv_offsets, type, instance->handle, static_cast<Api::Stream>(stream))));
#else
  return infinicclNotSupported;
#endif
}
