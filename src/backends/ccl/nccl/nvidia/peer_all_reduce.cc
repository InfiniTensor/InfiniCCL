#include "peer_all_reduce.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "backends/ccl/nccl/nvidia/api.h"

namespace infini::ccl {
namespace {
using Api = CclApi<BackendType::kNccl, Device::Type::kNvidia>;
using Rt = Runtime<Device::Type::kNvidia>;
using nccl::peer::DecodeMailbox;
// Only match ranks whose blocking initializations overlap in this process.
// A process with one rank never waits for local peers or enables this path.
struct Pending {
  int device;
  Api::Comm* comm;
};
std::mutex pending_mutex;
std::unordered_map<std::string, Pending> pending;
}  // namespace

struct Api::PeerPair {
  int device[2]{};
  DecodeMailbox* mailbox[2]{};

  ~PeerPair() {
    int previous;
    if (Rt::GetDevice(&previous) != cudaSuccess) return;
    for (int r = 0; r < 2; ++r) {
      if (mailbox[r] && Rt::SetDevice(device[r]) == cudaSuccess)
        Rt::Free(mailbox[r]);
    }
    Rt::SetDevice(previous);
  }

  bool Prepare() {
    for (int r = 0; r < 2; ++r) {
      const int local = device[r], peer = device[1 - r];
      int atomics = 0;

      if (Rt::SetDevice(local) != cudaSuccess ||
          cudaDeviceGetP2PAttribute(&atomics,
                                    cudaDevP2PAttrNativeAtomicSupported, local,
                                    peer) != cudaSuccess ||
          !atomics || !nccl::peer::Supported())
        return false;
      const auto status = cudaDeviceEnablePeerAccess(peer, 0);
      if (status == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else if (status != cudaSuccess) {
        return false;
      }
      if (Rt::Malloc(&mailbox[r], sizeof(DecodeMailbox)) != cudaSuccess ||
          Rt::Memset(mailbox[r], 0, sizeof(DecodeMailbox)) != cudaSuccess ||
          Rt::StreamSynchronize(nullptr) != cudaSuccess)
        return false;
    }
    return true;
  }
};

Api::Result Api::CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
  const char* enabled = std::getenv("INFINICCL_P2P_ALLREDUCE");
  int current;
  if (nranks != 2 || (rank != 0 && rank != 1) || !enabled ||
      std::strcmp(enabled, "1") != 0 || Rt::GetDevice(&current) != cudaSuccess)
    return ncclCommInitRank(&comm->native, nranks, id, rank);

  const std::string key(id.internal, sizeof(id.internal));
  comm->rank = rank;
  {
    std::lock_guard<std::mutex> lock(pending_mutex);
    auto [it, first] = pending.emplace(key, Pending{current, comm});
    if (!first && it->second.device != current &&
        it->second.comm->rank != rank) {
      auto pair = std::make_shared<PeerPair>();
      pair->device[rank] = current;
      pair->device[1 - rank] = it->second.device;
      const bool ready = pair->Prepare();
      if (Rt::SetDevice(current) != cudaSuccess) return ncclUnhandledCudaError;
      if (ready) {
        comm->pair = pair;
        it->second.comm->pair = pair;
      } else {
        cudaGetLastError();
      }
      pending.erase(it);
    }
  }
  const auto result = ncclCommInitRank(&comm->native, nranks, id, rank);
  {
    std::lock_guard<std::mutex> lock(pending_mutex);
    auto it = pending.find(key);
    if (it != pending.end() && it->second.comm == comm) pending.erase(it);
  }
  return result;
}

Api::Result Api::AllReduce(const void* send, void* recv, size_t count,
                           DataType dtype, RedOp op, const Comm& comm,
                           Stream stream) {
  if (comm.pair && dtype == ncclBfloat16 && op == ncclSum) {
    if (count == 2048 || count == 4096 || count == 8192 || count == 16384)
      return nccl::peer::Launch(
                 send, recv, count, comm.pair->mailbox[comm.rank],
                 comm.pair->mailbox[1 - comm.rank], stream) == cudaSuccess
                 ? ncclSuccess
                 : ncclUnhandledCudaError;
  }
  return ncclAllReduce(send, recv, count, dtype, op, comm.native, stream);
}
}  // namespace infini::ccl
