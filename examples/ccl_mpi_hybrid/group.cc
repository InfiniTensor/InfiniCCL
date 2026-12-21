/**
 * InfiniCCL Example: Grouped `Send`/`Recv` (OpenMPI + CCL Hybrid)
 *
 * MPI distributes the CCL unique ID. Each rank sends to its next neighbor
 * and receives from its previous neighbor in one native CCL group.
 */

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

// Public API
#include "infiniccl.h"

// Example-Specific Utilities
#include "utils.h"

// Internal Headers (Accessible via example-specific include paths, technically
// not public APIs)
#include "backend_manifest.h"

namespace ccl = infini::ccl;

int main(int argc, char **argv) {
  constexpr ccl::Device::Type kDevType =
      ccl::ListGetBest<ccl::DevicePriority>(ccl::EnabledDevices{});
  using Rt = ccl::Runtime<kDevType>;

  CHECK_INFINI(infinicclInit(&argc, &argv));
  int rank = 0;
  int size = 0;
  CHECK_INFINI(infinicclGetRank(&rank));
  CHECK_INFINI(infinicclGetSize(&size));
  if (size < 2) {
    std::cerr << "Grouped `Send`/`Recv` requires at least 2 ranks."
              << std::endl;
    CHECK_INFINI(infinicclFinalize());
    return EXIT_FAILURE;
  }

  const char *local_rank_str = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
  const int local_rank = local_rank_str ? std::atoi(local_rank_str) : 0;
  CHECK_RT(Rt, Rt::SetDevice(local_rank));
  char hostname[256];
  gethostname(hostname, sizeof(hostname));
  std::cout << "[Rank " << rank << "] Host: " << hostname
            << " | GPU: " << ccl::Device::StringFromType(kDevType)
            << " | Device " << local_rank << std::endl;

  // Bootstrap the native communicator with a host-side MPI broadcast.
  infinicclComm_t comm = nullptr;
  CHECK_INFINI(infinicclCommInitAll(&comm, size, nullptr));
  infinicclUniqueId id;
  if (rank == 0) {
    CHECK_INFINI(infinicclGetUniqueId(&id));
  }
  CHECK_INFINI(infinicclBroadcast(&id, &id, sizeof(id), infinicclChar, 0, comm,
                                  nullptr));
  CHECK_INFINI(infinicclCommInitRank(&comm, size, id, rank));

  constexpr size_t kNumElements = 1 << 20;
  constexpr size_t kBytes = kNumElements * sizeof(int32_t);
  constexpr int kWarmupIterations = 2;
  constexpr int kProfileIterations = 20;
  const int next = (rank + 1) % size;
  const int prev = (rank + size - 1) % size;
  std::vector<int32_t> h_send(kNumElements, rank + 1);
  std::vector<int32_t> h_recv(kNumElements, 0);
  int32_t *d_send = nullptr;
  int32_t *d_recv = nullptr;
  CHECK_RT(Rt, Rt::Malloc(reinterpret_cast<void **>(&d_send), kBytes));
  CHECK_RT(Rt, Rt::Malloc(reinterpret_cast<void **>(&d_recv), kBytes));
  CHECK_RT(Rt,
           Rt::Memcpy(d_send, h_send.data(), kBytes, Rt::MemcpyHostToDevice));
  CHECK_RT(Rt,
           Rt::Memcpy(d_recv, h_recv.data(), kBytes, Rt::MemcpyHostToDevice));
  CHECK_RT(Rt, Rt::StreamSynchronize(nullptr));

  auto exchange = [&]() {
    CHECK_INFINI(infinicclGroupStart());
    const auto send_status = infinicclSend(d_send, kNumElements, infinicclInt32,
                                           next, comm, nullptr);
    const auto recv_status = infinicclRecv(d_recv, kNumElements, infinicclInt32,
                                           prev, comm, nullptr);
    // Always close a successfully opened group, even after an enqueue error.
    const auto end_status = infinicclGroupEnd();
    CHECK_INFINI(send_status);
    CHECK_INFINI(recv_status);
    CHECK_INFINI(end_status);
  };

  for (int i = 0; i < kWarmupIterations; ++i) {
    exchange();
  }
  CHECK_RT(Rt, Rt::StreamSynchronize(nullptr));

  Timer timer;
  for (int i = 0; i < kProfileIterations; ++i) {
    exchange();
  }
  CHECK_RT(Rt, Rt::StreamSynchronize(nullptr));
  const double elapsed = timer.ElapsedMs() / kProfileIterations;

  CHECK_RT(Rt,
           Rt::Memcpy(h_recv.data(), d_recv, kBytes, Rt::MemcpyDeviceToHost));
  const bool correct = Validator::ValidateResult(
      h_recv.data(), kNumElements, prev + 1, rank, true, "Grouped Send/Recv");
  if (rank == 0) {
    // Report the payload on one point-to-point link in the ring.
    Metrics metrics{elapsed, kBytes, 2};
    metrics.Print();
  }

  CHECK_RT(Rt, Rt::Free(d_send));
  CHECK_RT(Rt, Rt::Free(d_recv));
  CHECK_INFINI(infinicclCommDestroy(comm));
  CHECK_INFINI(infinicclFinalize());
  return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
