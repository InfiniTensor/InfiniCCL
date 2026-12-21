/**
 * InfiniCCL Example: Single-Threaded Multi-GPU Group
 *
 * One host thread submits an `AllReduce` for every GPU in a single group.
 * Run with `--launcher none`.
 */

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

// Public API
#include "infiniccl.h"

// Example-Specific Utilities
#include "utils.h"

// Internal Headers (Accessible via example-specific include paths, technically
// not public APIs)
#include "backend_manifest.h"

using namespace infini::ccl;

int main(int argc, char **argv) {
  constexpr Device::Type kDevType =
      ListGetBest<DevicePriority>(EnabledDevices{});
  using Rt = Runtime<kDevType>;

  int num_gpus = 2;
  int opt;
  while ((opt = getopt(argc, argv, "g:h")) != -1) {
    if (opt != 'g') {
      std::cout << "Usage: " << argv[0] << " [-g num_gpus]" << std::endl;
      return opt == 'h' ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    char *end = nullptr;
    const long value = std::strtol(optarg, &end, 10);
    if (*end != '\0' || value < 2 || value > std::numeric_limits<int>::max()) {
      std::cerr << "Grouped `AllReduce` requires at least 2 GPUs." << std::endl;
      return EXIT_FAILURE;
    }
    num_gpus = static_cast<int>(value);
  }

  std::cout << "[Main Process] Target GPUs: " << num_gpus << std::endl;

  constexpr size_t kNumElements = 1 << 20;
  constexpr size_t kBytes = kNumElements * sizeof(int32_t);
  constexpr int kWarmupIterations = 2;
  constexpr int kProfileIterations = 20;

  // Check the highest requested device before allocating per-rank resources.
  CHECK_RT(Rt, Rt::SetDevice(num_gpus - 1));

  // Initialize the communicators concurrently before using them on one thread.
  infinicclUniqueId id;
  CHECK_INFINI(infinicclGetUniqueId(&id));
  std::vector<infinicclComm_t> comms(num_gpus, nullptr);
  std::vector<std::thread> threads;
  for (int rank = 0; rank < num_gpus; ++rank) {
    threads.emplace_back([&, rank] {
      CHECK_RT(Rt, Rt::SetDevice(rank));
      CHECK_INFINI(infinicclCommInitRank(&comms[rank], num_gpus, id, rank));
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }

  std::vector<int32_t *> d_send(num_gpus), d_recv(num_gpus);
  std::vector<int32_t> h_recv(kNumElements, 0);
  int32_t expected = 0;
  for (int rank = 0; rank < num_gpus; ++rank) {
    CHECK_RT(Rt, Rt::SetDevice(rank));
    std::vector<int32_t> h_send(kNumElements, rank + 1);
    expected += h_send[0];
    CHECK_RT(Rt, Rt::Malloc(reinterpret_cast<void **>(&d_send[rank]), kBytes));
    CHECK_RT(Rt, Rt::Malloc(reinterpret_cast<void **>(&d_recv[rank]), kBytes));
    CHECK_RT(Rt, Rt::Memcpy(d_send[rank], h_send.data(), kBytes,
                            Rt::MemcpyHostToDevice));
    CHECK_RT(Rt, Rt::Memcpy(d_recv[rank], h_recv.data(), kBytes,
                            Rt::MemcpyHostToDevice));
    CHECK_RT(Rt, Rt::StreamSynchronize(nullptr));
  }

  auto all_reduce = [&]() {
    CHECK_INFINI(infinicclGroupStart());
    infinicclResult_t status = infinicclSuccess;
    for (int rank = 0; rank < num_gpus; ++rank) {
      status = static_cast<infinicclResult_t>(Rt::Check(Rt::SetDevice(rank)));
      if (status != infinicclSuccess) {
        break;
      }
      status = infinicclAllReduce(d_send[rank], d_recv[rank], kNumElements,
                                  infinicclInt32, infinicclSum, comms[rank],
                                  nullptr);
      if (status != infinicclSuccess) {
        break;
      }
    }
    // Always close a successfully opened group, even after an enqueue error.
    const auto end_status = infinicclGroupEnd();
    CHECK_INFINI(status);
    CHECK_INFINI(end_status);
  };

  // Wait for all devices only after the group has been submitted.
  auto synchronize = [&]() {
    for (int rank = 0; rank < num_gpus; ++rank) {
      CHECK_RT(Rt, Rt::SetDevice(rank));
      CHECK_RT(Rt, Rt::StreamSynchronize(nullptr));
    }
  };

  for (int i = 0; i < kWarmupIterations; ++i) {
    all_reduce();
  }
  synchronize();

  Timer timer;
  for (int i = 0; i < kProfileIterations; ++i) {
    all_reduce();
  }
  synchronize();
  const double elapsed = timer.ElapsedMs() / kProfileIterations;

  bool correct = true;
  for (int rank = 0; rank < num_gpus; ++rank) {
    CHECK_RT(Rt, Rt::SetDevice(rank));
    CHECK_RT(Rt, Rt::Memcpy(h_recv.data(), d_recv[rank], kBytes,
                            Rt::MemcpyDeviceToHost));
    correct = Validator::ValidateResult(h_recv.data(), kNumElements, expected,
                                        rank, true, "Grouped AllReduce") &&
              correct;
    CHECK_RT(Rt, Rt::Free(d_send[rank]));
    CHECK_RT(Rt, Rt::Free(d_recv[rank]));
    CHECK_INFINI(infinicclCommDestroy(comms[rank]));
  }

  if (!correct) {
    std::cerr << "Grouped `AllReduce` validation failed." << std::endl;
    return EXIT_FAILURE;
  }
  Metrics metrics{elapsed, kBytes, num_gpus};
  metrics.Print();
  return EXIT_SUCCESS;
}
