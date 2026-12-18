// Run with exactly eight idle devices. Uses the public CCL API throughout.
#include <hip/hip_runtime.h>
#include <infiniccl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(expr)                                                  \
  do {                                                               \
    if (!(expr)) {                                                   \
      std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); \
      std::abort();                                                  \
    }                                                                \
  } while (0)

namespace {
constexpr int kRanks = 8;
constexpr size_t kCount = 4 * 4096;
void Worker(int r, infinicclUniqueId id, bool permuted, bool concurrent) {
  CHECK(hipSetDevice(permuted && r < 2 ? 1 - r : r) == hipSuccess);
  infinicclComm_t comm{};
  if (r == 7) usleep(50000);
  CHECK(infinicclCommInitRank(&comm, kRanks, id, r) == infinicclSuccess);
  std::array<hipStream_t, 2> stream{};
  std::array<uint16_t*, 2> storage{}, result{};
  std::vector<uint16_t> ones(kCount, 0x3f80), host(kCount);
  for (int i = 0; i < 2; ++i) {
    CHECK(hipStreamCreate(&stream[i]) == hipSuccess);
    CHECK(hipMalloc(&storage[i], (2 * kCount + 16) * sizeof(uint16_t)) ==
          hipSuccess);
    auto* in = storage[i] + (r + i) % 8;
    result[i] = ((r + i) % 2) ? in : in + kCount + 1;
    CHECK(hipMemcpy(in, ones.data(), kCount * sizeof(uint16_t),
                    hipMemcpyHostToDevice) == hipSuccess);
  }
  for (int i = 0; i < 2; ++i) {
    CHECK(infinicclAllReduce(storage[i] + (r + i) % 8, result[i], kCount,
                             infinicclBFloat16, infinicclSum, comm,
                             stream[i]) == infinicclSuccess);
    if (!concurrent) CHECK(hipStreamSynchronize(stream[i]) == hipSuccess);
  }
  for (int i = 0; i < 2; ++i) {
    CHECK(hipStreamSynchronize(stream[i]) == hipSuccess);
    CHECK(hipMemcpy(host.data(), result[i], kCount * sizeof(uint16_t),
                    hipMemcpyDeviceToHost) == hipSuccess);
    for (auto x : host) CHECK(x == 0x4100);
    CHECK(hipFree(storage[i]) == hipSuccess);
    CHECK(hipStreamDestroy(stream[i]) == hipSuccess);
  }
  CHECK(infinicclCommDestroy(comm) == infinicclSuccess);
}
}  // namespace

int main(int argc, char** argv) {
  infinicclUniqueId id{};
  if (argc == 3) {
    CHECK(std::strlen(argv[2]) == sizeof(id) * 2);
    for (size_t i = 0; i < sizeof(id); ++i) {
      unsigned byte;
      CHECK(std::sscanf(argv[2] + i * 2, "%02x", &byte) == 1);
      id.internal[i] = static_cast<char>(byte);
    }
    Worker(std::atoi(argv[1]), id, false, false);
    return 0;
  }
  for (int mode = 0; mode < 4; ++mode) {
    setenv("INFINICCL_TP8", mode == 2 ? "off" : "ordered", 1);
    CHECK(infinicclGetUniqueId(&id) == infinicclSuccess);
    if (mode == 3) {
      char hex[2 * sizeof(id) + 1];
      for (size_t i = 0; i < sizeof(id); ++i)
        std::snprintf(hex + 2 * i, 3, "%02x",
                      static_cast<unsigned char>(id.internal[i]));
      pid_t children[kRanks];
      for (int i = 0; i < kRanks; ++i) {
        char rank[] = {static_cast<char>('0' + i), 0};
        char* args[] = {argv[0], rank, hex, nullptr};
        CHECK(posix_spawn(&children[i], argv[0], nullptr, nullptr, args,
                          environ) == 0);
      }
      for (auto pid : children) {
        int status;
        CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0);
      }
    } else {
      std::vector<std::thread> workers;
      for (int i = 0; i < kRanks; ++i)
        workers.emplace_back(Worker, i, id, mode == 1, mode == 2);
      for (auto& worker : workers) worker.join();
    }
    std::fprintf(stderr, "PASS mode %d\n", mode);
  }
}
