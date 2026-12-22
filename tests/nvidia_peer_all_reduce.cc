// Standalone two-device check for the public C API and CUDA Graph replay.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <infiniccl.h>

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {
#define CHECK_OK(call)                             \
  do {                                             \
    if ((call) != 0) {                             \
      std::fprintf(stderr, "Failed: %s\n", #call); \
      std::abort();                                \
    }                                              \
  } while (false)

void Run(int rank, infinicclUniqueId id) {
  CHECK_OK(cudaSetDevice(rank));
  infinicclComm_t comm{};
  CHECK_OK(infinicclCommInitRank(&comm, 2, id, rank));
  cudaStream_t stream;
  CHECK_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  // Alternate fast-path sizes with a non-power-of-two NCCL fallback.
  for (int n : {2048, 4096, 2049, 8192, 16384, 2048}) {
    __nv_bfloat16 *in, *out;
    const auto bytes = n * sizeof(*in);
    CHECK_OK(cudaMalloc(&in, bytes));
    CHECK_OK(cudaMalloc(&out, bytes));
    std::vector<__nv_bfloat16> values(n);
    auto reduce = [&] {
      CHECK_OK(infinicclAllReduce(in, out, n, infinicclBFloat16, infinicclSum,
                                  comm, stream));
    };
    CHECK_OK(cudaMemsetAsync(in, 0, bytes, stream));
    reduce();
    CHECK_OK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < 7; ++k) reduce();
    CHECK_OK(cudaStreamEndCapture(stream, &graph));
    CHECK_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int k = 0; k < 8; ++k) {
      for (int i = 0; i < n; ++i)
        values[i] = __float2bfloat16(float(i % 47 + rank + k));
      CHECK_OK(cudaMemcpyAsync(in, values.data(), bytes, cudaMemcpyHostToDevice,
                               stream));
      CHECK_OK(cudaGraphLaunch(exec, stream));
      CHECK_OK(cudaMemcpyAsync(values.data(), out, bytes,
                               cudaMemcpyDeviceToHost, stream));
      CHECK_OK(cudaStreamSynchronize(stream));
      for (int i = 0; i < n; ++i) {
        if (__bfloat162float(values[i]) != float(2 * (i % 47 + k) + 1)) {
          std::fprintf(stderr, "rank %d count %d replay %d index %d mismatch\n",
                       rank, n, k, i);
          std::abort();
        }
      }
    }
    CHECK_OK(cudaGraphExecDestroy(exec));
    CHECK_OK(cudaGraphDestroy(graph));
    CHECK_OK(cudaFree(out));
    CHECK_OK(cudaFree(in));
  }
  CHECK_OK(infinicclCommDestroy(comm));
  CHECK_OK(cudaStreamDestroy(stream));
}
}  // namespace
int main() {
  infinicclUniqueId id{};
  CHECK_OK(infinicclGetUniqueId(&id));
  std::thread first(Run, 0, id), second(Run, 1, id);
  first.join();
  second.join();
  std::puts("AllReduce graph replay passed on both ranks");
}
