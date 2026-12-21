#include <common/hpcc_bfloat16.h>
#include <hccl.h>
#include <hcr/hc_runtime.h>
#include <pthread.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <thread>
#include <vector>

#include "backends/ccl/hccl/mars/all_reduce.h"
using B = __hpcc_bfloat16;
__global__ void fill(B* x, int rank, int trial) {
  int i = blockIdx.x * 256 + threadIdx.x;
  x[i] = __float2bfloat16(float(i % 13 - 6 + rank - trial));
}
#define OK(expr)                                                 \
  do {                                                           \
    int rc = (int)(expr);                                        \
    if (rc) {                                                    \
      fprintf(stderr, "failed line %d code %d\n", __LINE__, rc); \
      std::_Exit(1);                                             \
    }                                                            \
  } while (0)
int main() {
  hcclUniqueId id;
  OK(hcclGetUniqueId(&id));
  pthread_barrier_t bar;
  OK(pthread_barrier_init(&bar, nullptr, 8));
  std::thread threads[8];
  for (int i = 0; i < 8; i++)
    threads[i] = std::thread([&, i] {
      OK(hcSetDevice(i));
      hcStream_t st;
      OK(hcStreamCreateWithFlags(&st, hcStreamNonBlocking));
      hcclComm_t comm;
      OK(hcclCommInitRank(&comm, 8, id, i));
      void* buf;
      OK(hcMalloc(&buf, 4096 * 4096 * 2));
      OK(hcMemsetAsync(buf, 0, 4096 * 4096 * 2, st));
      for (int b :
           {1,   2,    3,    4,    5,    6,    7,    8,    9,   10,  11,
            12,  13,   14,   15,   16,   17,   18,   19,   20,  21,  22,
            23,  24,   25,   26,   27,   28,   29,   30,   31,  32,  33,
            34,  35,   36,   37,   38,   39,   40,   48,   63,  64,  65,
            80,  96,   127,  128,  129,  190,  255,  256,  257, 511, 512,
            513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096}) {
        auto ar = [&] {
          OK(infini::ccl::hccl::mars::AllReduce(
              buf, buf, b * 4096, hcclBfloat16, hcclSum, comm, st));
        };
        ar();
        OK(hcStreamSynchronize(st));
        pthread_barrier_wait(&bar);
        hcGraph_t graph;
        hcGraphExec_t exec;
        OK(hcStreamBeginCapture(st, hcStreamCaptureModeThreadLocal));
        ar();
        OK(hcStreamEndCapture(st, &graph));
        OK(hcGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        std::vector<B> hostbuf(b * 4096);
        auto* host = hostbuf.data();
        for (int trial = 0; trial < (b > 64 ? 2 : 16); trial++) {
          fill<<<b * 16, 256, 0, st>>>(static_cast<B*>(buf), i, trial);
          if (trial % 2) {
            OK(hcGraphLaunch(exec, st));
          } else {
            ar();
          }
          OK(hcStreamSynchronize(st));
          OK(hcMemcpy(host, buf, b * 4096 * 2, hcMemcpyDeviceToHost));
          for (int k = 0; k < b * 4096; k++) {
            float expected = float((k % 13 - 6 - trial) * 8 + 28);
            if (__bfloat162float(host[k]) != expected) {
              fprintf(stderr, "wrong batch=%d value %d %d %d %f vs %f\n", b, i,
                      trial, k, __bfloat162float(host[k]), expected);
              std::_Exit(1);
            }
          }
        }
        OK(hcGraphExecDestroy(exec));
        OK(hcGraphDestroy(graph));
      }
      OK(hcFree(buf));
      OK(hcclCommDestroy(comm));
      OK(hcStreamDestroy(st));
    });
  for (auto& t : threads) t.join();
  pthread_barrier_destroy(&bar);
  std::puts("PASS");
}
