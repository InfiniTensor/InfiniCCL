#include <cuda_bf16.h>

#include <type_traits>

#include "peer_all_reduce.h"

namespace infini::ccl::nccl::peer {
template <int Rows>
__global__ void exchange_decode_pairs(const __nv_bfloat16* src,
                                      __nv_bfloat16* dst, DecodeMailbox* local,
                                      DecodeMailbox* peer) {
  const int lane = threadIdx.x;
  const unsigned step = local->generation[lane] + 1;
  local->generation[lane] = step;
  // Publish all rows before polling, keeping the entire exchange on one CTA.
  __nv_bfloat162 values[Rows];
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    const int pos = row * kDecodePairs + lane;
    const __nv_bfloat162 value{src[2 * pos], src[2 * pos + 1]};
    values[row] = value;
    const unsigned bits = __bfloat16_as_ushort(value.x) |
                          (unsigned(__bfloat16_as_ushort(value.y)) << 16);
    const unsigned long long packet =
        (static_cast<unsigned long long>(step) << 32) | bits;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(
                     &peer->payload[step & 1][pos]),
                 "l"(packet)
                 : "memory");
  }
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    const int pos = row * kDecodePairs + lane;
    const auto value = values[row];
    unsigned long long received;
    do {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
                   : "=l"(received)
                   : "l"(&local->payload[step & 1][pos])
                   : "memory");
    } while (static_cast<unsigned>(received >> 32) != step);
    const __nv_bfloat162 other{
        __ushort_as_bfloat16(static_cast<unsigned short>(received)),
        __ushort_as_bfloat16(static_cast<unsigned short>(received >> 16))};
    const auto sum = __hadd2(value, other);
    dst[2 * pos] = sum.x;
    dst[2 * pos + 1] = sum.y;
  }
}

bool Supported() {
  cudaFuncAttributes attrs{};
  return cudaFuncGetAttributes(&attrs, exchange_decode_pairs<8>) ==
             cudaSuccess &&
         attrs.binaryVersion >= 80 && attrs.maxThreadsPerBlock >= kDecodePairs;
}
cudaError_t Launch(const void* send, void* recv, size_t count,
                   DecodeMailbox* local, DecodeMailbox* remote,
                   cudaStream_t stream) {
  auto launch = [&](auto rows) {
    exchange_decode_pairs<decltype(rows)::value>
        <<<1, kDecodePairs, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(send),
            static_cast<__nv_bfloat16*>(recv), local, remote);
    return cudaGetLastError();
  };
  switch (count) {
    case 2048:
      return launch(std::integral_constant<int, 1>{});
    case 4096:
      return launch(std::integral_constant<int, 2>{});
    case 8192:
      return launch(std::integral_constant<int, 4>{});
    case 16384:
      return launch(std::integral_constant<int, 8>{});
  }

  return cudaErrorInvalidValue;
}
}  // namespace infini::ccl::nccl::peer
