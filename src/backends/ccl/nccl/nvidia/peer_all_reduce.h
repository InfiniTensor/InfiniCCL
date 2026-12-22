#pragma once
#include <cuda_runtime.h>

#include <cstdint>
namespace infini::ccl::nccl::peer {
constexpr int kMaxElems = 16384;

// A naturally aligned 64-bit transfer carries two BF16 values and their
// generation together. Each lane publishes before waiting. Stream order
// limits the peer to one generation ahead, so two slots prevent overwrite.
constexpr int kDecodePairs = 1024;
struct DecodeMailbox {
  unsigned long long payload[2][kMaxElems / 2];
  uint32_t generation[kDecodePairs];
};

bool Supported();
cudaError_t Launch(const void* send, void* recv, size_t count,
                   DecodeMailbox* local, DecodeMailbox* remote,
                   cudaStream_t stream);
}  // namespace infini::ccl::nccl::peer
