#ifndef INFINI_CCL_MOORE_SMALL_ALL_REDUCE_CUH_
#define INFINI_CCL_MOORE_SMALL_ALL_REDUCE_CUH_
// Adapted from MooreThreads/vllm-musa custom_all_reduce.mu:
// atomic multi_rank_barrier and cross_device_reduce_{1,2}stage.
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <algorithm>
#include <type_traits>

namespace infini::ccl::moore_detail {

constexpr int MaxRanks = 8, MaxBlocks = 36;

struct alignas(128) Signal {
  unsigned self[MaxBlocks][MaxRanks];

  unsigned peer[2][MaxBlocks][MaxRanks];
};

struct Pointers {
  const void* input[MaxRanks];

  Signal* signal[MaxRanks];
};

template <typename T>
struct alignas(16) Pack {
  T values[16 / sizeof(T)];
};

template <int Ranks, bool Start, bool Fence = false>
__device__ void barrier(const Pointers& p, int rank) {
  if constexpr (!Start) __syncthreads();
  if (threadIdx.x < Ranks) {
    const int peer = threadIdx.x;
    const unsigned flag =
        atomicAdd(&p.signal[rank]->self[blockIdx.x][peer], 1) + 1;
    atomicExch(&p.signal[peer]->peer[flag & 1][blockIdx.x][rank], flag);
    while (atomicAdd(&p.signal[rank]->peer[flag & 1][blockIdx.x][peer], 0) !=
           flag) {
    }
  }
  if constexpr (Start || Fence) __syncthreads();
}

template <typename T>
__device__ void store(T* out, int index, Pack<T> value) {
  if ((reinterpret_cast<uintptr_t>(out) & 15) == 0) {
    reinterpret_cast<Pack<T>*>(out)[index] = value;
    return;
  }
#pragma unroll
  for (int i = 0; i < 16 / sizeof(T); ++i)
    out[index * (16 / sizeof(T)) + i] = value.values[i];
}

template <int Ranks, typename T>
__device__ Pack<T> sum(const Pointers& p, int index) {
  Pack<T> result;
  float values[16 / sizeof(T)]{};
#pragma unroll
  for (int rank = 0; rank < Ranks; ++rank) {
    const auto input = reinterpret_cast<const Pack<T>*>(p.input[rank])[index];
#pragma unroll
    for (int i = 0; i < 16 / sizeof(T); ++i)
      values[i] += static_cast<float>(input.values[i]);
  }
#pragma unroll
  for (int i = 0; i < 16 / sizeof(T); ++i)
    result.values[i] = static_cast<T>(values[i]);
  return result;
}

template <int Ranks, typename T, bool TwoStage>
__global__ void Reduce(Pointers p, T* output, int rank, int size) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  barrier<Ranks, true>(p, rank);
  if constexpr (!TwoStage) {
    for (int index = thread; index < size; index += stride)
      store(output, index, sum<Ranks, T>(p, index));
    barrier<Ranks, false>(p, rank);
  } else {
    const int part = size / Ranks;
    const int begin = rank * part,
              end = rank == Ranks - 1 ? size : begin + part;
    auto* temp = reinterpret_cast<Pack<T>*>(p.signal[rank] + 1);
    for (int index = begin + thread; index < end; index += stride)
      temp[index - begin] = sum<Ranks, T>(p, index);
    barrier<Ranks, false, true>(p, rank);
    for (int index = thread; index < part + size % Ranks; index += stride) {
#pragma unroll
      for (int source = 0; source < Ranks; ++source)
        if (source == Ranks - 1 || index < part)
          store(output, source * part + index,
                reinterpret_cast<const Pack<T>*>(p.signal[source] + 1)[index]);
    }
  }
}

template <int Ranks, typename T>
void launch(const Pointers& p, int rank, size_t count, musaStream_t stream,
            T* out) {
  const int packs = count / (16 / sizeof(T));
  // Eight S5000 peers saturate the link with 256 threads for BF16 reductions.
  constexpr bool kTuned = Ranks == 8 && std::is_same_v<T, __mt_bfloat16>;
  constexpr size_t kSingleStageBytes = kTuned ? 1024 * 1024 : 256 * 1024;
  const bool two_stage = count * sizeof(T) > kSingleStageBytes;
  const int threads = kTuned && !two_stage ? 256 : 512;
  const int blocks = std::min(MaxBlocks, (packs + threads - 1) / threads);
  if (two_stage)
    Reduce<Ranks, T, true><<<blocks, threads, 0, stream>>>(p, out, rank, packs);
  else
    Reduce<Ranks, T, false>
        <<<blocks, threads, 0, stream>>>(p, out, rank, packs);
}

}  // namespace infini::ccl::moore_detail

#endif
