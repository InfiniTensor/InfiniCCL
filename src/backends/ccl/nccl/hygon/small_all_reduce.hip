// Single engine, TP8 on one fully connected gfx936 node.
// Each block owns one scratch stripe across launches, even as M changes.
// A BF16 scatter and an FP32 sum followed by a BF16 multicast. Reusing
// either buffer requires receiving every peer's intervening barrier.
#include <hip/hip_runtime.h>
#include <infini/rt/hygon/peer_memory.h>
#include <rccl/rccl.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace infini::ccl::hygon {
namespace {
#if defined(INFINICCL_BW1000)
#if defined(INFINICCL_BW1000_RNE)
constexpr int P = 8, T = 256, maxRows = 256;
#else
constexpr int P = 8, T = 256, maxRows = 64;
#endif
#else
constexpr int P = 8, T = 128, maxRows = 64;
#endif
constexpr int stripes = maxRows * 4096 / (8 * P * T);
struct alignas(16) Pack {
  uint32_t v[4];
};
struct alignas(256) Stripe {
  uint32_t tick, fault;
  alignas(128) uint32_t ready[2][P];
  alignas(256) Pack data[2][P][T];
};
struct PeerTable {
  Stripe* p[P];
};

template <int phase>
__device__ __forceinline__ void exchange(PeerTable tab, Stripe& mine,
                                         unsigned me, uint32_t ticket) {
  const int lane = threadIdx.x;
  __threadfence_system();
  __syncthreads();
  if (lane < P) {
    __atomic_store_n(&tab.p[lane][blockIdx.x].ready[phase][me], ticket,
                     __ATOMIC_RELEASE);
    auto t = wall_clock64();
    while (__atomic_load_n(&mine.ready[phase][lane], __ATOMIC_ACQUIRE) !=
           ticket) {
      if (wall_clock64() - t > 75000000ull) {
        mine.fault = phase + 1;
        __builtin_trap();
      }
    }
  }
  __syncthreads();
  return;
}
#if defined(INFINICCL_BW1000)
#if defined(INFINICCL_BW1000_RNE)
// Round once after the fixed rank-order FP32 accumulation.
__device__ __forceinline__ uint32_t bf16_nearest(float value) {
  uint32_t u=__float_as_uint(value);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (u>>16)|0x40u;
  return (u+0x7fffu+((u>>16)&1u))>>16;
}
#endif
template<int phase=0>
#endif
__device__ __forceinline__ Pack sum8(Stripe& local, int lane) {
  float a[8] = {};
#pragma unroll
  for (int s = 0; s < P; s++) {
#if defined(INFINICCL_BW1000)
    auto x = local.data[phase][s][lane];
#else
    auto x = local.data[0][s][lane];
#endif
#pragma unroll
    for (int k = 0; k < 4; k++) {
      a[2 * k] += __uint_as_float(x.v[k] << 16);
      a[2 * k + 1] += __uint_as_float(x.v[k] & 0xffff0000u);
    }
  }
  Pack ans;
#pragma unroll
  for (int k = 0; k < 4; k++)
#if defined(INFINICCL_BW1000_RNE)
    ans.v[k] = bf16_nearest(a[2*k]) | (bf16_nearest(a[2*k+1])<<16);
#else
    ans.v[k] = (__float_as_uint(a[2 * k]) >> 16) |
               (__float_as_uint(a[2 * k + 1]) & 0xffff0000u);
#endif
  return ans;
}
#if defined(INFINICCL_BW1000)
// In ordered TP8 a stripe advances only after all peers have published the
// same ticket. Alternating both payloads and flags makes ticket t+2 unable
// to overwrite t before every peer consumed t and published t+1.
// A separate stripe bank keeps larger two-stage launches independent.
template<int phase, bool aligned>
__device__ __forceinline__ void direct_sum(PeerTable tab, unsigned me, const char* x,
                                           char* y, int packs, uint32_t ticket) {
  const int lane=threadIdx.x, b=blockIdx.x, index=b*T+lane;
  Stripe& local=tab.p[me][b];
  if(index<packs) {
    Pack a;
    if constexpr (aligned) a = reinterpret_cast<const Pack*>(x)[index];
    else __builtin_memcpy(&a,x+index*sizeof(Pack),sizeof(a));
#pragma unroll
    for(int s=0;s<P;++s) tab.p[(me+s)&7][b].data[phase][me][lane]=a;
  }
  exchange<phase>(tab,local,me,ticket);
  if(index<packs) {
    Pack a=sum8<phase>(local,lane);
    if constexpr (aligned) reinterpret_cast<Pack*>(y)[index]=a;
    else __builtin_memcpy(y+index*sizeof(Pack),&a,sizeof(a));
  }
  if(!lane)local.tick=ticket;
}
template<bool aligned>
__global__ void direct(PeerTable tab,unsigned me,const char* x,char* y,int packs) {
#pragma unroll
  for(int s=0;s<P;++s)tab.p[s]+=stripes;
  uint32_t ticket=tab.p[me][blockIdx.x].tick+1;
  if(ticket&1)direct_sum<1,aligned>(tab,me,x,y,packs,ticket);
  else direct_sum<0,aligned>(tab,me,x,y,packs,ticket);
}

#endif
// Each stripe reads every local source pack before signaling its peers.
// Output packs only overwrite positions read by the same lane and stripe,
// so ranks can independently use in-place or out-of-place buffers.
template <bool aligned>
__global__ void combine(PeerTable tab, unsigned me, const char* x, char* y,
                        int shard) {
  const int lane = threadIdx.x, b = blockIdx.x, index = b * T + lane;
  auto& local = tab.p[me][b];
  const uint32_t ticket = local.tick + 1;
  if (index < shard) {
#pragma unroll
    for (int j = 0; j < P; j++) {
      int dst = (me + j) & 7;
      Pack value;
      const char* src = x + (dst * shard + index) * sizeof(Pack);
      if constexpr (aligned)
        value = *reinterpret_cast<const Pack*>(src);
      else
        __builtin_memcpy(&value, src, sizeof(value));
      tab.p[dst][b].data[0][me][lane] = value;
    }
  }
  exchange<0>(tab, local, me, ticket);
  if (index < shard) {
    const Pack s = sum8(local, lane);
#pragma unroll
    for (int j = 0; j < P; j++) tab.p[(me + j) & 7][b].data[1][me][lane] = s;
  }
  exchange<1>(tab, local, me, ticket);
  if (index < shard) {
#pragma unroll
    for (int j = 0; j < P; j++) {
      auto value = local.data[1][j][lane];
      char* dst = y + (j * shard + index) * sizeof(Pack);
      if constexpr (aligned)
        *reinterpret_cast<Pack*>(dst) = value;
      else
        __builtin_memcpy(dst, &value, sizeof(value));
    }
  }
  if (lane == 0) local.tick = ticket;
  return;
}
}  // namespace
namespace {
struct Group {
  infini::rt::hygon::PeerMemory buffers[P];
  PeerTable peers{};
  unsigned ready_mask = 0;
  bool sealed = false;
  bool use_peer = false;
  bool reported = false;
};
struct Member {
  int rank;
  std::shared_ptr<Group> group;
};
std::mutex lock;
std::unordered_map<ncclComm_t, Member> members;
std::unordered_map<std::string, std::weak_ptr<Group>> groups;
}  // namespace

ncclResult_t Init(ncclComm_t* comm, int n, ncclUniqueId id, int rank) {
  // Ordered mode is opt-in. The caller promises no overlapping work on
  // this communicator, including replay. Use stock RCCL for concurrent streams.
  const char* mode = std::getenv("INFINICCL_TP8");
  if (n != P || rank < 0 || rank >= P || !mode || std::strcmp(mode, "ordered"))
    return ncclCommInitRank(comm, n, id, rank);

  // Publish before entering RCCL bootstrap. A group is local only if every
  // distinct rank with this unique ID published in this address space. Freeze
  // once on the first return, never on the first reduction. Early completion,
  // failed allocation, remapped devices and split processes all fail closed.
  std::string key(id.internal, sizeof(id.internal));
  std::shared_ptr<Group> group;
  {
    std::lock_guard<std::mutex> guard(lock);
    for (auto i = groups.begin(); i != groups.end();)
      if (i->second.expired())
        i = groups.erase(i);
      else
        ++i;
    group = groups[key].lock();
    if (!group) groups[key] = group = std::make_shared<Group>();
  }
#if defined(INFINICCL_BW1000)
  if (group->buffers[rank].Allocate(rank, P, 2 * stripes * sizeof(Stripe))) {
#else
  if (group->buffers[rank].Allocate(rank, P, stripes * sizeof(Stripe))) {
#endif
    std::lock_guard<std::mutex> guard(lock);
    if (!group->sealed) {
      group->peers.p[rank] = static_cast<Stripe*>(group->buffers[rank].data());
      group->ready_mask |= 1u << rank;
    }
  }

  auto status = ncclCommInitRank(comm, n, id, rank);
  {
    std::lock_guard<std::mutex> guard(lock);
    if (!group->sealed) {
      group->use_peer =
          status == ncclSuccess && group->ready_mask == (1u << P) - 1;
      group->sealed = true;
      std::fprintf(stderr,
                   "InfiniCCL TP8 initialization: mask=%x provider=%s\n",
                   group->ready_mask, group->use_peer ? "peer" : "RCCL");
    }
    if (status == ncclSuccess) members.emplace(*comm, Member{rank, group});
  }
  return status;
}

ncclResult_t Destroy(ncclComm_t comm) {
  auto status = ncclCommDestroy(comm);
  std::shared_ptr<Group> hold;
  {
    std::lock_guard<std::mutex> guard(lock);
    auto it = members.find(comm);
    if (it != members.end()) {
      hold = it->second.group;
      members.erase(it);
    }
  }
  return status;
}

ncclResult_t AllReduce(const void* input, void* output, size_t count,
                       ncclDataType_t dtype, ncclRedOp_t op, ncclComm_t comm,
                       hipStream_t stream) {
#if defined(INFINICCL_BW1000)
#if defined(INFINICCL_BW1000_RNE)
  // TP8 prefill. Use the same rank order and FP32 accumulator as the
  // short path. Chunking bounds scratch and the number of resident peers.
  constexpr size_t chunk = maxRows * 4096;
  if (dtype == ncclBfloat16 && op == ncclSum && count > 64*4096 &&
      count <= 4096*2048 && count % 2048 == 0 && std::getenv("BW_PREFILL6")) {
    Member local{};
    {
      std::lock_guard<std::mutex> guard(lock);
      auto it = members.find(comm);
      if (it != members.end() && it->second.group->use_peer) local = it->second;
    }
    if (local.group) {
      static thread_local bool reported=false;
      if (!reported) {
        std::fprintf(stderr,"BW_PREFILL6 rank=%d count=%zu chunk=%zu\n",local.rank,count,chunk);
        reported=true;
      }
      for (size_t off=0; off<count; off+=chunk) {
        auto span=count-off<chunk ? count-off : chunk;
        int shard=span/(8*P);
        const auto* src=static_cast<const char*>(input)+2*off;
        auto* dst=static_cast<char*>(output)+2*off;
        if ((uintptr_t(src)|uintptr_t(dst))&15u)
          combine<false><<<(shard+T-1)/T,T,0,stream>>>(local.group->peers,local.rank,src,dst,shard);
        else
          combine<true><<<(shard+T-1)/T,T,0,stream>>>(local.group->peers,local.rank,src,dst,shard);
        if (hipGetLastError()!=hipSuccess) return ncclUnhandledCudaError;
      }
      return ncclSuccess;
    }
  }
#endif
  if (dtype == ncclBfloat16 && op == ncclSum && count % 2048 == 0 &&
      count >= 2048 && count <= maxRows * 4096) {
#else
  if (dtype == ncclBfloat16 && op == ncclSum && count % 4096 == 0 &&
      count >= 4 * 4096 && count <= maxRows * 4096) {
#endif
    Member local{};
    {
      std::lock_guard<std::mutex> guard(lock);
      auto it = members.find(comm);
      if (it != members.end() && it->second.group->use_peer) {
        local = it->second;
        if (!local.group->reported) {
          std::fprintf(
              stderr,
              "InfiniCCL RCCL provider: local TP8 BF16 sum, count=%zu\n",
              count);
          local.group->reported = true;
        }
      }
    }
    if (local.group) {
#if defined(INFINICCL_BW1000)
      // Use the same protocol on every rank, even if alignment differs.
      // Eager graph warm-up and one- or two-token calls use the original path.
      hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
      if(count>=8192 && count<=32768) {
        if(hipStreamIsCapturing(stream,&capture)!=hipSuccess)return ncclUnhandledCudaError;
      }
      if (capture == hipStreamCaptureStatusActive) {
        const int packs=count/8;
        const char* x=static_cast<const char*>(input);
        char* y=static_cast<char*>(output);
        if((uintptr_t(input)|uintptr_t(output)) & 15u)
          direct<false><<<(packs+T-1)/T,T,0,stream>>>(local.group->peers,local.rank,x,y,packs);
        else
          direct<true><<<(packs+T-1)/T,T,0,stream>>>(local.group->peers,local.rank,x,y,packs);
        static thread_local bool seen=false;
        if(!seen){fprintf(stderr,"BW_DIRECT graph TP8 rank=%d count=%zu\n",local.rank,count);seen=true;}
        return hipGetLastError()==hipSuccess ? ncclSuccess : ncclUnhandledCudaError;
      }
#endif
      int shard = count / (8 * P);
      const auto* src = static_cast<const char*>(input);
      auto* dst = static_cast<char*>(output);
      if ((uintptr_t(input) | uintptr_t(output)) & 15u)
        combine<false><<<(shard + T - 1) / T, T, 0, stream>>>(
            local.group->peers, local.rank, src, dst, shard);
      else
        combine<true><<<(shard + T - 1) / T, T, 0, stream>>>(
            local.group->peers, local.rank, src, dst, shard);
      return hipGetLastError() == hipSuccess ? ncclSuccess
                                             : ncclUnhandledCudaError;
    }
  }
  return ncclAllReduce(input, output, count, dtype, op, comm, stream);
}
}  // namespace infini::ccl::hygon
