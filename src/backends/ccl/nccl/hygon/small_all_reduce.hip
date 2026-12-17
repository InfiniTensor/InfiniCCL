// Single engine, TP8 on one fully connected gfx936 node.
// Each block owns one scratch stripe across launches, even as M changes.
// A BF16 scatter and an FP32 sum followed by a BF16 multicast. Reusing
// either buffer requires receiving every peer's intervening barrier.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <infini/rt/hygon/peer_memory.h>
#include <rccl/rccl.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace infini::ccl::hygon {
namespace {
constexpr int P=8, T=128, maxRows=64;
constexpr int stripes=maxRows*4096/(8*P*T);
struct alignas(16) Pack { uint32_t v[4]; };
struct alignas(256) Stripe {
    uint32_t tick, fault;
    alignas(128) uint32_t ready[2][P];
    alignas(256) Pack data[2][P][T];
};
struct PeerTable { Stripe* p[P]; };

template<int phase>
__device__ __forceinline__ void exchange(PeerTable tab,Stripe& mine,unsigned me,uint32_t ticket){
    const int lane=threadIdx.x;
    __threadfence_system();
    __syncthreads();
    if(lane<P){
        __atomic_store_n(&tab.p[lane][blockIdx.x].ready[phase][me],ticket,__ATOMIC_RELEASE);
        auto t=wall_clock64();
        while(__atomic_load_n(&mine.ready[phase][lane],__ATOMIC_ACQUIRE)!=ticket){
            if(wall_clock64()-t>75000000ull) {mine.fault=phase+1; __builtin_trap();}
        }
    }
    __syncthreads();
}
__device__ __forceinline__ Pack sum8(Stripe& local,int lane){
    float a[8]={};
    #pragma unroll
    for(int s=0;s<P;s++){
        auto x=local.data[0][s][lane];
        #pragma unroll
        for(int k=0;k<4;k++){
            a[2*k]+=__uint_as_float(x.v[k]<<16);
            a[2*k+1]+=__uint_as_float(x.v[k]&0xffff0000u);
        }
    }
    Pack ans;
    #pragma unroll
    for(int k=0;k<4;k++)
        ans.v[k]=(__float_as_uint(a[2*k])>>16)|(__float_as_uint(a[2*k+1])&0xffff0000u);
    return ans;
}
__global__ void combine(PeerTable tab, unsigned me,
                        const Pack* __restrict__ x,Pack* __restrict__ y,int shard){
    const int lane=threadIdx.x,b=blockIdx.x,index=b*T+lane;
    auto& local=tab.p[me][b];
    const uint32_t ticket=local.tick+1;
    if(index<shard){
        #pragma unroll
        for(int j=0;j<P;j++){
            int dst=(me+j)&7;
            tab.p[dst][b].data[0][me][lane]=x[dst*shard+index];
        }
    }
    exchange<0>(tab,local,me,ticket);
    if(index<shard){
        const Pack s=sum8(local,lane);
        #pragma unroll
        for(int j=0;j<P;j++) tab.p[(me+j)&7][b].data[1][me][lane]=s;
    }
    exchange<1>(tab,local,me,ticket);
    if(index<shard){
        #pragma unroll
        for(int j=0;j<P;j++) y[j*shard+index]=local.data[1][j][lane];
    }
    if(lane==0)local.tick=ticket;
    return;
}
}
namespace {
struct Group {
  infini::rt::hygon::PeerMemory buffers[P];
  PeerTable peers{};
  int ready = 0;
  bool reported = false;
};
struct Member { int rank; std::shared_ptr<Group> group; };
std::mutex lock;
std::unordered_map<ncclComm_t, Member> members;
std::unordered_map<std::string, std::weak_ptr<Group>> groups;
}  // namespace

ncclResult_t Init(ncclComm_t* comm, int n, ncclUniqueId id, int rank) {
  auto status = ncclCommInitRank(comm, n, id, rank);
  const char* enabled = std::getenv("INFINICCL_TP8");
  if (status != ncclSuccess || n != P || !enabled || std::strcmp(enabled,"1")) return status;
  std::string key(id.internal, sizeof(id.internal));
  std::shared_ptr<Group> group;
  {
    std::lock_guard<std::mutex> guard(lock);
    for (auto i = groups.begin(); i != groups.end();)
      if (i->second.expired()) i = groups.erase(i); else ++i;
    group = groups[key].lock();
    if (!group) groups[key] = group = std::make_shared<Group>();
    members.emplace(*comm, Member{rank, group});
  }
  if (group->buffers[rank].Allocate(rank, P, stripes*sizeof(Stripe))) {
    std::lock_guard<std::mutex> guard(lock);
    group->peers.p[rank] = static_cast<Stripe*>(group->buffers[rank].data());
    ++group->ready;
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

ncclResult_t AllReduce(const void* input, void* output, size_t count, ncclDataType_t dtype,
                       ncclRedOp_t op, ncclComm_t comm, hipStream_t stream) {
  if (dtype == ncclBfloat16 && op == ncclSum && count % 4096 == 0 &&
      count >= 4*4096 && count <= maxRows*4096 && input != output) {
    Member local{};
    {
      std::lock_guard<std::mutex> guard(lock);
      auto it = members.find(comm);
      if (it != members.end() && it->second.group->ready == P) {
        local = it->second;
        if (!local.group->reported) {
          std::fprintf(stderr, "InfiniCCL RCCL provider: local TP8 BF16 sum, count=%zu\n", count);
          local.group->reported = true;
        }
      }
    }
    if (local.group) {
      if ((uintptr_t(input)|uintptr_t(output)) & 15u) return ncclInvalidArgument;
      int shard = count / (8 * P);
      combine<<<(shard+T-1)/T,T,0,stream>>>(local.group->peers, local.rank,
          static_cast<const Pack*>(input), static_cast<Pack*>(output), shard);
      return hipGetLastError() == hipSuccess ? ncclSuccess : ncclUnhandledCudaError;
    }
  }
  return ncclAllReduce(input, output, count, dtype, op, comm, stream);
}
}  // namespace infini::ccl::hygon
