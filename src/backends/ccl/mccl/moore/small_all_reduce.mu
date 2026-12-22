#include <sys/random.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>

#include "backends/ccl/mccl/moore/api.h"
#include "devices/moore/small_all_reduce.cuh"

namespace infini::ccl {
namespace {
constexpr size_t kSmallBytes = 2 * 1024 * 1024;
using Api = CclApi<BackendType::kMccl, Device::Type::kMoore>;

// Graph replay requires stable tensor addresses and the same collective order
// on all eight ranks. The existing same-process P2P check guards this path.
struct CaptureInputs {
  std::mutex lock;
  std::condition_variable ready;
  const void* slots[2][8]{};
  unsigned generation = 0, arrived = 0;
  bool disabled = false;
  size_t count = 0;

  bool gather(int rank, const void* ptr, size_t elements,
              moore_detail::Pointers& p) {
    std::unique_lock<std::mutex> hold(lock);
    if (disabled) return false;
    if (!arrived) count = elements;
    if (count != elements || (reinterpret_cast<uintptr_t>(ptr) & 15)) {
      disabled = true;
      ready.notify_all();
      return false;
    }

    // A rank cannot reach generation g+2 until every peer has left g.
    // Alternate slots so the next call can publish while others still read.
    const unsigned gen = generation;
    auto& inputs = slots[gen & 1];
    inputs[rank] = ptr;
    if (++arrived == 8) {
      ++generation;
      arrived = 0;
      ready.notify_all();
    } else {
      if (!ready.wait_for(hold, std::chrono::seconds(10),
                          [&] { return generation != gen || disabled; })) {
        disabled = true;
        ready.notify_all();
      }
      // A later round may have disabled the fast path. Always finish a
      // completed generation with the same kernel on every rank.
      if (generation == gen) return false;
    }
    for (int i = 0; i < 8; ++i) p.input[i] = inputs[i];
    return true;
  }
};

__global__ void DirectReduce(moore_detail::Pointers p, __mt_bfloat16* out,
                             int rank, int packs) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  moore_detail::barrier<8, true>(p, rank);
  moore_detail::Pack<__mt_bfloat16> val{};
  if (t < packs) val = moore_detail::sum<8, __mt_bfloat16>(p, t);
  // The matching CTA on every rank reads exactly the same pack range.
  // All reads must finish before any rank may overwrite its local input.
  moore_detail::barrier<8, false, true>(p, rank);
  if (t < packs) moore_detail::store(out, t, val);
}

// Each CTA owns the same pack range on every rank. Preserve the local
// input in-place while other ranks read it. The release barrier must occur
// even for CTAs that have no work left in the last iteration.
__global__ void DirectGather(moore_detail::Pointers p, __mt_bfloat16* out,
                             int rank, int packs) {
  using Pack = moore_detail::Pack<__mt_bfloat16>;
  const int step = blockDim.x * gridDim.x;
  moore_detail::barrier<8, true>(p, rank);
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < packs; t += step) {
    Pack data[8];
#pragma unroll
    for (int src = 0; src < 8; src++)
      data[src] = static_cast<const Pack*>(p.input[src])[t];
#pragma unroll
    for (int src = 0; src < 8; src++) {
      auto* shard = out + src * packs * 8;
      if (src != rank || p.input[src] != shard)
        moore_detail::store(shard, t, data[src]);
    }
  }
  moore_detail::barrier<8, false>(p, rank);
}

struct PeerBuffer {
  CaptureInputs exchange;
  CaptureInputs gather_exchange;
  int device;
  void* input{nullptr};
  moore_detail::Signal* signal{nullptr};
  ~PeerBuffer() {
    int previous;
    musaGetDevice(&previous);
    musaSetDevice(device);
    if (input) musaFree(input);
    if (signal) musaFree(signal);
    musaSetDevice(previous);
  }
};

struct ProcessIdentity {
  std::array<uint8_t, 16> nonce{};

  pid_t pid = getpid();

  bool valid = getrandom(nonce.data(), nonce.size(), GRND_NONBLOCK) ==
               static_cast<ssize_t>(nonce.size());
};

struct PeerInfo {
  std::array<uint8_t, 16> process_nonce;

  int device;

  int identified;

  uintptr_t owner;
};
}  // namespace

struct McclMooreComm {
  mcclComm_t native{nullptr};
  int rank{0};
  int small_ranks{0};
  bool direct_graph{false};
  bool direct_gather{false};
  void* setup_buffer{nullptr};
  musaStream_t stream{nullptr};
  musaEvent_t ready{nullptr}, completed{nullptr};
  std::mutex mutex;
  // All ranks retain all peer allocations until their streams have drained.
  std::array<std::shared_ptr<PeerBuffer>, moore_detail::MaxRanks> buffers;
  moore_detail::Pointers pointers{};

  void ReleaseSmallResources() {
    if (stream) musaStreamSynchronize(stream);
    if (ready) musaEventDestroy(ready);
    if (completed) musaEventDestroy(completed);
    if (stream) musaStreamDestroy(stream);
    if (setup_buffer) musaFree(setup_buffer);
    ready = completed = nullptr;
    stream = nullptr;
    setup_buffer = nullptr;
    buffers = {};
  }

  ~McclMooreComm() {
    ReleaseSmallResources();
    if (native) mcclCommDestroy(native);
  }
};

#define MUSA_TRY(call)                                 \
  do {                                                 \
    if ((call) != musaSuccess) return mcclSystemError; \
  } while (0)
#define MCCL_TRY(call)                        \
  do {                                        \
    const auto result = (call);               \
    if (result != mcclSuccess) return result; \
  } while (0)

Api::Result Api::CommInitRank(Comm* comm, int nranks, UniqueId id, int rank) {
  auto state = std::make_unique<McclMooreComm>();
  MCCL_TRY(mcclCommInitRank(&state->native, nranks, id, rank));
  state->rank = rank;
  if (nranks != 4 && nranks != moore_detail::MaxRanks) {
    *comm = state.release();
    return mcclSuccess;
  }
  static const ProcessIdentity process;
  PeerInfo local{};
  std::array<PeerInfo, moore_detail::MaxRanks> peers;
  int eligible = 0;
  const auto prepare = [&]() -> Api::Result {
    MUSA_TRY(musaGetDevice(&local.device));
    MUSA_TRY(musaMalloc(&state->setup_buffer, sizeof(local) + sizeof(peers)));
    MUSA_TRY(musaStreamCreateWithFlags(&state->stream, musaStreamNonBlocking));
    local.process_nonce = process.nonce;
    // A forked child must not reuse its parent's nonce.
    local.identified = process.valid && process.pid == getpid();
    local.owner = reinterpret_cast<uintptr_t>(&state->buffers[rank]);
    auto* buffer = state->setup_buffer;
    auto* gathered = static_cast<char*>(buffer) + sizeof(local);
    MUSA_TRY(musaMemcpyAsync(buffer, &local, sizeof(local),
                             musaMemcpyHostToDevice, state->stream));
    MCCL_TRY(mcclAllGather(buffer, gathered, sizeof(local), mcclUint8,
                           state->native, state->stream));
    MUSA_TRY(musaMemcpyAsync(peers.data(), gathered, sizeof(local) * nranks,
                             musaMemcpyDeviceToHost, state->stream));
    MUSA_TRY(musaStreamSynchronize(state->stream));

    eligible = local.identified;
    for (int i = 0; i < nranks; ++i) {
      const auto& peer = peers[i];
      if (!peer.identified || peer.process_nonce != local.process_nonce) {
        eligible = 0;
        break;
      }
    }
    for (int i = 0; eligible && i < nranks; ++i) {
      if (i == rank) continue;
      int access, atomics;
      const int peer = peers[i].device;
      if (peer == local.device ||
          musaDeviceCanAccessPeer(&access, local.device, peer) != musaSuccess ||
          !access ||
          musaDeviceGetP2PAttribute(&atomics,
                                    musaDevP2PAttrNativeAtomicSupported,
                                    local.device, peer) != musaSuccess ||
          !atomics) {
        eligible = 0;
        break;
      }
      const auto result = musaDeviceEnablePeerAccess(peer, 0);
      if (result == musaErrorPeerAccessAlreadyEnabled) {
        musaGetLastError();
      } else if (result != musaSuccess) {
        eligible = 0;
      }
    }

    if (eligible) {
      auto& own = state->buffers[rank];
      own = std::make_shared<PeerBuffer>();
      own->device = local.device;
      eligible = musaMalloc(&own->input, kSmallBytes) == musaSuccess &&
                 musaMalloc(reinterpret_cast<void**>(&own->signal),
                            sizeof(moore_detail::Signal) + kSmallBytes) ==
                     musaSuccess &&
                 musaMemsetAsync(own->signal, 0, sizeof(moore_detail::Signal),
                                 state->stream) == musaSuccess &&
                 musaEventCreateWithFlags(
                     &state->ready, musaEventDisableTiming) == musaSuccess &&
                 musaEventCreateWithFlags(
                     &state->completed, musaEventDisableTiming) == musaSuccess;
    }

    MUSA_TRY(musaMemcpyAsync(buffer, &eligible, sizeof(eligible),
                             musaMemcpyHostToDevice, state->stream));
    MCCL_TRY(mcclAllReduce(buffer, buffer, 1, mcclInt32, mcclMin, state->native,
                           state->stream));
    MUSA_TRY(musaMemcpyAsync(&eligible, buffer, sizeof(eligible),
                             musaMemcpyDeviceToHost, state->stream));
    MUSA_TRY(musaStreamSynchronize(state->stream));
    if (eligible) {
      for (int i = 0; i < nranks; ++i) {
        if (i != rank)
          state->buffers[i] =
              *reinterpret_cast<const std::shared_ptr<PeerBuffer>*>(
                  peers[i].owner);
        state->pointers.input[i] = state->buffers[i]->input;
        state->pointers.signal[i] = state->buffers[i]->signal;
      }
      // Keep the host owners alive until every rank has shared them.
      MCCL_TRY(mcclAllReduce(buffer, buffer, 1, mcclInt32, mcclMin,
                             state->native, state->stream));
      MUSA_TRY(musaStreamSynchronize(state->stream));
      state->small_ranks = nranks;
      const auto* opt = std::getenv("INFINICCL_MOORE_DIRECT_GRAPH");
      state->direct_graph = opt && opt[0] == '1' && opt[1] == 0;
      const auto* gather = std::getenv("INFINICCL_MOORE_GRAPH_ALLGATHER");
      state->direct_gather =
          state->direct_graph && gather && gather[0] == '1' && gather[1] == 0;
    }
    return mcclSuccess;
  };
  const auto result = prepare();
  if (result != mcclSuccess) {
    mcclCommAbort(state->native);
    state->native = nullptr;
    state->ReleaseSmallResources();
    return result;
  }
  if (state->small_ranks) {
    musaFree(state->setup_buffer);
    state->setup_buffer = nullptr;
  } else {
    state->ReleaseSmallResources();
  }
  *comm = state.release();
  return mcclSuccess;
}

Api::Result Api::CommDestroy(Comm comm) {
  const auto native = comm->native;
  comm->native = nullptr;
  delete comm;
  return mcclCommDestroy(native);
}

Api::Result Api::AllReduce(const void* send, void* receive, size_t count,
                           DataType dtype, RedOp op, Comm comm, Stream stream) {
  const size_t element = dtype == mcclFloat32    ? 4
                         : dtype == mcclBfloat16 ? 2
                                                 : 0;
  if (!comm->small_ranks || op != mcclSum || !element || count == 0 ||
      count > kSmallBytes / element || count * element % 16)
    return mcclAllReduce(send, receive, count, dtype, op, comm->native, stream);
  std::lock_guard lock(comm->mutex);
  if (comm->small_ranks == 8 && dtype == mcclBfloat16 && count <= 131072 &&
      comm->direct_graph) {
    musaStreamCaptureStatus status{};
    MUSA_TRY(musaStreamIsCapturing(stream, &status));
    if (status == musaStreamCaptureStatusActive) {
      auto p = comm->pointers;
      if (comm->buffers[0]->exchange.gather(comm->rank, send, count, p)) {
        int packs = count / 8;
        // Each CTA owns a distinct signal slot. Keep the launch at or below
        // 32 blocks even for 256 KiB BF16 activations.
        static_assert(moore_detail::MaxBlocks >= 32);
        const int threads = packs <= 2048 ? 128 : (packs <= 8192 ? 256 : 512);
        DirectReduce<<<(packs + threads - 1) / threads, threads, 0, stream>>>(
            p, static_cast<__mt_bfloat16*>(receive), comm->rank, packs);
        MUSA_TRY(musaGetLastError());
        return mcclSuccess;
      }
    }
  }
  MUSA_TRY(musaEventRecord(comm->ready, stream));
  MUSA_TRY(musaStreamWaitEvent(comm->stream, comm->ready, 0));
  MUSA_TRY(musaMemcpyAsync(comm->buffers[comm->rank]->input, send,
                           count * element, musaMemcpyDeviceToDevice,
                           comm->stream));
  const auto launch = [&](auto* output) {
    if (comm->small_ranks == 4)
      moore_detail::launch<4>(comm->pointers, comm->rank, count,
                              comm->stream, output);
    else
      moore_detail::launch<8>(comm->pointers, comm->rank, count,
                              comm->stream, output);
  };
  if (dtype == mcclFloat32)
    launch(static_cast<float*>(receive));
  else
    launch(static_cast<__mt_bfloat16*>(receive));
  MUSA_TRY(musaGetLastError());
  MUSA_TRY(musaEventRecord(comm->completed, comm->stream));
  MUSA_TRY(musaStreamWaitEvent(stream, comm->completed, 0));
  return mcclSuccess;
}

Api::Result Api::Broadcast(const void* send, void* receive, size_t count,
                           DataType dtype, int root, Comm comm, Stream stream) {
  return McclApi::Broadcast(send, receive, count, dtype, root, comm->native,
                            stream);
}

Api::Result Api::Reduce(const void* send, void* receive, size_t count,
                        DataType dtype, RedOp op, int root, Comm comm,
                        Stream stream) {
  return McclApi::Reduce(send, receive, count, dtype, op, root, comm->native,
                         stream);
}

Api::Result Api::AllGather(const void* send, void* receive, size_t count,
                           DataType dtype, Comm comm, Stream stream) {
  // Same-process P2P, graph-owned addresses, and identical collective
  // order are required, as for DirectReduce. Keep eager calls on MCCL.
  if (comm->direct_gather && comm->small_ranks == 8 && dtype == mcclBfloat16 &&
      count && count % 8 == 0 && count <= kSmallBytes / sizeof(__mt_bfloat16)) {
    std::lock_guard lock(comm->mutex);
    musaStreamCaptureStatus status{};
    MUSA_TRY(musaStreamIsCapturing(stream, &status));
    if (status == musaStreamCaptureStatusActive) {
      auto p = comm->pointers;
      if (comm->buffers[0]->gather_exchange.gather(comm->rank, send, count,
                                                   p)) {
        const int packs = count / 8;
        const int blocks =
            std::min(moore_detail::MaxBlocks, (packs + 255) / 256);
        DirectGather<<<blocks, 256, 0, stream>>>(
            p, static_cast<__mt_bfloat16*>(receive), comm->rank, packs);
        MUSA_TRY(musaGetLastError());
        return mcclSuccess;
      }
    }
  }
  return McclApi::AllGather(send, receive, count, dtype, comm->native, stream);
}

Api::Result Api::ReduceScatter(const void* send, void* receive, size_t count,
                               DataType dtype, RedOp op, Comm comm,
                               Stream stream) {
  return McclApi::ReduceScatter(send, receive, count, dtype, op, comm->native,
                                stream);
}

ReturnStatus Api::Gather(const void* send, void* receive, size_t count,
                         DataType dtype, int root, Comm comm, Stream stream) {
  return McclApi::Gather(send, receive, count, dtype, root, comm->native,
                         stream);
}

ReturnStatus Api::Scatter(const void* send, void* receive, size_t count,
                          DataType dtype, int root, Comm comm, Stream stream) {
  return McclApi::Scatter(send, receive, count, dtype, root, comm->native,
                          stream);
}

ReturnStatus Api::AllToAll(const void* send, void* receive, size_t count,
                           DataType dtype, Comm comm, Stream stream) {
  return McclApi::AllToAll(send, receive, count, dtype, comm->native, stream);
}

Api::Result Api::Send(const void* send, size_t count, DataType dtype, int peer,
                      Comm comm, Stream stream) {
  return McclApi::Send(send, count, dtype, peer, comm->native, stream);
}

Api::Result Api::Recv(void* receive, size_t count, DataType dtype, int peer,
                      Comm comm, Stream stream) {
  return McclApi::Recv(receive, count, dtype, peer, comm->native, stream);
}

#undef MUSA_TRY
#undef MCCL_TRY
}  // namespace infini::ccl
