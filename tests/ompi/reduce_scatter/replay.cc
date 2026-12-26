// From the repository root:
// c++ -std=c++17 -O2 -Isrc -Iinclude -Itests/ompi/reduce_scatter \
//   tests/ompi/reduce_scatter/replay.cc -o replay && ./replay
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "devices/cpu/caster_.h"
#include "devices/cpu/runtime_.h"
#include "backends/mpi/ompi/impl/reduce_scatter.h"

using namespace infini::ccl;

namespace {
void Check(bool ok, int line) {
  if (!ok) {
    std::cerr << "ReduceScatter replay failed at line " << line << "\n";
    std::abort();
  }
}

#define Require(expr) Check((expr), __LINE__)

struct Replay {
  const void *input;
  void *output;
  size_t count;
  size_t world;
  size_t width;
  MPI_Datatype type;
  MPI_Op op;
  const void *snapshot;
  const void *sum;
  int calls = 0;
};

Replay replay{};
int payloads = 0;
int staged_inputs = 0;
int staged_outputs = 0;

Communicator MakeComm() {
  Communicator comm(Device::Type::kCpu, 0);
  auto instance = std::make_unique<OmpiInstance>();
  instance->handle = MPI_COMM_WORLD;
  comm.set_inter_comm(std::move(instance));
  return comm;
}
}  // namespace

// Validate every byte presented to MPI and return the recorded rank block.
// The collective itself is outside the scope of this test.
int MPI_Reduce_scatter_block(const void *send, void *recv, int count,
                             MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
  Require(comm == MPI_COMM_WORLD && type == replay.type && op == replay.op);
  Require(send && recv && count >= 0 && size_t(count) == replay.count);
  Require(++replay.calls == 1);
  staged_inputs += send != replay.input;
  staged_outputs += recv != replay.output;
  if (count) {
    ++payloads;
    const size_t bytes = replay.count * replay.width;
    const auto a = reinterpret_cast<uintptr_t>(send);
    const auto b = reinterpret_cast<uintptr_t>(recv);
    Require(a % replay.width == 0 && b % replay.width == 0);
    Require(a <= b ? b - a >= bytes * replay.world : a - b >= bytes);
    Require(std::memcmp(send, replay.snapshot, bytes * replay.world) == 0);
    std::memcpy(recv, replay.sum, bytes);
  }
  return MPI_SUCCESS;
}

namespace {
enum class Layout { kSeparate, kSame, kRank, kBefore, kOffset, kAdjacent,
                    kOffsetInput, kOffsetOutput };

template <typename T>
T Sample(size_t index) {
  using L = std::numeric_limits<T>;
  if constexpr (std::is_floating_point_v<T>) {
    const T edge[] = {-T(0), L::denorm_min(), L::infinity(), -L::infinity(),
                      L::quiet_NaN(), L::max(), T(1) + L::epsilon()};
    if (index % 19 < 7) return edge[index % 19];
  }
  if (index % 17 == 0) return L::lowest();
  if (index % 17 == 1) return L::max();
  return static_cast<T>(int(index % 113) - 52);
}

template <typename T>
void Run(Communicator &comm, MPI_Datatype type, size_t n, int world, int rank,
         Layout layout, bool avg, void *stream) {
  comm.set_world_info(rank, world);
  const size_t bytes = n * sizeof(T);
  const size_t total = bytes * world;
  std::vector<T> storage(n * (world + 2) + 32, T(42));
  auto *base = reinterpret_cast<unsigned char *>(storage.data());
  auto *in = base + 8 * sizeof(T) + bytes;
  auto *out = in + total + sizeof(T);
  switch (layout) {
    case Layout::kSame: out = in; break;
    case Layout::kRank: out = in + rank * bytes; break;
    case Layout::kBefore: out = in - sizeof(T); break;
    case Layout::kOffset: ++in; out += 3; break;
    case Layout::kOffsetInput: ++in; break;
    case Layout::kOffsetOutput: ++out; break;
    case Layout::kAdjacent: out = in + total; break;
    case Layout::kSeparate: break;
  }

  // Use the local rank block as the recorded result, including signed zero.
  std::vector<T> block(n);
  for (size_t i = 0; i < n * world; ++i) {
    T value = Sample<T>(i + rank);
    std::memcpy(in + i * sizeof(T), &value, sizeof(T));
    if (i / n == size_t(rank)) block[i % n] = value;
  }
  std::vector<unsigned char> expected(storage.size() * sizeof(T));
  std::memcpy(expected.data(), base, expected.size());
  auto *snapshot = expected.data();
  replay = {in, out, n, size_t(world), sizeof(T), type, MPI_SUM,
            snapshot + (in - base), block.data()};
  Require(ReduceScatter::Call(in, out, n, DataTypeMapValue<T>,
                              avg ? ReductionOpType::kAvg : ReductionOpType::kSum,
                              &comm, stream) == ReturnStatus::kSuccess);
  Require(replay.calls == 1);
  for (size_t i = 0; i < n; ++i) {
    T value = block[i];
    if (avg) {
      if constexpr (std::is_same_v<T, float>) {
        value = value * (1.0f / world);
      } else {
        value = static_cast<T>(value / world);
      }
    }
    std::memcpy(snapshot + (out - base) + i * sizeof(T), &value, sizeof(T));
  }
  Require(std::memcmp(base, snapshot, storage.size() * sizeof(T)) == 0);
}

template <typename T>
void Cases(Communicator &comm, MPI_Datatype type) {
  int streams[2]{};
  int step = 0;
  // Include exact quotients, signed remainders, and non-binary reciprocals.
  // Keep the same communicator while rebinding ranks and changing streams.
  for (int world : {1, 2, 4, 8, 41}) {
    Run<T>(comm, type, 2053, world, world - 1, Layout::kSeparate, true,
           &streams[world % 2]);
    Run<T>(comm, type, 2053, world, 0, Layout::kRank, true,
           &streams[1 - world % 2]);
  }
  for (auto layout : {Layout::kSeparate, Layout::kSame, Layout::kRank,
                      Layout::kBefore, Layout::kOffset, Layout::kAdjacent,
                      Layout::kOffsetInput, Layout::kOffsetOutput}) {
    constexpr size_t limit = OmpiStagingBuffer::kInlineBytes / sizeof(T);
    // Cover the send and receive allocation thresholds independently.
    for (size_t n : {limit / 3 - 1, limit / 3, limit / 3 + 1, limit - 1,
                     limit, limit + 1, size_t(65537)}) {
      for (bool avg : {false, true}) {
        Run<T>(comm, type, n, 3, step % 3, layout, avg, &streams[step % 2]);
        ++step;
      }
    }
  }
}

void CheckGuards(Communicator &comm) {
  unsigned char value = 99;
  auto check = [&](int rank, int world, size_t n, DataType type,
                   ReturnStatus status) {
    comm.set_world_info(rank, world);
    replay = {&value, &value, 0, 1, 1, MPI_UINT8_T, MPI_SUM, nullptr, nullptr};
    Require(ReduceScatter::Call(&value, &value, n, type, ReductionOpType::kAvg,
                                &comm, nullptr) == status);
    Require(value == 99 && replay.calls == (status == ReturnStatus::kSuccess));
  };
  const auto invalid = ReturnStatus::kInvalidArgument;
  constexpr int limit = std::numeric_limits<int>::max();
  check(-1, 2, 1, DataType::kFloat32, invalid);
  check(2, 2, 1, DataType::kFloat32, invalid);
  check(0, 0, 1, DataType::kFloat32, invalid);
  check(0, 1, size_t(limit) + 1, DataType::kInt8, invalid);
  check(0, limit, limit, DataType::kFloat64, invalid);
  for (auto type : {DataType::kFloat16, DataType::kBFloat16}) {
    check(0, 2, 1, type, ReturnStatus::kNotSupported);
    check(0, 2, 0, type, ReturnStatus::kSuccess);
  }
}
}  // namespace

int main() {
  auto comm = MakeComm();
  Cases<int8_t>(comm, MPI_INT8_T);
  Cases<int16_t>(comm, MPI_INT16_T);
  Cases<int32_t>(comm, MPI_INT32_T);
  Cases<int64_t>(comm, MPI_INT64_T);
  Cases<uint8_t>(comm, MPI_UINT8_T);
  Cases<uint16_t>(comm, MPI_UINT16_T);
  Cases<uint32_t>(comm, MPI_UINT32_T);
  Cases<uint64_t>(comm, MPI_UINT64_T);
  Cases<float>(comm, MPI_FLOAT);
  Cases<double>(comm, MPI_DOUBLE);
  Run<int8_t>(comm, MPI_INT8_T, 2049, 129, 128, Layout::kRank, true, nullptr);
  Run<float>(comm, MPI_FLOAT, 1 << 20, 4, 3, Layout::kSeparate, false, nullptr);
  std::cout << "PASS " << payloads << " payloads, staged inputs=" << staged_inputs
            << ", staged outputs=" << staged_outputs << '\n';
  CheckGuards(comm);
  std::cout << "PASS 9 guard/empty cases\n";
}
