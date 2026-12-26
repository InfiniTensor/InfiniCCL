// Standalone CPU test. Only the SDK and the CMake feature probes are stubbed.
// From the repository root, build with:
// c++ -std=c++17 -O2 -Isrc -Iinclude -Itests/cncl/reduce_scatter tests/cncl/reduce_scatter/replay.cc -o replay
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "backends/ccl/cncl/cambricon/api.h"
#include "backends/ccl/cncl/type_map.h"
#include "backends/ccl/cncl/impl/reduce_scatter.h"

using namespace infini::ccl;

struct Queue { bool valid = true; };
struct Rank { size_t id; };

namespace {
using Api = CclApi<BackendType::kCncl, Device::Type::kCambricon>;
using Bytes = std::vector<unsigned char>;

void Check(bool ok, int line) {
  if (!ok) {
    std::cerr << "CNCL ReduceScatter replay failed at line " << line << '\n';
    std::abort();
  }
}
#define Require(expr) Check((expr), __LINE__)

struct Submission {
  const void* input;
  void* output;
  size_t count;
  cnclDataType_t type;
  cnclReduceOp_t op;
  Rank* rank;
  Queue* queue;
};

Submission last{};
int calls = 0;
cnclResult_t result = CNCL_RET_SUCCESS;

Communicator MakeComm(Rank& rank, int world) {
  Communicator comm(Device::Type::kCambricon, 0);
  comm.set_world_info(static_cast<int>(rank.id), world);
  auto instance = std::make_unique<CclCommInstance<Api>>();
  instance->handle = &rank;
  comm.set_intra_comm(std::move(instance));
  return comm;
}
}  // namespace

cnclResult_t cnclReduceScatter(const void* in, void* out, size_t n,
                               cnclDataType_t type, cnclReduceOp_t op,
                               Rank* rank, Queue* queue) {
  ++calls;
  last = {in, out, n, type, op, rank, queue};
  return queue && !queue->valid ? kQueueError : result;
}

namespace {
constexpr size_t kWorld = 8;
using Group = std::array<Rank, kWorld>;
using Batch = std::array<Submission, kWorld>;
using F = std::numeric_limits<float>;
static_assert(sizeof(float) == 4 && F::is_iec559);
constexpr std::array<float, 5> kEdges = {
    -0.0f, F::denorm_min(), F::infinity(), -F::infinity(), F::quiet_NaN()};

// Record the exact submission and postpone all reads until Drain. Buffers may
// be unaligned. This tests forwarding, not vendor support for in-place calls.
struct Shards {
  std::array<Bytes, kWorld> data, expected;
  Batch pending{};
  size_t count;
  size_t offset;

  Shards(size_t n, size_t start) : count(n), offset(start) {
    for (auto& b : data) b.assign(start + (kWorld + 1) * n * 4 + 16, 0xa5);
    expected = data;
  }

  void Submit(Communicator& comm, Rank& rank, Queue* queue, bool alias) {
    auto r = rank.id;
    auto* in = data[r].data() + offset;
    auto* out = in + (alias ? r : kWorld) * count * 4;
    const int before = calls;
    Require(ReduceScatter::Call(in, out, count, DataType::kFloat32,
                                ReductionOpType::kSum, &comm, queue) ==
            ReturnStatus::kSuccess);
    Require(calls == before + 1 && last.rank == &rank && last.queue == queue);
    Require(last.input == in && last.output == out && last.count == count);
    Require(last.type == cnclFloat32 && last.op == cnclSum);
    Require(data[r] == expected[r]);
    pending[r] = last;
  }

  void Drain(int epoch, bool alias) {
    // Late producers. A destination-specific sequence distinguishes every
    // shard. The first three sources also expose a changed summation order.
    for (size_t r = 0; r < kWorld; ++r) {
      for (size_t i = 0; i < kWorld * count; ++i) {
        float x = 0;
        if (r == 0) x = 1e30f;
        if (r == 1) x = -1e30f;
        if (r == 2) x = float(i + epoch);
        if (count >= 31 && i % count < kEdges.size()) {
          x = r == 0 ? kEdges[i % count] : -0.0f;
        }
        std::memcpy(data[r].data() + offset + i * 4, &x, 4);
      }
      expected[r] = data[r];
    }
    // Snapshot all results before writing any rank's possibly aliased slice.
    std::vector<float> sums(kWorld * count, -0.0f);
    for (const auto& s : pending) {
      for (size_t i = 0; i < sums.size(); ++i) {
        float x;
        std::memcpy(&x, static_cast<const unsigned char*>(s.input) + i * 4, 4);
        sums[i] += x;
      }
    }
    for (const auto& s : pending) {
      const auto r = s.rank->id;
      for (size_t j = 0; j < count; ++j) {
        const float want = count >= 31 && j < kEdges.size()
                               ? kEdges[j]
                               : float(r * count + j + epoch);
        const size_t dst = offset + ((alias ? r : kWorld) * count + j) * 4;
        std::memcpy(expected[r].data() + dst, &want, 4);
        std::memcpy(static_cast<unsigned char*>(s.output) + j * 4,
                    &sums[r * count + j], 4);
      }
    }
    Require(data == expected);
  }
};

void Interleave(Group& ranks, size_t n) {
  Queue a, b;
  Shards first(n, 16), second(n, 17);
  std::vector<Communicator> comms;
  comms.reserve(kWorld);
  for (auto r : {5, 2, 7, 1, 0, 6, 4, 3}) {
    auto& comm = comms.emplace_back(MakeComm(ranks[r], kWorld));
    first.Submit(comm, ranks[r], &a, false);
    second.Submit(comm, ranks[r], &b, true);
  }
  second.Drain(11, true);
  Require(first.data == first.expected);
  first.Drain(37, false);
  Require(second.data == second.expected);
}

// These large counts only cross the ABI. The stub never reads the buffers.
void CheckBoundary(Rank& rank) {
  auto comm = MakeComm(rank, kWorld);
  Queue a, b;
  uint32_t data[] = {0x80000000, 1, 0x7fc12345, 0x7f800000, 0xff800000};
  unsigned char snapshot[sizeof(data)];
  std::memcpy(snapshot, data, sizeof(data));
  auto check = [&](size_t n, Queue* queue, ReturnStatus status) {
    int before = calls;
    Require(ReduceScatter::Call(data, data + 1, n, DataType::kFloat32,
                                ReductionOpType::kMax, &comm, queue) == status);
    Require(calls == before + 1 && last.rank == &rank && last.queue == queue);
    Require(last.input == data && last.output == data + 1 && last.count == n);
    Require(last.type == cnclFloat32 && last.op == cnclMax);
    Require(std::memcmp(snapshot, data, sizeof(data)) == 0);
  };
  check(101191680, &a, ReturnStatus::kSuccess);
  check(71763712, &b, ReturnStatus::kSuccess);
  check(0, nullptr, ReturnStatus::kSuccess);
  if constexpr (sizeof(size_t) > 4) {
    check(size_t(std::numeric_limits<uint32_t>::max()) + 9, &a,
          ReturnStatus::kSuccess);
  }
  b.valid = false;
  check(1, &b, ReturnStatus::kSystemError);
  result = CNCL_RET_ERR_UNSUPPORTED;
  check(0, &a, ReturnStatus::kNotSupported);
  result = CNCL_RET_SUCCESS;
  check(1, &a, ReturnStatus::kSuccess);

  int before = calls;
  Require(ReduceScatter::Call(nullptr, data, 0, DataType::kFloat32,
                              ReductionOpType::kSum, &comm, &a) ==
          ReturnStatus::kInvalidArgument);
  Require(ReduceScatter::Call(data, nullptr, 0, DataType::kFloat32,
                              ReductionOpType::kSum, &comm, &a) ==
          ReturnStatus::kInvalidArgument);
  Require(ReduceScatter::Call(data, data, 1, DataType::kFloat32,
                              ReductionOpType::kAvg, &comm, &a) ==
          ReturnStatus::kNotSupported);
  Require(calls == before && std::memcmp(snapshot, data, sizeof(data)) == 0);
}
}  // namespace

int main() {
  Group ranks{};
  for (size_t i = 0; i < kWorld; ++i) ranks[i].id = i;
  for (size_t n : {0, 1, 31, 32, 33, 4097}) Interleave(ranks, n);
  CheckBoundary(ranks.back());
  std::cout << "PASS 8 ranks, 6 paired batches, " << calls
            << " native submissions, 3 preflight rejections\n";
}
