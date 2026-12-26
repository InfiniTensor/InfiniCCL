// Standalone CPU regression. Build from the repository root with:
// c++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -Isrc -Iinclude
//     -Itests/cncl/reduce_scatter tests/cncl/reduce_scatter/queue_order.cc
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include "backends/ccl/cncl/cambricon/api.h"
#include "backends/ccl/cncl/impl/reduce_scatter.h"
#include "backends/ccl/cncl/type_map.h"

// Each event covers exactly the submitted prefix, including any earlier waits.
// Poll one command at a time so that missing dependencies are reproducible.
struct Queue {
  using Command = std::function<bool()>;

  Command Record() {
    return [this, prefix = commands.size()] { return done >= prefix; };
  }

  bool Poll() {
    if (done == commands.size() || !commands[done]()) return false;
    ++done;
    return true;
  }

  std::vector<Command> commands;

  size_t done = 0;
};

namespace {

using namespace infini::ccl;
using Api = CclApi<BackendType::kCncl, Device::Type::kCambricon>;
using Bytes = std::vector<unsigned char>;
constexpr size_t kWorld = 8;
constexpr size_t kWidth = 11;
constexpr size_t kShard = kWidth * sizeof(float);
constexpr size_t kFull = kWorld * kShard;
static_assert(sizeof(float) == 4);

void Check(bool ok, int line) {
  if (!ok) {
    std::cerr << "Queue order check failed at line " << line << '\n';
    std::abort();
  }
}
#define Require(condition) Check((condition), __LINE__)

struct Batch {
  std::array<const void*, kWorld> inputs{};
  std::array<void*, kWorld> outputs{};
  std::array<Queue*, kWorld> queues{};
  size_t arrivals = 0;
  bool complete = false;

  // The last arrival reads the entire group before any consumer can proceed.
  bool Arrive() {
    if (++arrivals != kWorld) return true;
    for (size_t r = 0; r < kWorld; ++r) {
      for (size_t i = 0; i < kWidth; ++i) {
        float sum = -0.0f;
        for (auto* src : inputs) {
          float value;
          std::memcpy(&value, static_cast<const unsigned char*>(src) +
                                  r * kShard + i * sizeof(float),
                      sizeof(value));
          sum += value;
        }
        std::memcpy(static_cast<unsigned char*>(outputs[r]) + i * sizeof(float),
                    &sum, sizeof(sum));
      }
    }
    complete = true;
    return true;
  }
};

}  // namespace

struct Rank {
  size_t id;
  Batch* batch;
};

cnclResult_t cnclReduceScatter(const void* input, void* output, size_t count,
                               cnclDataType_t type, cnclReduceOp_t op,
                               Rank* rank, Queue* queue) {
  Require(count == kWidth && type == cnclFloat32 && op == cnclSum);
  Require(rank && rank->id < kWorld && queue);
  auto* batch = rank->batch;
  const size_t r = rank->id;
  Require(!batch->queues[r]);
  batch->queues[r] = queue;
  batch->inputs[r] = input;
  batch->outputs[r] = output;
  queue->commands.push_back([batch] { return batch->Arrive(); });
  queue->commands.push_back([batch] { return batch->complete; });
  return CNCL_RET_SUCCESS;
}

namespace {

// Model two BF16 parameters, of widths 4 and 7, with a padded final row.
float Gradient(size_t src, size_t dst, size_t column, size_t epoch) {
  if (dst + 1 == kWorld && column >= 9) return 0.0f;
  constexpr uint16_t edges[] = {0x8000, 0x0001, 0x7f80, 0xff80, 0x7fc1};
  uint32_t bits = 0;
  if (column < 5) {
    bits = src == 0 ? edges[column] : 0x8000;
  } else if (src < 2) {
    bits = src == 0 ? 0x7180 : 0xf180;
  } else {
    bits = 0x3f80 + (src * 113 + dst * 13 + column + epoch) % 127;
  }
  bits <<= 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct Buffers {
  Bytes packed;
  Bytes result;
  Bytes observed;
  Bytes expected_input;
  Bytes expected_output;
};

enum class Order { kFifo, kEvents, kNoProducer, kNoConsumer };

struct Group {
  std::array<Rank, kWorld> ranks{};
  std::array<std::array<Queue, 3>, kWorld> streams;
  std::array<std::unique_ptr<Communicator>, kWorld> comms;

  Group() {
    for (size_t r = 0; r < kWorld; ++r) {
      ranks[r].id = r;
      auto comm = std::make_unique<Communicator>(Device::Type::kCambricon, 0);
      comm->set_world_info(r, kWorld);
      auto instance = std::make_unique<CclCommInstance<Api>>();
      instance->handle = &ranks[r];
      comm->set_intra_comm(std::move(instance));
      comms[r] = std::move(comm);
    }
  }

  void Run(size_t epoch, Order order, bool alias) {
    Batch batch;
    std::array<Buffers, kWorld> storage;
    const size_t offset = 8 + epoch % 4;
    const bool fifo = order == Order::kFifo;
    const size_t lane = epoch % 3;
    for (size_t j = 0; j < kWorld; ++j) {
      const size_t r = (j * 3 + epoch) % kWorld;
      ranks[r].batch = &batch;
      auto& pack = streams[r][lane];
      auto& rs = streams[r][fifo ? lane : (lane + 1) % 3];
      auto& consumer = streams[r][fifo ? lane : (lane + 2) % 3];
      auto& b = storage[r];
      b.packed.assign(offset + kFull + 8, 0xa5);
      b.result.assign(offset + kShard + 8, 0x5a);
      b.observed = b.result;
      b.expected_input = b.packed;
      b.expected_output = b.result;
      auto* input = b.packed.data() + offset;
      auto* output = b.result.data() + offset;
      for (size_t i = 0; i < kFull / sizeof(float); ++i) {
        float x = Gradient(r, i / kWidth, i % kWidth, epoch);
        std::memcpy(b.expected_input.data() + offset + i * 4, &x, 4);
      }
      for (size_t i = 0; i < kWidth; ++i) {
        float sum = -0.0f;
        for (size_t s = 0; s < kWorld; ++s) sum += Gradient(s, r, i, epoch);
        std::memcpy(b.expected_output.data() + offset + i * 4, &sum, 4);
      }
      for (size_t start : {0u, 4u}) {
        pack.commands.push_back([=] {
          for (size_t d = 0; d < kWorld; ++d) {
            for (size_t i = start; i < (start ? kWidth : 4); ++i) {
              float x = Gradient(r, d, i, epoch);
              std::memcpy(input + d * kShard + i * 4, &x, 4);
            }
          }
          return true;
        });
      }
      if (!fifo && order != Order::kNoProducer) {
        rs.commands.push_back(pack.Record());
      }
      Require(ReduceScatter::Call(input, output, kWidth, DataType::kFloat32,
                                  ReductionOpType::kSum, comms[r].get(), &rs) ==
              ReturnStatus::kSuccess);
      Require(batch.queues[r] == &rs && batch.inputs[r] == input &&
              batch.outputs[r] == output && batch.arrivals == 0);
      // Local aliases are staged outside CCL. Publish only after copy-back.
      if (alias) {
        rs.commands.push_back([=] {
          std::memcpy(input + r * kShard, output, kShard);
          return true;
        });
        std::memcpy(b.expected_input.data() + offset + r * kShard,
                    b.expected_output.data() + offset, kShard);
      }
      if (!fifo && order != Order::kNoConsumer) {
        consumer.commands.push_back(rs.Record());
      }
      consumer.commands.push_back([=, &b] {
        std::memcpy(b.observed.data() + offset,
                    alias ? input + r * kShard : output, kShard);
        return true;
      });
      // A later producer-stream join must not extend the first event prefix.
      if (!fifo) pack.commands.push_back(consumer.Record());
    }

    // Try consumers first, then all reductions, then producers. Without the
    // producer edge, the reduction sees poison even with a valid consumer edge.
    for (;;) {
      bool progress = false;
      for (size_t i : {2u, 1u, 0u}) {
        for (auto& row : streams) progress |= row[(lane + i) % 3].Poll();
      }
      if (!progress) break;
    }
    Require(batch.complete && batch.arrivals == kWorld);
    for (auto& row : streams) {
      for (auto& queue : row) {
        Require(queue.done == queue.commands.size());
        queue = {};
      }
    }
    for (const auto& b : storage) {
      if (order == Order::kNoProducer) {
        Require(b.result != b.expected_output);
      } else {
        Require(b.result == b.expected_output && b.packed == b.expected_input);
      }
      Require((b.observed == b.expected_output) ==
              (fifo || order == Order::kEvents));
    }
  }
};

}  // namespace

int main() {
  Group group;
  for (size_t epoch = 0; epoch < 12; ++epoch) {
    for (bool alias : {false, true}) {
      for (auto order : {Order::kFifo, Order::kEvents, Order::kNoProducer,
                         Order::kNoConsumer}) {
        group.Run(epoch, order, alias);
      }
    }
  }
  std::cout << "PASS: 48 ordered groups, 24 missing producer waits, "
               "24 missing consumer waits, 768 submissions.\n";
}
