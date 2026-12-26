// Standalone CPU regression. Run under a deadline to catch rendezvous hangs.
// c++ -std=c++17 -O2 -pthread -Isrc -Iinclude -Itests/cncl/reduce_scatter
//     tests/cncl/comm_init_rank/process_size.cc -o process_size
// timeout 10 ./process_size
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "backends/ccl/cncl/cambricon/api.h"
#include "backends/ccl/cncl/impl/comm_destroy.h"
#include "backends/ccl/cncl/impl/comm_init_rank.h"

// An independent backend rejects the request before consuming any slot.
namespace infini::ccl {

template <>
struct CommDestroyImpl<BackendType::kGloo, Device::Type::kCpu> {
  static ReturnStatus Apply(void*) { return ReturnStatus::kNotSupported; }
};

}  // namespace infini::ccl

struct Rank {};

namespace {

using namespace infini::ccl;
using Api = CclApi<BackendType::kCncl, Device::Type::kCambricon>;
using Instance = CclCommInstance<Api>;
constexpr auto kOk = ReturnStatus::kSuccess;
constexpr auto kInvalid = ReturnStatus::kInvalidArgument;

thread_local int current_device;
Rank handles[4];
int calls = 0;
int world = 0;
std::vector<int> devices;
std::vector<int> ranks;
cnclResult_t result = CNCL_RET_SUCCESS;

void Check(bool ok, int line) {
  if (!ok) {
    std::fprintf(stderr, "CommInitRank check failed at line %d\n", line);
    std::abort();
  }
}
#define REQUIRE(expr) Check((expr), __LINE__)

void Verify(void* handle, int size, int rank, int dev) {
  auto* comm = static_cast<Communicator*>(handle);
  REQUIRE(comm && comm->size() == size && comm->rank() == rank);
  REQUIRE(comm->device_id() == dev);
  auto* intra = static_cast<Instance*>(comm->intra_comm());
  REQUIRE(intra && intra->handle == &handles[rank]);
  REQUIRE(CommDestroy::Call(handle) == kOk);
}

void CheckDestroy(cnclResult_t error, ReturnStatus expected) {
  // The second slot witnesses destruction of the owning communicator.
  struct Observer : BackendCommInstance {
    explicit Observer(int* count) : count(count) {}

    ~Observer() override { ++*count; }

    int* count;
  };

  int wrappers = 0;
  auto* comm = new Communicator(Device::Type::kCambricon, 0);
  auto instance = std::make_unique<Instance>();
  instance->handle = &handles[0];
  comm->set_intra_comm(std::move(instance));
  comm->set_inter_comm(std::make_unique<Observer>(&wrappers));

  cncl_free_calls = 0;
  cncl_free_result = error;
  auto rejected =
      CommDestroy::Execute<BackendType::kGloo, Device::Type::kCpu>(comm);
  REQUIRE(rejected == ReturnStatus::kNotSupported);
  REQUIRE(cncl_free_calls == 0 && wrappers == 0);

  REQUIRE(CommDestroy::Call(comm) == expected);
  REQUIRE(cncl_free_calls == 1 && wrappers == 1);
  // A standalone instance still owns its handle until destruction.
  {
    Instance fallback;
    fallback.handle = &handles[0];
  }
  REQUIRE(cncl_free_calls == 2);
  cncl_free_result = CNCL_RET_SUCCESS;
}

void Pair(int size, int high_rank, int low_rank, int low_device,
          ReturnStatus expected, bool implicit = false) {
  void* a = nullptr;
  void* b = nullptr;
  infinicclUniqueId id{};
  id.internal[0] = 73;
  auto run = [&](void** out, int rank, int dev) {
    current_device = dev;
    auto status = implicit ? CommInitRank::Call(out, size, id, rank)
                           : CommInitRank::Call(out, size, id, rank, 2);
    REQUIRE(status == expected);
  };
  int before = calls;
  std::thread worker(run, &a, high_rank, 2);
  run(&b, low_rank, low_device);
  worker.join();
  if (expected == kInvalid) {
    REQUIRE(calls == before);
  } else {
    REQUIRE(calls == before + 1 && world == size);
    REQUIRE(ranks == std::vector<int>({low_rank, high_rank}));
    REQUIRE(devices == std::vector<int>({low_device, 2}));
  }
  if (expected == kOk) {
    Verify(a, size, high_rank, 2);
    Verify(b, size, low_rank, low_device);
  } else {
    REQUIRE(!a && !b);
  }
}

}  // namespace

cnrtRet_t cnrtGetDevice(int* dev) {
  *dev = current_device;
  return cnrtSuccess;
}

const char* cnrtGetErrorStr(cnrtRet_t) { return "unexpected device error"; }

cnclResult_t cnclInitComms(cnclComm_t* out, int count, const int* devs,
                           const int* ids, int size, cnclCliqueId* id) {
  REQUIRE(id->bytes[0] == (count == 2 ? 73 : 0));
  ++calls;
  world = size;
  devices.assign(devs, devs + count);
  ranks.assign(ids, ids + count);
  if (result == CNCL_RET_SUCCESS) {
    for (int i = 0; i < count; ++i) out[i] = &handles[ids[i]];
  }
  return result;
}

int main() {
  infinicclUniqueId id{};
  void* c = nullptr;
  for (int n : {-1, 0, 3}) {
    REQUIRE(CommInitRank::Call(&c, 2, id, 1, n) == kInvalid);
  }
  REQUIRE(CommInitRank::Call(nullptr, 2, id, 1, 1) == kInvalid);
  REQUIRE(CommInitRank::Call(&c, 2, id, -1, 1) == kInvalid);
  REQUIRE(CommInitRank::Call(&c, 2, id, 2, 1) == kInvalid);
  REQUIRE(!c && calls == 0);

  current_device = 3;
  REQUIRE(CommInitRank::Call(&c, 2, id, 1, 1) == kOk);
  REQUIRE(calls == 1 && world == 2);
  REQUIRE(devices == std::vector<int>{3} && ranks == std::vector<int>{1});
  current_device = 0;
  REQUIRE(CommInitRank::Call(&c, 2, id, 0, 1) == kInvalid);
  REQUIRE(calls == 1);
  Verify(c, 2, 1, 3);

  Pair(2, 1, 0, 0, kOk, true);  // Implicit grouping still uses all ranks.
  Pair(4, 3, 1, 0, kOk);
  Pair(4, 3, 3, 0, kInvalid);
  Pair(4, 3, 1, 2, kInvalid);
  result = kQueueError;
  Pair(4, 3, 1, 0, ReturnStatus::kSystemError);
  result = CNCL_RET_ERR_UNSUPPORTED;
  Pair(4, 3, 1, 0, ReturnStatus::kNotSupported);

  // A failed attempt must not replace or mutate a pre-existing communicator.
  Communicator existing(Device::Type::kCambricon, 7);
  existing.set_world_info(2, 5);
  c = &existing;
  REQUIRE(CommInitRank::Call(&c, 2, id, 0, 1) == ReturnStatus::kNotSupported);
  REQUIRE(c == &existing && !existing.intra_comm() && existing.device_id() == 7);
  REQUIRE(existing.rank() == 2 && existing.size() == 5);
  result = CNCL_RET_SUCCESS;
  Pair(4, 3, 1, 0, kOk);
  REQUIRE(CommDestroy::Call(nullptr) == kInvalid);
  CheckDestroy(CNCL_RET_SUCCESS, kOk);
  CheckDestroy(kQueueError, ReturnStatus::kSystemError);
  CheckDestroy(CNCL_RET_ERR_UNSUPPORTED, ReturnStatus::kNotSupported);
  CheckDestroy(CNCL_RET_SUCCESS, kOk);
  std::puts("CommInitRank process size PASS");
}
