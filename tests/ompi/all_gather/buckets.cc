// c++ -std=c++17 -Isrc -Iinclude -Itests/ompi/all_gather
//     tests/ompi/all_gather/buckets.cc -o buckets && ./buckets
// Exercise mixed sequential buckets and overlapping staging lifetimes.
// The nested call models re-entry with a different communicator. It does
// not require or assume that a real MPI library supports recursive calls.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "devices/cpu/device_.h"
#include "return_status_impl.h"
#include "runtime.h"

#ifdef NDEBUG
#error "This test requires assertions"
#endif

namespace {

using Bytes = std::vector<unsigned char>;

struct Request {
  void *stream;
  unsigned char *input;
  unsigned char *output;
  const Bytes &gold;
  size_t bytes;
  int rank;
  int handle;
  int type;
  int units;
  int stage = 0;
};

Request *active;
int streams[2];
int calls;

}  // namespace

namespace infini::ccl {

template <>
struct Runtime<Device::Type::kCpu> {
  using Stream = void *;
  static constexpr int MemcpyDeviceToHost = 2;
  static constexpr int MemcpyHostToDevice = 4;
  static ReturnStatus Check(ReturnStatus value) { return value; }

  static ReturnStatus StreamSynchronize(Stream stream) {
    auto &r = *active;
    assert(stream == r.stream && r.stage == 0);
    ++r.stage;
    std::memcpy(r.input, r.gold.data() + r.rank * r.bytes, r.bytes);
    return ReturnStatus::kSuccess;
  }

  static ReturnStatus Memcpy(void *dst, const void *src, size_t n, int kind) {
    auto &r = *active;
    assert(r.stage + 1 == kind);
    if (kind == MemcpyDeviceToHost) {
      assert(src == r.input && n == r.bytes);
    } else {
      assert(kind == MemcpyHostToDevice && dst == r.output &&
             n == r.gold.size());
    }
    ++r.stage;
    std::memcpy(dst, src, n);
    return ReturnStatus::kSuccess;
  }
};

}  // namespace infini::ccl

#include "backends/mpi/ompi/impl/all_gather.h"

namespace {

using namespace infini::ccl;

struct Bucket {
  DataType dtype;
  int type;
  int width;
  int count;
};

void Run(Communicator &comm, Bucket b, int rank, int world, int handle,
         bool alias) {
  comm.set_world_info(rank, world);
  auto inst = std::make_unique<OmpiInstance>();
  inst->handle = handle;
  comm.set_inter_comm(std::move(inst));

  const int id = calls++;
  const size_t n = b.width * b.count;
  Bytes gold(world * n);
  // Include both signed zeros, infinities, NaNs and subnormals in BF16.
  constexpr uint16_t bits[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 1};
  for (size_t i = 0; i < gold.size(); ++i) {
    gold[i] = (id * 41 + i * 13 + i / n) & 255;
  }
  if (b.dtype == DataType::kBFloat16 && n > sizeof(bits)) {
    std::memcpy(gold.data() + rank * n, bits, sizeof(bits));
  }
  Bytes src(n + 16, 0xa5), dst(gold.size() + 16, 0x5a);
  Bytes want_src = src, want_dst = dst;
  const int offset = 1 + id % 7;
  auto *output = dst.data() + offset;
  auto *input = alias ? output + rank * n : src.data() + offset + 1;
  if (!alias) {
    std::memcpy(want_src.data() + offset + 1, gold.data() + rank * n, n);
  }
  std::memcpy(want_dst.data() + offset, gold.data(), gold.size());

  auto *stream = active ? &streams[active->stream == &streams[0]]
                        : &streams[handle % 2];
  Request request{stream, input, output, gold, n, rank, handle,
                  b.type, b.type == MPI_BYTE ? b.width * b.count : b.count};
  Request *parent = active;
  active = &request;
  auto status = AllGather::Call(input, output, static_cast<size_t>(b.count),
                                b.dtype, &comm, request.stream);
  active = parent;
  assert(status == ReturnStatus::kSuccess && request.stage == 4);
  assert(src == want_src && dst == want_dst);
}

}  // namespace

int MPI_Allgather(const void *send, int count, MPI_Datatype type, void *recv,
                  int recv_count, MPI_Datatype recv_type, MPI_Comm handle) {
  using namespace infini::ccl;
  auto &r = *active;
  assert(r.stage == 2 && handle == r.handle);
  assert(type == r.type && type == recv_type);
  assert(count == r.units && recv_count == count);
  ++r.stage;
  std::memcpy(recv, r.gold.data(), r.gold.size());
  if (handle != 2) {
    // Both staging buffers are live. An inner resize or reuse must not
    // invalidate the outer send or the already gathered peer slices.
    Communicator nested(Device::Type::kCpu, 0);
    Run(nested, {DataType::kFloat32, MPI_FLOAT, 4, 1025}, 1, 3, 2, true);
  }
  assert(std::memcmp(send, r.gold.data() + r.rank * r.bytes, r.bytes) == 0);
  std::memcpy(static_cast<unsigned char *>(recv) + r.rank * r.bytes, send,
              r.bytes);
  return MPI_SUCCESS;
}

int main() {
  using namespace infini::ccl;
  constexpr Bucket buckets[] = {
      {DataType::kBFloat16, MPI_BYTE, 2, 96},
      {DataType::kInt16, MPI_INT16_T, 2, 96},
      {DataType::kFloat32, MPI_FLOAT, 4, 96},
      {DataType::kBFloat16, MPI_BYTE, 2, 97},
      {DataType::kFloat16, MPI_BYTE, 2, 769},
      {DataType::kFloat32, MPI_FLOAT, 4, 1025},
      {DataType::kUInt8, MPI_UINT8_T, 1, 1},
      {DataType::kBFloat16, MPI_BYTE, 2, 96}};
  Communicator comm(Device::Type::kCpu, 0);
  for (int world : {8, 2, 3, 8}) {
    for (int rank = 0; rank < world; ++rank) {
      for (bool alias : {false, true}) {
        for (Bucket b : buckets) {
          Run(comm, b, rank, world, 3 + (calls / 2) % 2, alias);
        }
      }
    }
  }
  std::printf("PASS mixed buckets, rebind and nested staging: %d calls\n",
              calls);
}
