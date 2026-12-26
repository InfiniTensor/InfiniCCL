// From the repository root, build without an MPI installation:
// c++ -std=c++17 -Isrc -Iinclude -Itests/ompi/all_gather
//     tests/ompi/all_gather/producer.cc -o producer && ./producer
#include <algorithm>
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

struct Producer {
  unsigned char *input;
  const Bytes *payload;
};

Producer *expected;
int stage;
int fail_at;
int rank_id;
int ranks;
size_t bytes;
Bytes reference;
}  // namespace

namespace infini::ccl {
// Hold the write until the exact producer stream is synchronized.
template <>
struct Runtime<Device::Type::kCpu> {
  using Stream = void *;
  static constexpr int MemcpyDeviceToHost = 2;
  static constexpr int MemcpyHostToDevice = 4;

  static ReturnStatus Check(ReturnStatus status) { return status; }

  static ReturnStatus StreamSynchronize(Stream stream) {
    assert(stream == expected && stage == 0);
    if (++stage == fail_at) return ReturnStatus::kSystemError;
    std::memcpy(expected->input, expected->payload->data(), bytes);
    return ReturnStatus::kSuccess;
  }

  static ReturnStatus Memcpy(void *dst, const void *src, size_t n, int kind) {
    assert(stage + 1 == kind);
    assert(n == (kind == MemcpyDeviceToHost ? bytes : ranks * bytes));
    if (++stage == fail_at) return ReturnStatus::kSystemError;
    std::memcpy(dst, src, n);
    return ReturnStatus::kSuccess;
  }
};
}  // namespace infini::ccl

#include "backends/mpi/ompi/impl/all_gather.h"

int MPI_Allgather(const void *send, int count, MPI_Datatype type, void *recv,
                  int recv_count, MPI_Datatype recv_type, MPI_Comm handle) {
  assert(handle == MPI_COMM_WORLD && stage == 2);
  ++stage;
  assert(type == MPI_BYTE && recv_type == MPI_BYTE);
  assert(count == recv_count && static_cast<size_t>(count) == bytes);
  assert(std::memcmp(send, reference.data() + rank_id * bytes, bytes) == 0);
  for (int r = 0; r < ranks; ++r) {
    std::memcpy(static_cast<unsigned char *>(recv) + r * bytes,
                r == rank_id ? send : reference.data() + r * bytes, bytes);
  }
  return MPI_SUCCESS;
}

int main() {
  using namespace infini::ccl;
  Communicator comm(Device::Type::kCpu, 0);
  auto inst = std::make_unique<OmpiInstance>();
  inst->handle = MPI_COMM_WORLD;
  comm.set_inter_comm(std::move(inst));
  Producer streams[2]{};
  int cases = 0;
  constexpr uint16_t patterns[] = {0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc1,
                                   0x7f81, 0x0001, 0x807f, 0x7f7f, 0xffff};
  for (int world : {2, 3, 8}) {
    ranks = world;
    for (int rank = 0; rank < world; ++rank) {
      rank_id = rank;
      comm.set_world_info(rank, world);
      for (size_t n : {1, 16, 33, 96, 97, 512, 768, 769, 4097, 65536}) {
        bytes = n * 2;
        reference.resize(world * bytes);
        for (size_t i = 0; i < n * world; ++i) {
          uint16_t word = n == 65536 ? static_cast<uint16_t>(i + i / n)
                                      : patterns[(i + i / n) % 10] ^ (i / n);
          std::memcpy(reference.data() + 2 * i, &word, 2);
        }
        Bytes payload(reference.begin() + rank * bytes,
                      reference.begin() + (rank + 1) * bytes);
        for (bool alias : {false, true}) {
          for (int fault : {0, 1, 2, 4}) {
            Bytes src(bytes + 32, 0x55), dst(reference.size() + 32, 0xa5);
            size_t offset = 1 + cases % 7;
            auto *output = dst.data() + offset;
            auto *input = alias ? output + rank * bytes : src.data() + offset + 2;
            expected = &streams[(cases + cases / 4) % 2];
            ++cases;
            *expected = {input, &payload};
            stage = 0;
            fail_at = fault;
            auto status = AllGather::Call(input, output, n, DataType::kBFloat16,
                                          &comm, expected);
            assert(stage == (fault ? fault : 4));
            assert(status == (fault ? ReturnStatus::kSystemError
                                    : ReturnStatus::kSuccess));
            Bytes want_src(src.size(), 0x55), want_dst(dst.size(), 0xa5);
            if (fault != 1) {
              auto *p = alias ? want_dst.data() + offset + rank * bytes
                              : want_src.data() + offset + 2;
              std::memcpy(p, payload.data(), bytes);
            }
            if (!fault) {
              std::memcpy(want_dst.data() + offset, reference.data(),
                          reference.size());
            }
            assert(src == want_src && dst == want_dst);
          }
        }
      }
    }
  }
  std::printf("PASS BF16 producer, rank order, rebind, alias and faults: %d\n",
              cases);
}
