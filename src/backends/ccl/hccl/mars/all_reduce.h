#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_MARS_ALL_REDUCE_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_MARS_ALL_REDUCE_H_

#include <hccl.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace infini::ccl::hccl::mars {

// HPCC 3.9 on X203 can leave part of an in-place BF16 sum unreduced
// above 128 KiB with HCCL_FC_MAX_BLOCKS=36. Keep the adjacent size
// range in two independent collectives on the caller's stream. HCCL
// configuration must be fixed on all ranks before communicator creation.
inline hcclResult_t AllReduce(const void* src, void* dst, size_t count,
                              hcclDataType_t dtype, hcclRedOp_t op,
                              hcclComm_t comm, hcStream_t stream) {
  constexpr size_t kChunk = 65536;
  if (dtype == hcclBfloat16 && op == hcclSum && count > kChunk &&
      count <= 2 * kChunk) {
    static const bool split = [] {
      const char* blocks = std::getenv("HCCL_FC_MAX_BLOCKS");
      return blocks && std::strcmp(blocks, "36") == 0;
    }();
    if (split) {
      auto rc = hcclAllReduce(src, dst, kChunk, dtype, op, comm, stream);
      if (rc != hcclSuccess) return rc;
      src = static_cast<const char*>(src) + 2 * kChunk;
      dst = static_cast<char*>(dst) + 2 * kChunk;
      count -= kChunk;
    }
  }
  return hcclAllReduce(src, dst, count, dtype, op, comm, stream);
}

}  // namespace infini::ccl::hccl::mars

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_MARS_ALL_REDUCE_H_
