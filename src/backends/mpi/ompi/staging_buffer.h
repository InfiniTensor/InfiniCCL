#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_STAGING_BUFFER_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_STAGING_BUFFER_H_

#include <cstddef>
#include <cstdlib>

namespace infini::ccl {

// Blocking collectives can keep small shards local to the call. Each buffer
// has its own lifetime, including on concurrent streams and early returns.
class OmpiStagingBuffer {
 public:
  static constexpr std::size_t kInlineBytes = 1536;

  explicit OmpiStagingBuffer(std::size_t bytes, bool allow_inline = true)
      : data_(allow_inline && bytes > 0 && bytes <= kInlineBytes
                  ? storage_
                  : std::malloc(bytes)) {}

  ~OmpiStagingBuffer() {
    if (data_ != storage_) {
      std::free(data_);
    }
  }

  OmpiStagingBuffer(const OmpiStagingBuffer&) = delete;

  OmpiStagingBuffer& operator=(const OmpiStagingBuffer&) = delete;

  void* data() const { return data_; }

 private:
  alignas(std::max_align_t) unsigned char storage_[kInlineBytes];

  void* data_;
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_STAGING_BUFFER_H_
