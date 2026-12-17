#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_REDUCE_TYPES_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_REDUCE_TYPES_H_

#include <type_traits>

#include "caster.h"
#include "data_type_impl.h"
#include "dispatcher.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <Device::Type kDev>
ReturnStatus ScaleHostBuffer(void *buffer, size_t count, DataType data_type,
                             float scale) {
  DispatchFunc<kDev, AllTypes>(data_type, [&](auto dtype) {
    using T = typename decltype(dtype)::type;

    T *typed_buffer = static_cast<T *>(buffer);
    for (size_t i = 0; i < count; ++i) {
      if constexpr (std::is_integral_v<T>) {
        typed_buffer[i] =
            CastTo<kDev, T>(CastTo<kDev, double>(typed_buffer[i]) * scale);
      } else if constexpr (SupportsOpValue<T, decltype(scale), MulAssignOp>) {
        typed_buffer[i] *= scale;
      } else {
        const float value = ToFloat<kDev>(typed_buffer[i]) * scale;
        typed_buffer[i] = CastTo<kDev, T>(value);
      }
    }
  });

  return ReturnStatus::kSuccess;
}

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_REDUCE_TYPES_H_
