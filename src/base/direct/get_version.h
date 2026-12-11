#ifndef INFINI_CCL_BASE_DIRECT_GET_VERSION_H_
#define INFINI_CCL_BASE_DIRECT_GET_VERSION_H_

#include "operation.h"
#include "return_status_impl.h"
#include "version.h"

namespace infini::ccl {

class GetVersion : public DirectOperation<GetVersion> {
 public:
  static ReturnStatus Execute(int *version) {
    if (version == nullptr) {
      return ReturnStatus::kInvalidArgument;
    }
    *version = INFINICCL_VERSION_CODE;
    return ReturnStatus::kSuccess;
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_DIRECT_GET_VERSION_H_
