#ifndef INFINI_CCL_BASE_GROUP_START_H_
#define INFINI_CCL_BASE_GROUP_START_H_

#include "operation.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <BackendType backend_type, Device::Type device_type>
struct GroupStartImpl;

class GroupStart : public Operation<GroupStart> {
 public:
  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Execute() {
    return GroupStartImpl<backend_type, device_type>::Apply();
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_GROUP_START_H_
