#ifndef INFINI_CCL_BASE_GROUP_END_H_
#define INFINI_CCL_BASE_GROUP_END_H_

#include "operation.h"
#include "return_status_impl.h"

namespace infini::ccl {

template <BackendType backend_type, Device::Type device_type>
struct GroupEndImpl;

class GroupEnd : public Operation<GroupEnd> {
 public:
  template <BackendType backend_type, Device::Type device_type>
  static ReturnStatus Execute() {
    return GroupEndImpl<backend_type, device_type>::Apply();
  }
};

}  // namespace infini::ccl

#endif  // INFINI_CCL_BASE_GROUP_END_H_
