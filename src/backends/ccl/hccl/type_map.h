#ifndef INFINI_CCL_BACKENDS_CCL_HCCL_TYPE_MAP_H_
#define INFINI_CCL_BACKENDS_CCL_HCCL_TYPE_MAP_H_

#ifdef INFINICCL_MARS
#include "backends/ccl/hccl/mars/type_map.h"
#else
#include <hccl/hccl.h>

#include <cstddef>

#include "backends/ccl/common/api.h"
#include "backends/ccl/hccl/reduction_op.h"
#include "comm_impl.h"
#include "constexpr_map.h"
#include "data_type_impl.h"

namespace infini::ccl {

static constexpr ConstexprMap<DataType, HcclDataType, 12> kHcclDataTypeMap{{{
    {DataType::kInt8, HCCL_DATA_TYPE_INT8},
    {DataType::kInt16, HCCL_DATA_TYPE_INT16},
    {DataType::kInt32, HCCL_DATA_TYPE_INT32},
    {DataType::kInt64, HCCL_DATA_TYPE_INT64},
    {DataType::kUInt8, HCCL_DATA_TYPE_UINT8},
    {DataType::kUInt16, HCCL_DATA_TYPE_UINT16},
    {DataType::kUInt32, HCCL_DATA_TYPE_UINT32},
    {DataType::kUInt64, HCCL_DATA_TYPE_UINT64},
    {DataType::kFloat16, HCCL_DATA_TYPE_FP16},
    {DataType::kBFloat16, HCCL_DATA_TYPE_BFP16},
    {DataType::kFloat32, HCCL_DATA_TYPE_FP32},
    {DataType::kFloat64, HCCL_DATA_TYPE_FP64},
}}};

static constexpr ConstexprMap<HcclDataType, size_t, 12> kHcclDataTypeSizeMap{{{
    {HCCL_DATA_TYPE_INT8, 1},
    {HCCL_DATA_TYPE_INT16, 2},
    {HCCL_DATA_TYPE_INT32, 4},
    {HCCL_DATA_TYPE_INT64, 8},
    {HCCL_DATA_TYPE_UINT8, 1},
    {HCCL_DATA_TYPE_UINT16, 2},
    {HCCL_DATA_TYPE_UINT32, 4},
    {HCCL_DATA_TYPE_UINT64, 8},
    {HCCL_DATA_TYPE_FP16, 2},
    {HCCL_DATA_TYPE_BFP16, 2},
    {HCCL_DATA_TYPE_FP32, 4},
    {HCCL_DATA_TYPE_FP64, 8},
}}};

inline size_t HcclDataTypeSize(HcclDataType dtype) {
  return kHcclDataTypeSizeMap.at(dtype);
}

static constexpr ConstexprMap<ReductionOpType, HcclReductionOp, 5> kHcclOpMap{{{
    {ReductionOpType::kSum, {HCCL_REDUCE_SUM, false}},
    {ReductionOpType::kProd, {HCCL_REDUCE_PROD, false}},
    {ReductionOpType::kMax, {HCCL_REDUCE_MAX, false}},
    {ReductionOpType::kMin, {HCCL_REDUCE_MIN, false}},
    {ReductionOpType::kAvg, {HCCL_REDUCE_SUM, true}},
}}};

inline bool DataTypeToHcclType(DataType dtype, HcclDataType* hccl_dtype) {
  if (dtype < DataType::kInt8 || dtype >= DataType::kNumTypes) {
    return false;
  }
  *hccl_dtype = kHcclDataTypeMap.at(dtype);
  return true;
}

inline bool RedOpToHcclOp(ReductionOpType red_op, HcclReductionOp* hccl_op) {
  if (red_op < ReductionOpType::kSum || red_op >= ReductionOpType::kNumRedOps) {
    return false;
  }
  *hccl_op = kHcclOpMap.at(red_op);
  return true;
}

template <>
struct CclTypeMap<BackendType::kHccl, Device::Type::kAscend> {
  using Api = CclApi<BackendType::kHccl, Device::Type::kAscend>;

  static size_t DataTypeSize(HcclDataType dtype) {
    return HcclDataTypeSize(dtype);
  }

  static bool ToBackendDataType(DataType dtype,
                                typename Api::DataType* backend_dtype) {
    return DataTypeToHcclType(dtype, backend_dtype);
  }

  static bool ToBackendRedOp(ReductionOpType red_op,
                             typename Api::RedOp* backend_op) {
    return RedOpToHcclOp(red_op, backend_op);
  }
};

}  // namespace infini::ccl
#endif  // INFINICCL_MARS

#endif  // INFINI_CCL_BACKENDS_CCL_HCCL_TYPE_MAP_H_
