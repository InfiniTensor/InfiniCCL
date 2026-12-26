#pragma once

#include "cnrt.h"

// Test tokens only. Use distinct values to catch missing enum conversions.
using cnclComm_t = struct Rank*;
// The rank coordinator compares copied IDs byte for byte. An empty class
// has no members to preserve its object representation when copied.
struct cnclCliqueId {
  unsigned char bytes[16];
};
enum cnclDataType_t {
  cnclInvalid = 50, cnclInt8, cnclInt16, cnclInt32, cnclInt64, cnclUint8,
  cnclUint16, cnclUint32, cnclUint64, cnclFloat32, cnclFloat16, cnclBfloat16
};
enum cnclReduceOp_t { cnclSum = 70, cnclProd, cnclMax, cnclMin };
enum cnclResult_t { CNCL_RET_SUCCESS, CNCL_RET_ERR_UNSUPPORTED, kQueueError };

cnclResult_t cnclReduceScatter(const void*, void*, std::size_t, cnclDataType_t,
                               cnclReduceOp_t, cnclComm_t, cnrtQueue_t);
inline const char* cnclGetErrorStr(cnclResult_t) { return "injected queue error"; }
inline thread_local int cncl_free_calls = 0;
inline thread_local cnclResult_t cncl_free_result = CNCL_RET_SUCCESS;
inline cnclResult_t cnclFreeComm(cnclComm_t) {
  ++cncl_free_calls;
  return cncl_free_result;
}

// Unused functions referenced in the vendor adapter.
cnclResult_t cnclGetCliqueId(cnclCliqueId*);
cnclResult_t cnclInitComms(cnclComm_t*, int, const int*, const int*, int,
                           cnclCliqueId*);
cnclResult_t cnclGroupStart();
cnclResult_t cnclGroupEnd();
cnclResult_t cnclSend(void*, std::size_t, cnclDataType_t, int, cnclComm_t,
                      cnrtQueue_t);
cnclResult_t cnclRecv(void*, std::size_t, cnclDataType_t, int, cnclComm_t,
                      cnrtQueue_t);
