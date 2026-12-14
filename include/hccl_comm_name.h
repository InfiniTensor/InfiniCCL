#ifndef INFINI_CCL_HCCL_COMM_NAME_H_
#define INFINI_CCL_HCCL_COMM_NAME_H_

#include <cstdint>

#include "comm.h"

#ifdef __cplusplus
extern "C" {
#endif

// Copies the name of the intra-node HCCL communicator as a NUL-terminated
// string. Other communication backends return infinicclNotSupported.
infinicclResult_t infinicclGetHcclCommName(infinicclComm_t comm, char* name,
                                        size_t capacity);

// Counts and offsets are host arrays with one element per rank. Offsets and
// counts are expressed in elements of dtype, not bytes.
infinicclResult_t infinicclHcclAllToAllV(
    const void* input, const uint64_t* send_counts,
    const uint64_t* send_offsets, void* output, const uint64_t* recv_counts,
    const uint64_t* recv_offsets, infinicclDataType_t dtype,
    infinicclComm_t comm, void* stream);

#ifdef __cplusplus
}
#endif

#endif
