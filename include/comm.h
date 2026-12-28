#ifndef INFINI_CCL_COMM_H_
#define INFINI_CCL_COMM_H_

#include <cstddef>

#include "data_type.h"
#include "return_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define INFINICCL_UNIQUE_ID_BYTES 4108

typedef void *infinicclComm_t;

typedef struct {
  char internal[INFINICCL_UNIQUE_ID_BYTES];
} infinicclUniqueId;

// Initialization
infinicclResult_t infinicclInit(int *argc, char ***argv);
infinicclResult_t infinicclFinalize(void);

// Rank/Size Query
infinicclResult_t infinicclGetRank(int *rank);
infinicclResult_t infinicclGetSize(int *size);

// Capability query, answerable BEFORE any communicator exists: nonzero
// in `requires_full_visibility` when a backend compiled into this library
// requires every rank to see all peer devices for point-to-point
// communication (ranks cannot narrow their visible-device set via vendor
// visibility env vars).
infinicclResult_t infinicclRequiresFullPeerDeviceVisibility(
    int *requires_full_visibility);

// Communicator Management
infinicclResult_t infinicclGetUniqueId(infinicclUniqueId *id);
infinicclResult_t infinicclCommInitAll(infinicclComm_t *comm, int ndev,
                                       const int *devlist);
infinicclResult_t infinicclCommInitRank(infinicclComm_t *comm, int nranks,
                                        infinicclUniqueId id, int rank);
// Explicitly specify how many of the global ranks belong to this process.
// Use a fresh shared ID and call once per local device, concurrently for
// multiple local ranks. All callers in this process must agree on the count
// (1 through nranks). A worker owning a single rank passes 1. Backends that
// initialize ranks independently validate the count but need no rendezvous.
// The original entry point retains its implicit local grouping.
infinicclResult_t infinicclCommInitRankWithProcessSize(
    infinicclComm_t *comm, int nranks, infinicclUniqueId id, int rank,
    int process_size);
// Once CCL backend teardown starts, it consumes the communicator even on
// error. Do not reuse the handle or retry the backend release.
infinicclResult_t infinicclCommDestroy(infinicclComm_t comm);

// --- Reduction Operations ---
typedef enum {
  infinicclSum = 0,
  infinicclProd = 1,
  infinicclMax = 2,
  infinicclMin = 3,
  infinicclAvg = 4,
  infinicclNumOps
} infinicclRedOp_t;

// Group Semantics
infinicclResult_t infinicclGroupStart(void);
infinicclResult_t infinicclGroupEnd(void);

// Collective Communication Functions
infinicclResult_t infinicclAllReduce(const void *sendbuff, void *recvbuff,
                                     size_t count, infinicclDataType_t datatype,
                                     infinicclRedOp_t op, infinicclComm_t comm,
                                     void *stream);

infinicclResult_t infinicclBroadcast(const void *sendbuff, void *recvbuff,
                                     size_t count, infinicclDataType_t datatype,
                                     int root, infinicclComm_t comm,
                                     void *stream);

infinicclResult_t infinicclBcast(void *buff, size_t count,
                                 infinicclDataType_t datatype, int root,
                                 infinicclComm_t comm, void *stream);

infinicclResult_t infinicclReduce(const void *sendbuff, void *recvbuff,
                                  size_t count, infinicclDataType_t datatype,
                                  infinicclRedOp_t op, int root,
                                  infinicclComm_t comm, void *stream);

infinicclResult_t infinicclAllGather(const void *sendbuff, void *recvbuff,
                                     size_t count, infinicclDataType_t datatype,
                                     infinicclComm_t comm, void *stream);

infinicclResult_t infinicclGather(const void *sendbuff, void *recvbuff,
                                  size_t count, infinicclDataType_t datatype,
                                  int root, infinicclComm_t comm, void *stream);

infinicclResult_t infinicclScatter(const void *sendbuff, void *recvbuff,
                                   size_t count, infinicclDataType_t datatype,
                                   int root, infinicclComm_t comm,
                                   void *stream);

infinicclResult_t infinicclReduceScatter(const void *sendbuff, void *recvbuff,
                                         size_t recvcount,
                                         infinicclDataType_t datatype,
                                         infinicclRedOp_t op,
                                         infinicclComm_t comm, void *stream);

infinicclResult_t infinicclAllToAll(const void *sendbuff, void *recvbuff,
                                    size_t count, infinicclDataType_t datatype,
                                    infinicclComm_t comm, void *stream);

infinicclResult_t infinicclSend(const void *sendbuff, size_t count,
                                infinicclDataType_t datatype, int peer,
                                infinicclComm_t comm, void *stream);

infinicclResult_t infinicclRecv(void *recvbuff, size_t count,
                                infinicclDataType_t datatype, int peer,
                                infinicclComm_t comm, void *stream);

#ifdef __cplusplus
}
#endif

#endif  // INFINI_CCL_COMM_H_
