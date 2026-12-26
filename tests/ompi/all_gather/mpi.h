// Local stand-in for the MPI boundary of the AllGather test only.
#pragma once

using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;

enum {
  MPI_SUCCESS = 0,
  MPI_COMM_NULL = 0,
  MPI_COMM_WORLD = 1,
  MPI_INT8_T,
  MPI_INT16_T,
  MPI_INT32_T,
  MPI_INT64_T,
  MPI_UINT8_T,
  MPI_UINT16_T,
  MPI_UINT32_T,
  MPI_UINT64_T,
  MPI_FLOAT,
  MPI_DOUBLE,
  MPI_BYTE,
  MPI_SUM,
  MPI_PROD,
  MPI_MAX,
  MPI_MIN
};

inline int MPI_Comm_free(MPI_Comm *comm) {
  *comm = MPI_COMM_NULL;
  return MPI_SUCCESS;
}

int MPI_Allgather(const void *, int, MPI_Datatype, void *, int, MPI_Datatype,
                  MPI_Comm);
