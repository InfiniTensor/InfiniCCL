// Stand-in for the blocking MPI boundary of this CPU-only regression.
// Add this directory to the include path only for the replay translation unit.
#pragma once

#include <cstdint>

using MPI_Comm = int;
enum { MPI_SUCCESS, MPI_COMM_NULL, MPI_COMM_WORLD };
enum MPI_Datatype {
  MPI_INT8_T, MPI_INT16_T, MPI_INT32_T, MPI_INT64_T,
  MPI_UINT8_T, MPI_UINT16_T, MPI_UINT32_T, MPI_UINT64_T,
  MPI_FLOAT, MPI_DOUBLE, MPI_BYTE
};
enum MPI_Op { MPI_SUM, MPI_PROD, MPI_MIN, MPI_MAX };

inline int MPI_Comm_free(MPI_Comm *) { return MPI_SUCCESS; }
int MPI_Reduce_scatter_block(const void *, void *, int, MPI_Datatype, MPI_Op,
                             MPI_Comm);
