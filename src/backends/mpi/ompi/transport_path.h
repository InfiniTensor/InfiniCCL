#ifndef INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_PATH_H_
#define INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_PATH_H_

namespace infini::ccl {

enum class MpiTransportPath {
  kDirect,
  kHostAlias,
  kStaged,
};

inline const char *MpiTransportPathName(MpiTransportPath path) {
  switch (path) {
    case MpiTransportPath::kDirect:
      return "device-direct";
    case MpiTransportPath::kHostAlias:
      return "host-alias";
    case MpiTransportPath::kStaged:
      return "host-staged";
  }

  return "unknown";
}

}  // namespace infini::ccl

#endif  // INFINI_CCL_BACKENDS_MPI_OMPI_TRANSPORT_PATH_H_
