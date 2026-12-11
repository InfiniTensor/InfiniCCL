#include <cstdio>
#include <cstdlib>

#include "infiniccl.h"

int main() {
  int version = 0;
  if (infinicclGetVersion(&version) != infinicclSuccess) {
    return EXIT_FAILURE;
  }

  std::printf("InfiniCCL headers: %s (code %d)\n", INFINICCL_VERSION_STRING,
              INFINICCL_VERSION_CODE);
  std::printf("InfiniCCL library: %d.%d.%d (code %d)\n", version / 10000,
              version / 100 % 100, version % 100, version);

  return EXIT_SUCCESS;
}
