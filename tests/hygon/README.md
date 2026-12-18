# Local BF16 sum on gfx936

The default is RCCL. Set `INFINICCL_TP8=ordered` only when all ranks submit
in the same order and operations on this communicator never overlap, including
graph replays. Concurrent streams require the default mode or separate
communicators. The caller must join all rank initializations before submission.
All eight ranks must be local, visible, peer-accessible and mapped to device IDs
0 through 7 in rank order. Otherwise the group remains on RCCL. Normal RCCL
count, dtype and operation agreement is required. In-place, out-of-place and
unaligned BF16 buffers can differ between ranks.

Build with `WITH_HYGON=ON`, `HYGON_ARCH=gfx936`, `WITH_NCCL=ON` and
`INFINI_RT_ROOT` pointing at an InfiniRT prefix with the peer memory header.
On an idle eight-device host run the following from this directory.

```sh
hipcc --offload-arch=gfx936 -std=c++17 local_sum.hip -I"$INFINI_ROOT/include/infiniccl" -L"$INFINI_ROOT/lib" -linfiniccl -o local_sum
LD_LIBRARY_PATH="$INFINI_ROOT/lib:$LD_LIBRARY_PATH" ./local_sum
```

The test covers delayed rank startup, ordered reuse, mixed alignments and
in-place handling, a partially remapped communicator, concurrent streams with
peer mode disabled and an eight-process RCCL fallback. Each rank checks every
output. Only the first mode should log a local peer reduction.
