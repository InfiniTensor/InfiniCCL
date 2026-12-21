# Mars BF16 reductions on eight X203 devices

Build from the InfiniCCL checkout in an HPCC 3.9 environment with HCCL.
Use the same eight idle devices in rank order for each invocation.

```bash
htcc -std=c++17 -O3 -Isrc tests/mars/bf16_sum.cu -lhccl -lpthread -lhcruntime -lruntime_cu -o bf16_sum
env -u HCCL_FC_MAX_BLOCKS ./bf16_sum
HCCL_FC_MAX_BLOCKS=36 ./bf16_sum
```

Each rank submits dynamic, exactly representable BF16 integers and checks
every element of the in-place sum against the analytical result. Trials
alternate eager submission and graph replay. The 17 x 4096 case catches
a partial reduction observed on X203 at 36 blocks. A 16 x 4096 test alone
can pass while the next size returns unmodified values.

Leave HCCL at its default unless the runtime includes this workaround and
the configuration has been checked on the deployment. Set the environment
before process startup on all ranks. The workaround only applies to 36
blocks and BF16 sums above 128 KiB through 256 KiB. It uses two calls on
the original stream and propagates the first failure. A larger block
limit may introduce additional incorrect sizes.
