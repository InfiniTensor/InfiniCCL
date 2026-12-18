# Optional CNCL CSV tuner

Use the CNCL CSV tuner sources supplied with your CNCL environment. Configure
InfiniCCL with `-DWITH_CAMBRICON=ON -DWITH_CNCL=ON` and
`-DINFINICCL_CNCL_CSV_SOURCE_DIR=/absolute/path/to/tuner`. The directory must
contain the matching plugin.cc and plugin.h for your CNCL version. The plugin
runs inside CNCL. InfiniCCL still submits standard collectives to CNCL.

For the example eight-device configuration on CNCL 1.30.12, set these variables
before communicator creation (adjust lib to your installation library directory).

```bash
export CNCL_TUNER_PLUGIN="$INFINI_ROOT/lib/libcncl-tuner-csv.so"
export CNCL_TUNER_CONFIG_FILE="$INFINI_ROOT/share/infiniccl/cncl/tp8.conf"
```

Unset both variables to restore CNCL defaults. Verify the selected topology and
benchmark on your own interconnect before deploying this example.
