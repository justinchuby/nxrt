# FP32 KV transition validation

The [functional state example](../../architecture/STATE_OPERATORS.md) exercises
one append and a full read with caller-owned feedback. This is a correctness
and overhead probe. It does not approximate an entire decoder or demonstrate
a throughput gain. The [per-process results](probe.csv) include both rounds,
including the noisy GPU runs.

## What ran

Apple M5 Ultra, macOS 27.2.1, release build, ORT unavailable. The installed
first-party Drift artifacts were identified by SHA-256.

|File|SHA-256|
|---|---|
|libnxrt_ep_drift_plugin.dylib|adabe144312d698fd3ea629a17393a7d09797e84b7e5f84397f774643159524e|
|libnxrt_drift_metal.dylib|a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d|

For each backend the run order was portable, explicit, portable, explicit,
portable, repeated twice. One process per arm, one initial call and then
500 CPU or 100 Metal calls, fixed inputs with B=H=Hq=1, P=15, T=U=2, D=2,
Dv=3. Every invocation checks both K/V tensors exactly and both query results
to 2e-5 against the analytical mean for zero queries. CPU branch tests and
the Python reference separately exercise nonuniform scores.

Build time includes source loading, provider creation and session preparation.
The first call may compile lazily. Each call includes host result extraction.
Peak RSS covers the whole process and is not a GPU allocation counter.
The machine may have warm system caches. The runs held an exclusive Darwin
flock on `/tmp/onnx-genai-hostlock-darwin.flock` across each comparison.
The lock does not prevent unrelated background work.

|Provider and input|Build ms|First call ms|Warm p50 µs|Peak RSS MiB|
|---|---:|---:|---:|---:|
|CPU portable|5.42–9.06|0.40–0.80|2.71–3.63|20.08–20.17|
|CPU explicit|5.53–6.57|0.43–0.50|2.88–3.59|20.23–20.36|
|Metal portable|36.25–40.20|9.24–11.14|253–794|50.34–50.49|
|Metal explicit|34.78–38.37|9.50–14.08|280–847|50.37–50.66|

Both Metal paths required a single exclusive plugin partition. The separate
transfer trace saw 356 bytes of host input repacked and 364 bytes of direct
output on each call, zero reported input/output copy operations and zero KV
reuse. Those counters do not imply zero memory traffic. The explicit graph
still decomposes to two Concats and Attention. The warm ranges overlap,
and GPU baseline spread is too large to infer a performance difference.

## Repeat

Build the two examples, then run the following under the shared host lock.
Set DRIFT to a trusted first-party artifact directory. Drop the final argument
for CPU and use 500 iterations. Repeat with portable.onnx for the baseline.
For copy diagnostics only, set NXRT_DRIFT_METAL_TIMING and
NXRT_DRIFT_METAL_TRANSFER_TIMING to 1 and use one warm call.

```sh
cargo build --locked --release -p nxrt-mobius --example state_kv --example state_kv_probe
target/release/examples/state_kv target/state-kv
export NXRT_DRIFT_COMPILE_PARTITION=1
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT/libnxrt_drift_metal.dylib"
/usr/bin/time -l target/release/examples/state_kv_probe target/state-kv/explicit.onnx 100 \
    "$DRIFT/libnxrt_ep_drift_plugin.dylib"
```
