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

### Does folding the two appends save a transfer?

The independent control in `scripts/verify_state_kv.py` replaces the entire
example with one standard noncausal Attention using its past and present
ports. Run the debug probe with `backend/test_kv_direct/model.onnx`, one
warm iteration and the same tracing options. CPU and exclusive Drift Metal
both passed. Both traced Metal calls repacked 356 input bytes and staged
364 output bytes for a host copy. Neither reported any KV reuse. The graph
still submitted three command buffers. The expanded graph of the same
shape wrote those 364 bytes directly.

The probe deliberately reuses a 15-row input, so a 17-row output cannot be
reused as its next input. This isolates the cost of staging when reuse
misses. It does not measure a steady stream of cache hits. Drift's
[boundary pairs](../../../crates/nxrt-ep-drift/src/drift/graph.rs) retain
staged Attention outputs for possible reuse after an exact byte comparison.
This is different from removing a device-side layout conversion. Keep the
ordinary Concat expansion available without forcing additional staging.

## CPU to Metal to CPU handoff

The [handoff example](../../../crates/nxrt-mobius/examples/state_kv_probe/handoff.rs)
passed on the same host with the same plugin and backend hashes, and also
with a CPU middle session. It uses the public synchronous tensor boundary.
The CPU producer is destroyed after the first 15 rows. The next session
discards a completed 17-row candidate, retries with different rows, reaches
18 rows and rejects a request for 65. After that session is destroyed,
a fresh CPU consumer appends to both the 18-row child and the old 15-row
parent. All K/V elements match exactly. Every context element agrees with
an independent FP64 reference to 2e-5 absolute error, with nonzero queries.

The untraced run required exclusive placement (one plugin node out of one).
A separate debug trace recorded the following counters. The over-capacity
call produced no fourth Metal run. Each accepted invocation or discarded
candidate submitted three command buffers. Both buffer plans used ten
records with reported live peaks of 864 and 880 bytes, respectively.

|Candidate|Repacked input bytes|Direct output bytes|Reused KV bytes|
|---|---:|---:|---:|
|15 → 17, discarded|356|364|0|
|15 → 17, retry|356|364|0|
|17 → 18|368|372|0|

This demonstrates completion before handoff and immutable caller-owned
history. It gives no evidence of GPU page sharing or cancellation in flight.
Run with the same environment and lock as above. Omit the final plugin path
for the CPU control. Use the two transfer diagnostics above only for tracing.

```sh
cargo build --locked -p nxrt-mobius --example state_kv --example state_kv_probe
target/debug/examples/state_kv target/state-kv
target/debug/examples/state_kv_probe target/state-kv/explicit.onnx --handoff \
    "$DRIFT/libnxrt_ep_drift_plugin.dylib"
```

## Import baselines on the same host

The paired Llama fixture uses equivalent FP32 weights and independently
checks both importers against scalar hidden outputs, logits and feedback.
Each probe process creates a fresh local fixture before timing. The timer
covers opening, admission, graph building and binding. It excludes session
creation, fixture generation and graph destruction. The process RSS includes
all of them except session creation. Each iteration verifies stable graph
size and mapped bytes, one admission per source file and zero live leases
after dropping the owner. The filesystem cache may be warm.

Three alternating process pairs held the same host lock. Values below are
in process order. Each process reports the first import and 30 subsequent
imports. Both sources yielded 38 nodes and 23 initializers. This is a current
baseline for a tiny fixture. It cannot establish historical performance or
extrapolate to large checkpoints.

|Source|Mapped bytes|First µs|Warm p50 µs|Warm p95 µs|Peak RSS bytes|
|---|---:|---|---|---|---|
|GGUF|13024|4690, 674, 581|424, 251, 220|757, 321, 294|14041088, 13975552, 13991936|
|Two SafeTensors shards|13296|1550, 757, 701|479, 386, 356|600, 453, 420|14254080, 14352384, 14286848|

Build with `cargo test --release --locked -p onnx-transformers-importer --test llama_native --no-run`.
Use the printed binary path as TEST. Run the two measurement arms separately
with the shared host lock. Confirm one test runs per invocation.

```sh
"$TEST" --exact paired_llama_matches_scalar_prefill_decode_and_both_cache_roles
/usr/bin/time -l "$TEST" --exact paired_import_probe::gguf --ignored --nocapture
/usr/bin/time -l "$TEST" --exact paired_import_probe::safetensors --ignored --nocapture
```

## What an ONNX consumer can reuse

Run the [example and vector generator](../../architecture/STATE_OPERATORS.md#reproduce-the-checks).
Each directory contains a model and five datasets ordered by graph input
and output. Use the same inputs for each model. Expected outputs come from
a separate FP64 softmax reference rounded to FP32. The explicit model
requires the supplied Python operators or an implementing runtime. All three
standard models run with the stock ONNX reference evaluator. Shape checks
on standard models cannot enforce a caller's maximum history length.

|Question|Existing representation|What this experiment adds|
|---|---|---|
|Which tensor comes back on the next call?|[State bindings proposal](https://github.com/onnx/onnx/issues/8973)|The caller supplies the pair and a bound. A declaration alone cannot authorize mutation of an old version.|
|How do I overwrite a fixed bank?|[ONNX KV guidance](https://onnx.ai/onnx/technical/kv_cache.html)|Keep indexed replacement and unwritten slots intact. The append recognizer declines this case.|
|How do two readers use one new history?|Standard Concat and Attention with shared SSA inputs|A typed version makes the shared transition explicit. A page implementation can keep the successor resident. Standard tensors still describe all observable results.|
|How do I recover a prefix of a recurrence?|[Recurrent trajectory request](https://github.com/onnx/onnx/issues/8757)|The hybrid fixture replays from a checkpoint. A trajectory could save replay work. A feedback declaration provides no intermediate state.|

Under the [ONNX operator criteria](https://onnx.ai/onnx/repo-docs/AddNewOp.html),
this evidence supports interoperable feedback and further testing of recovery
cuts. It does not demonstrate a need to standardize four new serialized
operators. In particular the Metal run uses ordinary tensor expansion. An
upstream proposal would still need independent backend review and a concrete
case where bindings and existing operators cannot express the required result.

## Acceptance record for Mobius and functional state

These local runs use the same host as the probe. Counts are per run.
The first row covers revision `921f0c9c4`. The next row reruns its Mobius
subset after the component expansion change. Do not add these counts.

|Scope|Passed|Skipped or excluded|
|---|---:|---|
|IR, KV, Mobius, GGUF, Transformers and Torch unit and integration tests|1065|21 ignored, including two import probes run separately above|
|Mobius unit and integration tests after single-build export|173|0|
|Session library|174|20 ignored|
|Engine library, Native run|2032|34 ignored, 40 reference-only tests filtered out|
|Engine package and page integration targets|4|0|
|ONNX model package|22|0|
|Independent archive consumers|13|0|

The Native runs used an unavailable ORT library. The Engine filter excluded
the 40 tests separately identified as requiring ORT in the base revision.
These counts exclude remote CI and unsupported hardware. Repeat the focused
runs from the repository root.

```sh
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
cargo test --locked -p nxrt-ir -p nxrt-kv -p nxrt-mobius -p onnx-gguf-importer -p onnx-transformers-importer -p onnx-torch-importer --tests
cargo test --locked -p nxrt-session --lib
cargo test --locked -p nxrt-engine --test state_kv_pages --test mobius_assembly_package
cargo test --locked -p onnx-model-package
python3 .github/scripts/verify_native_dependencies.py
python3 .github/scripts/verify_hotpath_invariants.py
```

- The [independent consumers](../../../examples/mobius-authoring/README.md)
  resolved 41 archive files from a private loopback registry. Six author,
  three checkpoint and four reader tests passed. Mobius has three direct
  workspace production dependencies, IR, metadata and shape inference. The
  Torch importer does not pull in the GGUF frontend. The dependency checker
  verified eight product roots under default, minimal and CUDA features.
- The [state tests](../../../crates/nxrt-mobius/src/state/tests.rs)
  ran 35 tests across KV, linear attention, causal convolution, recurrent
  cells, Philox and windowing. They include all five cuts of a four-token
  hybrid candidate, stochastic diffusion retry and 256 logical Philox
  streams split across two workers in reverse order. The projection tests
  include dynamic masks, a changed transpose, an overridable split vector,
  distinct group capacities and a stale feedback declaration. Only the KV subset
  described in the wire contract has experimental serialization.
- The [page tests](../../../crates/nxrt-engine/tests/state_kv_pages.rs)
  check unchanged full-page identities and a distinct partial tail, two
  readers per append, a zero delta in the flat GQA present allocation
  counter and cleanup after a missing prefix or lease refusal. This counter
  only covers the flat GQA allocator. Page metadata, tail copies, attention
  reads and explicit host exports still cost work.
- Package tests cover an encoder, denoiser and VAE fixture, shared external
  ranges and guarded prepared-artifact selection. The host approves exact
  bytes after matching its own target. No vendor binary was executed.

This evidence is limited to the tested profiles. GPU-native paged execution,
GPU Philox replay, direct ANE and CUDA execution, asynchronous publication
across providers and large-checkpoint throughput remain unverified. The
assembly and decoder fixtures are deliberately small. There is no historical
before/after timing for the original GGUF extraction.
