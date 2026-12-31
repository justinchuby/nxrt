# FP32 KV transition validation

The [functional state example](../../architecture/STATE_OPERATORS.md) exercises
one append and a full read with caller-owned feedback. This is a correctness
and overhead probe. It does not approximate an entire decoder or demonstrate
a throughput gain. The [per-process results](probe.csv) include both rounds,
including the noisy GPU runs.

## Check fixed attention masks

Run the [written-prefix example](../../architecture/STATE_OPERATORS.md#bound-attention-reads-to-the-written-prefix)
from the repository root on Native CPU. No checkpoint is required.

```sh
bazelisk test //:nxrt-mobius-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=conformance::frontier:: --test_output=all --nocache_test_results
```

Look for `masked_bias_uses_one_shared_active_vector_at_32k ... ok`.
It checks that both readers use one selection and compares every output
byte with the full graph, including the K/V banks. The neighboring cases
cover observable masks, different biases and rejected short key axes.

## Check tiered prefix recovery

Run the [shorter-block fallback](../../state/NATIVE_SESSION_STATE.md#when-a-stored-block-cannot-be-restored)
from the repository root with no external model or ORT installation.

```sh
bazelisk test //:nxrt-engine-test //:nxrt-kv-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=tiered_recovery_skips_ --test_arg=candidates_are_lazy_ \
  --test_output=all --nocache_test_results
```

Expect two Engine passes and one KV pass. The Engine cases reopen an SSD
store with intact file checksums and misplaced recurrent fields in the two
longest blocks. Both a named turn and a continuous batch slot must read
three blocks, restore six rows and produce the cold reference tokens.
The KV case checks lazy lookup, length, signature and the exclusive floor.

For [mixed in-memory and tiered selection](../../state/NATIVE_SESSION_STATE.md#reuse-a-checkpoint-after-a-prompt-edit),
run the `recurrent_joint_prefix_` command in the walkthrough. Expect three
passes. Two use a hybrid decoder to check edits, commit, cancellation and
ties. The third supplies the selector with checkpoints from one CPU bank.
It pins a six-row block as a concurrent reader would. After a miss at nine
and a refused rollback reservation at seven, the decoder restores six rows
and can roll back to three. The test also checks equal-length candidates
with and without enough rollback space. A usable in-memory checkpoint wins
the tie without a block read.

## Check automatic recurrent reuse

Run the [two-session example](../../state/NATIVE_SESSION_STATE.md#reuse-a-checkpoint-without-repeating-the-hint)
against the bundled hybrid decoder and check the underlying radix lookup.

```sh
bazelisk test //:nxrt-engine-test //:nxrt-kv-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=recurrent_auto_reuse_ --test_arg=radix_split_key_ \
  --test_output=all --nocache_test_results
```

Expect two Engine passes and one KV pass. A stream can reuse five of
seven rows after the source session closes. A five-token prompt can
reuse three. Other scopes and cold starts miss. Cancelling before commit
restores the original version and tensor contents. The index test checks
every possible split between an identity header and borrowed tokens,
including splits inside compressed edges.

## Check recurrent checkpoint ownership

Run [the two-session example](../../state/NATIVE_SESSION_STATE.md#reuse-a-recurrent-checkpoint-under-memory-pressure)
from the repository root using the bundled Native CPU fixture.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=recurrent_live_prefix_ --test_output=all --nocache_test_results
```

Expect five passes. The pressure case reserves all remaining Host headroom
after turn admission, selects five saved rows over three live rows with
and without a pin, then releases the pressure and aborts. The ownership
case starts with a funded original checkpoint. It checks that both grants
remain held during the exchange, that cancellation restores the original
owner and that a committed retry matches the reference tokens. The guard
case rejects a different map at the same length and a separate mutable
CPU bank. The last two cases cover streaming, failure and competition with
a longer live prefix.

## Check CPU prefix storage

Run the [CPU restore cases](../../state/NATIVE_SESSION_STATE.md#storage-and-publication)
from the repository root. They use local fixtures and need no model download.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=tiered_cpu_prefix_ --test_output=all --nocache_test_results
```

Expect three passes covering storage and rollback.

- Restore six rows into an empty bank and a matching three-row bank.
  The addresses stay fixed. The decoder writes six and three rows per
  head respectively. Rollback recovers the original live bytes and length.
- Reserve the remaining Host budget. A divergent nine-row candidate needs
  a second bank and fails. Retry the six-row match with the same budget
  and roll it back to three rows.
- Reject an invalid final port before any write. Drop a valid unpublished
  restore and check the old cursor. Change one bit late in the second
  head and check that a 90-row restore uses a separate 91-row bank.

## Check model identity across reloads

Test [persistent block identity](../../state/NATIVE_SESSION_STATE.md#reusing-blocks-across-model-loads)
with the repository's tiny CPU decoder.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=persistent_prefix_ --test_output=all --nocache_test_results
```

Expect two passes. Change one external embedding between engine lifetimes.
The new weights get zero reused rows. Reopen each version to recover six
matching rows. The second case writes a prefix from a named session and
reads it in a batch slot with state files disabled. Its RAM-only control
starts cold and then reuses six rows within that engine.

## Check conditioned prefix reuse

Run from the repository root with ORT unavailable. The tests build a tiny
GGUF adapter and use local CPU fixtures. See [the Rust example](../../state/NATIVE_SESSION_STATE.md#share-conditioned-prefixes).

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=scoped_conditioned_prefix \
  --test_arg=tiered_import_cancel_restores_original_cpu_bindings \
  --test_arg=tiered_prefix_round_trips_between_cpu_bindings_and_tensor_rows \
  --test_output=all --nocache_test_results
```

Expect four passes.

- A matching adapter reuses two rows in RAM and after reopening SSD.
  Check all vocabulary log probabilities and KV against the scalar model.
  Changing scope, changing the scale or disabling the adapter starts cold.
- A different frozen input or scope fails before replacing the live state.
- Cancellation after a six-row restore returns to the original three rows.
  Retrying hits RAM and matches the successful generation.
- Switch from CPU bindings to tensors at six rows and back at nine. Check
  tokens against a cold forward and all KV bytes against cache-free replay
  with the same forward widths (6, 3, 1) to control for FP32 rounding.

## Check workflow input identity

From the repository root, run this Native CPU test with ORT unavailable.
It creates two temporary copies of the decoder workflow fixture.

```sh
bazelisk test //:nxrt-engine-test \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=workflow_file_binds_loaded_tensor_inputs --test_output=all --nocache_test_results
```

Expect one pass. The test changes [one packaged tensor](../../state/NATIVE_SESSION_STATE.md#ordinary-native-component-files)
from 8192 to 4096 without changing its path, type, shape or length. Restore
stops after the eight-byte marker and 32-byte identity. Failed migration
preserves both session versions and their saved bytes. A relocated copy with
the original input restores successfully and yields an identical checkpoint.

## What ran

The benchmark tables below record historical measurements. “Explicit”
refers to the retired tensor-boundary prototype. Current commands compare
plain and guarded execution of one portable graph. No timing here measures
the native opaque ABI. See the [native tests](../../../crates/nxrt-engine/tests/state_kv_pages/native.rs)
and [two-call page comparison](../../../crates/nxrt-engine/tests/state_kv_pages.rs)
for current correctness checks.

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
/usr/bin/time -l target/release/examples/state_kv_probe target/state-kv/portable.onnx 100 --guarded \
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
target/debug/examples/state_kv_probe target/state-kv/portable.onnx --handoff \
    "$DRIFT/libnxrt_ep_drift_plugin.dylib"
```

### Two sessions from one opaque package

The [managed round trip](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/branch.rs)
loads one entry twice after removing the source directory. A CPU row reader
forks a complete two-row page, an exclusive Metal session appends a third row,
and the CPU continues both the returned branch and its untouched sibling.
After the Metal step the pool holds two pages, one shared by both branches. Both
handoff plans report zero host copy bytes. Tensor execution can still move
data. The test compares both attention results against FP64 within 2e-5,
checks all K/V values exactly and requires the page pool to drain.

This passed on M5 Ultra with the plugin and bridge hashes in
[Distributing Metal pipeline archives](#distributing-metal-pipeline-archives).
Use that section's Bazel build and environment, then run

```sh
bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  invoke::slots::workflow::package::branch::repeated_entrypoint_round_trip_on_metal \
  --test-threads=1
```

The [bounded pool test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
`projected_chunks_reuse_verified_rows_and_retry_after_pressure` starts
with two or three rows and one free two-row page. Five rows in the
first case and seven in the second exhaust the pool. Appending two
rows on retry fits while the parent stays pinned. Both heads and unequal
K/V widths match dense execution. Holding the result blocks another
writer. Dropping it allows an exact retry.

The [imported Attention tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/extents.rs)
read three keys with one causal query. Signed Shape slices and Gather indices
must produce the same end-aligned result on pages. The length and mask may
share a private extent. An overridable index, a different source or a public
intermediate prevents this whole-region optimization.

The [32K tensor fallback test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs)
keeps the parent pinned during each append. With 16 rows per page an
unchanged result prefix allows the first writer to fill a spare row.
The projected graph still receives full Host tensors. The counts below
cover physical KV pages with the parent and first successor alive.

|Prior rows|Shared pages|Live pages|New page checkouts|
|---:|---:|---:|---:|
|32,767|2,048|2,048|0|
|32,768|2,048|2,049|1|
|32,769|2,049|2,049|0|

At 32,767 and 32,769 rows a second writer from the same parent checks
out one page and fills it directly from the projected result. The page
copy counter stays at zero. Inspect the first child's K/V after the
second write to detect accidental aliasing. See the
[reproduction commands](../../genai/WORKFLOW_CHECKPOINTS.md#check-whether-tensor-fallback-can-reuse-a-page).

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

### Historical control for the GGUF extraction

The [per-process measurements](gguf-extraction.csv) compare the parent
`dbbda489e` with the extraction commit `6ca2b6888`. This is a retrospective
replay of the paired fixture on the same M5 Ultra with Rust 1.100.1.
Both release executables import 38 nodes and 23 initializers with 13,024
mapped bytes and release all leases on drop. Timing excludes fixture
creation and destruction. A and B ran as ABBA three times under one
exclusive host lock. Values are medians across six processes per arm.

|Revision|First µs|Warm p50 µs|Warm p95 µs|Peak RSS bytes|
|---|---:|---:|---:|---:|
|A, before|629.0|248.0|341.7|7,086,080|
|B, after|703.4|252.2|344.5|7,192,576|

The warm p50 ranges overlap (195–275 and 204–271 µs). The experiment
does not establish a speedup or a regression. These are standalone
executables. Do not compare their RSS directly with a Rust test binary.

Run from the version of this repository containing the validation kit.
The [generator](gguf_probe.py) takes both arms from the same fixture and
probe source. Only the import path changes. Its outputs were compared
byte for byte with the sources used for the recorded binaries.

```sh
out=$(mktemp -d)
build_probe() {
    side=$1
    rev=$2
    package=$3
    dir="$out/$side"
    mkdir "$dir"
    git archive "$rev" | tar -xf - -C "$dir"
    mkdir -p "$dir/crates/$package/examples"
    python3 docs/validation/state-kv/gguf_probe.py "$side" > "$dir/crates/$package/examples/paired_gguf.rs"
    (cd "$dir" && cargo build --release --locked -p "$package" --example paired_gguf --target-dir "$out/target")
    mv "$out/target/release/examples/paired_gguf" "$dir/probe"
}
build_probe before dbbda489ecf2aed052f3499c6af4dc28a77a1a93 nxrt-mobius
build_probe after 6ca2b68882da1395907acc9001e18d11a9b8cac1 onnx-gguf-importer
# Hold the shared host lock for this loop on Darwin.
for round in 1 2 3
do
    for side in before after after before
    do
        /usr/bin/time -l "$out/$side/probe"
    done
done
```

## What an ONNX consumer can reuse

The [ONNX feedback discussion draft](onnx-feedback.md) gives a terminal-state
counterexample, an opset-29 recovery graph and a reproducible comparison
of 17 models and 138 Native CPU datasets. The draft identifies limitations
of the ONNX reference evaluator for empty scans and padded recurrent inputs.
The [RNG example](onnx-rng.md) isolates the effects of changing draw boundaries.

For KV specifically, run the [example and vector generator](../../architecture/STATE_OPERATORS.md#reproduce-the-checks).
Each KV directory contains a model and five datasets ordered by graph input
and output. The direct control and single-reader projection use the same
inputs. The [two-reader projection](onnx-feedback.md#two-readers-of-one-successor)
adds per-lane lengths. Expected outputs come from a separate FP64 softmax
reference rounded to FP32. All six models,
including [contiguous](../../architecture/STATE_OPERATORS.md#linear-and-circular-kv-snapshots) and
[noncontiguous writes](../../architecture/STATE_OPERATORS.md#noncontiguous-kv-rows),
run with the stock ONNX reference evaluator. Shape checks
on standard models cannot enforce a caller's maximum history length.

|Question|Existing representation|What this experiment adds|
|---|---|---|
|Which tensor comes back on the next call?|[State bindings proposal](https://github.com/onnx/onnx/issues/8973)|The caller supplies the pair and a bound. A declaration alone cannot authorize mutation of an old version.|
|How do I overwrite a fixed bank?|[ONNX KV guidance](https://onnx.ai/onnx/technical/kv_cache.html)|The plan proves paired TensorScatter writes or whole-row ScatterElements assignments and preserves unwritten slots. Append-only kernels decline this case.|
|Which version does an indexed reader see?|[Old and new readers](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)|Check both version IDs for linear, circular and scattered writes. Reject invalid frontiers before export or replacement. Compare mixed custom masks with physical rows and keep the independently proven reader.|
|Can I also read a separate bank?|[Mixed reads and writes](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)|Read a three-row source alongside an eight-row fixed bank. Inject a read failure after staging the write, verify rollback, then retry with zero history exports. Decline the split if the source lacks row access or the writer lacks replacement support.|
|How do two readers use one new history?|Standard Concat and Attention with shared SSA inputs|A typed version makes the shared transition explicit. A page implementation can keep the successor resident. Standard tensors still describe all observable results.|
|How do I recover a prefix of a recurrence?|[Recurrent trajectory request](https://github.com/onnx/onnx/issues/8757)|The hybrid fixture replays from a checkpoint. The [trajectory example](onnx-feedback.md) uses LinearAttention-29 states and raw convolution inputs to recover each row directly.|

Under the [ONNX operator criteria](https://onnx.ai/onnx/repo-docs/AddNewOp.html),
this evidence supports interoperable feedback and further testing of recovery
cuts. It does not demonstrate a need to standardize new serialized
operators. In particular the Metal run uses ordinary tensor expansion. An
upstream proposal would still need independent backend review and a concrete
case where bindings and existing operators cannot express the required result.

## State workload checks

Run the [#4186](https://github.com/justinchuby/nxrt/issues/4186)
acceptance cases on macOS or Linux from the repository root with Python 3
and Bazelisk. The resident plugin fixtures require one of these hosts.

```sh
python3 docs/validation/state-kv/workloads.py
```

The [runner](workloads.py) passes exact Rust test names to Bazel and checks
each target's log for every expected pass. A renamed or ignored case fails
the run even if libtest exits successfully. Keep the default
`bazel-testlogs` link. Set `BAZEL` to select an executable. Extra arguments
such as `--jobs=4` go to Bazel. The suite uses Native CPU and local plugin
fixtures with ORT disabled. No weights, live tools or accelerator are required.

For paged KV, apply `KvQuantConfig::with_policy` before sizing the pool.
An absent default preserves the source codec and any existing error bound.
An explicit component default pairs the requested codec with its tolerance.
Minimum precision rules can only widen the resulting storage type.
A unit-scale E4M3FN row fits either 16-bit float format. FP16 and BF16
together require FP32 to preserve both range and mantissa. Per-token
scales can change the range, so combining a scaled codec with a different
encoding also selects FP32. Check the resolved per-layer plan with
`PageTable::quant_config()`. The exact FP32 state reader rejects a narrower
component before sharing. The migration test checks the recovered values
and page bytes after a Host-backed cold round trip.

For example, set `KvComponentPolicy::default` on keys to
`Some((KvDType::Int8, KvErrorBound::new(0.001, 0.0)?))` and leave values
unchanged. Use `KvErrorBound::EXACT` for zero numerical error. Pass the
same resolved plan to `PageTable::planned_pool_bytes` and
`PagedKvCache::new_leased`. A bounded conversion accepts a finite value
when `|decoded - input| <= absolute + relative * |input|`. This limit
applies to each submitted FP32 element, without making a claim about
logits or the cumulative effect of earlier model operations.

An ordinary write checks all converted rows before page allocation,
copy-on-write or mutation. A sequential writer checks each complete layer
before writing it. Retry the rejected layer or drop the reservation to
abandon the token. Count-only appends cannot verify bounded rows. Checks
recompute the round trip for policy-selected conversions, with no scratch
tensor. Direct source codecs and unchanged FP32 rows skip this scan.

Both `KvPageStore::copy_to` and `copy_from_host` return the encoded
`PageStoreLayout` they actually transferred. Forward the destination's
receipt for delegated uploads. Migration and copy-on-write check the
counts of 16-bit, FP32, INT8, FP8 and scale elements before publishing.
Padding counts toward memory grants only. Host views are cross-checked
when present. Opaque devices report their own counts without a readback.
This checks transfer shape and assumes a backend that faithfully reports
the data it copied.

Changing the attention window keeps whole pages intersecting the requested
prefix or recent rows. Dropping sinks releases their page references.
A policy that needs an evicted row fails before any references change.
The transition tests compare 8,000 cases with a full page table, then
check encoded rows and scales against an unchanged sibling.

Preview, fork and rewind take an exclusive end position. A cut at or inside
the pinned prefix yields contiguous rows from zero. A cut strictly inside
the gap fails. To preserve KV through a rewrite, keep a live fork and
release it with `remove`. A cursor or page ID list cannot pin history.
Use the runtime's versioned state for recovery across multiple participants.

Prefetch requires all distinct pages in the requested range to fit in the
hot tier together. A range can lie in the pinned prefix or the retained
window. It cannot cross an evicted gap. Full restore includes both runs.
Promotions and peer evictions stage all replacements while the original
stores remain live. A failed copy or reservation leaves residency and LRU
order unchanged and releases temporary grants. Under pressure, request a
smaller range or free capacity before retrying.

After restore, a free allocation can coexist with a full hot tier. Ordinary
writes and branch copies still need room for the new live page. An idle
destination stays off the live count until both copy and eviction succeed.
Direct migration refuses to displace a peer. Use promotion to allow LRU
eviction.

The local tiered connector can also satisfy a fetch from its host payload.
It returns `FetchedKv.pages` only for a complete mirror on the requested
local GPU tier. If a chunk exceeds capacity or would displace a pinned or
higher-priority peer, the payload is still usable and the page list is empty.
A backend allocation or transfer error fails the fetch and preserves the
prior residency. Prefetch hints use the same placement rules.

Native RAM/SSD prefix capture sizes the primary KV frame and optional
recurrent sidecar together, including tensor headers and only the active
rows of proven fixed KV. It reserves the combined Host bytes before
serializing either frame. A refused grant skips caching and leaves the
live decoder usable. Restore checks each port against its assigned frame,
resolved shape and cursor before replacing any live tensor.

The [agent traces](delta.md) cover a 32K prompt with 100 tool returns,
a simulated wait with peer traffic and a middle edit. A separate recurrent
case extends a shorter saved prefix after cancellation and compares the
result with fresh segmented and whole-prompt execution. Eight-way forks exercise the paged cache and
a Native CPU decoder. The latter compares the Host budget of eight
independent snapshots with eight branches from one 32K version.
To compare fresh, full reuse, buffered delta and committed streaming, run
the [time-to-first-token comparison](delta.md#measure-time-to-first-token-after-a-tool).
Run [scheduler fairness](fair-prefill.md) separately.
The [optional compaction harness](../../../crates/nxrt-context-compaction/README.md)
compares a shorter prompt to a fresh Native run and separately checks
retained facts. Summary quality and end-to-end agent latency depend on the
application's policy, model and workload.

The [LoRA fork test](../../../crates/nxrt-engine/src/engine/prepared_gguf_lora_tests.rs)
disables a real GGUF adapter on a child and resumes its parent with the
equivalent default selection. Check zero versus four reused rows, compare
every log probability and KV tensor with an independent scalar forward,
and reject promotion after the conditioning change. Check the restore
decision directly so a later reset cannot hide a redundant KV load.

[Versioned workflow turns](../../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
reject stale inputs before admission and delivery, including after a move
between equal local session numbers. Check the captured receipt against the
leased owner after buffered and streaming calls. A relocated `.nxrtpackage`
runs without state files and produces distinct outputs for the same prompt
on consecutive turns. Its first receipt must stay unchanged. The
[tensor input test](../../../crates/nxrt-engine/src/multimodal/mod.rs)
binds a prepared query to the same opaque workflow and checks both the
committed version and the generated-token position after each turn.

[Direct generation](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
uses the same position for callbacks, forks and portable files. A callback
failure after commit counts the whole turn once. Returning that error again
from a later pre-commit hook must leave the position unchanged. For declared
prompt continuations, check admission against the exact workflow name and
the tensor extent. Export after restoring an earlier conversation and verify
the destination's history and position. A refused checkpoint import must
release the worker's payload reference before replying to the caller.

[KV row streaming](../../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
uses 4,099 rows, two heads and different K/V widths. Compare every byte
with the dense fields, including signed zero and a NaN payload. Export
16-row pages with 64 KiB of governed tensor scratch, restore into 32-row
pages with one page of scratch and fill a strided bank with a one-byte
staging grant. These bounds exclude I/O buffers and final storage. Cut
off the last byte and verify page retirement before retrying. Exercise
empty histories and two batch lanes with an adjacent sentinel byte.
The [mixed workflow](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
also injects a short write followed by an error and checks that there is
no implicit retry. A fresh export of the pinned cut must match the full
original file after a dense-to-paged restore.

[TensorBundle streaming](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
saves recurrence and RNG with the Host tensor grant fully occupied.
Truncate the last field, check that no earlier allocation remains, then
restore and re-encode byte for byte. Reject inconsistent shared dimensions
before consuming input and invalid Bool bytes before publication.
[Segmented history](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/segments.rs)
compares 389 uneven appends on two axes with a dense export and restores
the bytes through the bare graph API. The write allocation check excludes
the preallocated output buffer and the dense reference.

[Local workflow checkpoints](../../../crates/nxrt-engine/tests/workflow_session_continuation.rs)
compare the complete file bytes before and after an in-memory restore, then
continue a seeded component stream across owners. One draw can coincide
even when the RNG advanced too far. Exhaust Host capacity and retry the same
cut after checking both the version and bytes. Repeat a committed and empty
restore on contiguous and paged opaque slots. Check denied dependencies,
unchanged advisory counters and a second music take with a new draw offset.

For a versioned pin, advance the candidate, close it, then select the earlier
cut. Check the parent revision, generated count, KV and next draws. Retry a
nested selection under a restored Host limit. Reject a stale rollback and
selection into a grandparent without the intermediate. Rewinding across
the inherited prefix removes the live branch's selection rights while
an exact saved cut remains valid.

[Serving path selection](../../state/NATIVE_SESSION_STATE.md#select-a-nested-result-under-serving-leases)
uses two intermediate leases. Block dispatch and drop the caller before
admission, then repeat with a lost reply after publication. Check all
leases through completion, unchanged intermediates, the next root output,
and refusal of mixed registries, colliding local IDs across workers and
stale revisions.

[Versioned forks and checkpoints](../../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
use Native decoder and workflow owners with colliding local IDs. Reject
foreign versions and equal-length edits, then compare both a local fork
and a restored peer to the parent. A migrated source cannot authorize a
new snapshot. A private opaque package admits local forks independently
of portable export. A [tensor-only workflow](../../../crates/nxrt-engine/tests/workflow_session_continuation.rs)
checks both sides of preparation when the position stays at zero.

[Local pin accounting](../../state/NATIVE_SESSION_STATE.md#measure-storage-held-by-local-pins)
checks shared pages before and after closing a writer. Reject duplicate
handles, foreign registries and colliding IDs on different workers. Queue
a query behind a busy worker, then cancel, lease or close a selected name.
Check that refusal releases earlier leases.

The [versioned serving tests](../../../crates/nxrt-serving/src/driver/tests.rs)
use two Native CPU workers with colliding local session IDs. Compare a
buffered turn followed by a streamed delta against fresh full input. Reject
wrong leases, stale edits, ambiguous text and an old stamp after restoring
the same tokens and length. Drop the receiver while each delivery mode is
queued. The owner must release its lease without advancing or issuing a
new version.

The same serving suite runs live migration and recovery on both Native
decoders and interpreted workflows. Check the Host charge for independent
points and their clones through final release. Reject Disk without explicit
capacity. Limit Disk to one encoding, refuse a second, release and retry,
then recover after the source exits. Truncate each backing, reject a stale
checkpoint, drop the caller after enqueue and fail two workers in sequence.
Only the restored point follows the session. Compare the next turn with an
uninterrupted control. For a scoped decoder, move between colliding local
IDs, reject the old stamp and resume with the pending token plus one input.
The destination keeps the original prefix partition.

[Single-worker recovery](../../../crates/nxrt-serving/src/driver/tests/admission_tests/reload.rs)
fails the only decoder worker twice. Unload the old model each time and
recover on a new instance with colliding local IDs. Reject a live or
normally stopped source, stale cut, wrong key and foreign budget. The
workflow case truncates a Disk checkpoint and then loses the reply while
restoring a valid one. Verify exclusive publication, release the Disk
grant and match the second turn of an uninterrupted session.

Run the [serving restore estimates](../../state/NATIVE_SESSION_STATE.md#estimate-restore-costs-on-serving-workers).
Hold the target queue while a parent advances on a peer. Its old point
must be stale when the target starts work. Cancel a second queued query
and release its last checkpoint handle before unblocking the worker.
Check that neither query reserves a target session or a source lease
while queued. Repeat pricing after parking, reload and owner failure.

The pinned package test parks 80 logical slot bytes without encoding the
pages. Reject a 95 B restore cap without publishing a binding, then use a
96 B point for the three occupied pages. Sibling restores share the original
frame with zero new slot payload. The same file needs 128 B on paged import,
80 B on dense import and 512 B in a 32-row bank. Check refusal at the end
of the manifest without reading payloads. A mixed file needs 16 B of fields,
32 B of pages and 16 B of scratch. Reject a foreign memory authority
and a same-shaped program with a changed input. Resume after reloading
the original archive. Fail its
only worker, recover with the same pin on a third load and compare the
next turn to uninterrupted execution. Exercise peer fork, move, damaged
envelope and worker failure with both pin policies.

For both execution paths, block the source thread after checkpointing.
A live move using that point must publish while a second export would
still be blocked. Drop the caller, allow the source to retire and fail the
destination. Recover using a clone of the original point and compare the
next turn with a control. Reject a separate export for the old owner, a
truncated payload, a busy session and a stale checkpoint.

Park a Native decoder on Disk and a workflow in Host memory. Give the
registry one slot, run a peer, reject a premature resume and compare the
next turn after the peer closes. Race two clones against name reuse and
lose replies on both sides of the transfer. Crash after detachment before
close and resume on a survivor. The managed package loopback parks a
session during intervening HTTP traffic and then fails its restored owner.

Unload the decoder and run an independent workflow under the same budgets.
Check that the parked Disk charge survives. Reject a different key,
an independent server and changed model metadata. Restore the original
decoder, reject the stale placement even when local IDs collide, compare
the next turn with fresh input and verify the final Disk release.

The managed package test uses only archived files, changes a workflow
literal while keeping shapes and routes intact, and rejects the changed
program. Reload the original, resume from Host and compare the next HTTP
response against a fresh session whose KV history is empty.

An opt-in trace uses a real 60-second wait. Reproduce with ORT disabled.

```sh
bazelisk test //:nxrt-serving-test --nocache_test_results --test_timeout=180 \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=--ignored --test_arg=--nocapture --test_arg=portable_park_during_tool_wait
```

On Native CPU with the tiny decoder, each worker had one slot. The
resident session kept its slot. The parked session released its slot,
retained a 649-byte encoded Disk checkpoint and allowed a third request
to finish on the same worker during the wait. Both sessions then returned
IDs `[5, 23]`. These counts exclude filesystem overhead and do not measure
process RSS or production latency.

Fork a checkpoint onto a peer while the source command queue is blocked.
Use one session slot per worker for the decoder. Keep the parent's
placement and revision, compare independent continuations and recover the
parent after failure. Check duplicate IDs, registry capacity, cancellation,
corrupt data and a denied branch across two successful migrations. The
managed package loopback also serves the peer child through HTTP.

Fill two workers to their named session limits. Hold a lease while trying
another open and an anonymous generation. Fail the owner, refuse recovery
on the full peer, then free a slot and retry the same point. Check the
resumed output against a control. The [HTTP tests](../../../crates/nxrt-server/tests/http.rs)
cross the standalone engine's default limit and verify registry LRU order.
The standalone engine still evicts locally.

Race two workers registering one client id on both decoder and workflow
paths. Verify one owner survives and the losing registration releases its
slot. Reuse the id before closing its previous owner. Reject the old
binding and checkpoint, then close the old placement while the new one
is leased. Check cross-registry fork refusal and retry a misrouted
retirement on the original model. Run `cargo test --doc -p nxrt-serving`
for the public API restrictions.

For both Native decoders and workflows, reserve the entire worker queue.
Evict one binding and explicitly delete another, then disconnect both
callers before either close can enter the queue. Check the leases until
the queue drains, then verify retirement, invalidation of the saved point
and reuse of both slots. Also fail the owner while a close is waiting and
check that the caller sees an error and the lease is released.

The [Native selection tests](../../../crates/nxrt-engine/src/engine/session_fork/native/tests.rs)
check stale decisions before capture. Exhaust Host headroom, refuse an
active capture, then park the selected child and publish its retained cut
under pressure while a third session runs. Compare both continuations.
The [serving tests](../../../crates/nxrt-serving/src/driver/tests.rs) promote
a nested RNG branch one edge at a time. Check wrong leases, colliding worker
IDs, queue cancellation, a lost success reply and retry against a stale
base. After closing the child, continue from the parent and compare output.

[Local serving pins](../../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
retain a scored version, run another turn, close the child, then compare
the selected parent's next output with the child's. Check private package
slots without portable access. Refuse mismatched registries and workers,
exercise cancellation on both sides of publication and hold every command
permit while the last clone drops. Check slot recovery on idle release,
shutdown and owner failure.

Fork a saved version after the source has advanced or closed. Compare a
seeded stream and the next private KV write with continued execution. Check
that a Native Host fork preserves prefix scope and adds no second charge
for the retained boundary. Reject promotion across an intervening commit,
a reused name, a skipped generation or a different registry. A cancelled
queued fork must release both placement and pending name capacity.

The [sparse invocation test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs)
checks all eight choices of intermediate boundaries over four calls
against serial execution on dense, paged and mixed tensor/row paths.
Repeat with all 27 combinations of skipping, pruning or keeping the first
three calls. Check every requested step, including unavailable ones.
Release two imported snapshots and reuse both credits on the next call
without a new writer. Verify both slots when only one changed between imports. Reject a skipped
cut without publishing and return page counts to baseline. The
[fixed bundle test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
rolls three calls under a zero snapshot budget and rejects a fourth.
[Run both cases](../../state/STATEFUL_INFERENCE.md#keep-selected-calls-private-until-a-decision).

The [workflow tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
stage four turns on dense and paged KV with H/C, an accumulator, pending
draw and RNG. [Keep only workers 2 and 4](../../genai/AUTHORING_GUIDE.md#retain-a-worker-only-where-you-might-rewind).
Compare available Host capacity with four retained workers at identical
output count. Both paged runs use four live pages. Verify every accepted
output and the next turn, reject a missing cut, replay a replacement
suffix and preserve the destination after a private move. Then exhaust
Host headroom and [release workers after scoring](../../genai/AUTHORING_GUIDE.md#release-workers-after-scoring).
Check the next grant, LSTM state, pending draw, RNG and both KV histories.
Release the intermediate owner on a round trip before publishing and
reject promotion under the old lineage.

[Refused workflow moves](../../genai/WORKFLOW_CHECKPOINTS.md#keep-a-candidate-when-promotion-fails)
must return the original committed worker on denied capture and the exact
checkpoint on failed promotion. Retry against an unchanged direct parent.
Advance a competing parent to the same turn with different draws. Refuse
stale selection twice, consume the checkpoint under exhausted Host headroom
and compare both continuations. Check page counts, store traffic, old
children and replay rights for both capture paths.

[Independent checkpoint forks](../../genai/WORKFLOW_CHECKPOINTS.md#fork-a-saved-turn-without-the-source-worker)
must work after the source closes or exhausts its Host budget. Verify
that only the saved candidate can replace its parent. Compare canonical
checkpoint bytes and subsequent outputs on a relocated package. Refuse
changed inputs, weights or graphs. Share compatible payloads at zero copy
budget and retry a failed mixed-slot import after releasing a page.

[Checkpoint retention](../../genai/WORKFLOW_CHECKPOINTS.md#how-much-storage-do-checkpoints-add)
compares the same two branches before and after closing one writer.
Verify identical page, bank, split and byte counts when its checkpoint
takes its place. Reject duplicate clones and foreign pins. Distinct
captures may alias every unit. At four turns the intermediate two-row
cut adds 64 B of dense KV and zero bytes of paged KV. A raw segmented
append counts its extra 8 B chunk once.

The loader test creates eight stores under one package mapping scope
before requesting a digest. Eight concurrent requests must scan the same
typed extent once. After seven stores close, the last store reuses that
digest. Offset, dtype, shape and extent changes take separate entries.
A fresh mapping must read the bytes again. The session test verifies that
changing a single interior byte on a replacement mapping changes the
EPContext key and leaves the original key intact.

For [a single publication into a named session](../../state/NATIVE_SESSION_STATE.md#choose-a-nested-result-on-one-engine),
select a live descendant and a pin after its leaf closes. Keep all
intermediate versions current. Verify an out-of-order path, a replaced
ancestor, Native rollback after CPU KV writes, and a failed workflow
staging attempt followed by a retry. Compare the next tokens and
private slot contents with uninterrupted execution across dense, paged
and contiguous storage.

Compare nested Native promotion with independent execution for RNG, KV,
hidden state and pending tokens. Select an earlier cut after advancing a
leaf. Close the intermediate child, publish its pin and check that the live
leaf stays unchanged. Exercise same-token stale versions, sibling and foreign
claims, changed conditioning, cancellation, rewind, cold recomputation,
import and reset. Inject a failure after CPU KV writes and retry the same pin.

Run identical prompts with two explicit scopes and an ordinary session.
Check exact restored token counts and cold output parity across fork, reset,
owner close and SSD reopen. Verify that a shared connector also partitions
by scope and a private connector still requires the same session.

For recurrent radix pressure, pin the oldest of three checkpoints and
request more than one idle grant from another thread on the same Host
authority. Check the ledger, version and both removed keys. Restore from
the pinned prefix, release it, force reclamation and compare a cold retry.
The KV test also checks LRU order across overlapping edges and types.

For tiered prefixes, check that a recurrent sidecar cannot override a group
denial. Fail after capturing six rows of a seven-token prompt. Check the
original version and zero RAM or SSD publications. Retry cold, flush, reopen
the store and require a six-row SSD hit in a second session. During priority
suspension require zero publications until the terminal response. Test
private proposer state and request conditioning independently.

[Combine live, radix and tiered checkpoints](../../state/NATIVE_SESSION_STATE.md#reuse-a-checkpoint-after-a-prompt-edit)
under one semantic boundary. Check the selected row count, a cancelled
replacement and retry, exact block reuse, ties without a second block
read, and a middle edit against cold output.

The [suffix replay cases](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs)
keep the parent readable while recomputing two slots from an earlier
checkpoint. Exhaust one slot, reclaim the trial pages, then compare a
shorter replacement and the next step to fresh dense execution. Run with
direct pages and tensor lowering. The mixed workflow checks both KV
histories, LSTM state, Philox counter and pending draw. A relocated
`.nxrtpackage` replaces the last input at capacity, checking the exact KV
rows and recurrent fields under three placements. A sibling at the same
turn must lose its publication rights.

The [nested choices](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
include a replay that changes only the number of Philox draws. Promote the
winner one level at a time. The old sibling has the same turn, KV and LSTM
history but must lose publication rights. Read the pending draw before
sampling again. Compare the readout and next append to fresh dense execution.
Check that promotion leaves page counts and store traffic unchanged.
Select an earlier checkpoint after a rejected suffix. Exhaust Host grants
so a borrowed promotion fails, then move the winner and verify the next
turn against the dense oracle. Reject stale siblings and descendants even
at turn zero. In the [packaged pair](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs),
the mock device must see no seed, stage, read or offer at selection. On
the next turn expect one extra seed only if a later turn displaced the pair.

For [one publication across three edges](../../genai/WORKFLOW_CHECKPOINTS.md#publish-a-nested-choice-without-changing-intermediate-branches),
deny a staging fork under Host pressure. Install only the saved turn
at the destination with unchanged page counts and store traffic. Continue
both the chosen prefix and the unselected suffix. Compare against fresh
dense execution. Reject skipped, repeated and substituted intermediates,
same-turn replacement and a stale root. Recover the original checkpoint.

The [initial transfer test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
replaces a live destination with a newly created or reset session through
Host, Disk, shared slots and direct handoff. Check stale versions and a
damaged checksum before replacement. Compare the next generation and KV
rows with a fresh run. The [serving test](../../../crates/nxrt-serving/src/driver/tests/admission_tests/version.rs)
forks a session onto a sibling worker before its first request and compares
both first replies. The existing zero-token tensor workflow must still move
its populated accumulator and both histories.

The [live storage examples](../../genai/WORKFLOW_CHECKPOINTS.md#measure-live-storage-across-branches)
compare three forks before and after two independent writes. Check that
equal contents in separate pools never alias and closing an unselected
session leaves the result unchanged. Count a segmented tensor base once
across three versions. Reject a mixed query with unknown backing before
any row read or export. A query restricted to another group must
still succeed. In the split workflow, start both groups from one 32 B
page, then verify that two independent appends leave four distinct pages.
In the coupled workflow, count the KV page and both TensorBundle fields
once across a fork.

The [generation offer test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
compares two peers with an 88 B logical copy. Check 112 B peak for pages
versus 528 B for a fixed bank including the execution allowance. Reject
stale source and destination stamps independently, a tie at the margin,
a larger bank and extra scratch after quoting. Preserve both versions
on refusal and compare the next reply with an uninterrupted fork.
Change the negotiated route from an 80 B pair to an 80 B block and then
change only the block row limit. Both stale offers must fail with zero
imports. For tensor placement, switch to a cheaper block transfer. Check
the old turn survives and a fresh comparison commits exactly one import.

Run the [buffered generation handoff](../../genai/WORKFLOW_CHECKPOINTS.md#commit-the-move-with-the-first-response)
with an initial source, a paged-to-contiguous transfer and a shared
paged owner. Check request name, input shape, a bank that fits only the
import and cancellation or rejection at the final commit. Both original
versions, unrelated forks, logical counts and live page counts must
survive refusal. On success check this reply, the next reply and both KV
pairs against the uninterrupted fork. Reject replay of the old offer.

Run the [write forecast examples](../../genai/WORKFLOW_CHECKPOINTS.md#budget-for-the-next-kv-append).
With five rows in two-row pages verify peaks of 112 B for one appended row
and 144 B for two. A fresh bank stays at 528 B. An unpriced custom store
must decline an explicit forecast. Advance a sibling after quoting a
shared owner. Reject both generation handoff and tensor placement before
staging, retain the original cuts and check the revised split cost.
Count two writers to the same bare pin in one batch. Only one can reuse
the partial page or contiguous bank.

The [placement tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed/placement.rs)
use synthetic times and a real mixed state transfer. Stay paged at break-even,
reject insufficient headroom and retry after a denied allocation. Replace
a one-row import offer with a full pair between planning and execution.
Reject both additional staging and an increased storage charge before
import. For the same 40 B logical transfer, check a 40 B dense cut and
a 56 B paged cut. Include 8 B of execution headroom and verify that only
dense fits a 48 B limit. Check a 256 B contiguous bank with no live rows
and a shared history with no new KV charge. Compare independent paged
roots with the [actual Host ledger](../../../crates/nxrt-engine/src/managed/storage.rs)
across empty, partial and full pages. On a successful switch compare
the output and both histories with dense execution. Keep the old pages
until the last checkpoint drops.

The [group accounting test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
merges two source groups into one destination group. Check 32 shared bytes,
32 copied bytes and 8 separate carry bytes before any page export. Also
check two empty histories changing owners and a mixed group with 48 bytes
to copy, zero KV tensor staging between pools and an 8-byte retained output.

Inspect the [group estimates](../../genai/WORKFLOW_CHECKPOINTS.md#find-which-group-needs-the-memory)
before import. Compare 80 B of identical logical history with a 512 B
direct bank and a 96 B paged destination using a row loan. Each offer
samples the changing store once. Read it after the store grows, verify
that its original 16 B scratch forecast remains visible and reject the
move. Cover dense pairs, shared owners and a mixed KV and bundle group
without exporting the source for diagnostics.

The [two-program package tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/transfer.rs)
stage a consumer forward before transferring the writer. Cancel after
inspection, publish a local prefix without the switch, then switch and
compare both histories and the aggregate output with a serial branch.
Reject a denied branch and a 39-byte budget before exporting any pages.
At 40 bytes, fail the consumer read after import, reclaim its pages
and retry from the original producer.

The cold restart test saves an authorized cut, drops the program, moves
the archive and starts a separate process with a paged owner. Check the
next output and both slot histories. Reject a wrong deployment, slot,
capacity, damaged payload, truncated file or trailing bytes. A failed
save must preserve the previous file. A second case checks both KV
histories, workflow-owned LSTM and RNG carries and refusal of private
cells. A directory-to-ZIP test reuses one caller digest while varying a
graph operator, external weight bytes and input tensor contents separately.
Each mismatch must fail after the 40-byte marker and identity, before
inventory lengths or payloads. The original ZIP must reproduce the next
output even after replacing the directory seed. Run the Native workflow
file cases alongside them to check the shared envelope and output protocol.

### Execution paths

|Path|What establishes the result|
|---|---|
|Native|CPU programs read page rows directly. Classifier admission, ordinary collection outputs and indexed updates exercise independent capabilities.|
|Converted|Compare managed slots with explicit tensor feedback for attention, convolution, gated delta, RNN, GRU, LSTM, windows and stochastic steps. Unsupported row widths can use tensor lowering before a write.|
|Device fixture|Check feedback bank ownership, replay eviction, recovery, cross-session staging and a local copy decline followed by explicit Host transfer. Check EPContext port order and plugin table compatibility.|
|Rejected|Implicit draws in a closed loop, incompatible slot extents and incomplete API tables fail admission. A failed device copy or uncertain submission cannot be retried as a decline.|

#### Managed engine resources

The [generation checks](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/generation.rs)
bind a shared weight group and one prepared component to the ordinary
Engine API. Compare the generated IDs and both history tensors with five
explicit graph calls. Fork at five rows. The contiguous case copies zero
prefix bytes on first extension and 80 bytes when the second branch
diverges. The paged case shares the two sealed pages, grows past four
initial pages and releases its grant when the last pool handle drops.

The same ZIP runs with the engine's paged or contiguous policy and no
slot overrides. Close the parent, check the child's K and V, extend it and
verify that closing the last branch releases the backing grant. Reject
zero and overflowing page sizes at load. An addressable 32 MiB page on a
16 MiB budget fails on first use without publishing history. A smaller
explicit contiguous bank for that slot admits the same request.

The [HTTP checks](../../../crates/nxrt-server/src/tests/managed_package.rs)
run the default policy with one owner and paged storage with two on the
relocated archive, then contiguous storage on the expanded directory.
Check session forks, isolation and streaming. Block one request at token
selection, finish a second on the peer, disconnect the first and retry.

For paged and contiguous storage, move the package after admission and build
two owners on different threads. Check weight reuse, shared accounting and
different histories under identical session names. Drop the peer and factory,
run again and check that releasing the last owner and its response returns
the Host ledger to zero.

Check the [restore estimate](../../genai/WORKFLOW_CHECKPOINTS.md#estimate-storage-before-restoring)
before creating a receiving session. For Host and Disk, repeat the
estimate on the same point, then restore two groups at the 128 B limit.
For an explicit workflow verify that only the header and inventory have
been read and no page has been allocated. A bad payload checksum must
still fail at restore, leaving the previous version current.

Run the [worker reload example](../../genai/WORKFLOW_CHECKPOINTS.md#reuse-kv-across-a-worker-reload).
After source exit, restore the same pinned history with one shared KV
owner and one fresh page. Check refusal at 47 bytes, success at 48,
and zero additional slot bytes with both original owners. Verify that
`SharedSlots` refuses a different factory even with both owners.

Move an HTTP parent to a second worker after forking. Verify the child
keeps its original placement, the old parent is closed and both branches
continue from the same prefix. Restore a five-row paged history with two
generated tokens to a contiguous bank. Reject insufficient capacity,
truncation and a broken checksum without replacing the destination.
Move two opaque histories with a tensor accumulator at zero logical tokens.
Reject a different external weight before reading the inventory, invalidate
a stale fork plan at the same token count and verify both next outputs.

Fail two Native CPU owners in succession. Drop the first recovery caller
after enqueue. On a third worker, resume from a clone of the restored
point and compare the next tokens to uninterrupted execution. Reject an
independent export of the same turn and a point whose new owner advanced.

With a dedicated seven-page budget two independent sessions pin six pages.
Refuse a private append that needs two more. Verify the cursor, both
history tensors and page count, reset the peer, then compare the retry
against uninterrupted dense generation. Reject a zero width, an initial
pool larger than the Host budget and an unknown slot.

The [component routing checks](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/placement.rs)
keep two placements alive across requests and release both after a late
veto. Also reject a foreign Host owner, an invalid input dimension, a
direct row kernel without a complete graph and a route to a policy step.

On macOS use the build and environment from
[Distributing Metal pipeline archives](#distributing-metal-pipeline-archives).
Route only the output projection of a closed ZIP. Run with ORT disabled.

```sh
NXRT_DRIFT_COMPILE_PARTITION=1 NXRT_DRIFT_METAL_TIMING=1 \
  bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  invoke::slots::workflow::package::generation::placement::generation_metal_projection_with_paged_history \
  --test-threads=1 --nocapture
```

Require one passing test and two `drift-metal inputs=` records, one per
selected token. On M5 Ultra the two dispatches produced the same token IDs
and final K and V as explicit CPU execution. History stays in Host pages.
This check covers mixed execution only.

#### Mixed checkpoint recovery under page pressure

The [mixed workflow](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
saves the first CPU turn, closes the producer and relocates the ZIP. Restore
two independent heads in a two-page pool. Fork the first head and fill
its spare row. Keep that child pinned. A conflicting append from the
original head cannot fit. Check both K/V pairs, both recurrent fields
and both turn numbers after refusal. Drop the peer, retry, verify the
longer child remains unchanged and serialize the second turn. Release
the projected session and all its pages. Restore into a fresh CPU row executor.
Compare both slots at turns two and three and the next output against a
separate dense CPU run. Check that the last call borrowed paged rows.

The default suite runs the tensor path on CPU. For Metal on macOS use the
plugin setup from [Distributing Metal pipeline archives](#distributing-metal-pipeline-archives)
and run the exact hardware case with ORT disabled.

```sh
NXRT_DRIFT_COMPILE_PARTITION=1 NXRT_DRIFT_METAL_TIMING=1 \
  NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
  bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  invoke::slots::workflow::package::mixed::mixed_checkpoint_survives_metal_pressure_and_returns_to_cpu \
  --test-threads=1 --nocapture
```

Require one passing test. Check for Metal dispatch on the fork and on
the successful retry, with no dispatch for the refused step. The CPU
storage probe `invoke::impossible_projection_never_exports_the_history`
separately checks zero additional exports or imports on refusal.
KV storage stays on the Host.

#### Resume an active package without a checkpoint file

The [live resume test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
starts on CPU in a directory and resumes from a separate load of the ZIP.
Sharing the slot owners and processor allocation scope costs zero logical
payload bytes at the first move. Pin the original branch and verify
both versions share a page after the next append. When moving back,
refuse a 55 B
budget for 32 B of KV, 16 B of recurrent fields and 8 B of retained output.
Fill the receiving page pool and fail the last import with a 56 B budget.
Check the original state and retry on a fresh CPU row store. Compare turns,
fields, KV and the next output against an uninterrupted dense CPU worker.

For Metal use the same plugin setup and environment as the preceding
pressure test. Select the exact case below under its built-in host lock.

```sh
NXRT_DRIFT_COMPILE_PARTITION=1 NXRT_DRIFT_METAL_TIMING=1 \
  NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
  bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  invoke::slots::workflow::package::mixed::live_resume_from_cpu_through_metal_back_to_paged_rows \
  --test-threads=1 --nocapture
```

On M5 Ultra with ORT disabled the middle call produced one Drift Metal run,
40 B of Host inputs and 56 B of direct outputs. These are execution bytes,
separate from the transfer budget. KV pages stayed on the Host.

The [package identity test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
also compares canonical checkpoint bytes after resume, including output
cursors. Change the loaded seed, external weights or graph independently.
Each must fail before admitting the transfer.

#### Transfers between paged and contiguous KV banks

The [migration tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)
move 192 B of live FP32 K/V from pages into a 264 B contiguous bank
and then into a 216 B bank. The two heads use different K and V widths.
A 1 B staging grant rules out a temporary pair or even one row. Check
signed zero and NaN payloads bitwise. A 263 B destination grant prevents
the first export. A failure after writing one head refunds the whole bank
and leaves the paged source readable for retry.

Reverse the transfer from an eleven-row bank into three-row pages.
The same 1 B grant suffices for Host tensor staging. The store reuses a
24 B private gather row across both heads. Repeat with two-row source
pages and three-row destination pages under the same 1 B grant. Check
that transfer reads add no provider invocation bytes. Under two owners of
the same pool, verify that 71 B fails and a single 72 B block suffices.
A short second head or pool exhaustion retires all pages of a partial
import. Withdraw a loan after planning and require a new plan before any
allocation. Hold a conflicting reader or writer, then retry. Trimming
the pinned history must fail without changing a previous import.

The [package test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
switches storage after three committed turns. The logical move still costs
72 B including the recurrent carry and output. KV staging costs 0 B.
Discard the first destination forward, check that its 256 B bank is
released, then retry and publish. Compare turn four, both histories,
both recurrent fields and the output with uninterrupted dense execution.
Return to the original pool at 88 B with 0 B of KV tensor staging.
Discarding must refund all pages and keep the bank. Publishing must
release the bank and match the dense reference at turn five.
These are logical payloads and allocator grants, excluding process overhead.

The [tensor fallback test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
uses two heads and different K and V widths. Extend an empty bank, then
append two rows with the three-row parent pinned. Reject a divergent
extension under a one-bank limit. Verify the pinned child and the parent,
release the child, then retry from the parent with a different suffix.
Compare all resulting K and V bytes with dense execution.

For the Metal variant, use the [Drift plugin and bridge](#distributing-metal-pipeline-archives)
and disable ORT. The test takes the shared host lock.

```sh
NXRT_DRIFT_COMPILE_PARTITION=1 NXRT_DRIFT_METAL_TIMING=1 \
  NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
  bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  invoke::slots::workflow::package::mixed::resume_paged_package_on_metal_with_contiguous_history \
  --test-threads=1 --nocapture
```

On M5 Ultra, the initial implementation migrated into one 256 B Host bank
but failed after the first Metal forward when it requested a second 256 B
bank. With verified suffix writes, discard and retry both fit the original
256 B bank budget. Two Metal dispatches each reported 72 B of Host inputs
and 88 B of direct outputs. These execution tensors are separate from the
migration staging and bank budgets. KV storage remains on Host.
The return to CPU previously needed another 32 B of temporary Host
tensors. The same M5 Ultra test now completes both directions with
0 B of temporary KV tensors and checks turn five against the CPU oracle.

#### Publish a provider change with its first turn

The [mixed package test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/mixed.rs)
admits the destination import, then denies the memory needed by its
first graph call. Verify that dropping the failed attempt refunds the
page and leaves the source runnable. With working storage, inspect a
completed private result and cancel at the outer commit. Retry the same
input once on the CPU source. Publish a later turn on the destination.
Check both histories, recurrent fields, turn numbers and outputs against
an independent dense CPU run.

For the hardware variant use the preceding Metal environment and select
`invoke::slots::workflow::package::mixed::metal_resume_can_be_cancelled_after_dispatch_then_retried_on_cpu`.
On M5 Ultra, with ORT disabled, Drift logged exactly two Metal graph runs.
The cancelled result used 40 B of Host input and 56 B of direct output.
The later successful turn used 56 B and 72 B respectively. The retry ran
on CPU. This exercises cancellation after completion, with Host KV storage.

The [multi-turn test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
also checks the LSTM recurrence, two paged KV slots, pending sample and
next Philox block. Reject a short copy budget and invalid feed, rewind a
move, accept only the local prefix and commit a round trip. Verify that
only a published move retires prior replay and parent promotion rights.

#### Move a writer on its first forward

The [two-way tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/moves.rs)
use the C plugin and Native CPU. Upload 20 B, commit a 20 B Host backup
with the first Device result, then lose the next fence. Reject stale and
foreign pins. Veto and cancel separate CPU attempts before committing
epoch 2 from the backup. Verify epoch 3 on CPU without another Device read.

Inject upload, first-fence and backup-read failures. Lose a sibling fence
after a successful forward. Refuse a 19 B input limit and a 19 B Host
allocation grant. Each failure leaves the original writer available.
Retry a cancelled move from one pre-uploaded pin. Check ordinary outputs
and feedback separately on both sides of the switch.

Exercise a Host width of 1, a Device width of 2 and a recovery width of
4 with one live column per row. Refuse 15 B of staging before the first
upload. Cancel after uploading the unchanged 4 B slot and retry with 16 B
of staging. The fixture records 44 B in total, including the cancelled
4 B, the 20 B retry and the 20 B checkpoint. After losing the next fence,
grow on CPU from the checkpoint with 8 B copied, 24 B initialized and
4 B borrowed. Refuse 31 B, cancel after a complete CPU forward, then
commit epoch 2 under a 32 B limit. No further Device bytes move. Reject
a separate graph whose shared dimension disagrees after growth.

Repeat Device → CPU without a Host checkpoint. Widen a [2, 2] FP32
slot to [2, 4] with one live column and keep a 4 B scalar. The plugin
reads 4 + 12 B, including the gap between rows. The final inputs hold
12 B of live values and 24 B of seed values. A 35 B input limit or
physical grant causes zero reads. At 36 B, fail the second transfer and
check that only its entire 32 B destination stays charged. Separately,
cancel after the forward and retry from the same pin. Check 4 B read for
empty prefixes, 20 B for the original shape and 16 B from a committed
Device standby after quarantining the primary. Repeat with an independently
retained replica and no attached standby. Reject an earlier epoch and a fork
without I/O. Drop the caller's pin after planning, read only from the chosen
replica and verify both CPU results at epoch 2.

#### Back the first Device forward before retiring the Host writer

The [first-step tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/moves.rs)
move a 36 B Host cut into a 20 B Device profile. Preserve one live FP32
column per row, fill the new padding and carry the scalar. Upload 20 B,
compute, read 20 B from the primary and upload 20 B to a second runtime
before publishing epoch 1. The bridge reuses at most 16 B of Host staging.
Drop the result, retain the new handle and run epoch 2 on the standby
under a zero transfer limit. Check both versions by explicit download.

The strict C fixture loses the next primary fence before that retry.
Separate runs reject a 15 B grant, fail the second upload and lose
either fence or cancel the ticket after the last copy. Verify the Host
head stays at epoch 0 in each rejected attempt. Cancel another attempt
after the first 4 B checkpoint read, then publish a fresh Host checkpoint
with the replacement Device writer. On Apple Silicon,
`mlx_resident_first_device_standby` checks the successful switch across
two MLX runtimes under one 16 B staging grant. It swaps the primary and
standby twice at epoch 1. Neither swap issues a copy or a flush.

The [rotation tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/standby.rs)
use the C fixture to fail the new primary after all external pins are
gone. Retry on the former primary without moving any payload and verify
both epoch 2 values. Repeated rotations keep two allocations per runtime.
Replacing a Device backup with a Host checkpoint releases the old buffers
after the final fork drops. Removing the checkpoint then frees it after
the final pin drops. Foreign, stale, same-runtime and quarantined backup
choices must leave the previous pair intact.

Lose the backup fence on an independent dispatch after staging a move to
a third runtime. Refuse installation and read pin creation, release the
staged buffers and replace the failed backup with a Host checkpoint.
Repeat for promotion, restore and Host writer takeover. Check that the
Host writer can still advance, and that explicitly removing a failed
backup from a historical pin permits promotion and restore without I/O.
A busy but healthy backup allows read pins. Retry installation after the
other dispatch finishes and verify the original values.

#### Shrink a strided prefix without truncating live rows

The [two-way tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/moves.rs)
shrink FP32 [2, 4] to [2, 2] with one live column, distinct seed padding
and a separate 4 B scalar. Reject three live columns. Compare all four
Host and Device paths against the same first forward. Retain the old pin
and repeat Device → Host from a fork.

| Source → target | Required Host payload | Transfer |
| --- | ---: | --- |
| Host → Host | 16 B | Borrow the scalar |
| Host → Device | 16 B peak staging | Upload 4 + 16 B |
| Device → Host | 24 B through the forward | Read 4 + 20 B |
| Device → Device | 20 B peak staging | Read 4 + 20 B and upload 4 + 16 B |

The second row begins at byte 16. A 16 B read would miss it. Drop a
cursor after reading 20 B, retry and check a single publication. Reject
23 B for Host inputs. In the C fixture, a 19 B staging grant stops the
Device move before I/O. At 20 B, lose the second upload and verify that
its full 20 B workspace stays charged. The MLX test repeats the successful
moves on Apple Silicon with a shared 20 B staging grant and checks release.
The Device bridge uses Host staging.

#### Reuse recovery copies during Device handoff

The [resident standby tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/standby.rs)
use independent plugin runtimes from the C fixture. The counters below
measure transfer payloads after the recovery copy has been committed.
They exclude checkpoint creation, the next graph step and test readouts.

| Destination and available backing | Device readback | Upload | Peak Host staging |
| --- | ---: | ---: | ---: |
| Exact standby, unchanged shapes | 0 B | 0 B | 0 B |
| Different runtime, retained Host checkpoint | 0 B | 20 B | 0 B |
| Wider destination, retained Host checkpoint | 0 B | 36 B | 32 B |
| Third runtime, Device standby | 20 B | 20 B | 16 B |
| Wider third runtime, Device standby | 16 B | 36 B | 32 B |

For an equal-shape switch, fail the first destination fence and continue
on the original program without repair. Switch again to a third runtime
and check both fields and the single epoch advance. Compare direct sharing
with relocation followed by execution. Cancel a completed branch, reuse
its input replica at zero transfer budget, then reject the late result.
After primary loss, abort a 4 B partial upload and retry all 20 B from
the Host pin without staging or a read of the failed device.

Keep the primary busy, then lose its fence. Only a new plan after the
loss may bridge from the standby. Check synchronous and paced Host
snapshots against the original version. Interrupt growth after the 4 B
carry upload. The paused plan must fail before reading the next slot.
Check that the private allocation is released and a new plan reads the
4 B carry plus 12 B covering the live strided prefix from the standby.

Lose the primary fence before both Host checkpoint paths. Check the per-slot
schedule, refusal under an insufficient budget and the first committed
result after growth. Abort a partial growth and verify the retry. For
the shared route, invalidate a second staged installation at the same
epoch. Fail the second upload with a healthy primary and check that
the target is quarantined, the primary receives no read and the original
head can continue. These are simulated device transfers.

For synchronous transfers the first slot needs 4 B. Refuse a seed under
a 15 B Host cap (16 B required) and growth under a 31 B cap (32 B
required). Both must transfer zero bytes, release every new Device
allocation and leave both Host ledgers empty. For growth, reacquire the
original writer. With 32 B available, a lost first upload must retain
the full 32 B even though the plugin saw only 4 B.

With a 32 B managed Host budget, pause a growing transfer after its
12 B source read. Both the allocator and process ledger charge 32 B for
the entire upload destination. A fork cannot start its 4 B read. The
fixture checks that neither endpoint transferred another byte. Drop the
paused transfer and retry the fork. A lost read or upload retains 32 B
in quarantine. A lost forward fence after a completed upload retains
zero Host staging bytes. A synchronous read workspace grows from 4 B
to 32 B under that same cap. Reading 4 B again keeps 32 B charged until
an explicit trim. Trimming during the callback releases nothing.

The lower-level MLX quarantine check also passed on Apple M5 Ultra with
ORT disabled. It executes Add on Metal, injects an error during readback
after submission, checks that the caller's output is untouched and rejects
the next submission.

On the same machine, `mlx_resident_writer_round_trip` uses two independently
compiled MLX programs and a Native CPU session. Cancel a submitted forward,
reserve a replacement before draining and retry from the original Host pin.
The first successful forward commits a 20 B pair and checkpoint. Widen the
second slot from [2, 2] to [2, 4] and reverse output order. Both sessions share a
32 B Host budget for transfer buffers. A 4 B idle readback on the first
session blocks the second session's 32 B request. Release the idle buffer
and retry at the same version. The transition plan uses the checkpoint with 0 B source readback, 36 B upload and 32 B peak
staging. After dropping both programs, continue on CPU at epoch 3. Check
both fields and the original checkpoint. The byte counts describe the
plan, excluding checkpoint creation and verification reads. They do not
measure physical traffic or latency.

`mlx_resident_growth_on_both_writer_moves` passed the same width 1 → 2 → 4
round trip on M5 Ultra with a 16 B managed Host transfer budget and ORT
disabled. Check both pinned versions and zero remaining staging charges.
The same test also recovers directly from both uploaded and computed
MLX arrays without a Host checkpoint. The CPU session funds its own
36 B inputs. The C fixture supplies the lost fence and transfer byte counter.

Restart from a downloaded two-slot state with all 20 B of the shared Host
grant in use. Trim idle memory after upload and verify the first committed
Metal step reads the original values without the Host allocations.

Also run eight recurrent forwards without intermediate Host readback.
At each commit, a fork prevents reclamation of the previous input pair.
Drop the fork and use those allocations for the next pair of outputs.
Compare both final values against the scalar recurrence. A completion
fence alone cannot authorize multiple dependent calls before a flush.
Check that fixed-cycle preparation declines and preserves both loans.

With the [scoped SDK](../../../crates/nxrt-ep-mlx/README.md#build-and-verify)
in `MLX_PREFIX`, build the plugin and run these tests under the host lock.

```sh
bazelisk build --repo_env=MLX_PREFIX //:nxrt-ep-mlx-cdylib //:_nxrt-ep-api-test //:_nxrt-session-test
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1
export NXRT_MLX_PLUGIN_PATH="$PWD/bazel-bin/libnxrt_ep_mlx.dylib"
bazel-bin/_nxrt-ep-api-test --ignored --exact abi::host::tests::mlx_native_device_add_readback_and_quarantine
bazel-bin/_nxrt-session-test --ignored --test-threads=1 mlx_resident_
```

#### When does a recovery copy pay off?

On one Apple M5 Ultra (macOS 27.2.1, MLX 0.32.4), run two Add nodes on
each of two independently compiled sessions. The [probe](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/recovery_probe.rs)
forks a fixed Host state, uploads two FP32 slots (B bytes total), runs
session A, publishes, then advances the same writer again. Both steps
include preparation, enqueue and completion. Save includes the first
publication. Resume includes the second publication. Validate both
epochs and download all values on the first and last iterations outside
the timed intervals. No ORT or CPU operator fallback.

[PluginDeviceIo](../../architecture/EP_PLUGIN_ABI.md) observes two
stream flushes and the initial B upload on every route. Each additional
read or write below reached the plugin in two calls totaling B. Shared
inputs issued zero copies. These are payloads at the ABI, which cannot
tell us how many bytes moved through DRAM.

| Route | Save after A | Resume |
| --- | --- | --- |
| Local control | Publish | A shares |
| Bridge | Publish | Read A to Host, upload to B |
| Checkpoint | Read A to Host | Upload checkpoint to B |
| Standby | Read A to Host, upload to B | B shares |

[Fixed-floor control](resident_recovery.csv). Medians across four rotated processes
per row, 8 warmups then 64 samples per process, observations disabled.
Times in µs. Each column aggregates independently. RSS is the process
high-water mark in MiB including setup, validation and both sessions.

| Bytes | Route | First p50 | Save p50 | Resume p50 / p95 | Total p50 / p95 | RSS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 65,540 | Local | 228 | <1 | 237 / 314 | 462 / 602 | 61 |
| | Bridge | 230 | <1 | 240 / 311 | 469 / 603 | 61 |
| | Checkpoint | 226 | 8 | 221 / 285 | 454 / 573 | 61 |
| | Standby | 230 | 12 | 226 / 287 | 475 / 610 | 61 |
| 8,388,612 | Local | 348 | <1 | 238 / 307 | 592 / 688 | 109 |
| | Bridge | 330 | <1 | 470 / 534 | 801 / 899 | 125 |
| | Checkpoint | 336 | 144 | 325 / 353 | 808 / 861 | 133 |
| | Standby | 335 | 251 | 223 / 256 | 809 / 890 | 133 |

At the larger size, standby moves work before the switch. Total p50
ranges overlap (bridge 786–821 µs, standby 793–841 µs). Choose standby
when resume latency matters and the next session is known. The smaller
case has substantial run-to-run noise. This measures planned handoff on
a healthy device. The fault fixtures above cover failed completion.

##### Automatic Host cache calibration

The [runner](resident_recovery.py) now uses the production default.
Set `NXRT_HOST_ALLOC_CACHE_FLOOR_BYTES=1048576` for the control above.
[Automatic runs](resident_recovery_auto.csv) use the same protocol,
including independent callback checks. For the 8,388,612 B state:

| Route | Resume p50 (µs) | Total p50 (µs) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| Local | 231 | 581 | 114 |
| Bridge | 499 | 858 | 131 |
| Checkpoint | 346 | 853 | 139 |
| Standby | 239 | 858 | 139 |

Before bounding first touches, the large local control with automatic
calibration reached ~607 MiB RSS. In an observation process the peak rose
from 26 to 545 MiB while building the Host seed, before any forward. It
now rises from 26 to 49 MiB. The allocator still sees requests up to
256 MiB. The [probe](../../../crates/nxrt-memory-governor/src/large_alloc_cache.rs)
writes at most 256 locations in the first MiB of each allocation. This
bounds explicit touches. Allocators that eagerly commit memory may
still see higher peaks.

The managed checkpoint allocator separately retained B idle bytes after
the last checkpoint and zero on the other routes. Trimming released all
remaining grants. Run with `MLX_PREFIX` set as above.

```sh
bazelisk build -c opt --repo_env=MLX_PREFIX //:_nxrt-session-test //:nxrt-ep-mlx-cdylib
python3 docs/validation/state-kv/resident_recovery.py \
  bazel-bin/_nxrt-session-test bazel-bin/libnxrt_ep_mlx.dylib /tmp/recovery-new
```

#### Prepared KV graph and runtime fallback

The [package test](../../../crates/nxrt-engine/tests/state_kv_pages/native.rs)
loads an opaque graph and an approved, pre-lowered tensor graph from the
same variant. Repeat with a directory and a single ZIP. Two readers attend
to the first row at capacity 16. At capacity 32 the target misses and the
second session lowers the source at runtime. Check both contexts and the
two-row successor. On Unix the test also replaces the archive path between
source loading and artifact selection. Both reads use the original file.
This exercises portable graph preparation. Hardware binary reload remains
a separate check.

The same suite runs `prepared_file_admission_is_lazy_bounded_and_reentrant`
with a 256 KiB payload in both layouts. Verify that a miss skips file creation,
an oversized member leaves the file empty, and approval can read the same
archive again. Reject a nonempty destination, a negative host verdict, a
verifier error and a ZIP with a corrupted last byte.

The managed workflow check `managed_files_authorize_before_install_and_retry_from_source`
runs both layouts through `StagePreparation::file`. A foreign profile works
without a cache directory. An exact match requires a private directory,
full stream verification and successful installation. Check cleanup on
denial, partial verification and install failure, then retry and verify the
two-step KV history. The installer runs once for that successful build.

`managed_immutable_file_checks_every_worker_and_preserves_conflicts`
opens a directory and a ZIP concurrently against the same private cache
file. Both workers and a later retry must authenticate the full payload.
Check that a different profile touches no cache and that denied approval,
a short file, a final-byte mismatch after 16 KiB and a Unix symlink
cannot replace the winner. Confirm that only the selected file remains.

#### Compiled feedback reuse

When a cached wrapper includes a compatibility sidecar, a Device plugin
registers its hardware before validation. The factory can inspect the
selected device without creating an EP. The [lookup test](../../../crates/nxrt-session/src/epcontext_cache.rs)
covers both explicit selection and plugin enumeration. Discovery failure,
an unsupported factory ABI, a negative verdict, an unknown result or a
callback error causes a miss. Missing validators and an explicit
`EP_NOT_APPLICABLE` leave the final decision to compilation. A Host
interface that hides an accelerator supplies no accelerator descriptor.

The [two-slot test](../../../crates/nxrt-session/src/state/feedback/resident/tests.rs)
seeds an embedded EPContext for one of two additions. A matching sidecar
keeps the wrapper and registers its profile. A wrong device or callback
error withdraws the entry and compiles the source. In all three runs the
stream finishes with the original epoch visible. One publish advances it
to 1 and returns `v = 3` and `x = 4` from seeds 2 and 1. This C fixture
exercises Native discovery, cache reload, compilation and state ownership.
It does not measure a physical GPU or an external compiler.

The same fixture checks explicit in-memory restore. A bad target, missing
validator for a supplied claim, external context or swapped output fails
before dispatch. Retry with the right device, drop the wrapper bytes and
verify both slots publish together. The loader also rejects nested external
tensor references before file resolution.

Restore a 1 MiB binary from an inline attribute and from a mapped sidecar
in separate runs. The mock reads the full borrowed slice. Require total Rust
allocator requests on the dispatch thread below 256 KiB per run. This covers
resolution, grouping and synchronous restore. Graph decoding, mapped pages
and any copies a provider chooses to retain are outside this bound.

Load a source graph with two primaries referencing one compiled sidecar
from a directory and a stored ZIP. Check one mapped payload and matching
stage identities. On Unix replace the archive path before native binding.
The provider must still see the admitted bytes. Reject filename-based
plugin restore, missing files and traversal. Changing only the sidecar to
different bytes of equal length must change the checkpoint binding digest.

Capture a cold whole Device stage and restore its bytes under a fresh
plugin and weight group. Compare the resolver fingerprint and exact
compatibility string. Check independent two-slot publication and no
re-export on a hit. Disk cache conflicts, bad warmup and wrapper size
limits must fail before delivery. Missing output and sink rejection
must fail preparation.

The [clean-process test](../../../crates/nxrt-engine/src/packaged_context/tests.rs)
warms a portable graph and adds just the captured ONNX wrapper to a new
`.nxrtpackage`. Remove the original package and load the result in a child
process with an independently compiled fixture. The receiver matches the
live target and checks the wrapper digest supplied by the parent. The plugin
rejects creation until it has validated the embedded claim, including its
surrounding spaces. The producer publishes `v = 3, x = 4`. With a different
seed the receiver must start at epoch zero and publish `v = 7, x = 12`.
The child then selects the authenticated member with a second compiler
fixture that rejects the old device claim. Require one explicit host
approval, recompile from the package source and check fresh publication
of `v = 5, x = 8`. Append the new compiler profile. Both plugins now receive
the same ordered list. The older plugin must use the first wrapper without
opening the second. The newer one must obtain approval for the first
target's incompatibility and restore the second wrapper without recompiling.
Both publish the same fresh two-slot result. A separate negative test checks
validator errors, unknown results, a missing verdict, mismatched ports,
default rejection, denial of a later candidate and strict direct restore.
The test runs on macOS and Linux.

The [Native package exchange](../../../scripts/conformance/README.md#native-package-exchange)
runs this receiver and the mixed-slot restart on independently built hosts.
The workflow transfers a synthetic checkpoint separately from the immutable
packages. It requires both exact receiver tests to report their state checks.

The [Linux x86-64 producer](https://github.com/justinchuby/nxrt/actions/runs/52241934564/job/161553186303)
at `833ac5af6` shipped four synthetic files to an independent macOS arm64
build. The receiver checked the published exchange digest, verified both
compiler profiles with independent state, then restored the mixed KV and
recurrent checkpoint and checked its next turn. The compiled payload is a
portable fixture. Device-specific binaries still require a matching device
and compiler profile.

The [QNN mock](../../../crates/nxrt-ep-qnn/src/mock.rs) binds both a direct
wrapper and authorized bytes to one group. Check one binary restore, two
retrieved graphs, no extra graph compilation and independent fork, cancel
and retry results. To exercise the FP16 variant on a configured Qualcomm
HTP host with QAIRT installed, run

```sh
cargo test -p nxrt-ep-qnn --test qnn_hardware -- --ignored --exact htp_real_hardware_fp16_and_cross_session_shared_context
```

Require one passing test. An ignored test on another host proves only that
the harness built.

The [lazy projection test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/provenance.rs)
opens a native opaque graph from a directory and a ZIP. One row runs without
artifact access. On Unix, replace the ZIP pathname before the first wider
input. Deny the first authorization and check that the store counters stay
unchanged. Retry against the original open file. A mock provider binds
both updates to graph kernels and resolves their output sizes from tensor
metadata. Compare output and complete K/V bytes to a CPU planning miss
across widths 2, 1 and 2. Require one successful lookup across these calls.

#### ANE feedback banks

The in-process [feedback plan](../../../crates/nxrt-ep-ane/src/feedback.rs)
binds the previous bank directly as inputs and a free bank as outputs.
The caller seeds the first version, stages or submits steps and can read
any immutable version back explicitly. The tests below take the Darwin
host lock and require Apple Silicon with ANE and IOSurface access.

```sh
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort RUST_MIN_STACK=16777216
bazelisk build //:_nxrt-ep-ane-test //:_nxrt-ep-ane-test-transformer
bazel-bin/_nxrt-ep-ane-test --ignored --exact --test-threads=1 --nocapture \
  specialize::tests::resident_history_and_linear_attention_match_host_feedback \
  specialize::tests::reordered_slots_borrow_original_surfaces_with_one_free_bank \
  specialize::tests::fixed_banks_cross_compiled_transitions_under_one_authority \
  specialize::tests::fixed_invocation_reuses_only_exact_snapshots_across_private_frames \
  specialize::tests::opaque_fp16_fields_share_one_publication \
  feedback::pending::tests::delayed_completion_holds_both_banks
bazel-bin/_nxrt-ep-ane-test-transformer --ignored --exact --test-threads=1 --nocapture \
  feedback::resident_feedback_keeps_pinned_versions_across_abort_and_reuse \
  feedback::async_feedback_isolates_cancelled_and_replacement_writers
```

On Apple M5 Ultra, `fixed_invocation_reuses_only_exact_snapshots_across_private_frames`
uses two FP16 fields and one input and output of 32 bytes each. The first
call uploads a 64-byte seed. Continuing from both returned fields uploads
zero state bytes. Discarding the candidate or restoring a prior fork requires
another 64-byte seed. Three consecutive forwards in one private frame
produce scores 30, 41 and 54. Each transfers 32 input and 32 output bytes.
State readback totals 64 bytes at finish, down from 192 bytes for three
individual calls. Starting from that cut, Add → Mul → Add across two
compiled components produces 69, 1141 and 1160 with zero state uploads
and one 64-byte final readback. A fresh frame on Mul consumes the Add
cut with input −18 and returns 1140. The next frame on Add consumes the
Mul cut with input 2 and returns 1163 despite an older local replica.
Neither uploads state. Mul reads back 64 bytes on finish and dropping
the Add frame reads none. After ANE teardown the CPU sibling resumes the earlier cut with score 69. These are
logical payload counts from a functional test.

The same hardware check parks both feedback instances while retaining
the Host cut and compiled factories. On M5 Ultra the process manager and
funding ledger both move from 196,608 B to zero for feedback allocations.
At 98,303 B, reacquiring Add fails without any payload transfers or leaked
grants. At 98,304 B only Add resumes. It uploads the 64-byte checkpoint
and returns 1163. Restoring the full budget lets Mul borrow the new bank
and return 1159 without another upload. Teardown returns both counters
to zero. These counts exclude compiled code and driver memory.

With `OnDemand` the same test prepares Add and Mul under a 1 B feedback
limit. Both start without a pool. A denied Add call transfers zero bytes
and leaves both factories available. Raising the limit to 98,304 B lets
Add produce 69 while Mul stays unbound. Parking Add returns both counters
to zero. The portable test
`fixed_package_defers_all_pools_until_invoked_and_retries_first_bind`
also verifies that an unsupported factory never invokes eager compilation
and a failed first bind leaves the relocated package ready for retry.

With `Scoped`, Add → Mul → Add returns the same 69, 1141 and 1160 with
a 98,304 B feedback grant limit. Both counters show one pool after each
step and zero after finish. Each switch adds a 64 B read and a 64 B seed.
Two consecutive Add calls in an abandoned frame upload only once and
release the pool without readback. A standalone call also releases the
pool on return. These figures cover the test's feedback buffers only.

`scoped_package_releases_before_switch_and_retries_from_the_published_cut`
checks one bind per chain, a failed field read and a refused second bind
after a successful private readback. Neither failure advances the turn.
`scoped_switch_checks_owners_and_preserves_retained_peer_reuse` checks both
directions across a scoped boundary, including owner mismatch before
readback. The next retained pair can still share its bank directly.

The portable package check `fixed_package_maps_reversed_successors_and_retries_a_failed_readback`
loads a relocated archive with two same-schema slots and a mock compiler.
Each turn feeds the first score into a second invocation with a single
state readback. A fault after copying the first field preserves both
published scalars. Retrying starts from the previous Host cut and advances
exactly one turn. `private_slot_frame_flushes_at_consumer_changes_and_discards_failed_chains`
also checks the Device → Host → Device sequence and malformed follow-up feeds.
The two-component package repeats the fault and retry with the logical slots
swapped between ports. Two complete turns need only the initial upload.
Injected failure displaces the last replica, so retry uploads the intact
published tuple once. Frame tests cover partial overlap, EP decline via
Host, foreign owners before provider access and receiver budget failure
before dispatch. `fixed_frame_resumes_only_exact_peer_snapshots_across_turns`
also abandons a peer, retries from a cloned slot map and combines two
different cuts to force an upload. Parking the package and denying the
last component's rebind leaves both slots and the turn unchanged. Retry
provisions only missing pools. The raw invocation test
`parked_fixed_invocation_rechecks_capacity_and_keeps_a_retryable_factory`
also checks an unsupported factory and an oversized replacement pool.

On Apple M5 Ultra, `fixed_banks_cross_compiled_transitions_under_one_authority`
also completes an asynchronous forward with only one free bank and
32 bytes of protected Host output. Cancellation before publication keeps
the previous FP16 output and both original fields. The synchronous retry
publishes fields 5 and 35 with output 37, matching an independent program.
The free bank returns after the branch drops.

On Apple M5 Ultra, build `26B131`, the following are allocation sizes
reported by IOSurface. Bank bytes include all versions. Staging covers
ordinary I/O. Neither column counts the compiled model or driver storage.

|Graph and port type|One logical state|Banks|Bank bytes|Staging bytes|
|---|---:|---:|---:|---:|
|CausalConvWithState FP32|128|2|32,768|32,768|
|LinearAttention gated delta FP32|1,024|2|32,768|98,304|
|Two linked additions and a reader FP16|64|3|98,304|32,768|
|Two linked additions and a reader FP32|128|3|98,304|32,768|
|Same FP32 graph with two staging lanes|128|3|98,304|65,536|

For the first two graphs select opaque `StateRead` and `StateReplace`
ports via `FixedBundleProgram::select`. The default ANE instance declines
FP32 ports. The second instance explicitly allows FP16 compute. Compare
eight successive outputs and
the final state to separate tensor-only ANE calls that read and upload
the history each step.
All values matched exactly. The resident path binds the state surfaces
directly across seven intermediate boundaries. This removes 1,792 and
14,336 logical bytes of explicit state copies respectively (seven reads
and seven writes). Physical bus traffic and latency were not measured.

On M5 Ultra, `reordered_slots_borrow_original_surfaces_with_one_free_bank`
binds two same-schema FP16 slots to opposite inputs on sibling instances.
A shared read returns (7, 3) for source (3, 7). Sharing back restores the
original order. With one free destination bank, the asynchronous step adds
2 to the first input and multiplies the second by 2. It finishes after the
target program is dropped. Before that finish, a second receiver borrows
the same bank in its original order. Drop both programs and finish the
second request first. It publishes (7, 28) on its fork. The first request
still commits (9, 6). In the original
slot order a synchronous step then produces (8, 18). Both handoffs report
64 shared bytes and run with zero staging and upload allowances. Explicit
test readbacks check the values. The original pin remains (3, 7), and
releasing the last pins returns both funding counters to zero.

For the cross-program test, two independently compiled FP16 graphs share
an ordered pair of fields and a single physical funding authority. Each
computes `c = x + a`, updates `d` from `c` and `b`, and returns `x + d`.
The writer starts at (1, 4) and moves twice without uploading either input.

|Step|Update|Input|Next pair|Output|
|---|---|---:|---|---:|
|1|Add|2|(3, 7)|9|
|2|Multiply|2|(5, 35)|37|
|3|Add|1|(6, 41)|42|

Step 2 has one free destination bank. It goes to the private successor.
Cancel a submission with input 3 and transfer the wait to a drain.
Cancel a second submission and reserve its replacement before finishing
the old one. Verify the cancelled finish leaves the sentinel output and
the original pair untouched. Retry with input 2 and publish at epoch 2.

A separate funding authority declines sharing. With one free bank it
rejects the Host bridge before readback. With two free banks it stages
a 64-byte checkpoint and produces the same 37. Discard that result
without advancing the source. Compare both fields and the output of
the shared path against a separate explicit checkpoint and upload.
With a prepared independent input occupying one bank, submit with zero
transfer allowance, release the caller's pin and cancel after completion.
Check the original writer and both free destination banks. On a separate
fork force a 64-byte checkpoint upload even though sharing is available.
Compare both committed fields and the output with the reference.
All grants return to zero. The IOSurface unit test also rejects a stride
mismatch in just the second field and an allocation short by one byte.

The FP16 opaque test first offers a 4 KiB budget. The logical state fits,
but the minimum staging and bank allocations exceed it. With sufficient
space, discard a completed request, then publish two asynchronous steps.
Check the previous pair before each publication and read the final pair
after dropping the program. Reject a 63-byte transfer limit for the
64-byte pair. Bind a sibling from the original prepared projection
after dropping the producer. Give one bank to another request. Share the
original pair (5, 12) without taking the last free destination bank.
Both synchronous and asynchronous calls with input 2 produce output 21.
The private successor contains (7, 19). Discard it and verify the old
epoch is unchanged. This avoids the explicit 64-byte upload and keeps
one bank available for the output. These are logical payloads and bank
counts. The test also exports a Host checkpoint for the independent
transfer path and does not measure bus traffic or elapsed time.

Upload the same epoch into the last bank. Check that the free bank
count falls from two to zero while the lane stays free. Verify that
another upload fails. Transfer the writer onto the prepared bank,
move to Host and return to that bank at the same epoch. Check snapshot
identity on both moves, the other request's values and unchanged funding
of 131,072 bytes including the old pin. Release both banks and reuse the
Host checkpoint for CPU execution. Verify CPU output 21 at epoch
3 and ANE output 30 at epoch 4. Prepare a 64-byte Host standby before
publishing epoch 4. Cancel a later submission and retain its drain.
With both banks and the lane busy, stage CPU output 41 from the standby.
Cancel before publication and verify the ANE writer remains at epoch 4.
Export a fresh 64-byte checkpoint from that standby. Fork the copy on
CPU and check output 41. Refuse upload while the
drain holds the second bank and the lane. While both banks are still
pinned, let an independent fixed parent accept its CPU child on Host.
Check that the same Host allocation backs the new epoch. Drain on a
worker, upload a child of that Host version into the only free bank
and promote it back to ANE. Check bank identity and the complete pair
(11, 39). Release the branch and verify one bank and one lane are free.
Upload the original
child into the freed ANE bank and verify (11, 39) while the parent
remains at epoch 4. Promote to epoch 5 and verify the Host allocation
is shared. Reject takeover by the child or the stale parent. Resume from
the promoted standby and commit CPU output 54 at epoch 6. Move back
only after the first successful ANE forward. Check fields (15, 67),
output 69 and a matching Host standby at epoch 7. Hold both banks and
the lane, fork from the Host checkpoint at epoch 2 and reproduce 21
and 30 on CPU. Accept both steps together at epoch 8 and verify the
next output is 41 before draining the device. The old pin
still reads (5, 12). Submit it through a shared pin and drop both pins.
The outstanding drain retains the original 32,768-byte bank alongside
98,304 destination bytes. Waiting on the drain releases the original
grant and restores both destination banks and the lane.

The CPU/mock matrix races cancellation against a writer change 64 times.
Check that exactly one handle can advance and that the receipt agrees.

The [mixed chain](../../architecture/STATE_OPERATORS.md#one-commit-for-a-chain-of-host-and-fixed-programs)
in `opaque_fp16_fields_share_one_publication` starts a Host fork at (5, 12)
on M5 Ultra. CPU, asynchronous ANE, synchronous ANE and CPU each use
input 2. The ANE outputs are 30 and 41 and the final CPU output is 54. One 64-byte
upload seeds the chain. The second ANE step shares the first result without
transfer allowance. A 64-byte readback releases the final bank. Both banks
and the lane are free before publication. The fork advances once and the
original writer remains unchanged.

The same test links an ordinary ANE output directly into the CPU input.
With a fresh fork at (5, 12) and input 2, ANE returns 21 and (7, 19).
The 96-byte Host result frees both banks and the lane before CPU runs.
CPU consumes 21 and both fields, producing 68 and (28, 47). Check that
the original fork pin remains current until one publication at epoch 1.

Link both edges on a fresh fork. CPU produces 21 and (7, 19). Charge a
96-byte upload for the 32-byte ordinary tensor and the two fields. Finish
ANE after the CPU inputs have left scope and check its result of 68.
Return all 96 bytes and release both banks before the final CPU call.
Expect 211 and (96, 143), one published epoch and no intermediate receipt.

The same M5 Ultra test links two separately bound ANE instances under a
single Host ticket. For the direct route, cancel one attempt after the
second submit. Check that both lanes and both candidate banks stay
pinned until drain, then return to the pools. Retry from (5, 12) and
input 2. Across both forwards, check 64 seed bytes, zero state readback,
32 ordinary input bytes and 32 final output bytes before checkpointing.
A 31-byte final output limit rejects the result before reading either
payload and releases both programs' leases. On retry, read the named
output and explicitly request a 64-byte standby. Drop the consumer
program before publishing. Check output 68 and state (28, 47) at epoch 1.
Move write authority to the standby, release the last device pin and
feed the returned output to the CPU graph. Expect 211 at epoch 2 with
no further ANE transfers.

The session mock fails an accepted consumer at completion and after
the first of two output writes. It cancels during completion and races
a ready result against a replacement writer. Only the retry may return
named results. The ANE completion-channel test injects a synchronization
error for immediate delivery, deferred output collection and a movable
drain. Both banks and both lanes stay leased until retirement. The
separate hardware event test delays actual completion. These checks
do not simulate physical device removal.

The same test exercises `then_with_fallback` with a 64-byte state and
32-byte frame. Check EP counters between producer and consumer, excluding
the seed and the final result. The table gives logical bytes on M5 Ultra.

|Consumer|Shared|Readback|Upload|Peak Host staging|
|---|---:|---:|---:|---:|
|Compatible peer|96|0|0|0|
|Same instance with one lane|64|32|32|32|
|Independent funding domain|0|96|96|96|

The single-lane path reads the frame before reusing its lane. Both bridge
paths reject either limit one byte short with zero intermediate copies.
Pin one destination bank in the independent instance and check refusal
before readback even with sufficient byte limits. Each accepted route
returns 68. The two staged attempts are discarded and must leave the
pinned head unchanged. The mock suite also rejects a submission fault
and cancellation during negotiation without attempting Host fallback.

For comparison, with explicitly selected Host staging the first submission uploads
64 state bytes and 32 input bytes, returns 32 ordinary bytes and keeps the
successor on ANE. The second submission borrows that bank and consumes
the 32-byte result as its input. Check the EP's completed Host copy
counters before diagnostic reads. The second step copies 32 bytes in
each direction for ordinary I/O and zero state bytes. The producer has
one free bank until completion, then two. Check output 68 and state
(28, 47) at a single new epoch. These logical counters exclude driver
traffic. The [mock tests](../../../crates/nxrt-session/src/state/region/fixed/tests/host.rs)
also reverse slot order, reject either short budget, discard a private
standby and prevent a cancelled result from reaching the next program.

The deterministic tests also refuse a short readback limit, a partial
group and a second transfer without allowance. Inject source loss,
cancellation during readback and failure while finishing the second
submission. Check that the old head is still pinned, retry at the same
epoch and publish only the final result. A private standby must allow
the retry's next transfer even after its producer goes offline.

Run two Host invocations under one fixed reservation and preserve an
untouched slot. Reject stale or foreign checkpoints, missing slots and
partial device returns. Cancel during upload and after dispatch, then
retry against the same version. Promote a nested branch from Host to
fixed and back to Host one edge at a time. Reject skipped generations,
foreign owners, partial resets and promotion into an advanced parent.

The CPU/mock matrix tests two slots in reversed port order. With a
32-byte payload a 31-byte staging or input limit, a missing lane or
one spare bank prevents all reads. A retained checkpoint needs only
32 bytes of input allowance. Cancellation during readback prevents
upload, and cancellation during upload prevents forward dispatch.
Cancel a completed private step and reserve the same epoch again. Reject
the old publication and publish the replacement with a Host standby after
dropping its program. Check local drain refusal, discard and failed
standby preparation all release the reservation.

Simulate source loss after saving a Host checkpoint. Reject an insufficient
upload limit, inject an upload failure and retry without another source
read. Test explicit replicas with direct sharing, a retained Host copy
and a fresh readback from the selected replica. Reject same-epoch siblings,
stale cuts and foreign slot owners. The ANE tests exercise these transfer
routes on one machine. Only the mock injects physical read failure.

With three banks and one lane, hold a submission and seed the spare
bank while the lane is busy. With two lanes, verify that even a completed
but unread result holds both leases. Finishing it releases the lane
while the resulting snapshot retains its bank.

Separately round-trip FP16 and FP32 negative zero, a subnormal, infinity
and a NaN payload through a Host checkpoint without arithmetic. Compare
the raw bits, including FP32 ports with FP16 compute enabled.

`bazelisk test //:nxrt-session-test` also exercises reordered slots,
foreign owners, incomplete groups, upload failure and a competing
commit during upload. The late upload must lose without retiring
the current writer. Reject a short standby budget before reading, fail
a readback and cancel during a successful read. Only a replacement
writer can commit. Retrieving the prepared copy must never reread the device.
Replicate an earlier pin while its child writer is busy. Reject a sibling
fork point and stale promotion. Reuse the same Host storage across a new
fork while keeping the three lineages distinct.

The IR tests cover reversed equal-schema outputs, ambiguity, dynamic
fields and a mixed graph whose KV guards must survive tensor fallback.

The [two-slot case](../../../crates/nxrt-ep-ane/tests/transformer/feedback.rs)
uses reversed input order and an ordinary output between the state outputs.
Reject a budget one byte below the allocation. Cancel a completed candidate,
advance two branches, exhaust the pool, release a pin and resume. Destroy
the program and use a saved pin to restore explicitly into a different
plan. Direct use of a foreign bank must fail before dispatch.

For asynchronous execution, cancel the first ticket, resubmit from the
same version and overwrite host inputs. Collect the replacement before the
old result. Only the replacement can publish. Exercise exhaustion, discard,
abandonment and completion after plan destruction. Separately, delay an FP16
request with an IOSurface shared event and verify that a timed wait leaves
both banks pinned after the caller releases the base. Repeat with a
drain on another thread. Verify that the worker can poll before the event
is signalled and that both bank grants survive program destruction.
The hardware-free
`failed_fence_refuses_candidate_and_returns_leases` test injects a completion
error. The session test `movable_drain_reports_late_failure_and_local_decline_preserves_finish`
checks asynchronous error context and a thread-affine decline. These
checks establish ownership and ordering, with no assumption
about concurrent device execution.

The funded run uses one Host memory authority for overlapping plans.
On the local M5 Ultra the 64-byte FP16 state needed two 32 KiB banks
and a 32 KiB staging lane. Dropping the plan with one version pinned
retained 32 KiB. Compiling a replacement failed at 131,071 bytes and
succeeded at 131,072 bytes. Check both the process and Host counters
against IOSurface allocation sizes. These numbers exclude Host copies,
compiled programs and driver allocations. They measure buffer capacity,
with no claim about process RSS. The shared-event test also destroys
the plan before releasing the device. Both banks stay charged until
completion. Finishing keeps only the readable successor. Discarding on
the worker releases both banks.

For a separate checkpoint test within `opaque_fp16_fields_share_one_publication`,
charge both IOSurfaces and CPU checkpoint buffers to the same process and
Host ledger. The two banks and staging lane use 98,304 bytes. A process
limit of 98,367 bytes refuses the second 32-byte field and both counters
return to 98,304. At 98,368 bytes the same version exports and restores
bit for bit. After dropping the program and the source checkpoint,
the restored version retains one 32 KiB bank and its 64-byte Host standby.
Release it and trim idle CPU storage to return both counters to zero.

The [session tests](../../../crates/nxrt-session/src/state/region/fixed/tests.rs)
also inject an EP failure after writing the first of two slots. Check that
no failed destination enters the idle cache, retry from the same pin and
verify both fields. Reject incorrect logical byte counts even for a
device-only program with no checkpoint bindings.

#### ANE cross-program handoff

One repeated handoff used to spend more time creating and releasing
request mappings than copying the same state through Host memory. The
source bank and receiving program now keep one peer each. The first to
switch peers or go away releases the cache, before its own grants can
expire. The binding still matches the entire ordered set of IOSurface IDs.
An outstanding submission holds its own request and resource leases.
A cache entry holds no bank pin and cannot block pool reuse.

Run on Apple Silicon macOS. The [runner](ane_handoff.py) takes the shared
Darwin lock for the full sweep. Use a new output directory.

```sh
bazelisk build -c opt //:_nxrt-ep-ane-test
python3 docs/validation/state-kv/ane_handoff.py \
  bazel-bin/_nxrt-ep-ane-test /tmp/ane-handoff
```

The [probe](../../../crates/nxrt-ep-ane/src/specialize/tests/handoff.rs)
alternates two independently compiled opset 29 graphs with two banks and
one lane each. One opaque bundle holds two FP16 fields of shape
`[1, 64, 1, W]`, W = 16 or 512. Each step computes `a' = a + x`,
`b' = b + a'` and returns `x + b'`. Start with zero and a repeating
1–31 ramp. Alternate +1 and −1 inputs. Check every output element
against exact integer arithmetic, all epochs, the final fields, the
admitted route and the successful Host copies at every step. Require
all grants to return after teardown and trimming idle buffers.

- **Fresh** uses a new private request cache on every borrowed dispatch
  (test-only control). **Shared** uses production reuse. Both share a
  funding authority. For 120 steps these create 120 and 2 private caches
  respectively. This counts cache creation, not driver requests.
- **Bridge** uses different authorities, so each step reads and uploads
  the state. **Standby** also separates authorities but saves each
  successor before publication. It uploads the saved checkpoint next time.
  Both copy twice the logical state per step. Fresh and shared copy no
  state. All four copy one ordinary input and output totaling one state
  payload per step. Counts exclude seeding, final inspection, layout
  padding and physical bus traffic.

[32 fresh processes](ane_handoff.csv), Apple M5 Ultra, 96 GiB, macOS
27.2.1 build 26B131, Bazel 9.4.0 opt, base `664b152a9` plus this change.
Each route occupies each position once per size. After 20 warmups, time
100 steps. Entries are medians of four per-process percentiles, in µs.
Total covers reservation through publication. Submit includes planning,
synchronous transfers and enqueue. Wait blocks for a completion signal.
Finish includes result collection. Save includes optional backup and
publication. Phase medians need not sum to total.

|State|Route|Submit p50|Wait p50|Finish p50|Save p50|Total p50|Total p95|Total p99|Peak RSS MiB¹|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|4 KiB|Fresh|189.8|141.8|25.5|0.1|363.4|541.0|957.0|18.32|
|4 KiB|Shared|52.4|138.6|2.2|0.1|195.8|222.5|412.9|18.35|
|4 KiB|Bridge|59.5|141.3|2.2|0.1|205.0|243.8|771.8|18.67|
|4 KiB|Standby|55.6|138.1|2.2|3.8|203.4|228.2|810.1|18.67|
|128 KiB|Fresh|181.8|134.4|25.2|0.1|347.5|426.8|860.0|19.06|
|128 KiB|Shared|53.1|138.9|3.2|0.1|196.3|225.2|601.9|19.13|
|128 KiB|Bridge|62.0|146.1|3.2|0.1|214.5|240.4|708.1|19.59|
|128 KiB|Standby|56.7|141.6|3.3|6.6|209.9|236.0|660.6|19.66|

¹ Median process maximum RSS from Darwin `time -l`, including setup.
The two IOSurface pools together require 192 or 768 KiB of grants.
The Host limits admit exactly those pools plus zero, one (bridge) or two
(standby) state payloads. The two standby copies overlap before commit.
In these runs bridge and standby retained one payload idle at the end.
These counters describe funded allocations. They do not measure total
driver residency. RSS differences are too small to claim memory savings.

Repeated shared p50s ranged from 192–202 µs and 188–204 µs respectively.
The improvement over fresh mappings came mostly from submission and
finish. The 128 KiB shared path avoided 256 KiB of state copies versus
bridge per step. The two paths' latency difference was much smaller than
the cost of recreating mappings. These are single-lane small graphs.
No full-model throughput or multi-peer overlap is implied.

Two-program preparation including compilation and binding took 12.4–70.4 ms,
seed 9–82 µs and the first transaction 476–784 µs. System caches may persist.
The runner checked the binary digest before each process
(`d352c129b831441986281145842cd66383c2c0a63dc569dcf21397487369c4fe`),
held `/tmp/onnx-genai-hostlock-darwin.flock`, saw no active compiler
or swap events and sampled 0% GPU utilization before each run. The lock
coordinates participants. GPU sampling does not establish ANE idleness.

#### ANE readback

On Apple Silicon macOS, run the following in isolation. The test takes the
Darwin benchmark lock after the release build.

```sh
cargo test --release -p nxrt-ane-bindings --lib -- --ignored --exact \
  tensor_data::transfer_tests::completed_fp16_readback --nocapture --test-threads=1
```

The binding runs an FP16 ReLU on the ANE with shape `[1,128,1,1024]`.
Each completion yields one contiguous 256 KiB output. Read it twice in
alternating order. Direct readback writes into caller storage. Staged
readback allocates a 256 KiB temporary with `read_bytes` and copies it
to the same destination. Both paths use the same binding revision.
Change an input each step, fill the destination with a sentinel before
each read and compare every output byte after timing.

Local M5 Ultra, macOS build 26B131. Three runs of 10 warmups and 100
measured submissions each. Times in microseconds, p50 / p95 per run.

|Phase|Run 1|Run 2|Run 3|
|---|---:|---:|---:|
|Submit|47.9 / 54.7|51.0 / 74.9|47.1 / 60.6|
|Wait for completion|120.1 / 135.5|109.0 / 125.0|123.3 / 134.0|
|Direct read|5.5 / 6.5|4.8 / 6.5|5.0 / 7.1|
|Staged read|10.0 / 11.3|9.7 / 12.1|10.2 / 12.3|

These are warm binding costs. Compilation, allocation of reusable storage,
input writes and validation are outside the timed sections. Wait includes
host synchronization. The probe measures neither model throughput nor
physical bus traffic. For layout coverage, run
`bazelisk test //:nxrt-ane-bindings-test //:nxrt-ep-ane-test`. The tests
check scalar addresses, padding, lock refusal, Host offsets and strides,
uninitialized outputs, NaN restoration and exact state bits.

#### Rebinding a loaded ANE model

The opaque FP16 test above keeps a `PreparedFixedBundle` after dropping
the original execution instance. Bind the same projection while an older
bank is pinned and check refusal at one byte below the required overlap.
For the final bind, drop all prior banks and observe zero Host grants
while the prepared object is still live. On another thread, change to
three banks and two lanes under a new slot and owner. Require refusal
one byte below the new budget. At the exact budget, issue two requests,
drop the instance and collect in reverse order. Expect 25 then 23,
followed by zero retained grants after releasing the last seed.

Run this binding test to check the lifetime of the mappings themselves.

```sh
bazelisk build //:_nxrt-ane-bindings-test
bazel-bin/_nxrt-ane-bindings-test --ignored --exact \
  executable::private_requests_share_code_but_release_mappings --test-threads=1
```

On Apple M5 Ultra the two instances shared the loaded program and
procedure. The same surfaces reused one request within an instance but
produced distinct mappings across instances. A weak reference to the
first mapping expired when its instance dropped, with the second instance
and prepared executable still live. An initialized graph variable rejected
reuse. This checks process-local binding isolation. The compiler cache
test below covers a separate cross-process path.

#### ANE system compiler cache

On Apple Silicon with access to AppleNeuralEngine and IOSurface, run the
[feedback test](../../../crates/nxrt-ep-ane/tests/transformer/cache.rs)
with the matching trusted plugin. The parent takes the Darwin lock.

```sh
bazelisk build //:nxrt-ep-ane-cdylib //:_nxrt-ep-ane-test-transformer
export NXRT_ANE_PLUGIN="$PWD/bazel-bin/libnxrt_ep_ane.dylib"
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort RUST_MIN_STACK=16777216
bazel-bin/_nxrt-ep-ane-test-transformer --ignored --exact \
  cache::system_cache_reloads_graph_without_request_state --test-threads=1 --nocapture
```

Five processes use the same static opset 29 graph computing
`next = Conv(x, filter) + prior`. A fresh diagonal filter establishes a
cold control without deleting shared cache entries. Require a strict miss,
warm with runtime compilation enabled, reload in strict mode, negate one
coefficient and require a miss, then reload the original in strict mode.
Strict mode requires a positive system cache query and successful load.
It cannot invoke the binding's compiler path.

Each successful process requires one exclusive ANE partition, FP32 ports,
explicit FP16 compute and zero fallback. It starts with a different
history, aborts one complete forward, advances two forks independently
and resumes the first fork. Check every state element and the original
pin exactly. Values are representable in FP16.

All five checks passed on Apple M5 Ultra, OS build `26B131`, plugin SHA-256
`58960f4f4b8a2ff2a4d79b075fac4ec946a0b358e5959d40434cd00536fcb701`.
This covers local reuse of an entire compiled feedback graph. MIL lowering
and surface binding still run. The system cache supplies no distributable
binary through this API. Cross-host replay and a damaged system entry
remain unverified.

#### Distributing Metal pipeline archives

On macOS, set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the absolute path of a
trusted [Drift Metal bridge](../../../crates/nxrt-ep-drift/README.md#selecting-a-packaged-metal-pipeline-archive)
with binary cache diagnostics and the cache name query. Use a private
workspace under trusted ancestors. The probe takes the Darwin host lock.

```sh
bazelisk build //:nxrt-ep-drift-cdylib //:_nxrt-engine-test-state_kv_pages
mkdir -p target
export NXRT_TEST_PRIVATE_ROOT="$PWD/target"
export NXRT_TEST_PLUGIN_PATH="$PWD/bazel-bin/libnxrt_ep_drift.dylib"
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort RUST_MIN_STACK=16777216
bazel-bin/_nxrt-engine-test-state_kv_pages --ignored --exact \
  replica::dispatch::probe::prepared::metal_pipeline_distribution \
  --test-threads=1 --nocapture
```

Run four child processes. Start cold from a portable graph, then stream
the Metal archive from its file into a new `.nxrtpackage`. Request a
deliberately mismatched device identity and run the same package from
source in a separate cache directory.

Both matching receivers use the same initially empty private directory.
Each derives its target locally and opens the graph and prepared index
from one pinned archive. During session construction,
`SessionResources::ep_context_candidates` checks an unavailable profile
before the matching `StagePreparation::immutable_file` policy. Require
one successful authorization per build. The first session verifies the
archive digest and installs it before compilation. The second verifies
the packaged bytes again and checks the existing file for exact equality.
Require the same pipeline counters and unchanged file digest on both runs.

Each child rebuilds the graph and runs four FP32 forks from a shared
19-row prefix. Check both attention readers against the scalar oracle,
all K/V values and the unchanged parent. Require one Metal dispatch per
fork. Read the last cumulative pipeline counters in each process.

On Apple M5 Ultra (OS build `26B131`) the archive occupied 68,288 bytes.
Cold and incompatible runs each missed four pipelines. The matched run
loaded one archive with four hits and zero misses. This covers host-directed
pipeline reuse on one machine. Whole-graph compilation and cross-device
portability require separate evidence.

|Binary|SHA-256|
|---|---|
|Drift plugin|`8ec0418b2f3e63bc8b51d1d381f6b9865d675d3b1ec7c1b7dc035e28e0ae29a5`|
|Metal bridge|`a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d`|

##### Independent producers and receivers

Use the same test binary and setup above on each host. Supply each host's
own trusted plugin and bridge. Run the producer first. The export needs
a new path on the private test volume. Transfer the package separately
from the two trusted digests printed by the test. A digest obtained
alongside an untrusted download cannot authorize executable code.

```sh
probe=bazel-bin/_nxrt-engine-test-state_kv_pages
case_name=replica::dispatch::probe::prepared::metal_pipeline_distribution
NXRT_TEST_METAL_EXPORT="$PWD/target/a.nxrtpackage" \
  "$probe" --ignored --exact "$case_name" --test-threads=1 --nocapture

# On a receiver expected to hit, use the package and pipeline digests from A.
NXRT_TEST_METAL_IMPORT="$PWD/target/a.nxrtpackage" \
NXRT_TEST_METAL_PACKAGE_SHA256="$package_a" NXRT_TEST_METAL_EXPECT="$pipeline_a" \
  "$probe" --ignored --exact "$case_name" --test-threads=1 --nocapture

# On a different target B, verify source fallback and add its warmed profile.
# Omit the export variable to test only the miss.
NXRT_TEST_METAL_IMPORT="$PWD/target/a.nxrtpackage" \
NXRT_TEST_METAL_PACKAGE_SHA256="$package_a" NXRT_TEST_METAL_EXPECT=miss \
NXRT_TEST_METAL_EXPORT="$PWD/target/ab.nxrtpackage" \
  "$probe" --ignored --exact "$case_name" --test-threads=1 --nocapture
```

Repeat the hit command on both receivers with `ab.nxrtpackage`, its **new**
package digest, and each receiver's expected pipeline digest. The probe
checks a bounded private copy and the exact locally generated graph before
dispatch. It derives the graph and weight identities from that snapshot.
The local bridge supplies the cache basename, including the device registry
ID, OS build and Metal language version. No sender path is used.

On a hit, the first model execution must load one archive, record hits
and have zero pipeline misses. `cold_misses=skipped` means no control graph
ran on the receiver. A changed plugin, bridge or device identity must
miss. A miss runs the packaged source once and can reuse that run's archive
for export. Export also tests a deliberate mismatch and verifies replay
before publishing. A denied matched payload fails the test. The query may
probe language features and the child still constructs the graph. These
checks establish pipeline reuse without measuring startup latency.

On the M5 Ultra above, a second plugin built with
`--@rules_rust//rust/settings:per_crate_rustc_flag=crates/nxrt-ep-drift/src/lib.rs@-Copt-level=1`
had SHA-256 `00d0bfe3294bfd2740d43e5c11d5fa954b52b4a428f72caec6ac2011ef5f3230`.
It missed the first profile and executed the source with four cold misses.
After extending the package, each plugin loaded one archive with four hits
and zero misses. Both builds produced identical pipeline bytes. Using a
path derived from the payload digest and checking equality during repack
retained two targets with one 68,288-byte member. The ZIP went from
150,607 bytes with separate paths to 80,845 bytes with a shared path.
This verifies selection across builds on one machine. Repeat on separate
hosts before claiming cross-machine compatibility.

Regenerate packages from earlier bridge revisions. On the same M5 Ultra
with Drift plugin SHA-256
`5548952fe46769e095efc772a76ac83ccd0c7c118e3f7875faf97c44991e3ee3`
and bridge SHA-256
`a9d75ae59cce8648a59cec4bc8d302a5ca9b8becc56184413d6a61d7aab4b143`,
the first import skipped cold execution and recorded four hits and zero
misses. The second plugin above missed all four pipelines, then extended
the package. Both independent receivers skipped cold execution and hit
all four pipelines. Wrong package and pipeline digests were rejected.

With repeated immutable installation enabled on this host, the Drift
build at `14bb2d284` missed the profile from `cbef05eda` and compiled
four pipelines from source. After extension the shared ZIP held one
68,288-byte archive for both builds. Each receiver verified the same
entry twice before dispatch, skipped the cold run and reported four
hits with zero misses. This exercises separate processes on one host.

`ordered_profiles_select_one_verified_stage_without_downgrade` exercises
directory and ZIP packages with reversed host preferences. An incompatible
weight set points to an absent file. Each exact hit must install just one
file. Denial and byte limits must stop the search. The opaque branch test
also offers a second embedded wrapper and rejects any attempt to use it
after selecting the preferred profile.

With session-driven installation on the M5 Ultra above, Drift build
`b5b8dc2b3` (SHA-256
`968701de639ab8eb10300cf9b6fc817dc5395b082a10d11e4a62a98b195a3ad4`)
missed the earlier plugin profile
`558e4d8bb389a8bd9fbb4160e4b00108acda742e6312d8e19457b131100d348e`.
It compiled four pipelines from source and extended the package.
Each plugin then ran in two fresh receivers with four hits and zero
misses per process. A wrong pipeline digest failed session preparation.
These checks cover two plugin builds on one host.

The [assembly test](../../../crates/nxrt-engine/tests/mobius_assembly_package.rs)
also moves external SafeTensors weights from a directory into a ZIP.
With the same deployment profile, changing only the graph revision must
leave the external weight digest cache empty. A matching graph must
populate the cache. A one-byte bias change must miss without opening the
omitted plan.
The [lazy projection test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/provenance.rs)
checks matching identities and retry after denied approval on both media.

#### Embedded Metal state kernels

The [MLX build](../../../crates/nxrt-ep-mlx/build_metal.rs) embeds
`gdn_direct.metallib` and, when supported by the toolchain,
`int8_paged_nax.metallib`. These are compiled kernels. The plugin still
constructs a graph at runtime. Whole-model EPContext export and reload
require separate evidence.

On an Apple Silicon host with Metal 4 NAX, set `MLX_PREFIX` to the
[scoped SDK](../../../crates/nxrt-ep-mlx/README.md) and run

```sh
bazelisk test --repo_env=MLX_PREFIX --test_env=ONNXRUNTIME_EP_MLX_REQUIRE_NAX=1 \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=--test-threads=1 \
  --test_arg=state_writes_check_evaluated --test_arg=gdn_direct_tests \
  --test_arg=int8_nax_scatter_rejects --test_arg=int8_nax_misaligned \
  --test_arg=int8_decode_nax_matches --test_arg=int8_prefill_nax_matches \
  //:nxrt-ep-mlx-test
```

Check seven passes. The device requirement prevents the NAX tests from
silently skipping. The scatter test binds K and V to aligned views shifted
by one page. It checks the error returned by synchronous evaluation, the
entire unchanged backing, then all K/V bytes after retry with independent
destinations. The other tests check offset slices, adjacent ranges,
read-only aliases, inactive outputs, prefill and decode against an FP32
oracle, and direct state and capture outputs against the reference scans.

### Publication failures

The [architecture](../../architecture/STATE_OPERATORS.md) separates a
completed invocation from the caller's decision to publish it.

|Interruption|Observable check|
|---|---|
|Memory wait|A peer commits first. The original version cannot acquire a new writer.|
|Cancel at layer 20 of 32|Pin and fork during the partial append. Cancel from another thread and admit a new writer. The first forward finishes its remaining 12 layers privately. Its second token never starts. Compare all retried K/V layers with the uninterrupted branch. Late cancellation observes the published version.|
|Pinned destination|Hold a reader through fixed-bank reuse. Diverge using private storage and leave the pinned version intact.|
|Lost response|Recover the committed result from an in-memory receipt after another commit and teardown. Reject delayed acknowledgements across identical aborts.|
|Lost process|[Reopen](../../../crates/nxrt-engine/tests/state_kv_pages/layers/receipts/restart.rs) after outstanding issuance or between intent, effect, result and acknowledgement. The caller reconciles against a mock service. No storage durability claim.|
|Delayed tool result|Reject the old version even after slot reuse.|
|Cancel after sampling|Accept two of four candidates. Retry and compare with uninterrupted generation.|
|Fixed output preservation|Refuse 63 B for 32 B of output plus a 32 B input bridge before readback. Refuse insufficient backing for the second output. Inject failure after writing one output, cancel after completion, discard a pending submission and fail a standby. Check old handles and bytes, then retry both fixed and Host writer publication.|
|Host outputs linked to fixed programs|Mix a linked result with a scoped feed in reverse order. Verify original addresses. Refuse 63 B before a 64 B upload. Reject missing, duplicate, unknown, state and incompatible ports before dispatch. Lose a retained input during upload and refuse both synchronous and asynchronous forwards. Cancel after submission, then reuse the same version with one tensor feeding two ports.|
|Fixed outputs linked to Host|Fit two 16 B outputs and two 16 B slots into 64 B including the input bridge. Refuse 63 B or a failed slot allocation before the first read. Rotate three slots and verify all names and bytes. Fail readback after writing outputs, reject a state name as a tensor link and cancel after the next Host graph. Retry from the unchanged version.|
|Sibling failure or veto|Retain the published output and state together. A lost transfer quarantines both endpoints.|
|Owned Device startup|Fill the entire 20 B Host grant with a 4 B slot and a 16 B slot. Verify the plugin reads the original address, transfers 20 B and starts at epoch zero with exact values. After trimming idle memory, expect 0 B on success and only the second 16 B slot retained after losing its upload fence. A failed upload from a shared checkpoint instead retains its whole 20 B pin.|
|Device allocation refusal|Let the payload limit pass, then reject the second Device input during startup, checkpoint upload, cross-runtime handoff, standby publication and growth. Expect zero bytes transferred in either direction, no retained inputs, the original version and a successful retry.|
|Host checkpoint before commit|Read a 4-byte slot then a 16-byte slot. Stop before either read or after both. Check no later transfer, no retained provisional storage and an intact replacement writer. Refuse the second allocation under a 19-byte grant with zero Device reads for synchronous capture and publication. Check that a lost fence prevents a previously reserved read and that only the uncertain transfer retains funding. After growth, lose the Device fence before publication and retry on the original runtime.|
|Capture from a committed Host backup|Charge an independent 20-byte destination, refuse a 19-byte grant, cancel between slots and reject a same-epoch rebind. Lose the primary fence between copies. Complete scheduled and historical snapshots with zero Device transfer and compare both fields byte for byte.|
|Random loop|Cancel, replay and compare draws and carried fields. Untaken branches consume no draws.|

The suite also checks 19 rows across a 16-row page boundary, misaligned
recovery cuts, cancelled prefetch, import cleanup, migration racing a
writer, growth with a standby and
[serial and overlapping scratch](scratch.md). [Metal allocation sampling](fork.md#cancel-after-a-complete-wide-call)
covers a late publish after cross-session retry. Physical residency and
real driver failures need separate evidence.

### Workload evidence

|Workload|What the test checks|Limit of the evidence|
|---|---|---|
|Classifier|[Stateless admission](../../../crates/nxrt-executor/src/selected/tests/stateless.rs) allocates nothing. A [stateful classifier](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/collections.rs) returns ordinary collections alongside feedback.|The allocation check covers state admission and inventory visits only.|
|Diffusion|A [cross-session iteration](../../../crates/nxrt-mobius/src/state/tests/conformance/iteration.rs) commits draws, latents and history together. A [solver loop](../../../crates/nxrt-mobius/src/state/tests/conformance/native_loop.rs) restores history and draws. An [untaken branch](../../../crates/nxrt-mobius/src/state/tests/conformance/native_if.rs) skips an invalid gather and consumes no randomness.|The loop can use tensor lowering. Fixed Device storage is tested separately.|
|Music generation|[ACE fixtures](../../../crates/nxrt-engine/tests/ace_music_v1_flash_e2e.rs) resume and fork codes and compare windowed rendering with serial output.|Synthetic graphs exercise workflow semantics.|
|Recurrent stream|[Scan](../../../crates/nxrt-mobius/src/state/tests/conformance/native_scan.rs) carries a hidden vector across sessions and variable chunks. A final-step failure rolls back the whole chunk.|Native CPU with fixed per-step tensor shapes.|
|Streaming audio|[Window tests](../../../crates/nxrt-mobius/src/state/tests/conformance.rs) check chunk boundaries and flush. [Filter chains](../../../crates/nxrt-mobius/src/state/tests/conformance/stream/chain.rs) advance both histories at the accepted cut.|No real-time latency bound.|
|Sensors|[Borrowed frames](../../../crates/nxrt-session/src/state/feedback/tests/sensors.rs) can be reused before publication. Late and cancelled updates leave independent streams intact.|Synchronous Host loans only.|
|Recommendation|[Indexed reads](../../../crates/nxrt-session/src/state/publication/tests/indexed.rs) combine shared weights with pinned row corrections under a buffer budget.|The mutable corrections are independent of immutable expert caching.|
|Mixture of experts|[Cached programs](../../../crates/nxrt-executor/src/selected/expert_dispatch_tests/cache_selection.rs) protect selected experts through eviction, split CPU misses and retry failed cold builds. [Mapped reload](#mapped-expert-weights) preserves placement with external shape constants.|The portable adapter tests the rewrite. The MLX run also checks actual target calls. Neither counts OS page faults.|
|Transformer|[Projected decode](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs) checks traffic at 32K. [Forks](../../../crates/nxrt-engine/tests/state_kv_pages/batch/agents.rs) exercise tail copies, rewind and eviction. [Eight Metal branches](fork.md#direct-indexed-pool-inputs) compare fixed and shared pool storage. [Alternating sessions](fork.md#alternating-sessions) measure reuse across batch widths.|Metal sampling can miss brief allocations.|
|Multi-model pipelines|[Mixed workflows](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs) hand off committed values under budget. [Device tests](../../../crates/nxrt-session/src/state/feedback/resident/tests/handoff.rs) cover sharing, explicit copies and recovery after lost replay.|The default Device tests simulate transfers and completion.|
|Dense Device views|[Independent recurrences](../../../crates/nxrt-session/src/state/feedback/resident/tests/input.rs) reshape a published tensor. A scalar reader alone blocks bank reuse with unchanged allocation and copy counters. A separate runtime consumes a vector after the producer drops. Cancellation skips upload and quarantine blocks new views.|The C fixture checks ownership and transfer calls for one element. Reshape preserves element order and dtype.|
|Multiple Device inputs|[Two producers](../../../crates/nxrt-session/src/state/feedback/resident/tests/growth/feeds.rs) supply 16 B and 4 B around a feedback port. Verify one 16 B bridge, a 20 B destination and refusal before I/O when the second allocation fails. Mix sharing with copies, lose either second fence and retry a failed read from the original pin.|C plugin counters and transfer addresses cover payloads. Output and scratch budgets are separate.|
|Fixed pipeline inputs|[Two recurrent plans](../../../crates/nxrt-session/src/state/feedback/resident/tests/input/fixed.rs) exchange eight frames at stable addresses. Excluding diagnostic reads, each frame takes one local Device copy or two Host transfers. A declined copy preserves the old feed. Uncertain completion blocks replay.|The C fixture counts plugin calls and allocations. [The CUDA case](../../architecture/STATE_OPERATORS.md#feed-a-running-cycle-from-another-device-plan) needs hardware.|

The optional `metal_chain_commits_solver_and_draws_together` case uses
the trusted Drift Metal setup and exclusive lock described below. Run the
ignored case in `bazel-bin/_nxrt-mobius-test` with
`NXRT_DRIFT_COMPILE_PARTITION=0` and `1`. The sampler and readout run on CPU.
The CPU encoder exits before the first iteration. The same conditioning
tensor feeds every branch. After a cancelled attempt, the solver runs on
Metal for steps 1–2 and a fresh CPU session for steps 3–15. Four children
then share the exact step-15 slot snapshot. The parent is dropped and
the sampler, solver and readout sessions are replaced. The solver returns
to Metal for steps 16–17, with a different gain per child and reversed
execution order on the second step.

Each child starts at epoch zero while its Philox counter continues from
15. Compare every draw with an uninterrupted sampler and every latent,
prior and image with the FP32 recurrence. The ordinary CPU case runs the
same checks. The plugin uses Host I/O. This checks state continuity and
placement without claiming Device residency or allocation-free execution.

For interoperability, [the two-step comparison](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/portable.rs)
checks managed slots against explicit tensor feedback. Both paths use NXRT.
For a second implementation see the [independent ONNX checks](onnx-feedback.md).
Run [CUDA recovery](../../architecture/STATE_OPERATORS.md#repair-a-lost-device-runtime-from-host)
separately to check recapture on hardware.

### Mapped expert weights

Moving a Reshape target such as `[-1, 3]` into external data must preserve
the known expert count. The [reload regression](../../../crates/nxrt-executor/src/selected/expert_dispatch_tests/cache_selection/softmax_first.rs)
compares two route selections with the unfused graph. It also checks the
partition because a correct CPU result could hide a lost placement. The
loader and executor supply their existing weight store to shape inference.
Only immutable, bounded INT32 and INT64 scalars and vectors are eligible
for this external read. Without an admitted mapping inference remains
conservative. The graph keeps the original initializer references.

On M5 Ultra, macOS 27.2.1, all eight optional cache-selection tests passed
with MLX 0.32.4. These cover dense, affine and packed Q4_K banks, changing
token counts and ordered Softmax-first routing. The authored graph made
4, 3 and 4 target calls as routing changed and returned. The separate
arena test checked release of the physical grant at final scope drop.
Use the [scoped MLX build](../../../crates/nxrt-ep-mlx/README.md#build-and-verify)
and the shared host lock. This suite needs the Native arena factory. The
Drift build used for indexed attention lacks that export.

```sh
bazelisk test //:nxrt-executor-test //:nxrt-ep-api-test
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
export NXRT_MLX_PLUGIN_PATH="$PWD/target/debug/libnxrt_ep_mlx.dylib"
export NXRT_HYBRID_MOE_TEST_PLUGIN="$NXRT_MLX_PLUGIN_PATH"
export NXRT_HYBRID_MOE_TEST_DEVICE=mlx NXRT_HYBRID_MOE_TEST_PROVIDER=mlx
bazel-bin/_nxrt-executor-test --ignored --test-threads=1 expert_dispatch_fixture::cache_selection::
bazel-bin/_nxrt-ep-api-test --ignored --exact abi::native_arena::tests::mlx_factory_holds_real_physical_grant_until_final_scope_drop
```

## Acceptance record for Mobius and functional state

These local runs use the same host as the probe. Counts are per run.
The six-crate and Engine integration runs include the multi-append and
window checkpoint fixes. The Engine library and independent consumers
were tested earlier in the series. Counts overlap across runs.

|Scope|Passed|Skipped or excluded|
|---|---:|---|
|IR, KV, Mobius, GGUF, Transformers and Torch unit and integration tests|1067|21 ignored, including two import probes run separately above|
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
  ran 36 tests across KV, linear attention, causal convolution, recurrent
  cells, Philox and windowing. They include all five cuts of a four-token
  hybrid candidate, stochastic diffusion retry and 256 logical Philox
  streams split across two workers in reverse order. The projection tests
  include dynamic masks, a changed transpose, an overridable split vector,
  distinct group capacities and a stale feedback declaration. Additional tests
  exercise consecutive appends with and without a reader and 256 partitions
  of nine samples for each of two window tail policies. The native schema
  currently covers bounded append and attention.
- The [page tests](../../../crates/nxrt-engine/tests/state_kv_pages.rs)
  check unchanged full-page identities and a private tail on conflict, two
  readers per append, a zero delta in the flat GQA present allocation
  counter and cleanup after a missing prefix or lease refusal. This counter
  only covers the flat GQA allocator. Page metadata, tail copies, attention
  reads and explicit host exports still cost work.
- Package tests cover an encoder, denoiser and VAE fixture, shared external
  ranges and guarded prepared-artifact selection. The host approves exact
  bytes after matching its own target. The CPU tests use inert payloads.
  See [Metal pipeline distribution](#distributing-metal-pipeline-archives)
  for the hardware check.

This evidence is limited to the tested profiles. GPU-native paged execution,
GPU Philox replay, ANE plugin-resident feedback, CUDA execution, asynchronous publication
across providers and large-checkpoint throughput remain unverified. The
assembly and decoder fixtures are deliberately small.

## Paged decode at a 32K boundary

The [single-vector case](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores.rs)
uses one Boolean `[32768]` input for 128 queries and two query heads.
Within each four-key causal window, only even keys pass. Both the opaque
graph and its recognized tensor export read 8,192 logical KV bytes per
invocation (2 heads × 128 queries × 2 keys × 16 bytes) and export no
history. Each result is checked against the mean of its two visible values.
The test rejects any single calling-thread Rust allocation as large as
the 32 KiB mask and total requests reaching one 4 MiB query-by-key grid.
Input creation, persistent pages and allocations on other threads are
outside that check. Omitting singleton axes alone saves no payload bytes
over an equivalent `[1,1,1,32768]` input.

The [Native CPU test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs)
loads one opaque graph and runs three consecutive decode steps against a
page pool and its tensor reference. Both execute the projections, two
attention readers, residual, logits and score selection. Each invocation
compares the exposed context, logits and score within 0.00003 and checks
both exported state fields byte for byte. The next call uses the previous
successor.

With two query heads sharing one FP32 KV head, widths two and 16 rows
per page, each head borrows all P+1 pairs and one selected pair. One
pair occupies 16 bytes. With no competing writer, only crossing a full
page boundary requires a checkout.

|Prior rows P|Logical bytes borrowed|Page checkouts|COW pages|
|---:|---:|---:|---:|
|32,767|1,048,608|0|0|
|32,768|1,048,640|1|0|
|32,769|1,048,672|0|0|

Previously the two partial tails each required a 256-byte copy. This
saves 512 bytes of page copies across these three calls. The attention
reads above still occur. These counters measure traffic separately from
latency.

The [eight-branch test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs)
keeps the 32,767-row parent and all eight successors alive. The first
writer shares the last page with the shorter parent. Seven conflicts
copy seven pages (1,792 bytes). The nine references span 2,055 unique
pages, of which 2,048 are shared. Compare the pool traffic with
`StateStorageUsage::measure` across the nine pins. Both report 1,792 B
copied. Selecting the parent and first writer reports zero. Selecting
two divergent writers and repeating one of them reports two splits
and 512 B. The test exports each branch after the last write to verify
isolation, then releases all pages. See
[how to run it](../../genai/WORKFLOW_CHECKPOINTS.md#budget-for-concurrent-branches).

The [copy accounting checks](../../genai/WORKFLOW_CHECKPOINTS.md#find-the-cost-of-a-branch-write)
also exercise indexed updates and contiguous banks. Two updates within
one page cost 48 B. Updates across two pages cost 96 B. A contiguous
fork of three 40 B rows copies 120 B into a 320 B bank. Tier migration
preserves the original split count. Reusing the released page clears it.

The single-history test verifies shared page counts, unchanged peak page-store bytes,
zero migration or rollback snapshots and zero internal imports or exports.
The calling thread's largest Rust allocation request must stay below one
old K field (8P bytes). After first use, the sum of requests must also
stay below that field. Cold initialization can exceed the cumulative
threshold. Reallocations count their entire new size. Explicit export
outside the interval must trigger exactly two requests of the successor
field size and none of the previous field size. The paged store fills the
final K and V tensors directly.

The [Host allocation test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke.rs)
`kv_staging_reserves_both_fields_before_read_and_moves_dense_result`
uses a 32-byte governed allocator and a 32-byte history. With 16 bytes
already held, explicit export, migration and tensor execution all fail
before the store reads a row. Releasing those bytes allows migration
and a tensor retry. The test also checks the pinned parent after retry.

The [bank migration test](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)
moves eight rows with two heads and widths 1 and 2. A three-row destination
page needs 72 bytes of provisional Host tensors for a 192-byte payload.
Both a two-row paged source and a contiguous bank fit this budget and
refuse 71 bytes. The destination pages and one reusable multi-head gather
row are separate. Check signed zero and NaN payloads bitwise, a short last
block, independent owners over one pool, cleanup after second-page refusal
and full export for a source without range support. Withdrawing a two-row
offer after planning must reject the 48-byte plan. An explicit replan can
then authorize the 192-byte pair. The two-slot workflow checks that serial
staging uses the larger pair while transfer accounting counts both.

The [bundle tests](../../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
leave room for two scalar fields but refuse their RNG field. Export,
migration and zero initialization must leave no provisional buffers in
the idle cache. A zero-copy handoff succeeds under the same constraint.
The receiver and its fork refuse export while the original branch can
still export. Restoring capacity allows the fork to export all three
fields through the receiving allocator.

These checks allow score scratch and page indices. Borrow counts do not
measure bus traffic. The allocator observes neither other threads nor
foreign allocations or copies into existing scratch. The pool counter
measures page stores only. Repeat with ORT unavailable.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=projected_decode_borrows_rows --test_arg=--nocapture --test_output=all
```

## Paged replica on Metal

The [replica test](../../../crates/nxrt-engine/tests/state_kv_pages/replica.rs)
executes an ordinary ONNX 29 graph. Gather reads K and V by block table
and Q by the last committed slot. Reshape supplies the attention geometry.
A mask excludes padding. Each context is checked against an independent
FP64 calculation with absolute tolerance 0.00003. The CPU stages the KV
rows. The hardware test requires every prepared graph node to be claimed
by the plugin.

Two histories have 16 common rows and distinct tails, one KV head of
width two, FP32 K and V, three physical slots of 16 rows each. The four
INT32 index tensors occupy 44 bytes. The shared payload is 812 bytes
including 768 bytes of KV. With an 811-byte budget the allocation test
requires a refusal for all 812 bytes before the plugin allocates a slab.
It checks that all 811 bytes remain available, exercises explicit Host
fallback and retries a smaller layout under the same limit. At exactly
812 bytes the shared reader succeeds. Dropping it returns the full grant.

|Bind operation|Live KV bytes written|Other writes checked|
|---|---:|---|
|First pair|288|480 bytes of padding already zero from allocation, no additional clearing|
|Same pair|0|0|
|Reverse pair|0|16 index bytes|
|Advance one branch|32|No additional clearing|
|Restore old pair|16|Clear the 16 bytes of the retired row|

The baseline at `9473d90fc` used Apple M5 Ultra, macOS 27.2.1, debug build with
ORT unavailable and the Darwin host lock. It ran the same five calls
first with ordinary Host storage and then with shared plugin storage in
one session. The numbers below are the Metal backend's `repacked_bytes`
on each call, summed over the four executions shown. They exclude replica
construction, other CPU work and GPU memory reads.

|Backing|Two block gathers|Query gather|Attention|Total bytes per call|
|---|---:|---:|---:|---:|
|Host|400 + 400|392|1,296|2,488|
|Plugin shared|16 + 16|392|1,296|1,720|

The difference equals the two KV slabs. The block indices still incurred
packing, as did the query gather and attention inputs. This graph materializes
the gathered inputs internally. It demonstrates a synchronous device reader
of a versioned replica. It establishes neither zero-copy execution nor a
latency improvement, fused paged attention, capture or asynchronous retirement.

### Reading pages inside Attention

Drift can lower both private Gather → Reshape chains into the score and
value shaders. The exported graph stays unchanged. For a single KV head
each query head maps to a batch row. The entry at
`blocks[batch, token / page_size]` selects the physical page and
`token % page_size` selects the row. The number of columns times the
page size gives capacity. Live lengths and masks hide unused rows.

The pass requires whole partition compilation enabled, FP32 pools,
one shared INT32 table and immutable exact shapes. It accepts an optional
FP32 bias or Boolean visibility mask. Multiple queries per head require
one INT64 live length per batch member (`nonpad_kv_seqlen`). That input
already excludes tiled attention. Any visible intermediate or unproven
shape preserves the source operators. Each call checks every index before
dispatch. Negative indices use the ordinary Gather normalization rule.

For a private `Less(Range(0, capacity, 1), ends)`, the indexed plan
verifies the INT32 range or an identical immutable initializer. The
rank-four end tensor has one column, with optional batch, head and
query broadcast. Signed comparisons hide every key for nonpositive
ends. Ends above capacity still respect the live length. Both score
shaders clip the range after aligning the window to that length.

The [replica fixture](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
checks 18 queries against 32,768 keys. A single head-shared Boolean grid
would require 589,824 bytes. The bound reader uploads 72 bytes of ends
plus the usual 8-byte live length. One trailing query skips the ends.
When every consumer excludes future keys, the 18-query group also
skips the ends. With zero right extent and only the last key marked
valid, a single 32,768-byte padding row suffices. The first 17 outputs
are zero and the last sees that key. The mixed-window case keeps a
single shared grid when one reader still needs lookahead.

The same bank also splits at key 32,760, halfway through the final
16-key page. With 18 trailing queries, ten read the earlier chunk and
eight read the last eight keys. One pair of INT32 bounds per query
costs 144 bytes for the batch. The fixture checks the exact binding
budget, rejects one byte less and compares both heads against the
expected averages (1 and 3 for the first value component).

With distinct holes on two heads, the same case reserves 65,536 bytes of
padding and uploads 144 bytes of bounds per call. Explicit per-query Boolean
rows would take 1,179,648 bytes. The first head averages 1 and 9 across
the two chunks. The second sees an empty first chunk and only the final
key in the last chunk, returning 0 and 17. Swapping just the padding
swaps those answers and writes zero KV pages on the second call.
The initial padding upload costs 65,536 bytes. Swapping the heads changes
keys N−9 and N−6 in each head, spanning four bytes. The second
call writes eight bytes across two intervals. An identical third call
writes zero. The three calls upload 65,544 padding bytes in total.
These counts describe input payloads. They exclude Q, page tables, KV
updates, device padding and temporary buffers on unfused paths.

The [indexed tests](../../../crates/nxrt-ep-drift/src/operators/attention/indexed.rs)
reject changed comparisons, ramps and interval columns, preserve graph outputs and
verify a streaming plan whose logical grid exceeds the tensor limit.
The combined-mask test verifies both orders of the conjunction and
retains the original mask for observed grids or varying query rows.
The Metal case rebinds signed bounds across two heads and two lanes,
with 48 and 768 keys to exercise both score paths.

The historical counts below predate [packed Boolean inputs](#multiple-queries-per-history).

|Backing|Query gather|Indexed attention|Total repacked bytes per call|
|---|---:|---:|---:|
|Host|392|1,040|1,432|
|Plugin shared|392|272|664|

All five calls per backing now use two Metal graph executions. The second
has five inputs and three graph nodes for scores, softmax and reduction.
The shared case still packs the separate query gather and 272 bytes of
query and mask. This measures input packing on a tiny synchronous fixture.
It gives no estimate of model throughput or GPU bandwidth. A separate
Metal test exercises two query heads, different K and V widths, repeated
pages, invalid indices and recovery with a negative index.

Reproduce both revisions with the trusted ML Drift v5 Metal backend. The measured backend
SHA-256 was `a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d`
and the baseline debug plugin was
`ed47360ac3e78dbe80f5850414c8103b127e0ec680eccffb91f00532c192b623`.
The indexed build on `ed3710086` used debug plugin
`8445001ff70291e30478292cadb736ad1ee24bcea0e0aa48dca284f230593704`.
Serialize GPU comparisons with the Darwin lock. Omit both timing variables
for correctness-only runs.

```sh
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
cargo build --locked -p nxrt-ep-drift --no-default-features
export NXRT_TEST_PLUGIN_PATH="$PWD/target/debug/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY="$DRIFT/libnxrt_drift_metal.dylib"
export NXRT_DRIFT_COMPILE_PARTITION=1
NXRT_DRIFT_METAL_TIMING=1 NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
cargo test --locked -p nxrt-engine --test state_kv_pages -- \
    --ignored --exact replica::shared_page_gather --nocapture

# Indexed build only
cargo test --locked -p nxrt-ep-drift --no-default-features --lib -- \
    --ignored --exact attention::indexed::tests::metal_rebinds_across_invalid_and_negative_tables
```

### Multiple KV heads on Metal

The same reader can consume token-major multi-head pools. Gather gives
`[batch, columns, rows, kv_heads, width]`. Reshape flattens columns and
rows, then Transpose with `perm=[0,2,1,3]` moves heads before time. This
permutation matters even when both dimensions have equal length. Only a
singleton head or time dimension can skip the transpose. Drift proves
these private edges separately for K and V, then computes the page and
row in both attention shaders. Each query head uses its group's KV head.

The test forks at 16 rows, binds branches of length 17 and 19, reverses
their order, extends the shorter branch and restores it. The four binds
write 800, 0, 80 and 40 live KV bytes respectively. The 1,964-byte replica
holds three physical pages with two KV heads, key width two and value
width three, plus indices. The reference is a CPU state program built
from proven Mobius tensor feedback. Both Native CPU and exclusive Drift Metal
read the same logical histories through standard ONNX 29 and check every
context component within 0.00003 of that reference.

The following counts are per read on the M5 Ultra setup above. Each row
covers four calls with independent queries supplied as inputs. The
control disables partition compilation. Both the default and strict
settings gave the indexed counts with the same graph and plugin.

|Query heads|Control graph executions|Indexed graph executions|Control repacked bytes|Indexed repacked bytes|
|---|---:|---:|---:|---:|
|2 (MHA)|3|1|16 + 16 + 2,848|288|
|4 (GQA)|3|1|16 + 16 + 2,880|320|

The indexed graph has five inputs and three shader nodes. Remaining
packing equals query plus mask bytes. These counters exclude replica
writes and GPU memory traffic. Graph executions count calls into the
backend, which can submit multiple command buffers per call. This small
diagnostic does not establish model latency or throughput.

Use the same locked debug build and backend setup above. The measured
plugin SHA-256 was
`cde38db308e8b344e9a94a75778e85d0cc96c8fc43610def71fcbcc090a96480`.
Run each setting in a separate process under the Darwin host lock.

```sh
for mode in 0 default 1; do
    if [ "$mode" = default ]; then
        unset NXRT_DRIFT_COMPILE_PARTITION
    else
        export NXRT_DRIFT_COMPILE_PARTITION="$mode"
    fi
    NXRT_DRIFT_METAL_TIMING=1 NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
    cargo test --locked -p nxrt-engine --test state_kv_pages -- \
        --ignored --exact replica::shared_grouped_page_reads --nocapture || break
done
```


### Tentative row dispatch

[The integration test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch.rs)
starts two histories from a shared 16-row CPU prefix. A new session
appends to each private fork and executes two readers on the same
tentative replica. One reader has a different visibility mask for each
lineage. The other reads every live row. The caller cancels one ticket,
publishes the other, then reverses the order for the next step. Compare
all contexts with direct CPU row dispatch to absolute tolerance 0.00003
for standard ONNX with feedback. Check exported tail
rows per head after all sessions and handles have gone away.

The current second batch writes 80 live bytes. A retains the committed
row in its replica slot across a private page copy and B starts again
from a page boundary.

In the earlier M5 Ultra control before tail reuse, there were eight reads per setting across
both source encodings. Each default or strict Metal read ran one
five-input graph with three shader nodes and 320 repacked bytes. The
disabled-partition control ran three graphs with 2,912 repacked bytes
per read. The two batch binds per encoding copied 720 and 120 live KV
bytes respectively, independent of reader count. The boolean visibility
port is widened to INT32 for the indexed shaders. This fixture uses
synchronous Host staging and reports neither cold-start latency nor
device memory bandwidth.

The CPU failure test injects a kernel error on the second read. Both
reserved versions and the live page count must match the pre-call state.
Retry uses different values to catch stale replica slots. Other tests
reject a foreign writer, missing feeds, pre-cancellation and insufficient
replica capacity. The injected backend failure is a CPU mock.

Use the same Metal setup and three partition settings as above, with
`replica::dispatch::metal_runs_all_readers_before_publication` as the
exact test name. The local debug plugin for this run was
`9a48c5983b067874e2d78c6c937d1fd8c76d88ffbac8124f830a4bc3dbc86197`.

### Ragged prefix decisions

The [chunk fixture](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/chunks.rs)
compares a single four-query execution per reader with serial CPU appends.
It checks every FP32 context within 0.00003 and the final exported K and V
exactly. Both source encodings use four query heads, two KV heads, widths
2 and 3 and two readers. One sees just the current position. The other
sees every causal position. The first batch verifies three tokens on A
and one on B, accepts two on A and cancels B. The second batch replaces
the rejected suffix and verifies two tokens per branch in reverse order.

|Batch|Physical pages refreshed|Live K/V bytes written into the replica|
|---|---:|---:|
|A × 3, B × 1|3|800|
|B × 2, A × 2|2|160|

The second batch reuses A's two committed rows, replacing its rejected
third row even though the replica still contains that value. A second
case accepts just the first row of each two-row proposal for 15 rounds.
Each round writes 80 live bytes. Two siblings then append independently
to the same 15-row prefix. One inherits its slot and writes one row,
the other writes all 16, for 680 bytes total. Both readers check their
contexts against the expected means before either branch can publish.
Drop both proposals and reverse the branches on retry. Each slot now
retains the same 15 committed rows. The two changed final rows cost
80 live bytes in total, down from 1,280 without the common-parent check.

The assertions cover both Host tensors and persistent bindings on Native
CPU. Counts describe one projection shared by both readers. They exclude
padding clears, copies within a provider and the source store's private
page forks. A separate 19-query graph starts empty, accepts 0, 15, 16,
17 or 19 rows on 16-row pages, then resumes on CPU with a new value.
The failure fixture checks invalid later inputs and an injected second
reader error before verifying a successful retry.

Run `cargo test --locked -p nxrt-engine --test state_kv_pages replica::dispatch::chunks`
with ORT unavailable. For Metal, use the plugin setup above and run under
the shared host lock.

```sh
for mode in 1 0; do
    NXRT_DRIFT_COMPILE_PARTITION="$mode" NXRT_DRIFT_METAL_TIMING=1 \
    NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
    cargo test --locked -p nxrt-engine --test state_kv_pages -- \
        --ignored replica::dispatch::chunks::metal_ --test-threads=1 --nocapture || break
done
```

Both chunk tests passed with exclusive Drift Metal placement in both
modes on the M5 Ultra above. These totals sum every `drift-metal inputs=`
record in each test. The ragged test combines shared tensors and persistent
Host bindings across both encodings. The 19-row test uses shared tensors
with the portable encoding. Each cut runs both readers before acceptance.

|Case|Partition compilation|Reader calls|Graphs|Submissions|Host input bytes|Repacked bytes|
|---|---|---:|---:|---:|---:|---:|
|Ragged|Enabled|16|16|48|25,856|25,600|
|Ragged|Disabled|16|48|144|108,544|108,544|
|19 rows|Enabled|10|10|30|30,400|30,400|
|19 rows|Disabled|10|30|90|276,640|276,640|

In the split path the counts include intermediate graph inputs. They are
not a measure of physical memory traffic. This debug run checks parity
and packing only. Build with `--features workflow-test-support` at
`1ef5af228`, ORT unavailable, and use the backend in the first table.
The test executable and debug plugin had SHA-256 digests
`3e93bf059a3a2878d21e0fdcfb21ae4fd4dceb466986e26ddede40ea02ba48b8`
and `0e9afa0c89c5585eee4744c0f0ef4de38d5ae861d803e7a377b5ad1b710eab76`.

### Forking at a page boundary

The [matched fork comparison](fork.md) checks both attention readers and
the complete published state against an independent oracle. It separates
page copies, rollback storage and Metal repacking from end-to-end latency
at 16 and 19 committed rows.

### Persistent reader bindings

The [layer tests](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/borrow.rs)
bind each read-only program to a KV pair with `compile_bound_layer`.
While one worker computes a context, another can call `prefetch` on the
next reader with absolute row ranges from the same pinned bundle. Supply
one table row per ready history and start each range at a page boundary. The caller
owns scheduling and sets separate limits for persistent binding storage
and each speculative upload. A budget refusal leaves resident pages intact.
Once Q is ready, `read_bundles` checks the graph's actual visibility and
the live page generations. The hint grants no write or publication rights.

#### Prefetch before the batch is ready

Use a bound read-only reader. Pass any nonempty subset up to the compiled
batch size. A partial hint uploads only the requested pages, including
tail padding. It leaves the block table alone even when those pages fill
the pool. Keep the source pin for as long as you want to read its history.
Dropping a cancelled request releases its pin independently of the replica.

For example, take a two-lane reader with two 16-row blocks, one KV head
and two FP32 components each for K and V. The 17-row version shares its
first page with the 16-row version. Only the longer request is ready at
first. It ends up **second** at execution.

```rust
let ready = full.get().replica_input(std::num::NonZeroUsize::MIN);
let range = 0..17;
let warm = reader.prefetch(&[(ready, std::slice::from_ref(&range))], 512)?;
assert_eq!(warm.index_bytes, 0);

// Supply the full compiled batch here, in its final order.
let q = [("q", &[0.; 4][..])];
let row = KvRowInputs::unmasked(&q);
let (_, demand) = reader.read(&[(prefix.get(), row), (full.get(), row)])?;
assert_eq!((demand.kv_bytes, demand.index_bytes), (0, 16));
```

The cold upload costs 272 live bytes and 240 padding bytes. A 511-byte
limit rejects it before any write. When a hint is too large, skip it
and run the ordinary read. The read validates the complete batch and
loads any missing rows. Check the example and cancelled-lane replacement
on Native CPU with no model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=partial_prefetch_ --test_output=all --nocache_test_results
```

#### Share pages between sparse and full reads

Use two read-only regions over **the same KV history**. The caller
chooses the draft mask. The verification graph in this example reads all
keys and has no mask input. Run them sequentially on one reader group.
Keep different models' incompatible histories separate.

```rust
let full = ReplicaLayout { blocks: 4, batch: 1, blocks_per_sequence: 4, queries: 1 };
let narrow = ReplicaLayout { blocks_per_sequence: 2, ..full };
let group = store.host_replica(full, &host)?.into_reader_group();
let mut draft = group.compile_rows(narrow, masked_region, draft_builder)?;
let mut verify = group.compile_rows(full, full_region, verify_builder)?;

let mut keep = [0; 49];
keep[1] = 1;
keep[48] = 1;
let masks = [("keep", KvRowMask::padding(&keep))];
let q = [("q", &[0.; 4][..])];
let sparse = KvRowInputs { rows: &q, masks: &masks };
let (_, first) = draft.read(&[(pin.get(), sparse)])?;
let (verified, second) = verify.read(&[(pin.get(), KvRowInputs::unmasked(&q))])?;
assert_eq!((first.kv_bytes, second.kv_bytes), (272, 512));
```

With 16-row pages, the draft projects rows 0..16 and 48..49 into
two columns. The mask still hides 15 rows of the first page. The full
reader fills the missing middle pages. Repeating this pair with the
same pin writes zero KV and table bytes in the CPU fixture. These are
replica writes. They exclude provider transfers, workspace and Q.
The pool still reserves four physical pages.

If the draft mask changes to expose three pages, run a wider reader
with that mask or skip drafting. The narrow call fails before upload.
The verifier always uses its own visibility. A narrower reader can
retain unaddressed pages only within current pinned histories. Padding
slots that a Gather may load still need safe contents.

Run the [CPU cases](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
for disjoint ranges, a partial tail, empty visibility, changing masks,
verification parity and switching to another request.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=compact_padding_skips_ --test_arg=sparse_and_full_siblings \
  --test_output=all --nocache_test_results
```

#### Preserve causal and sliding windows

Keep the original graph attributes and pass masks in logical key order.
For example, let a full reader and a causal reader share the same
Boolean input over 49 keys. Use two trailing queries per head and
16-key pages. Compile a two-column table for sparse requests and keep
a four-column reader for requests that need the original positions.

```rust
let mut keep = [0; 49];
keep[0] = 1;
keep[48] = 1;
let masks = [("keep", KvRowMask::padding(&keep))];
let rows = [("q", &[0.; 8][..])];
let batch = [(pin.get(), KvRowInputs { rows: &rows, masks: &masks })];
let (out, writes) = narrow.read(&batch)?;
assert_eq!(out, full.read(&batch)?.0);
```

The first causal query sees key 0. The second sees keys 0 and 48.
Removing the middle pages preserves that distinction. The cold CPU
fixture copies 17 live rows, or 272 KV bytes.

Now try keeping **only key 15**. Both causal queries should see it.
Packing just the first page would place the queries at columns 14
and 15, hiding key 15 from the first query. The narrow call reports
the affected lane, reader and query. Retry the same inputs on `full`.
The failed attempt leaves the previous binding intact.

For a batch with enough columns per lane but too few physical pages,
the reader can keep four pages for this request and two for the other.
The two-lane test sets `queries: 4` for two queries per lane. The
[ONNX case](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
also checks a leading sliding window and a causal tail sharing FP32 bias
as the live length changes.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=compact_windows_ --test_output=all --nocache_test_results
```

#### Mix sparse and full reads in one batch

When both requests use the same compiled read-only region, give each
lane its own history, Q and mask. Use a full validity row for the
unrestricted lane in this example. Keep the real verification mask
when the verifier has holes. Use separate readers for different graphs.

Here two independent 49-row histories use 16-row pages. Each lane
needs room for four table entries. The first mask selects keys 1 and 48
so the batch fits six physical pages. Both the Host and bound CPU
paths match a reference with eight pages.

```rust
let layout = ReplicaLayout { batch: 2, queries: 2, blocks: 6, blocks_per_sequence: 4 };
let mut reader = store.compile_bound_rows(layout, masked_region, builder, 8192, false)?;
let mut keep = [0; 49];
keep[1] = 1;
keep[48] = 1;
let selected = [("keep", KvRowMask::padding(&keep))];
let complete = [("keep", KvRowMask::padding(&[1; 49]))];
let draft = (first.get(), KvRowInputs { rows: &first_q, masks: &selected });
let verify = (second.get(), KvRowInputs { rows: &second_q, masks: &complete });
let (outputs, writes) = reader.read(&[draft, verify])?;
assert_eq!(writes.pages, 6);
let (swapped, writes) = reader.read(&[verify, draft])?;
assert_eq!(swapped.contexts[0], outputs.contexts[1]);
assert_eq!((writes.kv_bytes, writes.cleared_bytes), (0, 0));
```

Changing the draft to touch a third page requires seven distinct pages.
Split the batch or increase `blocks` if placement fails. The previous
replica remains usable after this refusal. When both lanes read one pin,
the shared pages count once and each mask still controls its own result.
The model's input mask and compiled table width remain unchanged.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=mixed_reads_fit_ --test_output=all --nocache_test_results
```

#### Fit a sparse additive bias in two pages

For a read-only graph with FP32 input `bias` of shape `[1, 2, 3, 32768]`,
keep the original chronological key axis. Each of two heads has three
query rows. Suppose the application restricts these rows to the first
and last 16-key pages. Use a narrow reader for that case.

```rust
let layout = ReplicaLayout { batch: 1, queries: 3, blocks: 2, blocks_per_sequence: 2 };
let mut reader = store.compile_bound_rows(layout, region, builder, 1392, false)?;
let masks = [("bias", KvRowMask::Additive([1, 2, 3, 32768], &bias))];
let rows = [("q", &[0.; 12][..])];
let (out, writes) = reader.read(&[(pin.get(), KvRowInputs { rows: &rows, masks: &masks })])?;
```

Use the model's actual bias values. Only `f32::NEG_INFINITY` excludes a
key. A row containing a single finite value of `-10000.` still needs that
key. The reader takes the union across readers, heads and query rows.
If it spans three pages, retry with a wider table before consuming any
output. Keep a full reader for unrestricted verification.

#### Pass visible key ranges

If the application already knows the visible keys, skip the allocation
and scan of the original bias. For example, let each query see just
the last key of the 32,768-key history. With the same two-page reader
and pinned history [as above](#fit-a-sparse-additive-bias-in-two-pages),
pass six borrowed lists to the existing `bias` port.

```rust
use nxrt_ir::{DataType, state::{KvRangeMask, KvRowInputs, KvRowMask}};

let last = 32767..32768;
let lists = [std::slice::from_ref(&last); 6];
let mask = KvRangeMask::new(DataType::Float32, [1, 2, 3, 32768], &lists)
    .map_err(anyhow::Error::msg)?;
let masks = [("bias", KvRowMask::Ranges(mask))];
let rows = [("q", &[0.; 12][..])];
let (out, writes) = reader.read(&[(pin.get(), KvRowInputs { rows: &rows, masks: &masks })])?;
```

- Match the declared input name and type. Use `DataType::Bool` for a
  Boolean mask. Inside a range the value is true or FP32 zero. Outside
  it is false or negative infinity. Use `KvRowMask::Additive` if any
  key needs a different bias, including a finite penalty.
- For `[1,H,U,L]`, list all U queries for head zero, then head one,
  and so on. Use one list for `[1,1,1,L]` if the graph allows both
  axes to broadcast. L is the logical read length including any append,
  independent of page size, live prefix or table width.
- Give each row sorted, non-overlapping, nonempty half-open intervals
  in `0..L`. For example, `&[0..1, 32767..32768]` keeps both ends.
  Use `&[]` to hide every key in a row. Rebuild the mask when L changes.
- Use this encoding for explicit masks in `KvRowInputs`. Raw ONNX
  feeds still take tensors. The CPU row kernel clips ranges to the live
  window. A replica still stages the compiled mask width. It can skip
  whole hidden pages on read-only paths with explicit masks when ordinary
  placement would exceed the table or pool and the projection
  [preserves each window](#preserve-causal-and-sliding-windows).

The [32K CPU fixture](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
uses one KV head, key and value widths of two, and FP32 storage.
See `bank` for graph construction and `sparse_bias_updates` for both
readers. Inspect `out.contexts[0][0]` for the first batch item and
first graph reader. With only the last key visible, all six rows return
its value `[17., -17.]`. After hiding rows 0 and 2 and giving row 3
both ends, the hidden rows return zeros and row 3 returns `[9., -9.]`.
The 1,392-byte binding budget covers two pages and their table (520),
the projected bias (768), one length (8), Q and context (96).
On the first call only the last key is visible. The narrow reader uploads
768 bias bytes, versus 786,432 for the full table. The next call also
needs key zero and writes one new KV page (256 bytes). An identical
third call writes no KV or bias bytes. The test compares the range
result to a full dense reader and then replays the same request with
dense inputs on the narrow reader. Switching encodings writes no new KV
pages. These are binding transfer counts, excluding caller storage,
CPU work and provider workspace.

The standard ONNX tests cover distinct Boolean and FP32 masks, a shared
bias with unequal valid lengths and a changed mask that exceeds the grant.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=visible_ranges_ \
  --test_arg=two_slots_span_a_32k_boundary --test_arg=compact_shared_bias_ \
  --test_arg=compact_pages_cover_ --test_arg=mixed_reads_fit_ \
  --test_output=all --nocache_test_results
```

#### Sparse ranges across layers

In the 33-row CPU fixture, the second layer holds two FP32 key and three
FP32 value components per row. Warming rows 0..16 and 32..33 costs 640
bytes including tail padding. A full read adds 320 bytes for the middle
page and 12 bytes for the table. Warming all 972 bytes up front leaves
zero KV or table writes on demand. These are binding byte counts. Actual
overlap and latency depend on scheduling and the device.

The [32K boundary test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
also binds 256 queries to the same 32,767-row Host history. The replica
has 2,048 blocks of 16 rows and one 2 MiB INT32 block table. On a second
identical bind it keeps the table address, writes zero KV and index bytes,
and requests less than 32 KiB from the calling thread's Rust allocator.
The test excludes initial allocation, first placement, execution and any
provider storage. Before borrowing the rows this case requested 4,771,772
bytes on macOS arm64, including two temporary tables.

The [window test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
varies two query lengths over an immutable 48-row bank. Each row holds
two FP32 keys and two FP32 values. The test compares reader results with
the visible keys and checks the sum of the actual K and V binding uploads
against the replica's live and cleared bytes on every call.

|Visible end|Live bytes written|Bytes cleared|Reason|
|---|---:|---:|---|
|35 → 36|16|0|Expose one more row of the same page.|
|38 → 37|0|16|Hide one row while retaining the visible prefix.|
|37 → 34|256|48|The first query can see key 31 again. Reload its 16-row page and clear three rows in the last page.|

These counts cover binding writes. A provider can still pack data internally.
The [grouped test](../../../crates/nxrt-engine/tests/state_kv_pages/replica.rs)
cuts a 19-row branch back to 17 and restores it using shared or Host storage
with two KV heads and unequal K and V widths.

Run `cargo test --locked -p nxrt-engine --test state_kv_pages replica::dispatch`.
The same two-reader fixture above exercises Native CPU persistent I/O with
each source encoding. The two distinct queries and contexts, one explicit
mask and shared length input bring the total to 2,336 binding bytes
(previously 2,160 with serial reuse). A 2,335-byte limit fails before
binding allocation. Counts below are bytes per batch
observed through the binding API, excluding executor workspace and private
copies.

|Batch|Live K/V|Zero fill|Q + mask + lengths uploads|Context downloads|
|---|---:|---:|---:|---:|
|First|720|1,200|128 + 64 + 16|192|
|Reversed, after one branch commits|80|0|128 + 17 + 16|192|

The initial INT32 block table costs 16 more bytes. Subsequent writes cover
changed words. The second batch keeps the common 16 rows in place plus
the committed branch's first tail row. It writes one new row per branch.
Both readers share each update.

The mock provider fails after a ranged write has modified its destination.
The retry must initialize the entire pool and table. A second test fails
inside reader two in both serial and multi-output graphs, checks both
heads and page counts, and retries with
new values on a fresh bound session. The ordinary tensor session also
supports retry on its original executor. These tests cover synchronous
CPU transfers.

The [mask retry](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
injects a failure after the first of two FP32 head edits reaches the
binding. Retrying the identical input restores both heads with one full
mask upload and zero KV page writes. Reverting both edits writes eight
bytes, then another identical request writes zero mask bytes.

#### Historical Metal control with serial reader bindings

These packing measurements predate the multi-output graph. The commands
apply to the earlier checkout. For current binding counts see below.

On the same M5 Ultra, both readers ran exclusively on Drift Metal.
The persistent executor binds **Host** buffers. Its second batch uploaded
120 live KV bytes to those buffers. Metal still repacked all 1,920 KV
bytes on each indexed read. Shared tensors avoided that extra packing.
Both paths matched the CPU reference for both encodings, including
cancellation and reversed batch order.

|Reader storage|Partition compilation|Graphs per read|Host input bytes per read|Repacked bytes per read|
|---|---|---:|---:|---:|
|Shared tensors|Enabled|1|320|320|
|Persistent Host bindings|Enabled|1|2,256|2,240|
|Shared tensors|Disabled|3|2,912|2,912|
|Persistent Host bindings|Disabled|3|4,832|4,832|

Each row covers eight reads. Sum `drift-metal` counters across graphs
within one read. The remaining 320 indexed bytes cover Q and the widened
mask. These counters exclude CPU replica writes and do not measure DRAM
traffic, hardware capture or elapsed time. Prefer the shared path for
this workload when minimizing packing.

Use the Metal environment above with debug plugin SHA-256
`b0fc1d543a895cb4cdbcab2e43c6f2427aee7be36fb709e81ad90734c2405557`
and the backend in the first table. Run under the shared Darwin lock.

```sh
for mode in 1 0; do
    NXRT_DRIFT_COMPILE_PARTITION="$mode" NXRT_DRIFT_METAL_TIMING=1 \
    NXRT_DRIFT_METAL_TRANSFER_TIMING=1 \
    cargo test --locked -p nxrt-engine --test state_kv_pages -- \
        --ignored replica::dispatch::metal_ --test-threads=1 --nocapture || break
done
```

#### Linear fixed banks

The [linear prefix fixture](../../../crates/nxrt-mobius/src/state/tests/conformance.rs)
writes two tokens into each of two four-slot banks. The lanes start at
0 and 2. Both readers take lengths [2,4], a two-key causal window,
scale 0.25 and softcap 2. Only the second reader takes explicit holes.
The scalar check covers different K/V widths, unwritten slots filled
with 99 and a fully hidden final row. Neither reader builds a slot grid.

Run `bazelisk test //:nxrt-mobius-test //:onnx-gguf-importer-test-lfm3_native`.
The mixed local/global model checks shared length identity and compares
chunked fixed logits against the growing decoder. The scalar fixture
also passed with exclusive Drift Metal placement on Apple M5 Ultra in
both partition modes. With the trusted Metal environment and host lock
above, run the following for each mode.

```sh
cargo test --locked -p nxrt-mobius --lib -- --ignored --test-threads=1 \
    state::tests::conformance::metal_linear_prefix_
```

Run `bazelisk test //:onnx-gguf-importer-test-qwen4exp_causal_native` for
hybrid attention. Synthetic backbone and MTP graphs at capacities 16 and
4,096 fit a 16 KiB inline limit with the same node count within each pair.
The previous 4,096-entry INT64 slot array alone needed 32 KiB. Check the
two linear writes, the absence of a slot comparison and the length input.
The CPU draft compares logits and hidden states with a growing cache on a
three-token chunk and a continuation. Backbone cases cover resuming after
right padding and crossing the selection budget. These are graph and
numerical checks, not measurements of peak memory or throughput.

#### Reading the same keys in different storage orders

The [reader tests](../../../crates/nxrt-mobius/src/state/tests/conformance/readers.rs)
compare linear and wrapped banks against scalar GQA calculations for two
lanes, two query heads and different valid lengths. Cases cover a per-head
bias, right lookahead, causal clipping, fully hidden rows and maximal INT64
window bounds. The graph checks that neither a shared per-head bias nor
per-lane key padding needs query-sized rotation indices. Run
`bazelisk test //:nxrt-mobius-test` with ORT disabled.

The [portable example](../../../crates/nxrt-mobius/examples/state_kv.rs)
writes each bank once. Two readers use the successor. One reads a Boolean
mask with holes. The other applies a local causal rule, scale, softcap and
a shared five-element key bias. The [reference script](../../../scripts/verify_state_kv.py)
reorders valid keys in NumPy before selecting the window, independently
of the graph's physical addressing. It compares each reader and both
feedback outputs over five steps for each indexed write mode.

#### Visibility for flattened replica queries

The [length tests](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/lengths.rs)
append two tokens after one committed row. Both queries reference a single
frozen page table. The first sees length 2 and the second length 3. For a
two-key window the expected values come from [1,3] and [3,9]. The test uses
one uniform and one nonuniform query head, scales 0.25 and 0.5, and
softcaps of 1, 2 or none.
It checks both contexts of each reader against scalar math (absolute
tolerance 0.00003) and checks the committed version remains unchanged.

|Two readers, capacity 32|Visibility uploads per batch|Q uploads per batch|Binding budget|
|---|---:|---:|---:|
|Identical policies, same Q and score edge|16 bytes|32 bytes|864 bytes|
|Different windows, scales or softcaps, same Q|16 bytes|32 bytes|896 bytes|

These are binding counters on Native CPU and Drift Metal, Apple M5 Ultra,
macOS 27.2.1, debug build, ORT disabled. The cases exercise different
visibility policies. The previous different-window path uploaded
2 × 2 × 32 = 128 Boolean bytes. Lengths grow only with query count.
The extra context binding costs 32 bytes here. The binding budget
includes pages and the block table, excluding provider packing and
workspace. These figures do not establish a latency improvement.

The [packed head test](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch.rs)
uses two KV heads, two readers with different queries, four query heads
per reader, key width two and value width three. A shared Boolean mask
uploads 64 bytes. With 2,320 binding bytes both readers run together.
At 2,319 bytes they run serially, and below 2,160 bytes neither schedule
fits. Both successful plans upload 128 query bytes, return 192 context
bytes, match sequential attention and publish only the selected prefix.
See the [matched fork comparison](fork.md) for the unmasked case.

The same fixture compares two explicit readers with sequential CPU
attention on a fork. It alternates broadcast and per-head inputs across
tokens and calls, including fully hidden heads. A large positive bias
outside the second query's window must have no effect. Per two-query
dispatch the Boolean input uses 128 bytes. The FP32 bias uses 256 bytes
with a declared singleton head axis and 512 with a symbolic axis. The
binding totals are 1,264 and 1,520 bytes respectively. Both limits admit
the reader and one byte less fails. These counts include no length port.

The projected-page test starts from a pinned 31-row history and appends
two tokens across a 16-row page boundary. All local cases copy 17 live
rows (272 bytes). Adding a global reader copies 33 (528 bytes). This is
the first projection of FP32 K and V with two components each. The
counts exclude clearing, indices and provider transfers. Every case
compares both contexts against a sequential fork and accepts one token,
then exports all 32 rows including the first page.

For two readers using 16-row chunks, a ceiling of 2,048 blocks and
2,048 columns fits a 632-byte persistent binding budget. Two page slots
use 512 bytes, two table entries use 8, lengths use 16, Q uses 32 and
the two outputs use 64. There is no mask port. The test also covers
three-row chunks, per-head holes and a windowed FP32 bias.

The CPU test `two_slots_span_a_32k_boundary` and the exclusive Metal test
`metal_reads_committed_32k_bank` repeat the aligned case with 32,767
committed rows. Both check the same 632-byte binding budget
and 272 live bytes copied. Both rows are scored before accepting just
the first. The original pin and the new 32,768-row version share 2,047
complete pages. Each has its own tail. These counts exclude the source
store, page metadata and workspace.

At 32,768 committed rows the [grouped bias check](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/groups.rs)
binds two heads with three FP32 query rows each (786,432 bytes). Hiding
the final key in rows zero and two and revealing the first key in row
three used to upload 262,152 bytes. Row-level tracking uploads 12 bytes
in two writes. The last two edits touch across the head boundary.
Repeating the input uploads zero mask bytes. Both rebinds leave KV pages
and indices untouched. These are Host binding counters, excluding the
Host scan, provider packing and workspace. The test checks the contexts
on CPU and Metal with partition compilation both enabled and disabled.

The [position tests](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/positions.rs)
reuse one compiled reader for prefixes of 31 and 5 rows. Both two-query
batches are checked against sequential CPU forks. Cases include distinct
slopes of the same shape, a shared slope with per-head holes, repeated
and reversed coordinates, INT32 extremes, fully hidden heads and a
rejected short coordinate history. With capacity 48, each immutable bias
uploads 192 bytes for one slope or 384 for two across both batches
combined. Lengths upload 32 bytes total. The two static readers together
fit 1,288 or 1,672 binding bytes respectively. One byte less fails.
These are binding counters, excluding provider packing and workspace.

Use the Metal environment and lock above, with timing disabled. Repeat the
first command with `NXRT_DRIFT_COMPILE_PARTITION=0` for the unfused control,
adding `--skip metal_reduced_logit_preserves_the_original_column` because
that score reduction requires whole-partition compilation.

```sh
cargo test --locked -p nxrt-engine --test state_kv_pages -- \
    --ignored replica::dispatch::lengths::metal_ replica::dispatch::positions::metal_ --test-threads=1
cargo test --locked -p nxrt-ep-drift --no-default-features --lib -- \
    --ignored --exact attention::indexed::tests::metal_rebinds_across_invalid_and_negative_tables
```

The latter test requires the indexed kernel directly. It rejects invalid
lengths and block indices, reuses the kernel with new valid lengths and
checks the result against the selected physical rows.

### Multiple queries per history

Run the same engine test binary with `--ignored --exact
replica::dispatch::groups::metal_grouped_bank_keeps_one_table_and_compact_padding`
under the lock with partition compilation enabled. The current fixture
uses histories of 2 and 17 tokens, four query positions each and three
readers. The causal and bidirectional local readers share the same left
edge. Only the latter can see key zero at position −1. The third reader
has no window. Native CPU and exclusive Drift Metal both passed the
dynamic and bound checks. With a padded prefix, the bound reader uploads
64 bytes of padding and 32 bytes of ends across all three readers.
These are Host binding counters before private packing.

Run `bazel-bin/_nxrt-ep-drift-test --ignored --test-threads=1 lookahead
metal_direct_half_attention` with the same Metal backend. This checks
short and streaming indexed reads against FP64 through 32K keys, dense
and flash appends against uniform-logit means, and FP16 and BF16 reads
in both layouts. The runs above check correctness without timing.

The historical measurements below used two readers and only plain,
padding, bias and chunk rules, eight calls in total. They sum
`repacked_bytes` across the `drift-metal inputs=` lines with both timing
variables enabled and partition compilation on.

|Debug plugin on the same Metal backend|Graph executions|Repacked input bytes|
|---|---:|---:|
|`4a972edc8` with separate gathers|32|38,272|
|`4a0ffd7fb` indexed multi-row reads|16|27,776|
|Indexed reads with packed Boolean masks|16|22,816|

A single reader without a mask repacked 904 bytes. Two 32-key padding
rows added 8 bytes instead of 256. Eight chunk rows added 32 instead of
1,024. The FP32 bias still added 2,048 bytes. The public Boolean binding
keeps one byte per key. Drift writes one bit per key to a private INT32
input, rounding each row up to a whole word. The scalar mask broadcasts.
A short vector hides every missing key, including unused bits in its last
word. The 32,768-key packing test checks a 4,096-byte payload. Run the
indexed kernel tests by replacing the exact filter with
`attention::indexed::tests::metal_` and removing `--exact`.

Each reader in this small fixture binds the page pools separately and materializes scores
and probabilities. The counts measure this fixture's input packing only.
They exclude device-local traffic and give no model latency estimate.

### Streaming indexed attention

The [direct test](../../../crates/nxrt-ep-drift/src/operators/attention/indexed/stream_tests.rs)
uses two histories, four Q heads grouped over two KV heads, 16 query rows,
key width 32 and value width 64. It maps 32,768 logical keys onto five
repeated 16-token pages. A short Boolean mask, causal alignment and softcap
are all active. The FP64 reference checks every output, including empty
rows. The second call rebinds the same kernel with different lengths.

The separate `metal_streamed_log_normalizers_match_fp64` test checks the
second output on grouped and single-query reads, repeated pages, disjoint
pages and a sliding window. It compares the log of the FP64 denominator
and all context values. The [engine checks](../../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch/reductions.rs)
use exclusive plugin placement with indexed fusion enabled. Run these
correctness checks with the Metal environment and lock described above.

```sh
bazel-bin/_nxrt-ep-drift-test --ignored --exact \
    attention::indexed::stream_tests::metal_streamed_log_normalizers_match_fp64
NXRT_DRIFT_COMPILE_PARTITION=1 bazel-bin/_nxrt-engine-test-state_kv_pages \
    --ignored replica::dispatch::reductions::metal_ --test-threads=1
```

The measurements below cover the context-only path.

|Apple M5 Ultra, 32K capacity|Metal nodes|Buffer plan live peak (bytes)|Second call GPU ms, median (range)|
|---|---:|---:|---:|
|`33ba271fb` with the same fixture|3|33,595,392|15.86 (15.83–15.91)|
|Streaming|1|118,800|5.25 (5.24–6.36)|

The two full FP32 intermediates alone would require 32 MiB. The live peak
includes buffers in the backend plan and excludes other process memory.
Both runs reported 102,408 host input bytes. Page reuse is high and only
one batch member has a long history. The GPU times describe this fixture
only. They exclude compilation, CPU work and model scheduling.

Use the Metal backend and exclusive lock described above. Build the Bazel
`//:nxrt-ep-drift-test` target on both revisions. For the baseline add only
the test file linked above and its module declaration in `indexed.rs`.
Run each binary in a fresh process with `NXRT_DRIFT_METAL_TIMING=1` and
transfer timing off. Alternate baseline and streaming in ABBA order four
times, discarding the first quartet. In each of six measured processes per
revision take the first `live_peak` and the second `drift-metal inputs=`
line's `gpu_ms`. The 528-key windowed case follows those two 32K calls.

```sh
bazel-bin/_nxrt-ep-drift-test --ignored --exact --nocapture \
    attention::indexed::stream_tests::metal_grouped_long_history
```

The engine test `replica::dispatch::lengths::metal_reads_committed_32k_bank`
reads a published 32K history with one or 18 queries. It checks padding
and repeated per-query masks against exact binding budgets. For two
heads and 18 queries the repeated column costs 36 Boolean or 144 FP32
bytes, including rows with no visible keys. These counts measure the
engine binding before any provider packing.
Run it with partition compilation both on and off. With compilation on,
the full reader emitted one node. The 48-key local view retained the
three-stage fallback. Both preserve the version and exact binding limits.

#### Scalar visibility and bias

The [indexed tests](../../../crates/nxrt-ep-drift/src/operators/attention/indexed.rs)
separate two checks.

- The rewrite test uses a logical `[2,2,4096,196608]` score grid
  (3,221,225,472 elements). Direct and expanded Boolean and FP32 scalars
  each bind a single value. Only a streaming-capable plan may fuse this
  graph. This test inspects the plan without executing that workload.
- On Apple M5 Ultra, `metal_expanded_scalar_rebinds_over_paged_prefixes`
  runs a smaller graph with three physical pages of 16,384 keys each.
  Each of two heads reads the same pages in opposite order across two
  sequences. The first sequence sees two pages and averages 2 and 6.
  The second sees only the page containing 10. Rebinding the same kernel
  from visible to hidden and back returns (4, 10), (0, 0), (4, 10)
  for both a Boolean mask and FP32 bias. This checks addressing and
  rebinding. No timing or peak-memory claim follows from this test.

Use the backend setup above and run the correctness checks under the
shared host lock with ORT unavailable.

```sh
cargo test --locked -p nxrt-ep-drift --no-default-features --lib -- \
    --ignored --test-threads=1 attention::indexed::
cargo test --locked -p nxrt-engine --test state_kv_pages -- \
    --ignored --test-threads=1 replica:: --skip probe::
```

#### Single query over paged KV

Compare the same [indexed Attention tests](../../../crates/nxrt-ep-drift/src/operators/attention/indexed/stream_tests.rs)
with the three-stage implementation at `2f2f28829` and the workgroup
reduction. Both arms use a packed short Boolean mask, causal visibility,
softcap and live lengths. Each output is checked against FP64 within
`3e-4`. Each case also rebinds lengths with one empty history.

The first fixture maps two sequences onto five repeated pages. The second
uses **1,024 distinct pages** in permuted order with two long histories
(8,192 and 8,181 keys) and all 128 features active. Both use four Q heads
and two KV heads. The second fixture has 32 MiB of FP32 K/V inputs.

|Fixture and timer|Three stages, ms|Streaming, ms|Three stages, live B|Streaming, live B|
|---|---:|---:|---:|---:|
|Repeated 32K, second GPU interval|10.817 (10.714–14.082)|1.002 (0.813–1.862)|2,138,112|72,720|
|Repeated 8K, second GPU interval|2.700 (2.601–2.724)|0.272 (0.239–0.505)|565,248|66,576|
|Repeated 4,112, window 37, second GPU interval|0.994 (0.944–1.098)|0.042 (0.041–0.059)|306,192|67,648|
|Distinct 8K, synchronous Host call|4.766 (4.754–4.780)|2.231 (1.994–2.349)|33,822,736|33,564,688|

These are medians and ranges across six processes per arm on Apple M5
Ultra, macOS 27.2.1. The repeated-page timing varied across runs.
An earlier six-pair 32K run measured 10.823 ms and 1.876 ms respectively. The buffer plan counts live backend buffers, including
inputs. It excludes process RSS and threadgroup memory. Both arms submit
once. Streaming removes two dense matrices and reads K twice. The 32K
case still binds 87,048 input bytes. In the distinct-page case, inputs
dominate memory. These timers do not measure full-model token throughput.

Use the same backend and host lock as above. Build the two Bazel test
binaries with identical `stream_tests.rs`. Run each exact test in ABBA
order four times in fresh processes and discard the first quartet. For
`metal_single_query_long_history` use the second `gpu_ms` per shape with
`NXRT_DRIFT_METAL_TIMING=1`. For `metal_single_query_disjoint_pages` unset
both Metal timing variables. Take `median_ns` across 11 synchronous calls
after the first. This includes view setup, dispatch and returning a Host
result. A separate trace supplies the buffer plan. Compilation, input
creation and result checks are outside both timers. The engine's
`metal_reads_committed_32k_bank` also verifies one query on a real 32K
bank without a length input, including the exact binding budget.

## Streaming convolution across sessions

[The fixture](../../../crates/nxrt-mobius/src/state/tests/conformance/stream.rs)
uses two standard opset 29 `CausalConvWithState` nodes. The first consumes
raw audio, the second consumes the first filter's output. Each of 32 channels
uses taps [¼, −½, 1] with dilation 1 then 2. The two histories have different
lengths (2 and 4), so a partial commit would mix two points in time. The
reference advances a scalar sample at a time. Small integer inputs and binary
fractions allow exact FP32 comparisons of every sample and both histories.

```text
CPU, width 1  →  drop source session  →  pin prefix and fork
                       ├─ cancel after Metal results, retry with different input
                       └─ run rejected input on sibling
                  same Metal session, width 128
                                ↓
                  alternate branches on Metal, width 1
                  restore empty state on one branch, run again
                                ↓
                  drop both Metal sessions, resume both on CPU
                  verify pinned prefix and pre-reset snapshots
```

The device test requires exclusive plugin placement and inspects the prepared
nodes. The CPU version runs by default. State crosses sessions through explicit
Host tensors. Device completion precedes the publication decision. Cancellation
here exercises a late veto, with no attempt to interrupt a GPU submission.
Replaying `metal_stream_handoff` with `NXRT_DRIFT_COMPILE_PARTITION=0`
and `=1` gave the same samples and histories. The trace counted 32 and
16 Metal graph executions respectively for the same 16 device calls.

### Measurement

[Raw rows](stream.csv) on Apple M5 Ultra, macOS 27.2.1, release build on
`278ba40a7` with this fixture, ORT unavailable. Each cell is the median of
six fresh processes. Within each round, alternate tensors first and feedback
first. Setup includes graph construction and placement. First call includes
any lazy compilation. System and shader caches may already be warm. Peak RSS
is the process high-water mark from macOS `/usr/bin/time -l`, including
validation, plugin loading and setup. Device allocation peaks remain unmeasured.

|Width 128|Setup ms|First µs|Warm p50 µs|Warm p95 µs|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|
|Native CPU tensors|4.79|64.3|5.15|5.31|18.26|
|Native CPU feedback|4.80|64.7|5.33|5.56|18.52|
|Drift Metal tensors|57.46|8615|274.58|347.58|148.79|
|Drift Metal feedback|56.59|8861|270.10|353.00|148.88|

After the first call, skip eight calls and time 64, including replacement
of both histories or reservation through publication. Generate inputs and
check outputs outside each timer. The last untimed call compares the history
addresses before and after publication. Both addresses stayed unchanged in
all feedback processes. The tensor control moves the outputs directly.
Metal p50 ranges overlap (254–284 and 263–291 µs), with one tensor p95 of
1,042 µs. These observations describe this small graph only.

Separate traced processes ran the same 74 calls per Metal arm. Both arms
reused 768 convolution bytes on all 73 subsequent calls and reported zero
new graph staging allocations from call three. Every call still repacked
16,384 input bytes and copied 17,152 output bytes from Drift staging to Host
(16,384 signal plus 768 histories). Publishing those outputs preserved their
addresses, so optimizing the publication step alone would leave the staging
copies. Alternating branches in the separate handoff test reduced reuse to
at most 256 bytes per one-sample call. An executor-local cache must always
validate the supplied history.

### Reproduce on macOS

Use a trusted Metal backend. The release plugin SHA-256 was
`5b0fe27d1c391ebf9ef1cfe2b5aad6b4e6c176d68713a9619fc36a036d7ab66e`
and the backend was `a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d`.
The [driver](stream_probe.py) holds the Darwin lock described above across
the sweep, disables timing logs during measurement and prints separate
transfer summaries on stderr. The one-minute load average was 3.36 before
and after this run. Other background work is possible.

```sh
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
cargo build --release --locked -p nxrt-ep-drift --no-default-features
export NXRT_TEST_PLUGIN_PATH="$PWD/target/release/libnxrt_ep_drift.dylib"
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/path/to/libnxrt_drift_metal.dylib
cargo test --release --locked -p nxrt-mobius --lib host_stream_handoff
# Pass the executable printed on the Running unittests line above.
python3 docs/validation/state-kv/stream_probe.py /path/to/nxrt_mobius-test > stream.csv
```

## Typed streams and ordinary tensor execution

Does the synchronous [state program](../../architecture/STATE_OPERATORS.md#selecting-a-gpu-filter)
avoid a transfer when one filter consumes another's output? The
[fixture](../../../crates/nxrt-ep-drift/src/operators/causal_conv/state/tests/probe.rs)
builds the same ONNX 29 graph for every arm. A single FP32 initializer
holds three taps [¼, −½, 1] per channel. Dilation 1 then 2 gives separate
raw and filtered histories of 256 and 512 bytes. Each call accepts all
128 samples on each of 32 channels. A scalar reference checks all 4,096
output values and 192 history values exactly on each of 74 calls.

```text
ordinary    signal + two histories → InferenceSession → signal + two histories
typed split ticket → filter 1 → Host signal → filter 2 → publish both histories
typed fused ticket → [filter 1 → filter 2] at one cut → publish both histories
```

The ordinary controls move the two output tensors into the next call.
Metal requires exclusive plugin placement. We run the normal graph as one
partition and also disable partition compilation to separate the cost of
two executions. The typed arms select both filters on one explicit Rust
provider. Each measured step includes reservation, staging and publication.
Inputs already have their native representation at the start of each timer.
Input generation and all correctness checks run outside the timed step.

### Before whole-chain placement on Apple M5 Ultra

On macOS 27.2.1, the typed CPU path had lower warm p50 in all six pairs.
On Metal, the whole tensor graph won all six pairs. Keep whole-graph
execution available when placing a typed region. These results motivated
the [whole-chain comparison](#whole-chain-comparison) below.

[All 30 process measurements](typed_stream.csv) used production sources at
`86d5011c8` with this test fixture, release mode, and ORT unavailable.
Cells are medians of six process values, with the p50 range in parentheses.
Cold total is the median of paired setup plus first-call times. Peak RSS
comes from macOS `/usr/bin/time -l` and includes process startup, libraries
and validation. GPU allocation peaks were not measured.

|Path|Setup ms|First µs|Cold total ms|Warm p50 µs (range)|Warm p95 µs|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|---:|
|CPU tensors|5.81|71.52|5.88|6.06 (5.42–6.71)|6.98|18.04|
|CPU typed|0.26|16.73|0.28|4.58 (4.25–4.71)|4.71|10.73|
|Metal tensors, whole|96.58|9,747|106.28|283 (252–330)|1,065|269.09|
|Metal tensors, split|39.24|63,227|103.10|457 (448–480)|1,760|260.39|
|Metal typed|92.76|5,895|98.70|450 (445–503)|1,654|250.48|

The split and typed Metal p50 ranges overlap. The split path defers
compilation to the first call. Both tensor arms include the session and
dynamic plugin layers. The typed path uses an in-process Rust compiler.
These comparisons describe complete paths for this small graph. They
cannot isolate the overhead of a write ticket, or predict another model.

#### What crossed the boundary before fusion

Separate traces recorded 74 calls in each arm. Each row below describes
one chunk. `host_input_bytes` counts copies into the backend and
`repacked_bytes` describes a subset of those bytes. The two counters
overlap. Runs are native executable calls, independent of command buffer
splits introduced by tracing.

|Metal path|Calls|Runs per chunk|Host input bytes|Repacked bytes|GPU copy dispatches in / out|
|---|---:|---:|---:|---:|---:|
|Whole, first|1|1|17,152|16,384|0 / 1|
|Whole, remaining|73|1|16,384|16,384|0 / 1|
|Split tensors|74|2|34,304|0|0 / 0|
|Typed|74|2|34,304|0|0 / 0|

The whole graph reused 768 history bytes after the first call and reported
17,152 Host download bytes every time. Each two-run path reported 17,024
then 17,280 Host input bytes every call. That is two signals of 16,384
bytes each, two uses of the 384-byte taps and both histories. Their zero
GPU copy-dispatch counts still allow Host copies. These standalone kernels
have no graph download counter. A full intermediate signal crosses the
Host boundary, accounting for 16,384 of the 17,920 extra input bytes
relative to the warm whole graph.

Every address check observed zero bytes relocated. The typed adapter
still [builds new histories](../../../crates/nxrt-session/src/state/conv_chain.rs)
from the raw samples before publication. Replacing publication alone
cannot remove the intermediate transfer. No zero-copy claim follows.

|Release artifact|SHA-256|
|---|---|
|Unit test executable|`d30770574333cecc09e8c987d48be1e449d3b5b6760e6f0dcc4d83d8d7b8d4f0`|
|Drift plugin|`6950598a46e993a3441db062756abe491925680393b8913c6bf6fd2519bdc645`|
|Metal backend|`a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d`|

### Whole-chain comparison

The [36 process measurements](fused_stream.csv) use `15e517a76` plus the
whole-chain change on the same M5 Ultra and OS. Use the controls from this
run for comparisons. The two typed Metal cases run the same test with
`NXRT_DRIFT_COMPILE_PARTITION` off and on. The test verifies the selection.
Both accept all samples. The columns use the definitions above.

|Path|Setup ms|First µs|Cold total ms|Warm p50 µs (range)|Warm p95 µs|Peak RSS MiB|
|---|---:|---:|---:|---:|---:|---:|
|CPU tensors|5.94|71.90|6.01|6.48 (5.04–6.67)|6.83|18.14|
|CPU typed|0.27|16.46|0.28|4.50 (4.38–4.83)|4.67|10.71|
|Metal tensors, whole|73.29|9,672|82.71|283 (262–294)|1,010|158.16|
|Metal tensors, split|38.82|39,168|77.94|452 (431–463)|1,777|150.29|
|Metal typed, split|68.11|5,912|74.02|441 (401–477)|1,531|140.09|
|Metal typed, fused|67.88|5,153|73.02|250 (232–268)|944|140.38|

Fusion reduced the median warm p50 by 43% relative to split typed execution.
It beat both that control and whole tensor execution in all six p50 pairs.
CPU was still faster for this small chunk. The experiment measures complete
paths and cannot attribute the difference solely to bytes copied. It gives
no placement threshold for larger chunks or other devices.

Separate traces reproduced the tensor and split counts above. Every fused
call ran one two-node executable. It copied 17,924 input bytes into the
backend, including 4 repacked bytes for the shared cut. Removing the
16,384-byte intermediate signal and adding that cut saved 16,380 bytes per
chunk. The remaining inputs include the initial signal, 768 bytes of taps
and 768 bytes of history. The typed graph still returns the final signal
and both histories through Host pointers. It reports no graph download
counter. Publication relocated zero bytes in all 36 address checks.

|Release artifact|SHA-256|
|---|---|
|Unit test executable|`d8a99ce73f30e12fd07764a7caa3e5151635812d7f52b4974ee43be0ea1ffeec`|
|Drift plugin|`765059b441d35f04aa19130474bb1339d8109ff5614d52b7ae575b1abe21e13f`|
|Metal backend|`a21b9ace21a33f507b22b9d7ddc22b1183ce8a27197209ee2e44f84c56d6753d`|

### Reproduce the comparison

Use Apple Silicon with a trusted ML Drift v5 Metal backend. All arms use
one release test executable. Build the tensor plugin from the same tree.

```sh
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
export NXRT_ML_DRIFT_BACKEND_LIBRARY=/path/to/libnxrt_drift_metal.dylib
cargo build --release --locked -p nxrt-ep-drift --no-default-features
export NXRT_TEST_PLUGIN_PATH="$PWD/target/release/libnxrt_ep_drift.dylib"
cargo test --release --locked -p nxrt-ep-drift --no-default-features --lib --no-run
# Use the printed unit test executable and a new directory.
python3 docs/validation/state-kv/typed_stream.py /path/to/drift-test /tmp/stream-results
```

The [driver](typed_stream.py) holds the shared Darwin host lock, checks
artifact hashes before each launch, requires GPU utilization at most 10%
and waits for local Rust and Clang compilation to finish. The idle check
is a sample. Other desktop activity may still occur during a call.
The driver collects transfer traces separately, then runs six rounds
without tracing, reversing CPU order and using each permutation of the
two Metal tensor paths and the typed pair once. The typed paths stay
adjacent and alternate which runs first. Use the driver and fixture at
`15e517a76` for the earlier three Metal cases. Every case gets a fresh
process. System and shader
caches may already be warm. Setup covers graph and provider construction,
placement and any eager compilation. First call includes lazy compilation.
Skip eight more calls and take nearest-rank p50 and p95 over 64 calls.
Call 74 checks history addresses before and after publication or tensor
replacement. This measures relocation at that boundary only.

## Alternating two Native models

```sh
bazelisk build //:nxrt-serving-test
uv run --no-project --with onnx==1.24.0 python docs/validation/state-kv/rotation.py
```

The [runner](rotation.py) compares keeping both models and their sessions
resident (R) with a one-model publication limit (P). P checkpoints to Host
and parks after each turn. The next load retires the previous pool. Each
process starts with A loaded and runs AB four times. B uses the same
tiny-llm fixture with the FP32 feed-forward width increased from 32 to
262144 (33 MiB of synthetic projections and bias). Both paths append one
input token and generate two tokens per turn. All token IDs and committed
positions matched across arms. Closing or dropping the last owners and
unloading both models returned the shared Host charge to zero every time.

Apple M5 Ultra, macOS 27.2.1, Native CPU, Bazel fastbuild, ORT disabled.
Each round ran R P P R R P with a fresh process per arm and a cooperative
host lock. Filesystem caches and background load can vary. Each timing
below is the median of six switches after the initial AB pair, from park
of the previous session through load and binding of the next. It excludes
generation. RSS is the kernel high-water mark for the whole child process.

|Round|Arm|Loads after startup / retirements before teardown|Switch µs, three processes|Peak RSS MiB|
|---|---|---|---|---|
|1|R|1 / 0|1.5, 1.5, 1.5|165.81, 165.95, 165.69|
|1|P|7 / 7|169716, 167948, 169408|171.95, 166.92, 171.70|
|2|R|1 / 0|3, 2.5, 2.5|166.75, 167.03, 166.64|
|2|P|7 / 7|205629, 199027, 190163|175.42, 176.95, 176.73|

Reload dominated P. Its last small-model turn held 29,347 governed Host
bytes versus 68,189,988 for R. Peak RSS did not improve. The large model
dominates the pair and count-based admission allows construction to
overlap the incumbent. Use this probe for lifecycle and churn checks.
Production latency and device memory require measurements on the target
model pair and provider.
