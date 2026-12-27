# When does feedback need a recovery function?

Discussion draft for [ONNX #8973](https://github.com/onnx/onnx/issues/8973).
The models below use ordinary graph inputs and outputs. The proposed binding
fields are not serialized.

## A concrete distinction

A streaming model can carry its final matrix and convolution history straight
into the next call. A verifier might run four candidates and accept only
two. Wiring both final outputs back would commit two rejected steps.
There are three separate questions.

|Question|Where the answer lives|Example|
|---|---|---|
|What feeds the next call by default?|Feedback declarations and initialization|Pair `next_matrix` with `matrix`, and `next_history` with `history`. The example supplies both initial tensors explicitly.|
|What does one invocation compute?|Operator semantics and a pure graph|A dilated causal convolution feeds gated linear attention. Verification requests a trajectory. Ordinary continuation omits it.|
|Which result survives?|Caller decision and an optional pure state function|Given an accepted count per row, select the matrix and reconstruct the corresponding raw window. Publish them together after successful completion.|

This example exercises the [state-function idea](https://github.com/onnx/onnx/issues/8973#issuecomment-7691709705)
and the [question about abstract storage](https://github.com/onnx/onnx/issues/8973#issuecomment-7707829059).
A backend can hold opaque pages or recurrent buffers internally if every
observable tensor and continuation agrees with the public graph. A binding
alone gives no permission to overwrite a still-visible input. Two branches
can start at the same value and keep different successors.

## Why terminal outputs can lose the accepted state

Use two rows, one two-dimensional key/query head, two value heads, zero
initial matrices and zero log decay. All raw samples and initial histories
are ones. Both convolution filters produce 0.75. Every verification query
reads only the second coordinate.

|Row|First coordinate of the four keys|All readouts|Final matrix|First-coordinate read after accepting two|
|---|---|---|---|---|
|A|1, 0, −1, 0|Zero|Zero|0.75 in each head|
|B|0, 0, 0, 0|Zero|Zero|Zero|

The second key coordinate is always zero. Both final convolution histories
are identical. At step three the first row cancels its earlier update.
A new query with key zero and query `[1, 0]` exposes the difference at the
two-step cut. No function of just the ordinary readouts and final carries
can distinguish these rows. Retaining the original inputs and rerunning
the accepted prefix remains a valid alternative for this deterministic graph.

## Portable recovery in opset 29

[ONNX #8757 was resolved](https://github.com/onnx/onnx/issues/8757#issuecomment-7336444176)
by the optional `states` output of
[LinearAttention-29](https://onnx.ai/onnx/operators/onnx__LinearAttention.html).
The [Mobius example](../../../crates/nxrt-mobius/examples/state_recovery.rs)
uses three independently loadable graphs. Each call has explicit inputs.
The decision can arrive after the first invocation returns.

```text
    initial matrix M0 + history H0 + four raw samples + Q, K, log decay
                     │
                verify.onnx ───► readouts, final M4, final H4
                     │
           trajectory [M1, M2, M3, M4]         caller chooses [k0, k1]
                     │                                  │
                     ▼                                  ▼
      M0, H0, raw ───────────────► select.onnx ◄─────────┘
                                       │
                            validity, selected H and M
                                       │ all rows valid
                      next inputs ──► step.onnx ──► readout, next H and M
```

For each row with accepted count `k` in 0…4, gather entry `k` from
`Concat(M0[:, None], trajectory, axis=1)` along the time axis. The initial matrix
covers cut zero. The history width is four because the convolution has
three taps and dilation two. [CausalConvWithState-29](https://onnx.ai/onnx/operators/onnx__CausalConvWithState.html)
retains consecutive raw samples. Gather offsets `k + [0,1,2,3]` from
`Concat(H0, raw)`, including samples that were between filter taps.
Both gathers use `batch_dims=1`. Each row has its own cut.

The selector checks the signed count **before** adding offsets or indexing.
For an invalid row it returns false and the original pair. The caller must
inspect validity before advancing. The example rejects the batch if any
row is invalid. Invalid cases include negative indices, an extent overrun,
both INT64 extremes and a valid row paired with an invalid row. The function
requires a matched base, input block and trajectory. Shape checks cannot
establish their common origin. A runtime must retain that association.

## Reproduce and inspect the vectors

From the repository root with Cargo and a Python environment containing
ONNX 1.24.0 and NumPy 2 or newer, run

```sh
cargo build --locked -p nxrt-session --example conformance_runner
python conformance/run_state_tests.py --runner target/debug/examples/conformance_runner --output target/state-conformance
```

The [driver](../../../conformance/run_state_tests.py) builds the examples,
checks the graphs and writes standard ONNX backend-test directories under
`target/state-conformance/backend`. Each has `model.onnx` and numbered
`test_data_set_*/{input,output}_*.pb` tensors in graph order. Each Native
run starts in a fresh directory. Opaque port validation and obsolete revision
rejection run separately in Rust.

|Graph|Datasets|Reference and check|
|---|---:|---|
|KV portable and direct Attention|10|[Independent softmax](../../../scripts/verify_state_kv.py), five successive calls per graph from empty past through length 64|
|KV with two readers|5|One unrestricted read and one causal two-key window with independent per-lane lengths. Both consume the same successor.|
|Linear and circular KV|10|[Fixed banks](../../architecture/STATE_OPERATORS.md#linear-and-circular-kv-snapshots), per-row offsets, overwrite, wrap, unequal lengths, chronological masks and exact physical outputs|
|Noncontiguous KV|5|[Whole-row assignments](../../architecture/STATE_OPERATORS.md#noncontiguous-kv-rows) with negative positions, permutations, unequal K/V widths and exact physical outputs|
|Philox|3|[Known blocks](../../../scripts/verify_state_rng.py), including counter wraparound|
|Philox tensor|6|[Symbolic draws](onnx-rng.md) with independent NumPy expectations for whole, odd, empty and split draws|
|Philox in Loop|5|Two successive calls, an early exit at two of seven iterations and two empty scans with a nonzero input counter|
|Four-step verification|2|[NumPy recurrence](../../../scripts/verify_state_recovery.py) with FP64 accumulation and the cancellation example above|
|Per-row selection|29|25 valid pairs, three invalid batches and the cancellation example|
|One-step continuation|26|Every valid pair and the distinguishing query|
|RNN, GRU and LSTM|15|[NumPy gate equations](../../../scripts/verify_state_stream.py), unequal lengths, reordered lanes, reset and inactive carries|
|Window with Drop or ZeroPad|22|Absolute slices of the original signal, split and whole pushes, repeated flush and invalid checkpoints|

All 138 datasets passed on Native CPU with ORT unavailable, using Python
3.12, ONNX 1.24.0 and NumPy 2.5.5 on macOS arm64. Stock ONNX
ReferenceEvaluator exercises all 17 standard graphs with the limitations
below. The recovery check clears exported output
types and intermediate annotations before strict shape inference. It then
compares each inferred output type and shape to the declaration.

The [loop model](../../../crates/nxrt-mobius/src/state/tests/conformance/denoising.rs)
passed full checking and strict inference. The three nonempty reference
runs match all raw words, latent values and stream words exactly. ONNX
1.24.0 ReferenceEvaluator tries to stack an empty list for a zero-trip
scan. For a zero bound and a false entry condition the Native expected
values come directly from the unchanged inputs and an empty UINT32[0,4]
tensor. The converted CPU check below independently verifies both cases.

History, selected state, validity, KV tensors, raw RNG words, RNG successor
and uniforms must match exactly. Native also compares both recovered carries
byte-for-byte against a sequence of single-step calls. Context, readouts,
computed matrices and trajectory comparisons use absolute and relative
tolerances of 2e−5. Normal samples use 2e−6. These are small FP32 correctness
checks. They do not establish a GPU speedup, general reduced-precision
equivalence or direct support for these models in other runtimes.

### Two readers of one successor

The [Mobius example](../../../crates/nxrt-mobius/examples/state_kv.rs)
appends once. Only the local reader receives `valid`. Its last query
aligns with key `valid[b] - 1` in lane `b`. Each query sees at most
that query's aligned key and its predecessor. Empty rows produce zeros.

```text
past, chunk → KVAppend → next ──┬── full read
                                ├── local read ← valid[B]
                                └── next call
```

The two lanes grow through 1, 4, 16, 17 and 64 stored rows. The local
lengths are [0,1], [4,3], [13,16], [17,0] and [48,63]. Lane 1 hides
all 17 rows on call four. On call five its first query can see rows
15 and 16 (zero-based). Discarding the suffix would lose that history.
The oracle slices chronological rows and computes both softmaxes in FP64.
It also compares every returned K/V row exactly.

The tensor graph uses two Concats and two standard Attention nodes.
Only the second Attention receives `nonpad_kv_seqlen` at input 6
(zero-based). No dense mask is supplied. This case needs no new ONNX
operator. A binding can describe the full K/V feedback pair. The local
visibility limit belongs to that read and conveys no permission to
truncate or recycle storage.

### Stream checkpoints across calls

The [stream exporter](../../../crates/nxrt-mobius/examples/state_stream.rs)
uses three forward lanes, time-major input and width two. RNN and LSTM
return the full sequence. GRU omits that output. The first lengths are
`[3, 1, 0]`. The oracle supplies that successor to a continuation, a
sibling with lane order `[2, 0, 1]` and its last lane reset, another
continuation of the original checkpoint and an entirely inactive batch.
Each serialized case stands alone. H and C travel together. Native and ORT
must preserve inactive state bytes exactly and return zero padding.
Active sequences and computed carries use absolute and relative tolerances
of 2e−5 against FP64 gate calculations rounded to FP32 at the call boundary.

ONNX 1.24.0 ReferenceEvaluator produced nonzero values at padded RNN and
LSTM positions and a different GRU successor for the short lane. For this
additional check, truncate X to each distinct positive length, set every
length to that extent and compare the corresponding lanes only. Native
and ORT run the complete padded batches with the original lengths.

Window cases use width four and hop two. Push 3, 0, 2 and 4 samples,
then flush. Also run all nine samples with the end flag set. Compare
frames, absolute origins, acceptance and all four feedback tensors exactly.
The tests include a closed stream with pending overlap, a premature
advance and a cursor too close to INT64_MAX. Invalid checkpoints must
leave the old state intact. A Boolean-result Where for phase validation
passed full ONNX checking but prevented ORT CPU 1.32.0 from loading both
converted models. Mobius now combines the open and closed conditions with
Boolean And and Or. No window-specific conversion is needed.

## Independent CPU replay at opset 28

With the vectors from the preceding commands, install ONNX Runtime 1.32.0
in a separate Python environment with ONNX 1.24.0 and NumPy 2.5.5. Run

```sh
python conformance/run_state_ort.py target/state-conformance/backend
```

On macOS arm64, the default ORT 1.32.0 CPU session rejected all
17 unchanged standard opset 29 graphs at load time. Its diagnostic
reported support through opset 28. The [independent replay](../../../conformance/run_state_ort.py)
uses the ONNX version converter on in-memory graphs and the original
serialized tensors. The same output checks apply to both runners.

|Route to ORT CPU|Datasets passed|What this checks|
|---|---:|---|
|ONNX converter alone|110|Six KV graphs, raw and tensor Philox, the five Loop cases including both empty scans, selection at all tested cuts, three recurrent cells and two window policies|
|Expand the recovery fixture, then convert|28|Two verification cases and 26 one-step continuations including the distinguishing query|

Direct conversion of the recovery graphs rejects dilation 2. The example
also uses separate value-head counts and requests every recurrent state
during verification. The test checks the fixture's wiring, types, shapes
and attributes before expanding it. This includes the four Identity edges
that connect the two state inputs and two replacements to their operators. Concatenate history and raw samples,
apply a grouped dilated Conv, and slice the last four raw samples. For each
step and value head, compute `M = exp(decay) * M + key * filtered_value`
and reduce `M * query` along the key dimension. Stack the intermediate
matrices only when the graph requests a trajectory.

For fixed KV, the graph maps logical mask bits to physical columns.
The independent oracle gathers the valid keys and values in chronological
order before computing FP64 softmax. The two lanes use five slots, key
width two and value width three. ORT reported a full 80-byte key copy
and a 120-byte value copy on each of the ten TensorScatter calls. These ORT
diagnostics do not cover ScatterElements. Native copy costs require separate measurement.

All 138 converted datasets passed. This demonstrates a decomposition for
these fixed examples. Native receives the original opset 29 graphs with
ORT disabled. No conversion happens
in production or during the default conformance check.

## Recommendation for review

1. Keep feedback declarations useful on their own. Specify initialization,
   caller override and default continuation separately from optional recovery.
   A consumer that ignores the declaration should still be able to run a
   tensor model with explicit feeds.
2. Show how to compose a pure state function with a prior invocation,
   retained inputs and a later control decision. A per-row count by itself
   does not identify which invocation produced a candidate. Keep ownership,
   authorization, cancellation, fences and atomic publication with the runtime.
3. Preserve the distinction between growing attention and
   [fixed indexed KV replacement](https://onnx.ai/onnx/technical/kv_cache.html).
   The append cases above do not qualify arbitrary scatter updates. Physical
   paging, quantized storage and COW can vary behind the same observable
   transition. See the separate [page-reader checks](README.md#reading-pages-inside-attention).
4. Prefer the existing trajectory plus standard gathers for this workload.
   A full FP32 trajectory costs `4 × B × T × Hv × Dk × Dv` bytes before
   allocation overhead. [ONNX #8831](https://github.com/onnx/onnx/issues/8831)
   asks about compact recovery for delta updates. This gated example has no
   delta correction. Evaluate correction precision, retained bytes, replay
   cost and next-step parity on a real delta workload before proposing any
   additional output under the [operator criteria](https://onnx.ai/onnx/repo-docs/AddNewOp.html).
