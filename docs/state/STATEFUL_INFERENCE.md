# Run a model that carries state between calls

A streaming model needs the previous call's result to process the next
input. In NXRT that result can be an immutable state value. The graph
defines how to read it and produce its successor. Your application chooses
when the successor becomes visible, or delegates that decision to a workflow.

**New to stateful inference?** [Run the streaming sum on CPU](#run-a-streaming-sum).
It takes one command and creates its own model.

| Choose a graph interface | Start with |
| --- | --- |
| A graph and a loop you control | [Pass a state value](#pass-a-state-value) with `InvocationSession` |
| Choosing one decoder plan or two | [Compare cold startup, warm generation and state transfer](../benchmarks/decoder-plans.md) |
| Standard ONNX Attention with separate K and V inputs | [Read a paged history](#read-a-paged-history-from-onnx-attention) and check which execution path ran |
| ONNX Attention with past and present ports | [Append and reuse the result](#append-through-onnx-attention-and-reuse-the-result) even with intermediate `Identity` nodes |
| A fixed KV bank updated by position | [Check the required rows before import](#initialize-or-restore-a-fixed-kv-bank) and share it with an append session |
| A move to another session with limited memory | [Set a Host memory limit](#move-state-with-a-host-memory-limit) and retry from the original version |
| Several calls that must agree on the same version | [Bind named slots](#bind-named-slots) and publish together |
| A package that declares the loop and state groups | [Run a workflow](#run-a-workflow) with tensor inputs or a generation request |
| A package with private state inside one Python call | [Load a directory or archive](../../crates/nxrt-python/README.md#run-a-workflow-with-private-kv-history) and set a KV row bound |

| Read a large history | Start with |
| --- | --- |
| A graph that needs only the logical length or element count | [Query history length without reading the rows](#query-history-length-without-reading-the-rows) |
| A new execution shape and storage owner | [Move state between specialized sessions](#move-state-between-specialized-sessions) and keep a retry point |
| Several sessions derived from one graph | [Choose a session by tensor shape](#choose-a-session-by-tensor-shape) before materializing feeds |
| A decoder that needs only some logits | [Select logits before projection](#select-logits-before-projection) and keep the full KV append |
| A custom reader that uses one KV field | [Read only keys or only values](#read-only-keys-or-only-values) with a smaller Host staging budget |
| Several Attention nodes reading the same keys and values | [Share one history across query head counts](#share-one-history-across-query-head-counts) and pass one padding mask |
| A KV reader that already knows which keys are visible | [Pass logical key ranges](../validation/state-kv/README.md#pass-visible-key-ranges) to avoid building a dense Boolean or zero/negative-infinity mask. Keep additive rows for other bias values. |
| An ONNX exporter that inserts broadcast axes separately | [Keep padding and positions compact](../architecture/STATE_OPERATORS.md#exporting-compact-broadcasts) and check whether the session stayed on pages |

| Choose what to publish | Start with |
| --- | --- |
| A fixed memory budget for rewind points | [Preview which steps fit](#preview-which-steps-fit) before releasing anything |
| A sampler or input cursor that must match graph state | [Commit application data with slots](#commit-application-data-with-slots) |
| A winning result several forks deep | [Publish a descendant](#publish-a-descendant) while keeping each intermediate available |
| A decision after multiple private calls | [Keep only selectable results](#keep-selected-calls-private-until-a-decision) and publish one |
| A rejected suffix that needs replacement before commit | [Rewind a private trajectory](#rewind-a-private-trajectory) under the same writer |
| Even the first private call was wrong | [Replace all calls](#replace-all-private-calls) or commit only a caller checkpoint |
| Only some rows of one call are valid | [Select a row prefix](#select-a-row-prefix) and optionally run a correction |

| Run a workflow across calls | Start with |
| --- | --- |
| Several generation requests on one Engine | [Choose a session name](#choose-a-session-name) and release the right history |
| A callback failed while delivering a reply | [Check what the workflow committed](#check-what-the-workflow-committed) before retrying |
| A chained draft with complete dense KV | [Verify only new tokens](#verify-only-new-tokens) and feed the pending token once |
| A chained draft after another request ran | [Use one retained pass for drafting and recovery](#use-one-retained-pass-for-drafting-and-recovery) |
| Features prepared while a session could change | [Submit tensors at the observed version](#submit-tensors-at-the-observed-version) and reject a late result |
| A Native CPU workflow to resume on another worker | [Save and restore a session](NATIVE_SESSION_STATE.md#generic-native-cpu-workflow-files) and [check package inputs](NATIVE_SESSION_STATE.md#ordinary-native-component-files) |

| Serve and reuse sessions | Start with |
| --- | --- |
| A tool result ready after a wait | [Check the session version and append](NATIVE_SESSION_STATE.md#returning-to-a-session-after-other-work) or [stream committed tokens](NATIVE_SESSION_STATE.md#stream-a-tool-result) |
| A Native session with an edited prompt | [Reuse a complete prefix](NATIVE_SESSION_STATE.md#reuse-a-checkpoint-after-a-prompt-edit) from live state, a recurrent checkpoint or RAM/SSD blocks |
| Two Native sessions with common instructions | [Request a checkpoint once](NATIVE_SESSION_STATE.md#reuse-a-checkpoint-without-repeating-the-hint) and let the next session select a complete prefix |
| A batch of requests from different users | [Run the scoped batch example](NATIVE_SESSION_STATE.md#reuse-a-prefix-in-a-continuous-batch) to share eligible blocks only within each authorized group |
| A Rust service selecting a candidate after a tool returns | [Append exact tokens, select a branch and undo](../server/RUST_SERVING.md#choose-a-branch-and-keep-an-undo-point) by public session name and committed version |
| A cleanup job for an old branch | [Close at the observed version](../server/RUST_SERVING.md#discard-only-the-turn-you-observed) so a later edit or a replacement session survives |
| A Rust service moving a live session between workers | [Guard the next write with the destination version](NATIVE_SESSION_STATE.md#use-the-published-session-version) even when another turn finishes during handoff |
| Independent text prompts or chats in a Rust service | [Partition prefix reuse](../server/RUST_SERVING.md#partition-prefix-reuse-across-requests) and inspect hits in buffered or streamed responses |
| A recurrent model moving between a batch and a named session | [Save an exact checkpoint](NATIVE_SESSION_STATE.md#share-an-exact-checkpoint-between-a-batch-and-a-named-session) even with the block store disabled |
| Multiple sessions using LoRA or frozen request tensors | [Share conditioned prefixes](NATIVE_SESSION_STATE.md#share-conditioned-prefixes) inside an authorized scope |

## Run a streaming sum

From the repository root, run the [complete Rust example](../../crates/nxrt-engine/examples/streaming_sum.rs).
It builds a one-field model in memory and runs it on the Native CPU provider.
You need no model files, inference metadata, accelerator or ONNX Runtime.

```sh
cargo run -p nxrt-engine --example streaming_sum
```

The model adds each sensor reading to a running sum. The application
decides which readings count. Look for these four lines.

```text
first sample -> 2
discarded preview -> 102
accepted branch -> 5
next sample -> 9
```

The graph has two kinds of output. Read `total` to display a number.
Pass the opaque `next` value into `prior` to continue. The graph computes
both outputs from the same sum, but only the second carries state.

```text
first session    0 + 2 ──► 2    keep next, drop the session
                           │
second session             ├── +100 ──► 102   discard
                           ├── fork ──► 2 + 3 ──► 5
                           │                      │ promote
sensor slot                2 ────────────────────► 5 ── +4 ──► 9
```

Follow the example in three steps.

1. **Carry one value.** `model()` declares a bundle with one Float32 field
   named `sum`. `initial_fields` supplies zero. After `invoke`, clone
   `out.state("next")?` to keep the value beyond the call. For a simple
   loop, feed it back to `prior` and stop here. No slot or fork is required.
2. **Choose when to commit.** A second session uses a clone of the same
   `BundleOwner`. `StateSlots::start` puts the saved value in an application
   slot named `sensor`. `bind_slots` maps that slot to the graph's
   `prior → next` transition. Reserve against the version you read.
   `stage` runs the forward and `inspect` lets you check the provisional
   total. Call `publish()` to accept it or drop the pending result to
   discard it. Use `run` when every successful reading should count.
3. **Try a correction independently.** `fork_for_promotion` lets a child
   commit its own reading while the parent stays available. The parent
   accepts the child snapshot with `promote` only if the original parent
   version is still current. The last call reads the parent to prove the
   correction took effect.

If you see `StateConflict::Stale`, another commit has changed the head.
Pin it again and decide whether the reading still applies. Replaying a
reading already accepted by another writer would count it twice. A dropped
preview cannot undo an external action, so deliver accepted readings only
after the corresponding commit succeeds.

### Adapt it to your graph

Replace `model()` and the empty weight store in the example with the
graph and weights loaded together. Supply the model directory so external
weight paths resolve relative to the ONNX file.

```rust
let dir = std::path::Path::new("models/sensor");
let (graph, weights) = nxrt_loader::load_model_ir_bytes_with_weights(
    &std::fs::read(dir.join("step.onnx"))?, dir, &Default::default(),
)?;
```

Use a graph with native state ports. Match the names, field types and
initial values to its signature. For a model with KV history, use
[`KvOwner` and `empty`](#pass-a-state-value) instead of the sum bundle.
For a standard ONNX graph with ordinary past and present tensors, see
[sharing a history with a standard ONNX graph](../architecture/STATE_OPERATORS.md#sharing-a-history-with-a-standard-onnx-graph).
For a deployed package with its own loop, [run the workflow](#run-a-workflow).

## Try it on CPU

To try KV history, cancellation and package checkpoints, run this from
the repository root with [Bazel](../../bazel/README.md).
The tests create the graphs and a tiny package locally. No model download,
accelerator or ORT installation is needed.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=checkpoint_example:: \
  --test_arg=renamed_ports_handoff_read_and_fork \
  --test_arg=partial_import_and_cancel_cannot_publish_any_slot \
  --test_arg=--test-threads=1 --test_arg=--nocapture \
  --test_output=all --nocache_test_results
```

Expect four passes. The [workflow example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/checkpoint_example.rs)
saves one turn, closes the engine, changes KV storage and resumes. It
prints the following token IDs. A restart from empty state would repeat
`[4, 5]` on the same input. The resumed run matches the uninterrupted one.

```text
first [4, 5], saved 2 logical tokens
destination slot peak 512 bytes
restored 2 logical tokens, next [0, 0, 0]
uninterrupted next [0, 0, 0]
```

The other checks move one value between graph sessions, fork a committed
version and verify that a failed or cancelled write leaves both slots intact.

## Pass a state value

Use this path when your application already owns the loop. Load just the
graph and its weights. No inference metadata is required. In the
[`stream_one_value` test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/checkpoint_example.rs),
`decode.onnx` has tensor inputs `q` and `x`, state input `a`, tensor
output `z` and state output `a_out`. Here is the in-memory part of that
example, with an explicit Native CPU provider.

```rust
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_session::{ExecutionProviderOrder, Tensor, state::{InvocationSession, KvOwner}};
use std::sync::Arc;

let providers = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?));
let owner = KvOwner::dense(32.try_into()?);
let mut session = InvocationSession::new(graph, weights, providers, &[("a", owner)])?;
let row = |x| Tensor::from_f32(&[1, 1, 1, 2], &[x, 0.]);
let q = row(0.)?;
let x = row(2.)?;
let empty = session.empty("a")?;
let out = session.invoke(&[("q", &q), ("x", &x)], &[("a", &empty)])?;
let history = out.state("a_out")?.clone();
assert_eq!(history.history()?.length, 1);
```

For the next call, pass `&history` in place of `&empty` and supply the
new tensors. Keep the old value to retry or branch. Cloning a state handle
pins the same version. Drop unused pins to let the store reclaim space.

- If the graph leaves KV dimensions unresolved, use `empty_with` with
  explicit geometry. The 32 above is a capacity in rows.
- For standard ONNX past and present tensors, [bind the K/V ports](../architecture/STATE_OPERATORS.md#sharing-a-history-with-a-standard-onnx-graph)
  with `InvocationSession::from_tensor_kv`. Verify layer, position and
  head conventions before sharing a history.
- If your tensor graph writes consecutive positions into a fixed K/V bank,
  [bound attention reads to the written prefix](../architecture/STATE_OPERATORS.md#bound-attention-reads-to-the-written-prefix)
  before creating the session. You can supply padding and score bias as
  key vectors without building a full causal grid for each query.
- For a recurrent model, keep hidden and cell fields in one [TensorBundle](../architecture/STATE_OPERATORS.md#fixed-tensor-bundles).
  For [random draws](../architecture/STATE_OPERATORS.md#stochastic-workloads),
  retaining the same stream state permits replay. Split the stream to
  draw independently on sibling branches.

## Select logits before projection

A prompt of 2,048 tokens may need only the last distribution. A verifier
may want several rows from a later segment. A dense decoder can append
every token to each KV state and project just those rows. The graph fixes
the index rank at construction. Each call supplies the indices and row count.

For a local Transformers checkpoint, choose the ports once. The same
options work with Mobius `CausalLMTask::build_with_history`.

```rust,ignore
use onnx_transformers_importer::{
    DenseHistoryOptions, ImportOptions, LogitsRows, import_dense_with_history_checkpoint,
};

let decoder = import_dense_with_history_checkpoint(
    directory, admission, ImportOptions::default(), None,
    DenseHistoryOptions {
        logits_rows: LogitsRows::Shared("rows"),
        ..Default::default()
    },
)?;
```

Bind `decoder.graph` and `decoder.weights` to an `InvocationSession`
with a KV owner per layer as in [Pass a state value](#pass-a-state-value).
For a two-layer decoder with a three-token segment, feed its last row
even if the KV history already contains thousands of tokens.

```rust,ignore
let rows = Tensor::from_i64(&[1], &[2])?;
let result = session.invoke(
    &[("input_ids", &ids), ("position_ids", &positions), ("rows", &rows)],
    &[("past.0", &past[0]), ("past.1", &past[1])],
)?;
let logits = result.tensor("logits")?; // [batch, 1, vocab]
let next = [result.state("present.0")?.clone(), result.state("present.1")?.clone()];
```

| Graph choice | INT64 feed for a segment of length S | Logits |
| --- | --- | --- |
| `LogitsRows::All` (default) | No index input | [B, S, V] |
| `LogitsRows::Shared("rows")` | [L], e.g. `[0]` for one token or `[2, 0, 2]` for a three-token segment | [B, L, V] |
| `LogitsRows::PerLane("rows")` | [B, L], e.g. `[[2], [1]]` for two lanes | [B, L, V] |

When an intermediate chunk needs no logits, pass an empty index tensor
(`Tensor::from_i64(&[0], &[])?` for shared rows or shape `[B, 0]` per lane).
The Native CPU fixture returns `[B, 0, V]` and appends the whole segment.
This requires a plan that supports zero extents. It does not guarantee
that a particular provider skips launching the head.

Indices are local to this segment. ONNX Gather and GatherND preserve
order and duplicates. Set `output_hidden_state: true` to also return
`last_hidden_state` for **all** S tokens. A key mask controls visibility.
Neither it nor the row selection shortens an append. For different append
lengths, group compatible lanes or invoke separately. Keep the original
state until the call succeeds and you choose to adopt the successors.

The generation workflow binds a shared rank-one index input. A
[packaged tensor workflow](#start-a-packaged-decoder-with-a-symbolic-batch)
can also bind per-lane indices. The [two-lane example](../../crates/onnx-transformers-importer/tests/support/dense_history.rs)
builds a local checkpoint and checks each layer against full-prefix replay.

```sh
bazelisk test //:onnx-transformers-importer-test-llama_native --test_arg=selected_logits_preserve_every_append
```

## Choose a session by tensor shape

Build a bounded set of specializations from one immutable source. Keep
the symbolic session for legal shapes that have no specialization.
For example, this graph accepts per-lane logits indices. The
`input_ids` and `position_ids` ports share batch and segment symbols.
The `rows` input shares the batch symbol and has a separate output count.

```rust,ignore
use nxrt_session::{SessionResources, SharedWeightGroup, apply_dimension_overrides};
use nxrt_session::state::InvocationSession;

let group = SharedWeightGroup::new("decoder");
let resources = SessionResources::from(providers).weight_sharing_group(&group);
let mut graph = source.graph.clone();
apply_dimension_overrides(&mut graph, &[
    ("input_ids".into(), 0, 2),
    ("input_ids".into(), 1, 4),
    ("rows".into(), 1, 1),
])?;
let owners = [("past.0", owner.clone()), ("past.1", owner)];
let fixed = InvocationSession::new(
    graph, source.weights.clone(), resources.clone(), &owners,
)?;
let dynamic = InvocationSession::new(
    source.graph, source.weights, resources, &owners,
)?;
let mut sessions = [fixed, dynamic];
let shapes: [(&str, &[usize]); 3] = [
    ("input_ids", &[batch, segment]),
    ("position_ids", &[batch, segment]),
    ("rows", &[batch, requested]),
];
let session = sessions.iter_mut()
    .find(|plan| plan.check_tensor_shapes(&shapes).is_ok())
    .ok_or_else(|| anyhow::anyhow!("no matching tensor signature for {shapes:?}"))?;
let result = session.invoke(&feeds, &states)?;
```

This example assumes the same source, owner bindings, device and input
types across sessions. The caller chooses the preference order.
`check_tensor_shapes` checks names, declared ranks, fixed extents and
shared symbols across ordinary tensor inputs. It accepts any shape for
an undeclared rank. Pass each tensor input exactly once and omit opaque
ports. Inspect the returned error to diagnose a mismatch. Invocation
still checks the real inputs and state. Never retry a failed execution
on another plan just because the shape matched.

For independent requests, group only compatible work. With empty KV and
one precision, the [CPU example](../../crates/onnx-transformers-importer/tests/support/dense_history.rs)
groups by segment length and requested row count. Two four-token
requests with one row each run together, then move to a two-lane
single-token specialization. A three-token request for two rows uses
the dynamic session. For populated histories, also check compatible
state geometry, ownership and capacity. Keep incompatible requests
separate. Preserve the original lane mapping when returning results.

```sh
bazelisk test //:onnx-transformers-importer-test-llama_native --test_arg=one_source_routes
```

## Start a packaged decoder with a symbolic batch

Use one ONNX component and a tensor workflow for callers that supply token
segments directly. Declare a `KVCache` slot per layer with initializer
`required`. Bind its input to `past.i` and its successor to `present.i`.
Group the slots so the next call sees one committed history. The same
`invoke` step handles a prompt, a token or another chunk.

When batch is the only unresolved KV dimension, supply it at request
start. The runtime checks the shared requirements of every consumer.
No K/V tensors, physical layout or history lengths belong in the request.

```rust,ignore
use nxrt_engine::managed::ManagedWorkflow;
use nxrt_model_io::Value;

let mut program = ManagedWorkflow::open_package(path, None, options)?;
let batch = 2.try_into()?;
let mut state = program.start(&[
    ("kv0", program.empty_kv("kv0", batch)?),
    ("kv1", program.empty_kv("kv1", batch)?),
])?;
let inputs = [
    ("ids".into(), Value::from_slice_i64(&[1, 3, 2, 4, 2, 6], &[2, 3])?),
    ("positions".into(), Value::from_slice_i64(&[0, 1, 2, 0, 1, 2], &[2, 3])?),
    ("rows".into(), Value::from_slice_i64(&[2, 1], &[2, 1])?),
].into();
let output = program.run_tensors(&mut state, inputs)?;
let scores = &output["scores"]; // [2, 1, vocab]
```

Reuse the state for subsequent segments at the same batch size. Start
a new state for a different batch. A fixed graph batch must match.
For a fully known empty geometry, the workflow can declare `empty`
and call `start(&[])`. If a consumer requires populated rows or other KV
dimensions remain unknown, supply [initial K/V tensors](#run-a-workflow)
to a required slot instead.

The [complete fixture](../../crates/onnx-transformers-importer/tests/support/dense_history.rs)
builds a two-shard checkpoint, adds the workflow to the export only,
and writes a single `.nxrtpackage` with `WeightExport::External`.
It removes the source before opening the archive and compares both
batch sizes against metadata-free calls.

```sh
bazelisk test //:onnx-transformers-importer-test-llama_native --test_arg=moved_decoder_package
```

## Read only keys or only values

A custom scoring graph may need the keys to rank candidates before
requesting any values. In Mobius, use the ordinary `KVRead` and connect
only what the graph needs. This example returns just the keys.

```rust,ignore
use nxrt_mobius::builder::{GraphBuilder, Limits};

let mut graph = GraphBuilder::new(Limits { max_nodes: 8, max_inline_bytes: 0 });
let history = graph.kv_state_input("history")?;
let [keys, _] = history.read(&mut graph.ops())?;
graph.output("keys", &keys)?;
let graph = graph.finish()?;
```

To return only values, bind `let [_, values] = history.read(&mut graph.ops())?;`
and expose `graph.output("values", &values)?;`. No flag is needed.

Bind the **complete** history to the session. Given the same `providers`
and `owner` setup as in [Pass a state value](#pass-a-state-value), this
reads two key rows. Use a store-backed owner to keep the pair in pages.

```rust,ignore
let weights = Arc::new(nxrt_loader::WeightStore::new());
let mut session = InvocationSession::new(graph, weights, providers, &[("history", owner)])?;
let k = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.])?;
let v = Tensor::from_f32(&[1, 1, 2, 3], &[5., 6., 7., 8., 9., 10.])?;
let state = session.initial("history", [k, v])?;
let output = session.invoke(&[], &[("history", &state)])?;
assert_eq!(output.tensor("keys")?.to_vec_f32(), [1., 2., 3., 4.]);
```

On the tensor fallback of a flat graph, the session stages only the fields
required from each stored snapshot. For a batch of one, two KV heads,
32,768 rows and FP32 widths 2 and 3, copying the pair takes 1.25 MiB.
Keys alone need 512 KiB and values alone need 768 KiB. These are Host
staging bytes. Model outputs and kernel workspace have separate costs.

- Two inputs bound to the same snapshot share one export. If one needs K
  and the other needs V, budget for both.
- A nested graph may capture either field. The session keeps both when
  it cannot rule out that use. Appending rows also consumes both fields.
- `StateValue::export_in`, migration and checkpoints preserve the pair.
  Reading one field leaves the other available for later calls.
- For standard attention, use `KVAttention` to let a compatible execution
  provider read pages directly. A one-field tensor still spans every row.

Run the [CPU tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/read.rs)
for dense, paged and contiguous histories, shared inputs and failed exports.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages --test_arg=invoke::read::
```

### Query history length without reading the rows

If only your Rust application needs the length, use
`let rows = state.history()?.length;` on the bound `StateValue`. This reads
no payload. Avoid exporting K and V just to inspect their dimensions.

To compute positions or construct a mask, the graph may only need the
length of a history. Apply standard ONNX `Shape` to the K or V returned by
`KVRead`. Both have layout `[batch, heads, length, width]`. Slice axis 2 to
get one INT64, or call `Size` to get a scalar count of **elements**.

The following CPU example starts with two rows. Run the code inside
a function returning `anyhow::Result<()>`.

```rust
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::Attribute::Int;
use nxrt_mobius::builder::{GraphBuilder, Limits};
use nxrt_session::{ExecutionProviderOrder, Tensor, state::{InvocationSession, KvOwner}};
use std::sync::Arc;

let mut g = GraphBuilder::new(Limits { max_nodes: 8, max_inline_bytes: 0 });
let history = g.kv_state_input("history")?;
let [keys, values] = history.read(&mut g.ops())?;
let length = g.ops().onnx(
    "Shape", &[(&keys).into()], &[("start", Int(2)), ("end", Int(3))],
)?;
let elements = g.ops().unary("Size", &values)?;
g.output("length", &length)?;
g.output("elements", &elements)?;
let graph = g.finish()?;

let providers = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?));
let owner = KvOwner::dense(32.try_into()?);
let weights = Arc::new(nxrt_loader::WeightStore::new());
let mut session = InvocationSession::new(graph, weights, providers, &[("history", owner)])?;
let k = Tensor::from_f32(&[1, 1, 2, 2], &[1., 2., 3., 4.])?;
let v = Tensor::from_f32(&[1, 1, 2, 3], &[5., 6., 7., 8., 9., 10.])?;
let state = session.initial("history", [k, v])?;
assert_eq!(state.history()?.length, 2);
let output = session.invoke(&[], &[("history", &state)])?;
assert_eq!(output.tensor("length")?.to_vec_i64(), [2]);
assert_eq!(output.tensor("elements")?.to_vec_i64(), [6]);
Ok(())
```

The capacity is 32, but the history holds two rows. `Shape` returns a
one-element vector `[2]`. `Size` returns the scalar `6` because each value
row has three elements. A sliding window or padding mask on a reader
does not change the logical dimensions of the bound snapshot.

On a flat native graph with a Host-accessible primary provider, tensor
fallback can supply these results directly from the input snapshot.
Every use of that field must be a supported `Shape` or `Size` query
directly after the read. Other uses, nested graphs and reads of an appended
successor keep ordinary execution. No inference manifest or option is needed.

The [32K test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/read.rs)
asks for two equivalent length slices, a four-axis value shape and an
element count. These fit in 48 bytes of Host input storage because the
length slices share one scalar-sized vector. No KV payload is exported.
The input budget excludes graph outputs and execution workspace.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages --test_arg=invoke::read::descriptor_
```

## Read a paged history from ONNX Attention

Use this when a standard ONNX graph reads existing keys and values.
The [runnable example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/extents.rs)
builds an opset 29 graph with inputs `q, k, v` in that order and output
`y`. It needs no inference metadata, model download or ORT library.
Run it from the repository root.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::paired::extents:: --test_output=all
```

For your own loaded `graph` and `weights`, resolve the two input IDs
on that graph. Replace the example's input positions and dimensions with yours.
Here the history holds one head with two floats per key and per value.
The pool has eight pages of two rows each. The owner limits one history
to eight rows.

```rust
use nxrt_engine::native_decode::PagedKvStore;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::DataType;
use nxrt_kv::{KvDType, LayerTensorConfig, PagedKvCache};
use nxrt_session::{ExecutionProviderOrder, Tensor, state::{InvocationSession, KvOwner, TensorKvBinding}};
use std::sync::Arc;

let past = [graph.inputs()[1], graph.inputs()[2]]; // k, v in this example
let pool = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
    2, KvDType::F32, vec![LayerTensorConfig::with_widths(1, 2, 2)], 8,
))?;
let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool));
let providers = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?));
let mut reader = InvocationSession::from_tensor_kv(
    graph, weights, providers,
    &[TensorKvBinding { input: "memory", past, present: None, owner }],
)?;
let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
let k = Tensor::zeros(DataType::Float32, vec![1, 1, 3, 2])?;
let v = Tensor::from_f32(&[1, 1, 3, 2], &[2., 1., 4., 1., 12., 1.])?;
let history = reader.initial("memory", [k, v])?;
let result = reader.invoke(&[("q", &q)], &[("memory", &history)])?;
assert_eq!(result.tensor("y")?.to_vec_f32(), [6., 1.]);
```

With `present: None`, reuse `history` for the next query. To append,
[bind the two present outputs](../architecture/STATE_OPERATORS.md#sharing-a-history-with-a-standard-onnx-graph)
and pass the returned state to the next call.

**Check the result.** This graph passes the full key length to the
seventh Attention input. The single causal query sees all three rows,
so the first output is (2 + 4 + 12) / 3 = 6. Omitting that input on
this graph gives 2. The masked example feeds three flags
`[false, false, true]` and gets 12.

**Choose the length input.** Suppose Q has one query and the cache has
three rows. Both K and V give the history length 3, even when a value
has a different feature width from a key. Use the K or V edge consumed
by this Attention node. For a fully valid history, these ONNX expressions
give the seventh input.

| Batch | INT64 length vector | Example |
| --- | --- | --- |
| Fixed at one | `Shape(V, start=2, end=3)` | `[3]` |
| Variable or larger | `Expand(Shape(V, start=2, end=3), Shape(Q, start=0, end=1))` | `[3, 3]` for two lanes |
| Padded | Supply the actual valid lengths as a graph input | `[3, 1]` if the second lane has one valid row |

You can reuse the one-element V length in a mask shape
`Concat(Shape(Q, end=3), Shape(V, start=2, end=3), axis=0)`.
The resulting axes are batch, query heads, queries and history rows.
Keep the expansion private so the row reader can use the original
flags. Query axis 2 would give 1 here and hide two rows.

**Check the execution path.** For this example, `reader.row_provider()`
identifies the row kernel and `reader.has_tensor_projection()` stays
false after the call. The private broadcast can consume the flags
directly. Exposing the computed lengths as an output preserves them
and can require tensor execution. If binding fails, check K/V order
and [how the graph computes valid lengths](../architecture/STATE_OPERATORS.md#express-full-lengths-in-standard-onnx).
Use an ordinary tensor session if the state transition cannot be proven.

### Append through ONNX Attention and reuse the result

Use this when the model has separate inputs for **past** and **new**
keys and values. Run the [paged reader tests](#read-a-paged-history-from-onnx-attention) and look for
`identity_past_appends_and_reuses_the_successor`. The example deliberately
puts V before K in both public port lists.

```text
graph inputs  [z, q, x, k, v]            graph outputs [b, y, a]
                       ┌──────────────┐
x (past K) → Identity →│              │→ a (present K)
z (past V) → Identity →│  Attention   │→ b (present V)
q, k, v (new rows)    →│              │→ y (context)
                       └──────────────┘
```

Use the [pool and provider setup](#read-a-paged-history-from-onnx-attention) above with this graph. Resolve
IDs after loading the model. Bind the public past and present pairs in
**K, V order** even when the exporter inserted `Identity` nodes. Only
the new rows go in the tensor feeds. The names `bank` and `updated` are
local to this session.

```rust
let binding = TensorKvBinding {
    input: "bank",
    past: [graph.inputs()[2], graph.inputs()[0]], // x, z
    present: Some(("updated", [graph.outputs()[2], graph.outputs()[0]])), // a, b
    owner,
};
let mut session = InvocationSession::from_tensor_kv(graph, weights, providers, &[binding])?;
let empty = session.empty("bank")?;
let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
let v = Tensor::from_f32(&q.shape, &[2., 4.])?;
let first = session.invoke(&[("q", &q), ("k", &q), ("v", &v)], &[("bank", &empty)])?;
let prior = first.state("updated")?;
let second = session.invoke(&[("q", &q), ("k", &q), ("v", &q)], &[("bank", prior)])?;
assert_eq!(second.tensor("y")?.to_vec_f32(), [1., 2.]);
assert_eq!(prior.history()?.length, 1);
assert_eq!(second.state("updated")?.history()?.length, 2);
```

Both queries and keys are zero. The second call gives equal weight to
the first value `[2, 4]` and the new value `[0, 0]`. Reusing `empty`
would give `[0, 0]`. You can also reuse `prior` to try another second row.

| What you see | What to check |
| --- | --- |
| Session creation fails | Check the public port order. Each forwarded field needs a standard `Identity` with matching FP32 shape and symbols. Both present fields must come from a proven update of this bank. |
| `row_provider().is_some()` and `has_tensor_projection()` stays false | This example ran on pages. Keep passing the returned state directly. |
| The graph also returns a copy of V | The `identity_tap_remains_an_observable_tensor` test retrieves that output with `out.tensor("values")?`. The session preserves it through tensor execution. Remove that output at export if you only need the context. |

#### Bind a model that renames its present outputs

Some exporters keep the new K and V inside the graph for Attention and
add `Identity` nodes to give the outputs different names. Use the same
`TensorKvBinding` as above. Resolve **the public outputs** in K, V order.
There is no extra cache to initialize.

```text
x, k → Concat → K′ ─┬→ Identity ────────────→ present_key   (output 2)
                    └───┐
q ──────────────────────┼→ Attention ───────→ y             (output 1)
                    ┌───┘
z, v → Concat → V′ ─┴→ Identity → Identity ─→ present_value (output 0)
```

Here `present` is `Some(("updated", [graph.outputs()[2], graph.outputs()[0]]))`.
For a fully valid single lane, `Shape(present_value, start=2, end=3)`
can supply the seventh Attention input even when the reader takes V′
directly. The two names refer to the same rows. Feeding both old inputs
straight through `Identity` does not create an update. Use `present: None`
for a read-only history.

Run the [public output examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired.rs)
from the repository root.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=public_history_ --test_output=all
```

Expect three passes. The append example reads one existing row and
appends one zero row. Both fused Attention and paired Concat return
`[1, 2]` with zero history exports before the explicit export check.
The second example keeps an extra key output accessible as a tensor.
The [indexed example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)
overwrites row 3 of an eight-row bank. With two rows per page, it copies
one page and shares the other three with the old version.

## Initialize or restore a fixed KV bank

An indexed update writes to an address in an existing bank. If the bank
has eight rows and the model can see seven, initialize **all eight**.
Pass seven as the valid length if the reader accepts a valid prefix.
The last row still needs storage so the next write can address it.

Start with the [paged CPU setup](#read-a-paged-history-from-onnx-attention).
Set `LayerTensorConfig::with_widths(2, 1, 2)` for two heads, one float
per key and two per value. Keep the owner capacity at eight rows.
Allow nine pages in the pool to run the restore below with both the
original and the updated bank still live (four original pages, one
changed page, four restored pages). The
[example graph](../../crates/nxrt-engine/tests/state_kv_pages/invoke/paired/replacements.rs)
lists past K then V as its first two inputs and returns V then K.
Here the model permits zero-filled initial rows and accepts a
`[batch, updates]` position tensor.

```rust
use nxrt_ir::state::KvInputRows;

let binding = TensorKvBinding {
    input: "bank",
    past: [graph.inputs()[0], graph.inputs()[1]],
    present: Some(("next", [graph.outputs()[1], graph.outputs()[0]])),
    owner: owner.clone(),
};
let mut session = InvocationSession::from_tensor_kv(graph, weights, providers, &[binding])?;
let input = session.shared_state_input("bank")?;
let requirements = input.kv_requirements()?;
assert_eq!(requirements.rows, KvInputRows::Full(8.try_into()?));
let bank = session.initial("bank", [
    Tensor::zeros(DataType::Float32, vec![1, 2, 8, 1])?,
    Tensor::zeros(DataType::Float32, vec![1, 2, 8, 2])?,
])?;
let k = Tensor::from_f32(&[1, 2, 1, 1], &[100., 101.])?;
let v = Tensor::from_f32(&[1, 2, 1, 2], &[100., 101., 102., 103.])?;
let slots = Tensor::from_i64(&[1, 1], &[3])?;
let out = session.invoke(
    &[("k", &k), ("v", &v), ("slots", &slots)],
    &[("bank", &bank)],
)?;
let updated = out.state("next")?;
assert_eq!(updated.history()?.length, 8);
```

### Restore a bank from saved rows

Save the logical dimensions alongside the FP32 row stream. This example
uses a byte vector for a single bank. For large states, pass a file or
another writer and reader directly.

```rust
let allocator = nxrt_session::HostTensorAllocator::standalone();
let saved_history = updated.history()?;
let mut bytes = Vec::new();
updated.write_kv_rows(&allocator, &mut bytes)?;

input.check_exact_kv_import(saved_history)?;
let restored = input.read_kv_rows(saved_history, &allocator, &mut bytes.as_slice())?;
input.validate(&restored)?;
```

Budget space for the restored version if the originals are still live.
A seven-row history fails the preflight before any page is acquired or
payload byte consumed. Restore a complete checkpoint or rebuild the bank
from the model's initial state. Arbitrary padding can change the next
result. For live state across different owners, use
`input.plan_migration(&value)?` to negotiate a transfer.

### Fill the bank in a separate session

If an append session already produces the rows, replace the call to
`session.initial` above with this handoff. Bind the producer's opaque
`kv_tensor_0` input to a clone of the same owner. Here `keys` and
`values` hold eight rows with the shapes shown above.

```rust
let append = producer.shared_state_input("kv_tensor_0")?;
let shared = append.intersect(input.clone())?;
let empty = shared.empty()?;
let produced = producer.invoke(
    &[("k", &keys), ("v", &values)],
    &[("kv_tensor_0", &empty)],
)?;
let bank = produced.state("next")?.clone();
drop(producer);
input.validate(&bank)?;
```

The appender accepts an empty seed. The indexed session still requires
eight rows, so validate against `input` before switching. Pass `bank` to
`session.invoke` as above. With two rows per page, overwriting row 3
shares three pages and copies one. The old version stays readable.

Run the admission checks without ORT. Expect four passes covering
checkpoint reads, cross-owner migration, shared entrypoints and a capacity
overflow where only one of the two tensors declares the update length.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=bank_admission_ --test_output=all
```

## Move state between specialized sessions

Suppose a four-row producer owns dense KV and a one-row consumer uses
pages. Both were prepared from the same symbolic graph. There are two
independent compatibility checks.

1. **Executable.** Resolve the prepared artifact against the actual
   tensor stage after specialization. Shape changes can change its graph
   fingerprint even when the weights and host profile match. A missing
   match permits ordinary source planning. If the matching artifact
   fails authorization, stop preparation and retain the producer.
2. **State.** Bind each logical slot to the intended input of the consumer.
   Reuse a compatible owner directly. For a different owner, [plan an
   exact migration](#move-state-with-a-host-memory-limit) and check the
   combined memory requirement before staging. Keep the old snapshot
   until every slot and the new call succeed.

For a destination session already bound to slots, stage the first
call under one ticket. Here `first` and `second` are the two privately
imported values. Keep the receiving head private until publication.

```rust,ignore
use nxrt_session::state::StateSlots;

let head = StateSlots::start(&[("first", first), ("second", second)])?;
let base = head.pin()?;
let ticket = head.reserve(base.version())?;
let cancellation = ticket.cancellation();
let pending = writer.stage(ticket, &feeds)?;
if request_cancelled {
    cancellation.cancel();
    drop(pending);
} else {
    let committed = pending.publish()?;
    // Hand off the receiving head and deliver committed.outputs together.
}
```

Cancellation after evaluation can still abort publication. Discard the
private candidate and retry from the pinned base with a fresh ticket.
For a managed workflow with tensor carries, use the existing
[workflow handoff](../genai/WORKFLOW_CHECKPOINTS.md#move-a-session-between-live-engines)
to transfer the whole bundle.

The [Native CPU test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
uses a deliberately denied test artifact to verify the selection boundary.
It then migrates two histories of different lengths, cancels, retries,
and compares both histories with a dense continuation.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages --test_arg=specialized_handoff
```

## Move state with a Host memory limit

If two sessions can use the same owner, pass the existing value directly.
If you need different storage, first check that both models assign the
same meaning to the state. The receiver can then negotiate a lossless
transfer. For one graph input, use the destination session and a pinned
source value. In this example `headroom` is a `u64` count of additional
Host bytes you can afford while keeping the source live.

```rust
let allocator = nxrt_session::HostTensorAllocator::standalone();
let input = destination.shared_state_input("bank")?;
let next = match input.plan_migration(&bank)? {
    None => bank.clone(), // already shared
    Some(mut plan) => {
        let cost = plan.bind_host_footprint()?;
        anyhow::ensure!(cost.peak_bytes() <= u128::from(headroom), "insufficient headroom");
        plan.stage(&allocator)?
    }
};
input.validate(&next)?;
```

For a managed workflow, use one plan for the entire committed turn.
Limit the **logical bytes copied** and the **peak additional Host payload**
separately. Use `plan_resume` for a compatible package resume or
`plan_migration` for an explicit handoff to a component with required slots.

```rust
consumer.plan_migration(&mut state, max_copy_bytes)?
    .with_host_peak_limit(headroom)?
    .install()?;
```

The [two-slot example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
starts with both limits set to 72 bytes, enough to copy two 32-byte
histories and an 8-byte tensor. If the second import
now needs 32 bytes of scratch, the call fails before importing that slot.
The first private copy is released. The source stays at the original turn.
If 104 bytes are available, build a fresh plan and retry with
`with_host_peak_limit(104)`. Keep the copy limit at 72.

`host_footprint()` only reports a forecast. The bounded calls recheck
retained storage and temporary scratch before each import. They do not
reserve memory. Allow separately for allocator overhead and the next
forward pass. If a store cannot forecast its cost, use a different store
or omit the peak limit and manage physical memory yourself.

Run the rollback and retry example on Native CPU. Expect one pass.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=migration_rechecks_scratch_between_serial_imports --test_output=all
```

## Share one history across query head counts

Suppose two Attention nodes read the same prefix. One has two query
heads and the other has four. Give the cache **two KV heads**. Each
reader groups its own consecutive query heads over those two heads.
The graph specifies the query head counts. No metadata or extra copy
of the cache is needed.

1. In a native graph, pass the same state value to both reads. To
   include a new token, append once and pass the successor to both.
   In standard ONNX, feed both nodes from the same K and V edges and
   [bind the past pair once](#read-a-paged-history-from-onnx-attention).
2. For FP32 keys of width 2 and values of width 3, use
   `LayerTensorConfig::with_widths(2, 2, 3)`. Supply Q in head-major
   order. With one new token and no past, the results are easy to check.

   | Q shape | KV head used by each query head | Context shape |
   | --- | --- | --- |
   | `[1,2,1,2]` | 0, 1 | `[1,2,1,3]` |
   | `[1,4,1,2]` | 0, 0, 1, 1 | `[1,4,1,3]` |

3. For shared padding, connect one Boolean input shaped `[1,1,1,L]`
   to both readers. Include the new token in `L` if both read the
   successor. With the direct row API, pass `KvRowMask::padding(&keep)`
   once, with a byte per key (1 visible, 0 hidden). For different
   per-head rules, use separate inputs. A two-head mask cannot broadcast
   to the four-head reader.

Here is the wiring in Mobius. Given a `GraphBuilder` named `g`,
declare `q` and `q2` as above, `k` as `[1,2,1,2]`, `v` as
`[1,2,1,3]` and `keep` as the Boolean input from step 3.

```rust
let past = g.kv_state_input("memory")?;
let next = past.append(&mut g.ops(), &k, &v)?;
let first = next.attention(&mut g.ops(), &q, Some(&keep))?;
let second = next.attention(&mut g.ops(), &q2, Some(&keep))?;
g.output("first", &first)?;
g.output("second", &second)?;
g.kv_state_output("next", &next)?;
```

Use `next` as the next call's `memory`. For read-only attention,
call both methods on `past` and omit the append and the state output.

Run both examples from the repository root without a model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=different_query_heads --test_output=all
```

The [append example](../../crates/nxrt-engine/tests/state_kv_pages/replica/dispatch.rs)
checks the six and twelve output floats, one page write and a retry
after a bad mask. The [read-only example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/scores/normalizer.rs)
uses different query lengths as well. It compares dense execution,
native paged reads and reloaded ONNX, including one log normalizer per
query position and head. For paged rows, use static positive query head
counts divisible by the KV head count. For example, two KV heads cannot
serve a reader with three query heads.

## Bind named slots

A slot names a value across calls, even when graph port names differ.
The [two-session example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots.rs)
uses a shared `KvOwner` and changes graph sessions after the first call.
Sharing weights alone grants no access to a history.

```text
                        graph input → output       visible lengths
producer writes first       a → a_out
                second      b → b_out              (1, 1) after run
                             │
                  pin this version ─── fork        (1, 1)
                             │
consumer writes first   kv_tensor_0 → next         (1, 1) during stage
                             │
                          publish                  (2, 1) on the original
```

Given the producer's `head`, its committed pin `old` and a compatible
`InvocationSession` called `session`, bind only the slot the consumer
needs. `inputs` contains the consumer's ordinary tensors.

```rust
use nxrt_session::state::SlotBinding;

let fork = old.fork();
let mut consumer = session.bind_slots(&[SlotBinding {
    slot: "first",
    input: "kv_tensor_0",
    successor: Some("next"),
}])?;
let pending = consumer.stage(head.reserve(old.version())?, &inputs)?;
let committed = pending.publish()?;
assert_eq!(committed.state.get().get("first")?.history()?.length, 2);
assert_eq!(committed.state.get().get("second")?.history()?.length, 1);
assert_eq!(fork.pin()?.get().get("first")?.history()?.length, 1);
```

- Use `run` to compute and publish in one call. Use `stage` if you need
  to decide after the forward. Drop the pending result to abort. Send
  outputs to downstream consumers only after publication succeeds.
- Reserve against the exact version you read. On a stale version, reread
  and decide whether the request still applies. A fork has its own version.
- See [creating the head and binding the producer](../architecture/STATE_OPERATORS.md#managed-slots-in-memory)
  and [budgeting concurrent writes](../genai/WORKFLOW_CHECKPOINTS.md#budget-for-the-next-kv-append).

## Commit application data with slots

Suppose you consume readings from a file. If you save the new sum before
advancing the cursor, a retry can count a reading twice. Use one
`StateHandle<StateSlots<C>>` when both values must change together.
Here `C` is the index of the next unread sample. A decoder could use a
struct containing its sampler checkpoint and pending token.

Start with the zero state and bound `step` from the
[streaming sum test](../../crates/nxrt-engine/examples/streaming_sum.rs).
The application reads two samples and accepts only the first.

```rust,ignore
use nxrt_session::state::{StateHandle, StateSlots};

let slots = StateSlots::new(&[("sensor", zero)])?;
let head = StateHandle::new(slots.with_carry(0_u64));
let base = head.pin()?;
let readings = step
    .stage(head.reserve(base.version())?, &[("sample", &value(2.)?)])?
    .retain(2.try_into()?)
    .advance(&mut step, &[("sample", &value(100.)?)])?;

assert_eq!(*head.pin()?.get().carry(), 0);
let first = readings.publish_with(1.try_into()?, 1)?;
assert_eq!(total(&first.outputs)?, 2.);
assert_eq!(*first.state.get().carry(), 1);
```

The arguments to `publish_with` here are the retained step and its
matching cursor. The caller keeps the cursor for each selectable step.
Continue from `first.state` with the corrected reading 3. The test checks
that the sum becomes 5 and the cursor becomes 2.

| What you want to commit | How to publish it |
| --- | --- |
| One forward or a chain ending in `then` | `pending.publish_with(next_cursor)?` |
| A retained whole call | `trajectory.publish_with(step_id, cursor_at_step)?` |
| No accepted calls, but a new cursor | `trajectory.publish_base_with(next_cursor)?` |
| Part of a [row chunk](#select-a-row-prefix) | `chunk.select_prefix(count)?.publish_with(cursor_at_cut)?` |
| Only the sampler advanced after rejecting every row | `chunk.select_prefix(0)?.publish_with(next_sampler)?` |
| A prefix followed by a correction | `chunk.select_prefix(count)?.then(&mut correct, &[], &inputs)?.publish_with(after_correction)?` |

Keep the carry immutable. Prepare its successor privately from the same
pin you reserve against. A cancelled publication leaves both values at
the old version. Drop the candidate on error and read a fresh pin before
retrying. A stale writer cannot install its cursor over a successful
retry. Deliver outputs or acknowledge a file offset only after success.

This is an in-process Rust API. A pin, fork, promotion or restore covers
the entire pair. The graph never sees the carry. The caller owns its
meaning, size and any durable encoding. For a value computed by the graph,
use a state port. If you need only graph state, keep using
`StateSlots::start` and `publish()`.

**Using managed components.** If your program already maps component
ports to slot groups, keep those bindings. For the
[two-group example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/chunk.rs),
the second slot needs an initial value. The first slot starts empty.

```rust,ignore
let state = program.start_with_carry(&[("second", second)], 0_u64)?;
let base = state.snapshot()?;
let chunk = program.stage_append_chunk("populate", &state, base.version(), &feeds)?;
let saved = chunk.publish_with(2.try_into()?, 2)?;
assert_eq!(*saved.carry(), 2);
let output = program.read("inspect", &saved, &query)?;
```

The last line reads the saved version even if the live head has advanced.
Use a read-only component from the same program. For several calls use
`program.stage`, then `program.advance` and
`trial.publish_with(step_id, cursor_at_step)?`. The component bindings
and branch permissions still apply.

Run all three examples on CPU. They check whole-step selection, a
cancelled KV correction followed by retry, and reads of both versions
after promoting a managed branch.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=streaming_sum::cursor_ \
  --test_arg=invoke::slots::chunk::carry_ --test_output=all --nocache_test_results
```

## Publish a descendant

Suppose you try several corrections to a sensor reading. One correction
itself has two alternatives. You want one of those alternatives on the
main stream and still need the original correction for comparison.

Starting from `head`, `step` and `value` in the [streaming sum example](../../crates/nxrt-engine/examples/streaming_sum.rs),
replace the code from `// Try a corrected reading` up to `Ok(())` with
the following code. The root starts at 2.

```rust
let (trial, outer) = head.pin()?.fork_for_promotion();
let intermediate = step.run(
    trial.reserve(&trial.version()?)?, &[("sample", &value(3.)?)],
)?;
let (leaf, inner) = intermediate.state.fork_for_promotion();
let winner = step.run(
    leaf.reserve(&leaf.version()?)?, &[("sample", &value(4.)?)],
)?;
let selected = head.reserve(outer.parent())?
    .promote_path(&outer, &[(&trial, &inner)], &winner.state)?;
assert_eq!(&trial.version()?, intermediate.state.version());
assert!(matches!(head.reserve(base.version()), Err(StateConflict::Stale { .. })));
assert_eq!(head.version()?, *selected.version());
println!("accepted descendant -> {}", total(&winner.outputs)?);
```

```text
root     2 ──────────────────────────► 9   one commit
         └─ outer                     ▲
trial       2 + 3 = 5                 │    still 5
                    └─ inner          │
leaf                   5 + 4 = 9 ─────┘
```

Pair each live intermediate with the fork point it issued. List the
pairs from the root's child toward the selected snapshot. For one direct
child, use `promote`. For managed components, use
`root.promote_path(&outer, &[(&trial, &inner)], &winner)?` with a
`ManagedSnapshot`. A [workflow checkpoint](../genai/WORKFLOW_CHECKPOINTS.md#publish-a-nested-choice-without-changing-intermediate-branches)
carries its own fork points.

The selected pin can outlive its leaf. The root and each intermediate
must still match the versions at which their forks were authorized.
Restoring the same data advances the version. On conflict, keep the
candidate for inspection and reevaluate it against the latest inputs.
See [atomic selection and replay](../architecture/STATE_OPERATORS.md#selecting-a-descendant-in-one-commit)
for failure cases and a runnable two-slot test.

## Keep selected calls private until a decision

Suppose a streaming model processes three chunks. You may need to commit
just the first chunk or all three. You still need the state after chunk 2
to compute chunk 3, but you can release chunk 2's outputs before running
chunk 3.

Start with `pending` from `stage` above, **before** calling `publish`.
Pass the next two input sets and the number of chunks the caller accepts.
This example requires an exact match. If the caller accepts two, it
aborts the attempt and can retry from the unchanged head.

```rust
use nxrt_session::state::{BoundInvocation, PendingInvocation, SlotResults, StateInputs};
use std::num::NonZeroUsize;

pub fn select_chunks(
    pending: PendingInvocation,
    consumer: &mut BoundInvocation,
    second: StateInputs<'_>,
    third: StateInputs<'_>,
    accepted: NonZeroUsize,
) -> anyhow::Result<Option<SlotResults>> {
    let attempt = pending.retain(3.try_into()?)
        .advance(consumer, second)?              // keep 1 and 2
        .advance_replacing_tip(consumer, third)?; // keep 1 and 3
    if attempt.latest_retained_at_or_before(accepted)? == Some(accepted) {
        return Ok(Some(attempt.publish(accepted)?));
    }
    Ok(None) // dropping the writer leaves the original version visible
}
```

- `retained_steps()` lists 1 and 3. Asking for the latest choice at or
  before 2 returns step 1. Publishing step 2 directly would abort with an
  error. The caller decides whether an earlier result is acceptable.
- The limit passed to `retain` here counts the first result and both advances, even though
  the code drops the middle result. To keep only the latest choice under
  this limit, use `advance_replacing_tip` on both advances.
- If you only ever need the final result, chain
  `pending.then(consumer, &[], second)?.then(consumer, &[], third)?`
  and call `publish()`. This skips trajectory tracking entirely.

[How slot snapshots are budgeted](../architecture/STATE_OPERATORS.md#recovering-a-selected-boundary)
explains when an earlier choice still needs storage. The same operations
are available on `ManagedComponents` and `ManagedTrajectory`.

Try both the multi-slot and recurrent cases without ONNX Runtime.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::recovery:: \
  --test_arg=mixed_trajectory_retains_fixed_versions_at_whole_calls \
  --test_output=all --nocache_test_results
```

### Rewind a private trajectory

Suppose a streaming model processed three chunks, then a correction
arrives for chunk 2. You can keep chunk 1 and replace the suffix before
any reader sees it. Use `SlotTrajectory::rewind` for directly bound graphs
or `ManagedTrajectory::rewind` for managed components. Both select a
complete retained invocation across all slots. A KV length alone cannot
identify the corresponding recurrent state or random stream.

Start with the first private result from `BoundInvocation::stage`. Allow
four executions, including the discarded work and the correction.

```rust
use nxrt_session::state::{BoundInvocation, PendingInvocation, SlotResults, StateInputs};

pub fn replace_suffix(
    first: PendingInvocation,
    consumer: &mut BoundInvocation,
    second: StateInputs<'_>,
    third: StateInputs<'_>,
    correction: StateInputs<'_>,
) -> anyhow::Result<SlotResults> {
    let mut trial = first.retain(4.try_into()?)
        .advance(consumer, second)?
        .advance(consumer, third)?;
    trial.rewind(1.try_into()?)?;
    assert_eq!(trial.tip_step().get(), 1);
    assert_eq!(trial.steps().get(), 3);
    let trial = trial.advance(consumer, correction)?;
    assert!(trial.retained_steps().map(|s| s.get()).eq([1, 4]));
    let selected = trial.tip_step();
    Ok(trial.publish(selected)?)
}
```

The corrected result gets ID 4. IDs 2 and 3 stay unavailable, so a
delayed decision for the old step 2 cannot publish the correction.
`tip_step()` names the current private result. `steps()` counts all
completed calls against the limit. Use `retained_steps()` to list the
remaining choices and `latest_retained_at_or_before` to preview a cut.

- Rewind borrows the attempt. On an unavailable step or a store failure,
  its previous choices remain intact. Retry while the writer is active.
  Cancellation revokes the writer. Drop the attempt to abandon all work.
- Advance consumes the attempt. A failed advance aborts it. Only
  a successful publication exposes the selected state to other callers.
- A rewind restores only state in the bound slots. Keep any external
  sampler or application data keyed to the same invocation IDs. Deliver
  effects only after publication.

Run the [two-slot comparison and fault tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs)
and the [paged KV, recurrent and RNG example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/bundle.rs)
on CPU from the repository root.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::recovery::rewind_ \
  --test_arg=invoke::slots::workflow::package::bundle::rewind_ \
  --test_output=all --nocache_test_results
```

### Replace all private calls

Suppose an audio stream delivers a correction for the first of two
uncommitted chunks. Both chunks changed the model's running state.
Use `advance_from_base` to process the replacement under the same
writer. Save one execution in the limit for this case.

```text
committed state ─┬─ 1. noisy audio ── 2. later audio    discard both
                 └─ 3. clean audio ── publish            one new version
```

```rust
use nxrt_session::state::{BoundInvocation, PendingInvocation, SlotResults, StateInputs};

pub fn replace_all(
    first: PendingInvocation,
    session: &mut BoundInvocation,
    second: StateInputs<'_>,
    clean: StateInputs<'_>,
) -> anyhow::Result<SlotResults> {
    let trial = first.retain(3.try_into()?).advance(session, second)?;
    let corrected = trial.advance_from_base(session, clean)?;
    let step = corrected.tip_step();
    assert_eq!(step.get(), 3);
    Ok(corrected.publish(step)?)
}
```

Only the clean audio has been committed. Process the later audio again
if you still need it. With managed components, use
`let corrected = components.advance_from_base("filter", trial, clean)?;`
and publish its `tip_step()`. Substitute the component name in your package.

| Desired result | Operation on the trajectory |
| --- | --- |
| Keep the first call and redo the second | `rewind(1.try_into()?)?` then `advance` |
| Keep the latest state but release its output as you continue | `advance_replacing_tip` |
| Start again from the original state | `advance_from_base` |
| Keep the original model state and record a new input cursor | `trial.publish_base_with(next_cursor)?` on [slots with a carry](#commit-application-data-with-slots) |
| Leave the model, cursor and version untouched | `drop(trial)` |

Restart releases rejected outputs and snapshots before the next forward.
It preserves the original cancellation handle and limits. Old step IDs
stay invalid. If the correction fails, the attempt ends and the original
version stays visible. Publishing only a cursor advances the version
once and returns no rejected outputs.

Run the CPU tests for a two-page KV pool, recurrent state, RNG,
cross-session recovery and cancellation.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::recovery::restart_ \
  --test_arg=invoke::slots::workflow::package::bundle::restart_ \
  --test_output=all --nocache_test_results
```

### Select a row prefix

Suppose one call appends four rows. You accept two and already have a
replacement for the third. Publishing twice would let a reader see an
incomplete correction. Keep the two accepted rows private, run the next
session on them, then publish once.

Use `stage_append_chunk` when the graph can prove each accepted row is
independent of later rows in the append. You must know that row 2 means
the same decision in every slot and batch lane. Each slot can have its
own starting length. For a recurrent update or another graph without
that proof, keep [whole calls](#rewind-a-private-trajectory) or rerun
the shorter input.

For example, you can feed token IDs directly if each row goes through
an immutable embedding table, feature normalization and a projection.
There is no need to export K/V or split the graph at the embedding.
See the [projection examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke/projected.rs)
for both opaque ports and ONNX tensor pairs.

**Several decoder layers.** Bind every layer's history to a separate
slot on the same head. Build Q, K and V from the same input rows. When
a layer reads its newly appended history, express causality directly
on the reader. In Mobius, with split heads and a KV input `past`, use

```rust,ignore
use nxrt_ir::state::{KvAttentionOptions, KvVisibility};

let next = past.append(&mut op, &k, &v)?;
let options = KvAttentionOptions {
    visibility: KvVisibility { causal: true, ..Default::default() },
    ..Default::default()
};
let context = next.attention_with_options(&mut op, &q, options, None)?;
```

Feed the context into the next block and expose `next` as this slot's
successor. This needs no triangular mask input. Keep any additional
mask your model requires. If a later write depends on such a masked
read, use a shorter run instead. See the
[conditions for a safe cut](../architecture/STATE_OPERATORS.md#selecting-rows-inside-one-invocation).

**Rotary positions.** Supply one position per proposed row, including
rows you may later reject. For example, accepting two rows from positions
`[1, 0, 1, 1]` keeps the keys rotated at `[1, 0]`. The count uses append
order. It does not count distinct IDs or truncate the lookup table.
You can also supply matching cosine and sine rows. A mismatch in any
required input rejects the proposal before the write. See
[which phase computations permit a cut](../architecture/STATE_OPERATORS.md#rotary-projections).

**Stage four rows.** Start with a [bound writer](#bind-named-slots)
and a store that supports exact prefix selection. These are the input
names and shapes from the three-layer CPU example.

```rust,ignore
use nxrt_session::Tensor;

let base = head.version()?;
let ids = Tensor::from_i64(&[1, 4], &[1, 3, 0, 2])?;
let positions = Tensor::from_i64(&[1, 4], &[7, 1, 4, 0])?;
let proposal = [("indices", &ids), ("positions", &positions)];
let chunk = writer.stage_append_chunk(head.reserve(&base)?, &proposal)?;
assert_eq!(chunk.rows().get(), 4);
let logits = chunk.inspect()?["logits"].as_tensor().unwrap();
assert_eq!(head.version()?, base);
```

Use the speculative logits to decide how many rows to keep. To accept
two and finish, call `chunk.publish(2.try_into()?)?`. To include a
replacement in the same commit, pass the chunk, `2`, a
compatible bound session and its one-row inputs to this function.

```rust
use nxrt_session::state::{BoundInvocation, PendingAppendChunk, SlotResults, StateInputs};

pub fn correct_chunk(
    chunk: PendingAppendChunk,
    accepted: usize,
    correction: &mut BoundInvocation,
    inputs: StateInputs<'_>,
) -> anyhow::Result<SlotResults> {
    let prefix = chunk.select_prefix(accepted)?;
    Ok(prefix.then(correction, &[], inputs)?.publish()?)
}
```

The empty link list matters. The proof covers only the retained state.
An unrelated output may have read all four rows. Selection discards
every ordinary output, including at full width.
Only the correction's outputs accompany the new state.

**What if the first proposal was wrong?** Suppose the graph already
holds A and B. You reject C and D and want to append X. Call
`correct_chunk(chunk, 0, &mut correction, replacement_inputs)?`.
The correction sees A and B under the same writer. Other callers see
the original version until you publish.

| Decision after proposing C and D | Direct call | Visible result |
| --- | --- | --- |
| Abandon the attempt | `drop(chunk)` | A B, same epoch and cursor |
| Keep only the sampler decision | `chunk.select_prefix(0)?.publish_with(next_sampler)?` | A B, new epoch and cursor |
| Replace both rows | `correct_chunk(chunk, 0, &mut correction, inputs)?` | A B X, one new epoch |
| Keep C and replace D | `correct_chunk(chunk, 1, &mut correction, inputs)?` | A B C X, one new epoch |

`correct_chunk` above uses slots without a carry. For a sampler, use
[`publish_with`](#commit-application-data-with-slots) after `then`.
`select_prefix` now takes a `usize` from zero through `chunk.rows().get()`.
If you have a `NonZeroUsize`, pass `count.get()`. The direct shortcut
`chunk.publish(count)` still requires a nonzero count.

- **If staging rejects a slot**, check the named slot's producer, the
  widths of all position and data inputs and the store's support for
  exact prefixes. Reserve again before running a shorter input.
- **Use managed components** by staging with
  `components.stage_append_chunk("verify", &state, &base, &proposal)?`.
  Call `chunk.select_prefix(accepted, 2.try_into()?)?` to get a trajectory.
  Step 1 is the selected state, even when `accepted` is zero. To commit
  only the sampler, use `trial.publish_with(1.try_into()?, next_sampler)?`.
  To include a replacement, run
  `components.advance("correct", trial, &inputs)?` and publish step 2.
  Use your component names in place of `verify` and `correct`.
- **Handle failure** by starting a new attempt from the current head.
  Selection and correction consume the attempt. An invalid count, a
  failed correction or cancellation leaves the committed state unchanged.

Run the [direct and managed examples](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/chunk.rs)
on CPU. They check all five choices from zero through four, compare
the next read with a serial run and exercise a failed correction. The
[three-layer example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/stack/embedded.rs)
starts with one saved token. After accepting two of four new tokens,
each history has three rows. The next session reads those rows directly,
even when switching between opaque inputs and recognized tensor pairs.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::projected::embedded_prefixes_ \
  --test_arg=invoke::stack::embedded::causal_ \
  --test_arg=invoke::stack::embedded::tensor_feedback_and_opaque_inputs_ \
  --test_arg=invoke::rotary:: \
  --test_arg=invoke::slots::chunk:: --test_output=all --nocache_test_results
```

### Release earlier choices under memory pressure

If you learn which chunks matter only after seeing their scores, use
`advance` for each one. Inspect the outputs, then release choices you
can rule out. This example keeps the newest result and any still
available result at or after a caller-selected step.

```rust
use nxrt_session::state::SlotTrajectory;
use std::num::NonZeroUsize;

pub fn release_older(
    attempt: SlotTrajectory,
    earliest: NonZeroUsize,
) -> anyhow::Result<SlotTrajectory> {
    let before = attempt.slot_retention()?.additional_bytes();
    let attempt = attempt.retain_steps(|step| step >= earliest)?;
    println!("extra slot bytes {before} -> {} ({} snapshots)",
             attempt.slot_retention()?.additional_bytes(),
             attempt.retained_snapshots());
    Ok(attempt)
}
```

After four calls, `release_older(attempt, 3.try_into()?)?` leaves steps
3 and 4 if you started with all four. The predicate sees only earlier
retained steps, once each in ascending order. The tip always survives.
Use `retain_steps(|_| false)` to keep only the tip. You can still advance
within the original limit. Discarded steps lose their outputs and cannot
be published. Nothing is replayed or committed.

The byte query is optional. It measures intermediate slot backing beyond
the base and the tip. A store without accounting can still release choices.
A snapshot can share all its pages, and an earlier prefix may still need
a later snapshot. Check the [recovery rules](../architecture/STATE_OPERATORS.md#recovering-a-selected-boundary)
before reducing `limit_snapshots`. For an ordered stream that must deliver
every accepted output, use [workflow turns](../genai/AUTHORING_GUIDE.md#release-workers-after-scoring).

### Preview which steps fit

Suppose you want to keep as many recent choices as possible. Given an
extra byte budget, `earliest_retained_within` finds the earliest choice
you can keep **together with every later retained choice**. It leaves the
attempt untouched. If you still need an older step, you can change the
budget or keep a different subset before releasing anything.

```rust
use nxrt_session::state::SlotTrajectory;

pub fn keep_recent(
    attempt: SlotTrajectory,
    extra_bytes: u64,
) -> anyhow::Result<SlotTrajectory> {
    let first = attempt.earliest_retained_within(extra_bytes)?;
    Ok(attempt.retain_steps(|step| step >= first)?)
}
```

In the [two-slot CPU example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/recovery.rs),
each slot uses 16 bytes per row. At step 3 the slots have four and five
rows. Keeping step 3 costs 144 bytes. You must be able to restore both.

| Extra bytes | Steps that fit when 1, 2, 3 and 4 are available |
| ---: | --- |
| 0–143 | 4 |
| 144–255 | 3, 4 |
| 256–335 | 2, 3, 4 |
| 336 or more | 1, 2, 3, 4 |

If you dropped step 2, then 224 bytes buys steps 1, 3 and 4. A shared
page already held by the base or latest state costs zero extra bytes.
An otherwise discarded snapshot may still be needed to recover a prefix.
The budget excludes outputs, workspace and any new allocations needed
to publish a choice. Other branches may still hold the released pages.
Repeat the query after advancing. It reserves no memory and does not
change the snapshot count limit.

Use the same methods on `ManagedTrajectory`. For a package that must
deliver outputs in order, [budget workflow workers](../genai/AUTHORING_GUIDE.md#release-workers-after-scoring)
instead. Run both CPU examples and the prefix case with

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=retention_budget_ \
  --test_arg=tensor_projection_ends_the_chain \
  --test_arg=mixed_trajectory_retains_fixed_versions \
  --test_output=all
```

### Keep trailing padding out of committed state

A four-row execution bucket can contain three real rows, of which the
verifier accepts two. Bind that first limit immediately after staging,
before handing the decision to another caller. Both direct and managed
append chunks support it.

```rust,ignore
let base = head.version()?;
let chunk = writer.stage_append_chunk(head.reserve(&base)?, &feeds)?
    .limit_valid_rows(3)?;
assert_eq!(chunk.rows().get(), 4); // physical rows
assert_eq!(chunk.valid_rows(), 3); // maximum legal cut
let accepted = decide(chunk.inspect()?, chunk.valid_rows())?;
if let Some(n) = std::num::NonZeroUsize::new(accepted) {
    chunk.publish(n)?;
} else {
    drop(chunk); // no new version
}
```

The bound starts at the physical width. Narrowing it to zero is legal.
Widening the bound or selecting more than the valid count aborts the
writer. Accepting all three real rows still trims the fourth row.
Inspection exposes physical outputs for private decisions. The caller
must prove which outputs are valid and map them to logical rows.

Use this only for a **shared leading prefix** of synchronized appends
whose state is independent of later rows. All staged rows still need
capacity and legal inputs. A key mask cannot establish this bound.
For unequal lengths, group compatible lanes or run separate calls.
Use a shorter legal invocation for updates without an exact prefix cut.

The [split ONNX example](../../crates/onnx-transformers-importer/tests/support/dense_history.rs)
binds `prompt_past.0` and `step_past.0` to the same logical slot with
one owner. It runs a one-token prompt, verifies a chunk in the other
session and returns to the first session after accepting a prefix.
It checks every layer against full replay before and after the next token.

```sh
bazelisk test //:onnx-transformers-importer-test-llama_native --test_arg=split_decoders
```

## Run a workflow

When the package owns the loop, it supplies slot bindings and groups.
For tensor workflows that must deliver every accepted output, see
[retaining only selected workers](../genai/AUTHORING_GUIDE.md#retain-a-worker-only-where-you-might-rewind).
You can keep all four outputs while allowing rewind only after turns 2 and 4.
To reuse a committed turn after the original session closes, see
[forking a saved turn](../genai/WORKFLOW_CHECKPOINTS.md#fork-a-saved-turn-without-the-source-worker).
When several candidates share an intermediate result, you can
[publish a nested choice](../genai/WORKFLOW_CHECKPOINTS.md#publish-a-nested-choice-without-changing-intermediate-branches)
in one step and keep the intermediate available for other trials.
For named sessions on one `Engine`, see
[selecting a live or saved descendant](NATIVE_SESSION_STATE.md#choose-a-nested-result-on-one-engine).
For a serving worker, [lease the full selection path](NATIVE_SESSION_STATE.md#select-a-nested-result-under-serving-leases).
If the parent advanced while you were scoring a candidate,
[recover the candidate](../genai/WORKFLOW_CHECKPOINTS.md#keep-a-candidate-when-promotion-fails)
and continue independently.

For a tensor-driven application with private state, use
[`nxrt.load`](../../crates/nxrt-python/README.md#run-a-workflow-with-private-kv-history)
or Rust's `nxrt_engine::application::ApplicationModel::open`. The same
root workflow runs from a directory or a `.nxrtpackage` archive. Bind
only the [application inputs](../genai/AUTHORING_GUIDE.md#application-inputs).
In Rust, set `EngineConfig::context_limit` to a positive row count if the
package leaves KV capacity to the host. The
[Rust loop example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
appends twice to two histories, reads the mean and starts fresh on the next call.
To retain a turn, open a [managed workflow](../genai/MODEL_PACKAGE.md#binding-a-managed-engine-in-rust)
once and keep its state. For example, if the package declares a required
KV slot named `left`, supply its initial key and value tensors in that order.

```rust
let mut workflow = ManagedWorkflow::open_package(path, None, options)?;
let initial = workflow.initial_kv("left", [keys, values])?;
let mut state = workflow.start(&[("left", initial)])?;
let first = workflow.run_tensors(&mut state, first_inputs)?;
let second = workflow.run_tensors(&mut state, second_inputs)?;
```

Use `workflow.start(&[])?` when all slots initialize themselves. Pass the
same state to continue or start another state for an independent request.
To evaluate several turns before deciding, use a
[bounded workflow attempt](../genai/AUTHORING_GUIDE.md#selecting-a-prefix-of-whole-turns).
Budget every execution, including discarded turns. After a rewind,
[choose by turn ID](../genai/AUTHORING_GUIDE.md#choose-a-turn-after-a-rewind)
so a delayed decision cannot commit a replacement with the same output
position.

The [required-slot test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package.rs)
shows how an invalid seed is rejected before any turn runs.

For a self-contained text generation package with a tokenizer and a
context bound, inspect the declared components before running it.

```sh
nxrt show assistant.nxrtpackage
nxrt generate assistant.nxrtpackage --prompt "Hello" --stream
```

Use your own generation package here. The CPU checks above use token IDs
directly in Rust. See [package requirements and serving](../genai/MODEL_PACKAGE.md#inspecting-running-and-serving-the-root-workflow)
for the command-line path.

| What should survive? | What to use |
| --- | --- |
| A single KV value or bundle under your own loop | [Stream a bare value](../genai/WORKFLOW_CHECKPOINTS.md#stream-a-single-kv-value-from-a-bare-graph) and keep its geometry and other state yourself |
| A running session moving to a trusted peer | [Live handoff](../genai/WORKFLOW_CHECKPOINTS.md#move-a-session-between-live-engines) after checking the destination and memory budget |
| A client retries after the worker restarted | [Save the reply with the exact session version](NATIVE_SESSION_STATE.md#save-a-reply-and-its-exact-session-together) and return it without a second inference |
| A named workflow session across process restarts | Keep the same package and a [checkpoint of the committed session](../genai/WORKFLOW_CHECKPOINTS.md) |

## Choose a session name

Try the [two-turn example](../../crates/nxrt-engine/examples/pipeline_session.rs)
from the repository root. It uses a bundled model on Native CPU.

```sh
cargo run -p nxrt-engine --example pipeline_session
```

Each turn adds one prompt token and one generated token. The count goes
from 2 to 4. Reset brings it back to 0 and the next turn succeeds. The last
line shows the expected error from trying to use the ID after closing it.

Create a session once and keep its ID with the Engine that created it.
For plain generation call `engine.generate_in_session(id, request)?`.
For pipeline inputs pass the same ID as a string on every turn.

```rust
use nxrt_engine::PipelineGenerateRequest;

let id = engine.create_session()?;
let call = PipelineGenerateRequest::new(request).with_session_id(id.to_string());
let result = engine.generate_with_pipeline_request(call);
// Close when the conversation ends, including on failure.
engine.close_session(id)?;
let output = result?;
```

For a Native decoder the default prompt mode appends new tokens. Set
`request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full`
if the request contains the complete history. Call `engine.reset_session(id)?`
to clear history and reuse the handle. Omit `with_session_id` for anonymous
generation.

| Where the request runs | What the name means | How to release it |
| --- | --- | --- |
| Native decoder, buffered or streaming, including direct decoder tensors | Exact decimal spelling of a live named ID. If the ID is 1, `"01"`, `"+1"` and `""` fail before admission. A closed ID also fails. | `engine.close_session(id)?` |
| Interpreted workflow with an Engine handle | The exact ID string addresses the registered session and its token count. | `engine.close_session(id)?` releases both. Raw cleanup is rejected. |
| Interpreted workflow with an application name | Use a distinct name such as `"job/7"`. Repeat it to reuse session-scoped state. Here `"01"` and `"1"` are independent keys. | `engine.forget_workflow_session("job/7")?` |

An ID is local to its Engine. After a restart restore a checkpoint into a
new session. If another turn can finish while you wait, [check the observed
version](NATIVE_SESSION_STATE.md#returning-to-a-session-after-other-work)
before appending. A name alone cannot detect an intervening turn.

Run both CPU checks from the repo root. They verify that a rejected request
leaves both named and anonymous history intact and that clearing an independent
workflow leaves the registered session's KV and token count unchanged.

```sh
bazelisk test //:nxrt-engine-test //:nxrt-engine-test-state_kv_pages \
  --test_arg=pipeline_generation_requires_the_exact_live_native_owner \
  --test_arg=raw_cleanup_cannot_split_a_registered_workflow_owner
```

## Submit tensors at the observed version

Suppose an audio encoder starts work on a recording. While it runs, the
user resets the conversation. The session ID still matches. Attaching the
features to that ID would put the old recording into the new conversation.
Capture the version **before** starting the work and keep it with the result.

Run the [Rust example](../../crates/nxrt-engine/examples/versioned_inputs.rs)
on the bundled Native CPU decoder. It supplies synthetic features directly,
so it needs no microphone, model download or ONNX Runtime.

```sh
cargo run -p nxrt-engine --example versioned_inputs
```

```text
first turn: 2 tokens
discarded stale input
second turn: 4 tokens
```

For your own package, use its declared input name and tensor contract.
`features` below is an `nxrt_model_io::Value`. The version already identifies
the session, so omit `with_session_id`.

```rust
let base = engine.session_version(id)?;
// Keep base with the work while preparing features.
let call = nxrt_engine::PipelineGenerateRequest::new(request)
    .with_input("request.audio_features", features);
let output = engine.generate_with_pipeline_at_version(&base, call, Default::default())?;
let committed = engine.session_version(id)?;
```

If you already have a `ServingRequest`, set `session_id = Some(id)` and
`media = Some(GenerationMedia::Tensors(input))`. Call
`engine.serve_at_version(&base, turn, callbacks)?`. Both entry points
check the owner and version before binding inputs or notifying the caller
of admission. For an asynchronous worker, use
[the lease and turn receipt](NATIVE_SESSION_STATE.md#versioned-turns-on-a-serving-worker).

**What carries over?** An interpreted workflow decides which values persist
through its declared state. A Native decoder accepts tensors wired directly
to its inputs. Supply the features on every turn. Append adds exact token
IDs to history. The current features apply to that entire history, so
changing them can require a fresh prefill even when every old token matches.
Use Full for a replacement prompt. To accumulate distinct chunks of audio,
use a workflow with explicit streaming state. Projected and windowed media
remain stateless.

**What can I retry?** On `SessionVersionConflict`, discard the late result
or reconcile it with the current conversation. Blindly replacing the stamp
would defeat the check. After a delivery error inspect the version while
you still own the Engine. A stream may have published a prefix, and a
workflow may have committed its entire turn before the callback failed.
On a serving worker, retain the [individual turn receipt](../server/RUST_SERVING.md#check-what-survived-an-interrupted-stream)
before disconnecting so that a later edit cannot obscure the failed turn's position.

### Check what the workflow committed

A buffered workflow can commit four generated tokens and then lose the
connection during the second callback. The next turn continues after all
four tokens. Repeating the request could advance the same session twice.

For a named session, keep the original error and inspect the version
before releasing the Engine. Given `engine`, `id`, `request` and a token
callback `receive`, handle the failure at the call site.

```rust
let before = engine.session_version(id)?;
let result = engine.generate_in_session_with_callback(id, request, Some(&mut receive));
if let Err(error) = &result {
    let current = engine.session_version(id)?;
    if let Some(delivery) = error.downcast_ref::<nxrt_engine::CommittedOutputDeliveryError>() {
        eprintln!("workflow committed {} generated tokens", delivery.committed_tokens);
    }
    // Reconcile the session revision and your delivery receipts before retrying.
    let advanced = current != before;
    eprintln!("session version changed: {advanced}");
}
let reply = result?;
```

`committed_tokens` counts generated tokens for this turn. It excludes the
prompt and says nothing about how much the client received. Track client
acknowledgements separately. The total session position can include prompt
tokens. Other streaming paths may commit a prefix, so the absence of this
error alone does not prove rollback.

The [DFlash test](../../crates/nxrt-engine/tests/dflash_flat_block.rs) injects
failures before the first callback and during the second, then compares
the next turn with uninterrupted generation. To run it on CPU, use

```sh
bazelisk test //:nxrt-engine-test-dflash_flat_block \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=committed_delivery_failure_advances_only_the_named_session
```

### Verify only new tokens

Prefill once with `run_pipeline_retained`. Pair its result with the policy
state before the next draw using `chained_prefix`. Then alternate
`verify_chained_block` and `resume_chained_block` on the same engine.
The target processes just the proposal during verification and one token
on resume. It still reads previous KV. A dense graph may still copy the
history when it produces its next cache.

Run the [suffix tests](../../crates/nxrt-engine/tests/gemma4_chained_workflow.rs)
from the repository root with the included tiny CPU package.

```sh
bazelisk test //:nxrt-engine-test-gemma4_chained_workflow \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort --test_arg=suffix_verification
```

These tests compare resumed logits and KV with fresh execution, check
the next random draw after cancellation and verify that CPU branches
reuse input buffers while keeping their own histories.

Here is one iteration using the tests' [request builders and greedy selector](../../crates/nxrt-engine/tests/common/chained.rs).
The `chained` module belongs to the example. For your own package, supply
its auxiliary inputs and substitute its logits binding and token policy.

```rust
use nxrt_engine::{Engine, EngineConfig};

let mut engine = Engine::from_dir(&chained::fixture_root(), EngineConfig::default())?;
let tokens = chained::PROMPT_TOKENS;
let pass = engine.run_pipeline_retained(
    chained::verification_request(tokens, 0, chained::HOMOGENEOUS)?
)?;
let width = 4;
let prefix = engine.chained_prefix(pass, ())?;
let block = engine.verify_chained_block(
    &prefix, width, chained::suffix_request(width, prefix.materialized_len())?,
    chained::select_greedy,
)?;
drop(prefix); // Release the old pass if you don't need another branch.
let mut transcript = tokens.to_vec();
transcript.extend_from_slice(block.decision().committed());
let position = block.materialized_len();
assert_eq!(position + 1, transcript.len());
let next = engine.resume_chained_block(&block, chained::suffix_request(1, position)?)?;
assert_eq!(next.materialized_len(), transcript.len());
// Use &next for the next verification. next.pass() exposes the logits.
```

**When does the sampler advance?** The engine reads the seed token from
the retained input. Your selector gets `ChainedPrediction::Prefix` once
to choose the first token from the last prefix logits. Width includes it.
For proposal `[2, 7, 8]` the target evaluates all three inputs together.
The engine then asks for `ChainedPrediction::Verified` rows in order.

| Outcome | Selector returns, including prefix | KV rows kept | Token fed once on resume |
| --- | --- | --- | --- |
| Reject `8` | `2, 7, 4` | `2, 7` | `4` |
| Accept all | `2, 7, 8, 5` | `2, 7, 8` | `5` |

Append the entire decision once. Resume evaluates its last token without
sampling or appending it again. To stay within an output budget, reserve
one token beyond the width for the correction or bonus. With only one
token left, select from the prefix directly. See
`ChainedFixture::speculative_decode` for the loop.

**Random sampling.** Keep the setup through `let width = 4;` and replace
the rest with the following using `rand` and `rand_chacha` 0.10. The next
prefix carries the advanced RNG, so seed only once.

```rust
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;

let rng = ChaCha12Rng::seed_from_u64(371);
let prefix = engine.chained_prefix(pass, rng)?;
let block = engine.verify_chained_block(
    &prefix, width, chained::suffix_request(width, prefix.materialized_len())?,
    |private, input| {
        let row = chained::logits_row(input)?;
        Ok(i64::from(nxrt_engine::sampling::sample_categorical(row, private.random())))
    },
)?;
let position = block.materialized_len();
let committed = block.decision().committed().to_vec();
let next = engine.resume_chained_block(&block, chained::suffix_request(1, position)?)?;
assert_eq!(next.selection_state().get_word_pos(), committed.len() as u128);
```

The selector advances a private clone. Include mutable policy data such as
grammar state in the same snapshot. A clone sharing mutable storage cannot
isolate updates. Inspect `block.selection_state()` before resume if you need
to checkpoint the decision.
If you stop inside a block at EOS, discard the rest. Rebuild at the exact
stop point before continuing a truncated reply.

**Request contract**

- Use a chained package with one target and one proposer call. The initial
  pass takes one nonempty, host-readable `Int64[1, n]` token row and all
  initial KV. Declare every semantic history in `rollback_state`. Each must
  be an invocation-scoped, directly bound, zero-based dense append history
  with the same live length. Head widths may differ.
- For verification and resume, pass empty `GeneratePrompt::TokenIds` and
  omit prompt and history tensors, including their application aliases.
  The engine binds them. Supply positions starting at the current KV length.
  The fixture uses a mask spanning past plus new tokens and position IDs
  covering only the new tokens. Honor your own graph's mask contract.
- Keep requests anonymous and free of component overrides. For named
  sessions, opaque state, retained windows, adapters or external effects,
  use the owning workflow's recovery mechanism. The
  [lower-level API](#use-one-retained-pass-for-drafting-and-recovery)
  also supports drafting separately from verification.

**Retry and branch.** These checkpoints are local to one engine. Each
attempt consumes its request and borrows its checkpoint. To reproduce the
same result, use deterministic model execution and selection. Build a fresh
request with the same positions, mask and conditioning. The checkpoint
cannot capture randomness or side effects outside the supplied state.

| What happened? | What to keep | What to do next |
| --- | --- | --- |
| Selection failed or the candidate was cancelled | `&prefix` | Verify again. No prefill is needed. |
| The decision was recorded and resume failed | `&block` | Retry resume. Skip verification, sampling and transcript updates. |
| Two branches need the same context | `&prefix` | Verify twice with independent policies. Keep each returned block with its own transcript. |
| A branch already resumed | `&next` | Verify the next proposal. Drop older checkpoints unless you need to branch again. |

Each resume evaluates the pending token in its own private pass. Reusing a
block starts another branch at the same position. Keep the selector free
of external side effects. Neither private call replaces the public output
queue. Only deliver the chosen decision once. Checkpoints pin their
buffers until dropped. For process restart, retain the transcript and
corresponding policy state separately.

### Use one retained pass for drafting and recovery

Suppose you verify a prefix for A, run B, then advance A again. To draft
from the **first** prefix, keep the result of that verification call.
The name A alone identifies neither the prefix nor the draft state.

Use this low-level API for a package with `proposal_execution.kind: chained`.
This example follows the [greedy fixture](../../crates/nxrt-engine/tests/common/chained.rs).
Its verification request covers the nonempty committed `tokens` and the
target emits `logits`. Use your own target's output binding and sampling
policy. Width includes the guaranteed token and must fit `max_proposal_width`.

```rust
use nxrt_engine::pipeline::speculative::ChainedProposalOptions;

let pass = engine.run_pipeline_retained(request)?;
let seed_token = *tokens.last().expect("nonempty committed prefix");
let logits = pass.get("logits").expect("fixture emits logits");
let guaranteed_token = i64::from(logits.argmax_last_row()?);
// Other requests may run here. Keep both token IDs with this pass.
let proposal = engine.propose_chained(&pass, ChainedProposalOptions {
    seed_token,
    guaranteed_token,
    width: 3,
})?;
assert_eq!(proposal.tokens[0], guaranteed_token);
drop(pass); // Release intermediates once drafting is complete.
```

Keep the `RetainedWorkflowPass` on the original engine. Another engine
loading the same package has a different worker and rejects the pass.
The engine reads borrowed KV and recurrent seeds from each cell's final
writer in that pass, even when the live session has advanced. Use `get`
for a read-only view. For diagnostics, `pass.into_tensors()` transfers
the raw bindings and consumes the pass. A raw map cannot be used to draft.

**Which KV rows survive verification?** Suppose the proposal is
`[2, 7, 8]` and the target predicts `[2, 7, 4, 5]`. The third KV row
contains the rejected input `8`. Keep the rows for `[2, 7]`, commit
`[2, 7, 4]` to your transcript, and feed `4` once on the next call.
If all drafts match, the target's extra prediction is also pending.

Verify the prefix plus the proposal in a **new** retained pass. The
fixture's [helpers](../../crates/nxrt-engine/tests/common/chained.rs) build
the request and align predictions starting at the last prefix position.
For complete append histories starting at zero, recover as follows.

```rust
let prefix = tokens.len();
let mut block = tokens.to_vec();
block.extend_from_slice(&proposal.tokens);
let verified = engine.run_pipeline_retained(
    chained::verification_request(&block, 0, chained::HOMOGENEOUS)?
)?;
let predicted = chained::block_aligned_predictions(&verified, prefix, proposal.tokens.len())?;
let decision = engine.accept_chained_proposal(&proposal, &predicted)?;
let mut saved = engine.speculative_rollback_state(verified)?;
if decision.requires_rollback() {
    let keep = prefix + decision.materialized().len();
    engine.rollback_speculative_state(&mut saved, keep)?;
}
let output = decision.committed();
let next_input = decision.pending_token();
```

Extraction consumes `verified` even on error. It moves the declared
`rollback_state` values into `saved` by cell name. Dense truncation edits
only that map. If any cell is recurrent or has a trimmed history, retain
an exact result at the desired prefix or recompute it. A failed truncation
leaves the map intact. Normal workflow calls can update a named session,
so use an isolated branch for tentative work. Editing `saved` cannot
rewind a live session.

Run the [two-session example](../../crates/nxrt-engine/tests/gemma4_chained_workflow.rs)
on CPU. It verifies A, B, A in order, then expects drafts `[2, 7, 8]`,
`[2, 9, 10]` and `[2, 8, 7]` from those three results.

```sh
bazelisk test //:nxrt-engine-test-gemma4_chained_workflow \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
```
