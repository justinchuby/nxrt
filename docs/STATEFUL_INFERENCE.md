# Run a model that carries state between calls

A streaming model needs the previous call's result to process the next
input. In NXRT that result can be an immutable state value. The graph
defines how to read it and produce its successor. Your application chooses
when the successor becomes visible, or delegates that decision to a workflow.

| What do you have? | Start with |
| --- | --- |
| A graph and a loop you control | [Pass a state value](#pass-a-state-value) with `InvocationSession` |
| Several calls that must agree on the same version | [Bind named slots](#bind-named-slots) and publish together |
| A package that declares the loop and state groups | [Run a workflow](#run-a-workflow) with tensor inputs or a generation request |

## Try it on CPU

Run this from the repository root with [Bazel](../bazel/README.md).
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

Expect four passes. The [workflow example](../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/package/checkpoint_example.rs)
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
graph and its weights. No inference metadata is required. In `stream_one_value`
above, `decode.onnx` has tensor inputs `q` and `x`, state input `a`, tensor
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
- For standard ONNX past and present tensors, [bind the K/V ports](architecture/STATE_OPERATORS.md#sharing-a-history-with-a-standard-onnx-graph)
  with `InvocationSession::from_tensor_kv`. Verify layer, position and
  head conventions before sharing a history.
- For a recurrent model, keep hidden and cell fields in one [TensorBundle](architecture/STATE_OPERATORS.md#fixed-tensor-bundles).
  For [random draws](architecture/STATE_OPERATORS.md#stochastic-workloads),
  retaining the same stream state permits replay. Split the stream to
  draw independently on sibling branches.

## Bind named slots

A slot names a value across calls, even when graph port names differ.
The [two-session example](../crates/nxrt-engine/tests/state_kv_pages/invoke/slots.rs)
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
- See [creating the head and binding the producer](architecture/STATE_OPERATORS.md#managed-slots-in-memory)
  and [budgeting concurrent writes](genai/WORKFLOW_CHECKPOINTS.md#budget-for-the-next-kv-append).

## Run a workflow

When the package owns the loop, it supplies slot bindings and groups.
For a tensor-driven application, start with [workflow authoring](genai/AUTHORING_GUIDE.md)
and [binding a managed engine](genai/MODEL_PACKAGE.md#binding-a-managed-engine-in-rust).
For a self-contained text generation package with a tokenizer and a
context bound, inspect the declared components before running it.

```sh
nxrt show assistant.nxrtpackage
nxrt generate assistant.nxrtpackage --prompt "Hello" --stream
```

Use your own generation package here. The CPU checks above use token IDs
directly in Rust. See [package requirements and serving](genai/MODEL_PACKAGE.md#inspecting-running-and-serving-the-root-workflow)
for the command-line path.

| What should survive? | What to use |
| --- | --- |
| A single KV value or bundle under your own loop | [Stream a bare value](genai/WORKFLOW_CHECKPOINTS.md#stream-a-single-kv-value-from-a-bare-graph) and keep its geometry and other state yourself |
| A running session moving to a trusted peer | [Live handoff](genai/WORKFLOW_CHECKPOINTS.md#move-a-session-between-live-engines) after checking the destination and memory budget |
| A named workflow session across process restarts | Keep the same package and a [checkpoint of the committed session](genai/WORKFLOW_CHECKPOINTS.md) |
