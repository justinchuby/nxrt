# Inference Metadata Authoring Guide (`v2`)

This guide shows how to author or programmatically generate self-contained,
validated `inference_metadata.yaml` (or `.json`) documents for every major model
archetype: single-pass encoders, autoregressive LLMs (full KV, hybrid
sliding-window + attention sinks, SSM/recurrent, compressed attention, quantized
KV), edge/static-shape accelerators, multimodal/audio/video/diffusion pipelines,
and speculative decoding.

See [inference metadata and workflow design](../architecture/INFERENCE_METADATA.md) for the target architecture. This guide covers the v2 implementation.

See the [inference metadata specification](../../specs/INFERENCE_METADATA_V2.md).
For the JSON Schema, see
[`schema/inference_metadata.schema.json`](../../schema/inference_metadata.schema.json).

---

## Rebuilding a v1 document

A bare ONNX graph needs no inference metadata. A document supplied as JSON or
YAML must declare `schema_version: v2`. Regenerate it from the graph and
workflow source. Changing the version string alone cannot migrate state.

| Existing declaration | Where it belongs in v2 |
| --- | --- |
| Tensor loop carry | `workflow.state` with its tensor contract and shape recurrence |
| External tensor group layout, axes and aliases | `workflow.serving.state_service.groups.<group>.binding` |
| Native opaque graph state | `workflow.slot_groups.<group>.binding.slots.<slot>` with a qualified type, initializer and per-component bindings |
| Permission to branch and groups that must recover together | Group `recovery.branch_access` and `recovery.coordinate_with` |
| Static snapshot, fork or rollback depth promises | Remove them. Check live support for the requested operation on every participating resource. |

Rust builders use `StateGroupContract::new(binding)` with the same management
defaults as YAML. Use [`WorkflowBuilder::slot_group`](../../crates/nxrt-metadata/src/builder.rs)
for `OpaqueStateBinding` or `WorkflowBuilder::state_group` for a
`TensorStateGroup`. The former requires no serving interface. A new
`InferenceMetadata` defaults to `MetadataRevision::V2` in Rust.

For example, a native cache slot can bind `populate.a` and `inspect.bank`
to one committed value as shown [below](#opaque-slots-shared-by-graph-components).
Declaring `layout: opaque` on the group or adding `rollback_positions: 8`
to its recovery policy is invalid. Neither is a portable fact about that slot.
Independent extension versions, ONNX opsets and the outer package manifest
version are unchanged.

## Core principles

1. **Single unified `v2` schema**: Stamp `schema_version: v2`. Every core struct
   enforces `deny_unknown_fields`, so typos and unsupported fields fail closed at
   load time.
2. **Self-contained documents**: Semantic fields (`scope`, `recurrence`, `stage`,
   `role`, `source`) are emitted explicitly so a package never depends on
   implicit runtime defaults.
3. **One graph ABI (`pipeline.workflow`)**: Component ports, state groups, and
   steps are the sole source of truth. Use canonical ONNX dtype names (`float16`,
   `bfloat16`, `float32`, `float8_e4m3fn`, `int64`, `bool`, ...).
4. **Zero per-layer boilerplate**: Author layer-indexed state once with
   `port_templates`, `Invoke.state_groups`, and `Loop.carried_groups`. At load
   time, `WorkflowSpec::expand_state_groups()` deterministically expands them
   into canonical explicit ports, state cells, zero-literal seeds, and loop
   carries, and runtimes compile the expanded graph once into a zero-overhead
   execution index.
5. **No runtime policy in metadata**: Memory budgets, execution providers, cache
   eviction capacities, chunked-prefill schedules, and lease TTLs belong to the
   runtime, never the package.

---

## Application inputs

A package exposes one dictionary for each call to `nxrt.load(path).run(inputs)`.
Inspect `inputs`, `outputs` and `describe()` on the loaded package before
constructing a request. The Python package surface supports tensor workflows
and the regular grid program on Native CPU. Request-driven generation and
media adapters retain their own entry points.

For tensor workflows an application input uses `source.name` as its public
key. An [overridable tensor asset](MODEL_PACKAGE.md#tensor-input-assets)
uses its workflow input key. The workflow binds defaults and carries state
between invocations of its components. For example, a loop can refer to
`limit` internally while the caller supplies `{"cycles": 4}` along with the
required tensors.

```yaml
limit:
  source: {kind: application, name: cycles}
  role: {kind: runtime, version: "1.0", role: max_iterations}
  contract: {dtype: int64, shape: []}
  required: false
  default: 3
```

Keep each public name unique. It may equal its own workflow key. A name
that also selects a different workflow input, even a private literal or
asset, fails compilation. For example, if the workflow already has an
input called `cycles`, rename the alias above or use that input directly.
This keeps initial binding and prepared updates consistent.

See the [executable loop example](../../crates/nxrt-python/tests/test_package.py)
for an invocation-scoped accumulator, an optional scalar operand and a dynamic
loop bound. An omitted operand uses its literal default. The next request
starts from its own initial value.

For a tensor-driven root workflow with private opaque state, declare the
component ports in `slot_groups`. Use `initializer: empty` for a KV history
and publish `model.max_sequence_length` if the package supplies the bound.
Size it for every append in one invocation, including loop iterations.
The host can tighten that bound at load. Leave tensor bundle shapes in
the graph. The [Python reader](../../crates/nxrt-python/README.md#run-a-workflow-with-private-kv-history)
shows which inputs the caller sees. Slots with `initializer: required`
need explicit values through `ManagedWorkflow::start`.

When logical inputs need conversion into several workflow tensors,
`preprocessing.application` declares the external input names and a typed
`transform`. Its `inputs` map uses a tagged binding for each name, for example
`"cycles": {"usage": "iterations", "minimum": 1, "maximum": 24, "default": 3}`.
Each usage determines the value type. The transform supplies field geometry,
normalization and the mapping to workflow sources. The loader checks that
every binding occurs once, count defaults are in range, and the resulting
ports agree with the workflow. Rename a public key by changing the binding
map and keep the workflow and graph unchanged.

The first transform, `regular_grid`, packs history and static fields, generates
or accepts time features, and consumes random samples or a seed. The input
description reports the corresponding `exactly_one` and `at_most_one` groups.
Each iteration executes the declared workflow. Only requested results are
published, while any intermediate fields required by the next iteration are
still computed. See the [input and output shapes](../../examples/weathernext2/README.md#application-io).
Use `nxrt.InferenceSession` for direct access to a component's ONNX tensors.

## 1. Single-Component Model (Encoder / Embedding / Classifier / Reranker)

```yaml
schema_version: v2
pipeline:
  workflow:
    inputs:
      input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      embeddings:
        contract: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      encoder:
        implementation: { kind: onnx, artifact: encoder.onnx }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            embeddings: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: encoder
        inputs: { input_ids: input_ids }
        outputs: { embeddings: out.embeddings }
      - kind: emit
        value: out.embeddings
        output: embeddings
        mode: replace
```

---

### Opaque slots shared by graph components

A slot names one logical value across calls. Use `input` alone for a reader
and add `successor` for a writer. Leave `kind`, `access`, `layout` and `update`
off the opaque binding. See the [complete workflow example](../../specs/INFERENCE_METADATA_V2.md#121-state-groups-and-opaque-slots).
This fragment belongs under `pipeline.workflow`. The caller supplies the three
graph sessions. Only their ordinary tensor arguments appear in invocation feeds.

```yaml
components:
  populate: {implementation: {kind: graph}}
  advance: {implementation: {kind: graph}}
  inspect: {implementation: {kind: graph}}
slot_groups:
  context:
    recovery: {branch_access: allowed}
    binding:
      slots:
        history:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            populate: {input: a, successor: a_out}
            advance: {input: kv_tensor_0, successor: next}
            inspect: {input: bank}
```

- Declare each slot once. The native graph proves the qualified type and which
  successor descends from the input. An omitted successor requires read-only
  access. Keep these ports out of tensor contracts and SSA feeds.
- Bind sessions with `nxrt_engine::managed::ManagedComponents::bind`. All uses
  of a slot must share one explicit owner and compatible logical dimensions.
  An `empty` slot needs dimensions proven across the graphs and a component
  that can start empty. For `required`, supply the initial immutable value
  to `start`. Use `zero` for zero-bit initialization of a supported
  fixed-shape tensor bundle. No initializer serializes a handle or selects storage.
- The caller owns the bundle returned by `start` and selects the order of
  `run` calls. Reads observe one committed version. A writer publishes all
  selected successors atomically. `fork` shares the complete committed cut
  only if every group allows branching. Dropping a bundle releases its pins.
- Workflow lowering orders each access on `state:<slot>`. A read advances the
  ordering token while the published state version stays unchanged.
  The tensor-only runner rejects opaque slots. Direct `ManagedComponents`
  invocation supports native KV and fixed-bundle graphs. It excludes workflow tensor state,
  external effects, component caching, required retention, checkpoint and
  extension services.

### Tensor carries and opaque slots in one workflow

Use `ManagedWorkflow` for an authored loop with both kinds of state. An
ordinary tensor branch output names one source per arm. Each written opaque
slot joins its own ordering tokens. A skipped write forwards the incoming
token. A branch cannot read a value defined only inside its sibling.

Consider a loop that adds a delta to a tensor and appends the result to two
histories. Another arm just returns the delta as the next tensor. Starting
with zero, two additions of 1 create the history `[1, 2]`. Fork here. On the
parent, select the second arm with delta 10. Both histories still contain
`[1, 2]`. The next turn adds 2 twice.

| Tensor lifetime | Parent history | Fork history |
| --- | --- | --- |
| Session | `[1, 2, 12, 14]` | `[1, 2, 4, 6]` |
| Invocation | `[1, 2, 2, 4]` | `[1, 2, 2, 4]` |

The session carry remembers 10 on the parent and 2 on the fork. The invocation
carry starts each turn at zero. The opaque histories live with their bundles.
Cancelling at either branch join publishes neither the pending tensor nor
the private writes. Dropping the parent leaves the fork usable. See the
[executable example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/branch.rs).

The compiled state plan exposes `tensor_group`, `tensor_groups` and
`opaque_slots`. Use `recovery_groups` for the directed closure of a requested
set, including dependencies between the two interfaces. This is a consistency
requirement. An executor must still support every affected participant.
The direct opaque executor excludes workflow-managed tensor carries. Its [retained outcomes](../architecture/STATE_OPERATORS.md#selecting-a-retained-outcome)
cover all slots in a caller-owned bundle.

When the workflow controls execution, bind a
[managed workflow](../architecture/STATE_OPERATORS.md#running-a-mixed-workflow)
with explicit sessions for the invoked graphs. It executes tensor carries
and opaque slots together across loops and publishes once per successful
turn. Use `run_tensors` for application inputs or `run` for request controls.
Each state represents one logical request. This in-memory API requires
commit-only output and fixed graphs with explicit state.

Use [a bounded attempt](#selecting-a-prefix-of-whole-turns) when the caller
needs to inspect candidate outputs before choosing a common state version.

For a [directory entrypoint](../architecture/STATE_OPERATORS.md#opening-a-managed-package),
declare each invoked component as `{kind: onnx, artifact: graphs/step.onnx}`.
Use portable relative paths. Put a nonzero tensor seed in the workflow as
a literal or require caller input. A KV slot with `initializer: required`
accepts a history explicitly imported through `initial_kv`.

For a [fixed tuple](../architecture/STATE_OPERATORS.md#fixed-tensor-bundles)
that advances together, declare `value_type: {domain: pkg.nxrt.state, name: TensorBundle}`
and `initializer: required`. The graph defines the ordered fields. Supply
them once in that order and select one successor per writer.

```rust
let seed = program.initial_fields("carry", vec![("h", h), ("c", c)])?;
let mut state = program.start(&[("carry", seed)])?;
let output = program.run_tensors(&mut state, inputs)?;
let copies = state.export_fields("carry")?;
```

A slot can span components with different port names. Each must agree on
the schema, including field order. KV and fixed tuples can share
[one graph](../architecture/STATE_OPERATORS.md#mixed-state-in-one-graph)
or span components. Bind a slot per input and commit the joint result
once per successful turn.

See the [executable multi-session example](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots.rs)
for two groups, a required prefix and a reader with a nonempty precondition.

### Selecting a prefix of whole turns

Suppose four inputs advance two KV histories, an accumulator, LSTM H/C
and a sampler. After inspecting the results the application accepts two.
The sampler still needs to account for the failed check and replacement.
Publishing immediately at turn two would lose those draws. Instead, run
one more private turn with the model disabled and the sampler enabled.

```rust,ignore
// Application helpers supply the workflow's tensor inputs.
let mut attempt = program.attempt(&mut state, 5.try_into()?, control)?;
for x in [1., 2., 4., 8.] {
    attempt = attempt.advance(&mut program, step_inputs(Some(x), 1)?)?;
}
let preview = attempt.inspect(2.try_into()?, "score")?;
// The decision in this example accepts two inputs.
let corrected = attempt.rewind(2)?
    .advance(&mut program, step_inputs(None, 2)?)?;
assert_eq!(corrected.issued_turns(), 5);
assert!(corrected.output_turns().iter().map(|id| id.get()).eq([1, 2, 5]));
let decision = corrected.retained_turns().next_back().unwrap();
let outputs = corrected.publish(decision)?;
```

The caller gets the two accepted outputs and the decision output together.
The model has advanced twice and the sampler four times. The workflow
defines the switches and draw counts. See the [executable test](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
for every rejection position, a bonus on full acceptance and the next turn.

A turn ID names one execution within this attempt. Rewinding drops
outputs and workers while preserving the IDs of earlier decisions.
Here the correction is the third output and has ID 5. Publishing ID 3
would refer to a rejected proposal and abort the attempt.

```text
executed            1     2     3     4     5
original path       A ─── B ─── C ─── D
                          └──────────────── decision
outputs to deliver  A     B                 decision
```

- Budget all executions, including discarded proposals, moves that run
  a turn on another worker, and any decision turn. Rewinding to zero
  also keeps this count. Each ordinary advance costs a fork and its
  outputs. Every group must allow branching.
- Inspection borrows a provisional host tensor. Keep external effects until
  publication succeeds. The attempt holds exclusive access to this state.
  The program can still serve other states between calls.
- Publish a retained prefix directly, or rewind to any retained boundary
  (zero selects the parent) and continue. Dropping the attempt, a failed
  transition or cancellation before commit leaves the parent intact.
- A turn may itself contain a loop or a batch. To select an interior point,
  expose separate turns or replay the chosen inputs from a retained boundary.

### Retain a worker only where you might rewind

Suppose a streaming pipeline processes four chunks. The client needs all
four outputs, but you can accept the work only in pairs. Use `advance`
to start each pair and `advance_replacing_tip` to finish it on the same
private worker. The parent remains unchanged until publication.

```text
attempt turn        0       1       2       3       4
state to rewind     parent          yes             yes
outputs to deliver          A       B       C       D
                                    │               │
                                  A,B           A,B,C,D
```

```rust
use nxrt_engine::{GenerationControl, PipelineTensors};
use nxrt_engine::managed::{ManagedWorkflow, ManagedWorkflowState, WorkflowAttempt};

pub fn stage_pairs<'a>(
    program: &mut ManagedWorkflow,
    state: &'a mut ManagedWorkflowState,
    chunks: [PipelineTensors; 4],
    control: GenerationControl,
) -> anyhow::Result<WorkflowAttempt<'a>> {
    let [a, b, c, d] = chunks;
    // Four inputs and room for one possible replacement.
    let attempt = program.attempt(state, 5.try_into()?, control)?
        .advance(program, a)?
        .advance_replacing_tip(program, b)?
        .advance(program, c)?
        .advance_replacing_tip(program, d)?;
    assert_eq!(attempt.latest_retained_at_or_before(3)?, 2);
    Ok(attempt)
}
```

- `issued_turns()` returns 4. `output_turns()` lists 1 through 4 and
  `retained_turns()` lists 2 and 4.
- `inspect(3.try_into()?, "score")` can still read a provisional aggregate
  if the workflow emits `score`. `publish(4.try_into()?)` returns all four
  outputs in order, including the ones at turns 1 and 3. Budget for them.
- If only three inputs matched, explicitly choose `publish(2.try_into()?)`
  to commit A and B. To try a different suffix, use `rewind(2)?` and
  advance again. A direct request to publish or rewind to 3 fails and
  drops the whole attempt. Zero always refers to the parent. Use
  `rewind(0)?` to restart within the remaining budget or drop the
  attempt to abort.
- After a [program transfer](../architecture/STATE_OPERATORS.md#commit-a-program-switch-with-the-first-consumer-turn),
  continue with the destination program. The private worker remembers
  that it crossed owners even when you replace its first recovery point.
- For [direct slot calls](../state/STATEFUL_INFERENCE.md#keep-selected-calls-private-until-a-decision),
  publication returns just one selected result. Replacing the tip there
  releases its previous output too.

#### Choose a turn after a rewind

When moving from `turns()`, choose the query that matches the decision.

| Question | Query |
| --- | --- |
| How much work has the attempt consumed? | `issued_turns()` |
| How many outputs would publishing the tip deliver? | `output_turns().len()` |
| Which ID belongs to output number N (one-based)? | `output_turns().get(n - 1)` for N greater than zero |
| Which workers still have a complete state? | `retained_turns()` |
| Which of those can I resume at or before a given ID? | `latest_retained_at_or_before(id.get())?` |

Use IDs only with their original attempt. To accept exactly N outputs,
look up the corresponding ID and check that it is retained. A predecessor
may indicate an earlier replay point. Only the caller can decide to
replay or accept less. Zero selects the parent for rewind only.

#### Release workers after scoring

A workflow can also keep every turn while scoring, then release older
workers before committing. For example, after four calls to `advance`,
keep a possible rewind to turn 2 and the current worker at turn 4.

```rust
use nxrt_engine::managed::{SlotScope, WorkflowAttempt};

pub fn keep_second_and_tip(
    attempt: WorkflowAttempt<'_>,
) -> anyhow::Result<WorkflowAttempt<'_>> {
    let before = attempt.slot_retention(SlotScope::All)?.additional_bytes();
    let attempt = attempt.retain_turns(|turn| turn.get() == 2)?;
    let after = attempt.slot_retention(SlotScope::All)?.additional_bytes();
    println!("extra slot bytes {before} -> {after}");
    Ok(attempt)
}
```

The predicate visits only earlier retained workers. A discarded worker
cannot be selected again. You can still inspect turn 3 and publish all
four outputs, or rewind to 2 and replace the suffix. Releasing an earlier
worker on another engine preserves the current worker's ownership and
does not restore old promotion rights.

The two-slot CPU fixture below reports 192 → 64 extra bytes with dense KV
and 0 → 0 with shared pages. Both runs recover Host headroom for a new
grant because the workers also hold recurrent state. The slot counters
exclude tensor carries and outputs. Use the allocator to admit new work.

To choose by budget, preview the most recent workers that fit before
calling `retain_turns`. The query returns `None` before the first turn.
With workers at turns 1, 3 and 4, the same dense example can keep 3
and 4 for 96 extra bytes. Publishing turn 3 still delivers outputs 1–3.

```rust
use nxrt_engine::managed::{SlotScope, WorkflowAttempt};

pub fn keep_recent_workers(
    attempt: WorkflowAttempt<'_>,
    extra_bytes: u64,
) -> anyhow::Result<WorkflowAttempt<'_>> {
    let Some(first) = attempt.earliest_retained_within(SlotScope::All, extra_bytes)? else {
        return Ok(attempt);
    };
    Ok(attempt.retain_turns(|turn| turn >= first)?)
}
```

Use `SlotScope::Group("history")` or `SlotScope::Slot("right")` to price
only that group's or slot's opaque storage. Releasing a worker always
releases the whole turn's rewind point. Use `All` to budget every opaque
slot together. See [what the byte budget covers](../state/STATEFUL_INFERENCE.md#preview-which-steps-fit).

Run the [mixed workflow tests](../../crates/nxrt-engine/tests/state_kv_pages/invoke/slots/workflow/attempt.rs)
on CPU with no model download.

```sh
bazelisk test //:nxrt-engine-test-state_kv_pages \
  --test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort \
  --test_arg=invoke::slots::workflow::attempt:: \
  --test_output=all --nocache_test_results
```

## 2. Autoregressive Decoder LLM (Compact `port_templates` + Hybrid / Quantized State)

### State groups and graph bindings

This section describes **explicit tensor feedback**. See [opaque slots](#opaque-slots-shared-by-graph-components) for native state ports.

A group describes what its owner must preserve across invocations. A binding
describes what the graph exchanges. For example, the same retention policy
can apply to caches whose head widths differ. A tensor cell names its group through
`service_group`. An opaque slot belongs to its enclosing slot group. It does not authorize a write, imply shared
storage or define which updates commit together.

| Fact | Where to declare it |
|---|---|
| Retention, reuse, recovery dependencies, branch authorization, extension and portable checkpoint | `state_service.groups.<id>` |
| Tensor kind, graph-visible layout, sequence axis, alias constraints, update, lengths, compressed records and numerical contract | `state_service.groups.<id>.binding` |
| Explicit tensor aliases or layer templates | `binding.ports` or `binding.port_templates` |

The Rust type `StateGroupContract<B>` keeps the management fields independent
of the port contract. The tensor workflow uses `TensorStateGroup` with
`B = TensorStateBinding`. Only the tensor binding needs a layout. Rebuild
flat declarations with this nesting. Mixing flat and nested fields is an
error even if the values agree. A tensor port alias with `access: read_only`
may omit its output. If the graph requires an output, discard it without
updating the input. A writable alias must bind its own output.
`binding.update` describes the tensor transition. An `emit` with
`mode: replace` or `mode: append` controls the public result independently.



Use `port_templates` with `layers: { kind: range, start, count }` or
`{ kind: explicit, indices: [...] }`, omit `initializer` to auto-synthesize
typed zero seeds, and wire entire groups with `state_groups` and
`carried_groups`.

This single 75-line document defines a hybrid 32-layer model combining
full-attention FP8-quantized KV layers, per-group sliding-window attention with
attention sinks (StreamingLLM), and recurrent/SSM layers:

```yaml
schema_version: v2
hardware_requirements:
  weight_memory_mb: 1800
  max_activation_memory_mb: 192
  static_shapes_only: false
  required_dtypes: [float16]
  beneficial_dtypes: [float8_e4m3fn]
pipeline:
  workflow:
    inputs:
      request.input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
      request.max_iterations:
        contract: { dtype: int64, shape: [1] }
        role: { kind: runtime, version: "1.0", role: max_iterations }
        source: { kind: request }
        required: false
        default: 256
      package.sequence_capacity:
        contract: { dtype: int64, shape: [1] }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 4096
      package.active:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: true
      package.done:
        contract: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: false
      package.accepted_len:
        contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: opaque }
        source: { kind: literal }
        required: false
        default: 0
    outputs:
      tokens:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tokens
        stage: pre_adapter
    components:
      decoder:
        implementation: { kind: onnx, artifact: decoder.onnx }
        contract: { id: onnx-genai.autoregressive-decode, version: "1.0" }
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          roles: { input_ids: token_ids, logits: logits }
      token_policy:
        implementation: { kind: binding }
        contract: { id: onnx-genai.token-policy, version: "1.0" }
        ports:
          inputs:
            logits: { dtype: float16, shape: [batch, sequence, vocab], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            token: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
            active: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            done: { dtype: bool, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
            accepted_len: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }
    state:
      sequence:     { contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: request.input_ids, recurrence: { kind: bounded, axis: 1, max: package.sequence_capacity } }
      active:       { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.active,       recurrence: { kind: invariant } }
      done:         { contract: { dtype: bool,  shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.done,         recurrence: { kind: invariant } }
      accepted_len: { contract: { dtype: int64, shape: [batch], batch_layout: { kind: request_aligned, axis: 0 } }, scope: invocation, initializer: package.accepted_len, recurrence: { kind: invariant } }
    serving:
      active: active
      done: done
      accepted_len: accepted_len
      state_service:
        groups:
          full_kv:
            binding:
              kind: full_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              quantization: { dtype: float8_e4m3fn, group_size: 64, symmetric: true }
              port_templates:
                decoder:
                  - input: "past_key_values.{layer}.key"
                    output: "present.{layer}.key"
                    role: key
                    contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                    recurrence: { kind: invariant }
                    layers: { kind: explicit, indices: [3, 7, 11, 15] }
                  - input: "past_key_values.{layer}.value"
                    output: "present.{layer}.value"
                    role: value
                    contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                    recurrence: { kind: invariant }
                    layers: { kind: explicit, indices: [3, 7, 11, 15] }
          sliding_kv:
            retention: { window_size: 4096, sink_tokens: 4 }
            binding:
              kind: sliding_attention
              sequence_axis: 2
              layout: bnsh
              aliasing: permitted
              port_templates:
                decoder:
                  - input: "past_key_values.{layer}.key"
                    output: "present.{layer}.key"
                    role: key
                    contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                    recurrence: { kind: invariant }
                    layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] }
                  - input: "past_key_values.{layer}.value"
                    output: "present.{layer}.value"
                    role: value
                    contract: { dtype: float16, shape: [batch, 8, sequence, 128], batch_layout: { kind: request_aligned, axis: 0 } }
                    recurrence: { kind: invariant }
                    layers: { kind: explicit, indices: [0, 1, 2, 4, 5, 6] }
    steps:
      - kind: loop
        continue_when: active
        max_iterations: request.max_iterations
        termination: generation_eos
        carried:
          - { cell: sequence, next: step.token }
          - { cell: active, next: body.active }
          - { cell: done, next: body.done }
          - { cell: accepted_len, next: body.accepted_len }
        carried_groups: [full_kv, sliding_kv]
        steps:
          - kind: invoke
            component: decoder
            inputs: { input_ids: sequence }
            outputs: { logits: step.logits }
            state_groups: [full_kv, sliding_kv]
          - kind: invoke
            component: token_policy
            inputs: { logits: step.logits }
            outputs: { token: step.token, active: body.active, done: body.done, accepted_len: body.accepted_len }
          - kind: emit
            value: step.token
            when: active
            output: tokens
            mode: append
```

---

## 3. Edge Serving, NPU Static Specialization, & Keyed Weight Containers

**Prefer one symbolic ONNX graph for all EPs.** Portable packages should keep
symbolic dimensions (`batch`, `sequence`, `past_seq`) and `state_service` KV
contracts so dynamic EPs (CPU, CUDA, Metal) get continuous batching and paged
KV while static-only EPs (Qualcomm QNN, Intel NPU, Apple ANE) specialize the
same symbolic graph into fixed shape buckets and static KV buffers at EP compile
time (see [`EP_PLUGIN_ABI.md`](../architecture/EP_PLUGIN_ABI.md#2-shape-specialization--one-model-for-all-eps-rule)).

When shipping an explicitly pre-specialized static-shape or edge package:

- Declare fixed-capacity KV buffers via `update: { kind: indexed_scatter, write_indices: ..., capacity: ..., write_indices_ports: ... }` (see `examples/inference_metadata/catalogue/18-static-cache-indexed-scatter.yaml`) and `PortRole::ValidTokens` / `padding.valid_lengths` for bucketed sequence inputs.
- Declare static footprint bounds in `hardware_requirements`:
  - `weight_memory_mb`: static parameter footprint in MiB.
  - `max_activation_memory_mb`: static peak scratch/activation bound in MiB.
  - `static_shapes_only: true`: optional distribution hint when every graph is already exported with fixed extents or fixed-capacity buffers.
- Bind external GGUF or SafeTensors weight containers directly via top-level `graph_weights`:
  ```yaml
  graph_weights:
    decoder.onnx:
      - path: weights/model.gguf
        format: gguf
  ```
- For compressed-attention architectures (MLA / CSA), use `kind: compressed_attention` with open integer `ratio` and explicit `indexed: true | false`:
  ```yaml
  kind: compressed_attention
  compression:
    ratio: 4
    record_format: fp8_e4m3_block64
    indexed: true
  ```

---

## 4. Multimodal, Audio, Video, Diffusion, & World Models

All modalities share the same workflow IR:

- **Vision / VLM / Video**: Declare typed `preprocessing.image` / `preprocessing.video` programs and bind inputs with `role: { kind: runtime, version: "1.0", role: media }` or `video_media`, `num_frames`, `fps`. Use `batch_layout: { kind: token_packed, axis: 0, levels: [...] }` for ragged patch/frame sequences without padding waste, and `value_range: zero_to_one | negative_one_to_one | zero_to_255` on image/video outputs.
- **Audio / Speech / Realtime**: Declare `preprocessing.audio` and `outputs.<name>.media` (`container: wav | raw`, `encoding: pcm_s16_le | pcm_f32_le`, `sample_rate_hz`, `channels`, `delivery: buffered | streaming`). For duplex/realtime models, attach a `profiles.<name>.realtime` contract.
- **Diffusion / Flow Matching**: Use `batch_layout: { kind: request_expanded, axis: 0, factor: 2 }` for classifier-free guidance (CFG) and a `kind: loop` over the denoiser component with `iteration` induction values.
- **Action / World Models**: Use `RuntimeInputRole` (`action_input`, `action_domain_id`, `action_chunk_size`, `condition_frame_indices`) and `WorkflowOutputRole::Action` / `Video`.

For overlapping audio windows, have an authored component select the samples
owned by each window, including the final partial window, before `emit` with
`mode: append`. Append concatenates the declared samples; it does not infer a
hop size or remove overlap.

The [workflow catalogue](../../examples/inference_metadata/catalogue/README.md)
includes both a [streaming audio design](../../examples/inference_metadata/catalogue/26-ace-music-v1-flash.yaml)
and an [exported caption-to-audio workflow](../../examples/inference_metadata/catalogue/27-ace-music-v1-flash-caption-to-audio.yaml)
with graph-owned sampling and buffered WAV delivery.
They illustrate declarations; execution evidence is tracked
[separately](../../examples/inference_metadata/evidence/README.md).

---

### Sharing graphs and weights between execution modes

A package can expose several entry points over a single set of ONNX files.
Select a variant at load time with `EngineConfig::package_variant`. A manifest
can point each variant at the same directory and give it a different
`executor_info.nxrt.inference_metadata`. The first matching variant is the
default. Keep the default first when serializing the manifest.

The [ACE-Music exporter](../../scripts/ace_music_generation.py) writes these
variants into one directory with one tokenizer and one copy of each graph and
external weight file.

| Variant | Input | Output | Graphs loaded |
| --- | --- | --- | --- |
| `generate` (default) | Caption and frame count | Token IDs and stereo PCM for WAV encoding | LM, sampler and renderer |
| `codes` | Caption and frame count | Token IDs and a zero-based int64 `music_codes` row of shape `[1, frames]` | LM, sampler and row packing |
| `continue_codes` | Caption, planned frame count, session ID and turn budget | Committed `music_codes` of shape `[1, generated]` | LM, sampler and cursor helpers |
| `render` | Caption and `music_codes` | Stereo PCM for WAV encoding | Row unpacking and renderer |
| `stream` | Caption and frame count | Token IDs and raw float PCM chunks | Same learned graphs with shorter overlapping windows |

Music codes are generated inside the workflow. The condition graph supplies
the seeded random draws and initial noise for the requested length. The
sampling graph consumes LM logits and recent codes at each step. Its output
feeds the next LM invocation. The seed and the solver schedule are export
settings. Durations vary per request within the exported position budget.

### Reusing deterministic component results

The exporter declares eligible components for each program. For example,
the ACE Music converter declares LM prefill by default. With
`--cache-encoders`, generation and streaming also reuse the encoded prompt
and lyrics. The render programs receive only the encoder policy. Measure
both single-request latency and concurrent throughput before enabling it.
Skipping CPU work can increase overlap and contention on a shared device.

```yaml
manifest:
  prefill_cache_components: [lm_prelude, lm_recurrent_block, lm_coda]
  exact_cache_components: [prompt_encoder, lyrics_encoder]
```

Listing a component asserts that its outputs depend only on immutable weights
and its explicit input tensors. Omit sampling, random operators and components
that read external or mutable state. Choose one policy per component.

- `prefill_cache_components` requires at least one empty input, such as
  the initial KV history. Subsequent decoding skips cache lookup.
- `exact_cache_components` checks every invocation, including nonempty
  inputs. Use it for expensive deterministic encoders with recurring inputs.
  Avoid it for high-frequency calls with changing state.

Both policies match every named input by dtype, shape and bytes, including
any recurrent state. Changing the caption or encoded duration invalidates
only the affected matches. For example, an unchanged lyric input can still
hit across captions. Sampling and audio generation still run.

The Native Host interpreter shares detached snapshots within one
loaded model across its resident programs and invocation workers. The cache
requires a declaration on the root workflow. Each resident program also
declares its own eligible components. The root must be effect-free and
invocation-local without adapters, speculative execution or persistent
kernel state. Private workspaces and components with
in-place KV bindings bypass it. The engine retains at most 32 entries under
`EngineConfig::pipeline_cache_bytes` (512 MiB by default). Set it to zero
to disable reuse, including when requests must be isolated. A cache miss or
insufficient cache space leaves the ordinary execution path available.

A ready result can be read concurrently by multiple workers. When the Host
memory budget denies a new snapshot, the cache releases only entries the new
snapshot would replace and retries once if any were removed. A failed retry
leaves the computed request result available without caching it.

On concurrent misses with the same input fingerprint, a worker waits up to
three seconds per component for publication. It verifies all inputs against the
snapshot before reuse. If the producer fails, the next worker can compute
and publish its own result. A worker that times out can execute independently
without replacing the pending result.

### Branching a score

To branch a score, load the standalone `continue_codes` variant. Set
`total_frames` once for the whole song and supply the same value and
caption on each turn. The prompt includes the duration. Each turn advances
by up to `max_new_tokens` frames and returns the entire committed prefix.
Stop when the row reaches the planned length.

```rust
let turn = |session: &str, budget: usize, offset: i64| -> anyhow::Result<_> {
    let mut req = GenerateRequest::new(GeneratePrompt::Text("Warm piano trio".into()));
    req.options.max_new_tokens = budget;
    Ok(PipelineGenerateRequest::new(req)
        .with_session_id(session)
        .with_input("total_frames", Value::from_slice_i64(&[32], &[1])?)
        .with_input("draw_offset", Value::from_slice_i64(&[offset], &[1])?))
};
engine.run_generation_outputs(turn("take", 12, 0)?)?;
let prefix = engine.checkpoint_workflow_session("take")?;
let original = engine.run_generation_outputs(turn("take", 20, 0)?)?;
engine.restore_workflow_session_checkpoint("alternate", &prefix)?;
let alternate = engine.run_generation_outputs(turn("alternate", 20, 7)?)?;
```

The optional `draw_offset` rotates the exported random draws for this turn.
It defaults to zero. Reuse the offset on later turns to keep that rotation.
Checkpoints include the next token, cursor, score and hybrid LM state.
Restore on the same worker. To branch a take under a new name, authorize
`recovery.branch_access: allowed` on every participating group and its
dependencies. The `continue_codes` publisher opts in by default and preserves
explicit restrictions. The caller owns checkpoint lifetime and lookup.
This workflow caches music codes and LM state only. Render a completed row
separately to obtain audio.

For other workflows, list fixed input keys in `manifest.session_input_cells`.
Each entry names a semantic session cell with a workflow input as its
initializer and the same input as its next value in one top-level loop.
The engine compares dtype, shape and bytes before resuming. Use small,
host-readable keys. Keep mutable controls outside this set.

For a single render, keep all stages in one workflow. For repeated renders,
move the `music_codes` tensor from `PipelineOutputs::into_tensors()` into
`PipelineGenerateRequest::with_input` on the `render` variant. The row
shape determines the duration. Use the original caption and matching package
to reproduce the original conditioning. Releasing the code generator first
can reduce peak memory. A named additional workflow is useful when the same
live engine should own both entry points.

Disk sharing does not guarantee that independent engines share compiled
programs, packed weights or device buffers. Within one engine, reuse a single
component declaration across steps and named workflows. When graph topology
must change, reference the same external tensor byte ranges from both ONNX
files using `external_data` location, offset and length. Share only identical
dtype, layout and contents. Keep references inside the package. Separate
per-request KV, recurrent state, noise, cursor and output buffers.

For Native Host plugins with a host-accessible shared allocator, declare
output dimensions using the same symbols as the inputs when their extents
are guaranteed equal. For example, an input and its replacement state may
both use `[batch, heads, width]`. The runtime can then lend a fresh shared
output allocation to the plugin and retain its owner with the result.
A failed call discards the new allocation. An earlier result can remain
live across calls. Use a distinct symbol for a growing sequence or any
other data-dependent extent. The session sizes those outputs at runtime.

The root manifest can list `resident_programs` by name. Each such program
borrows the worker's original Native component sessions during its turn.
The named `streaming_program` also borrows those sessions and must accept the
same inputs as the root. Use this only with invocation-local state and no
external effects. The worker serializes these entry points. Applications
opening separate engines or worker processes still get independent sessions.

The exporter includes `codes`, `render` and `render_audio` as resident
programs. Use `Engine::run_named_generation_outputs` with text captions.
The standalone variants still support loading just the components needed
for one task. The following example keeps the music codes in caller-owned
memory and renders them twice on the same worker.

```rust
use nxrt_engine::{Engine, GeneratePrompt, GenerateRequest, PipelineGenerateRequest};
use nxrt_model_io::Value;

fn replay(engine: &mut Engine, caption: &str, frames: usize) -> anyhow::Result<()> {
    let request = || {
        let mut req = GenerateRequest::new(GeneratePrompt::Text(caption.into()));
        req.options.max_new_tokens = frames;
        PipelineGenerateRequest::new(req)
    };
    let codes = engine.run_named_generation_outputs("codes", request())?
        .into_tensors().remove("music_codes").expect("exported code row");
    let shared = Value::into_alias_with_shape(codes, &[1, frames as i64])?;
    for _ in 0..2 {
        let row = shared.try_alias_clone().expect("shared storage")?;
        let audio = engine.run_named_generation_outputs(
            "render", request().with_input("music_codes", row),
        )?;
        // Consume audio["audio"] before the next render.
        assert_eq!(audio["audio"].shape()[2], frames as i64 * 1920);
    }
    Ok(())
}
```

This reuses the complete score. It skips the LM and reruns the renderer.
The row does not include recurrent state for continuing the LM. Preserve
the caption, package revision, duration and generation settings with the
row when reproducing a previous request. Use `run_named_pipeline_outputs`
for raw tensor inputs such as the conditioning tensors of `render_audio`.

#### Streaming and batching

Use `Engine::stream_pcm` to receive incremental output. The default package
selects `stream_audio` for PCM streaming and keeps buffered WAV generation on
the root. Each graph chunk reserves transport capacity before commit. A later
failure can end the body early. Streaming PCM cannot use the offline WAV
encoder's whole-song peak measurement. Shortening the denoiser context can
change the music even with identical codes, seed and solver schedule.

Use one model ID with `nxrt-server --models-config` for both delivery modes.

```json
{"models":[{"id":"ace","path":"/models/ACE-Music.nxpackage","package_variant":"generate"}]}
```

```sh
curl --fail http://127.0.0.1:8080/v1/audio/speech --json '{"model":"ace","input":"Warm piano trio","max_output_units":225,"response_format":"wav"}' -o song.wav
curl --fail --no-buffer http://127.0.0.1:8080/v1/audio/speech --json '{"model":"ace","input":"Warm piano trio","max_output_units":225,"response_format":"pcm","stream":true}' -o song.pcm
```

Here 225 units produce nine seconds. The OpenAI speech endpoint sends
interleaved signed little-endian PCM16 at 48 kHz in stereo for this export.
Read sample counts from the byte stream. HTTP chunk boundaries may change in
transit.

For a streaming waveform with peaks outside the PCM16 range, use
`--stream-prevent-clipping` during metadata export. This sets
`media.prevent_clipping: true` on both streaming programs. The setting
affects conversion to signed PCM16 only. The raw float samples stay intact.

Buffered WAV delivery uses one gain computed from the complete waveform.
Streaming delivery cannot see future peaks. It uses the largest absolute
sample across channels at each sample frame. Up to 0.875 full scale the
samples pass through unchanged. Above that point a smooth curve maps the
peak toward full scale, applying the same gain to every channel. For
example, a peak of 1.0 becomes 0.9375. This changes loud transients but
requires no lookahead or extra buffering. Splitting a waveform at different
frame boundaries gives identical PCM16 bytes. Leave the option off to keep
the usual hard clamp.

To check time to first audio and continuous playback, run the
[streaming PCM benchmark](../../scripts/bench_streaming_pcm.py) from the
repository root. It reads the request body from standard input. The nine
second example above should return 432000 sample frames per channel.

```sh
python3 scripts/bench_streaming_pcm.py http://127.0.0.1:8080/v1/audio/speech --expected-frames 432000 <<'JSON'
{"model":"ace","input":"Warm piano trio","max_output_units":225,"response_format":"pcm","stream":true}
JSON
```

For a three-minute test of this export, use 4500 units and 8640000 expected
frames. For other packages, obtain the duration contract from their metadata.
If duration varies, omit the frame count or pass `--reference song.pcm` to
compare a deterministic stream byte for byte against an existing raw file.
Without either check a stream ending cleanly on a frame boundary can still
be shorter than intended.

The JSON report times the request through the end of the HTTP body, including
connection setup and any reference reads. `real_time_factor` divides that time
by audio duration. A value below one alone does not guarantee uninterrupted
playback. `first_frame_s` measures the first complete sample across all
channels. `playback_stall_s` estimates cumulative starvation if playback
begins immediately at that frame. It accounts for buffered audio between
reads and excludes sound device latency. `max_frame_gap_s` is the longest
gap between client reads delivering complete frames, which can reflect
transport buffering as well as generation time.

To measure contention, send a second request over an independent connection
to the same endpoint. For example, save the following as `peer.json`.

```json
{"model":"ace","input":"Warm piano trio","max_output_units":250,"response_format":"wav","stream":false}
```

```sh
python3 scripts/bench_streaming_pcm.py http://127.0.0.1:8080/v1/audio/speech --expected-frames 480000 --wav-request peer.json --pcm-offset-ms 60 <<'JSON'
{"model":"ace","input":"Warm piano trio","max_output_units":250,"response_format":"pcm","stream":true}
JSON
```

Use `60` to start PCM about 60 ms after WAV, `-60` to start PCM first, or
omit the offset for simultaneous submission. Warm up each format separately
before comparing orders. Check the measured client start difference
`pcm_offset_s` and both `pcm` and `wav` reports. `pair_completion_s` runs from
the earlier request start to the later body completion. For deterministic
tests pass `--reference` and `--wav-reference` with separate serial outputs,
including the WAV header for the latter.

The workflow manifest's `window_edges` describes the final sequence of
counted loops. The source loop commits one row per iteration into a tensor
with the requested total extent along axis zero. Each edge names a carried
`cell` of its producer, plus immutable setup `inputs` for its consumer.
Consumer iteration zero reads through the exclusive end `min(total, first)`.
Each later iteration advances by `stride` rows up to the total. An optional
`startup: {advances: 3, stride: 96}` uses 96 rows for the first three
advances after iteration zero. Both startup fields must be positive.
The graph producing loop counts and slices must use the same schedule. The consumer promises to leave all but
`hold_back` rows of that prefix unchanged in its output, releasing the
entire tail at the last iteration. Consumers must respect their declared
read ranges. Use disjoint graph components and a single unconditional
terminal append. One bounded channel per edge transfers stable deltas.
The Native worker publishes in order and returns every session to its owner.

Streaming starts with a shorter window by default. Subtract the smaller
of the decoder overlap and half the regular hop (rounded down) from the
streaming chunk size. This leaves at least half a hop of fresh context.
The default 128-frame decoder with 32 frames of overlap starts with 96
frames. Denoising waits for 112 codes, holds back 16 rows and releases
96 rows. The decoder publishes 80 frames (3.2 s) after trimming. Later
windows advance by 96 frames and the final window releases the entire tail.

Use `--stream-first-frames 128` with the default decoder to wait for a
full first window (144 codes and 4.48 s of initial audio). Set
`--stream-chunk-frames` to change the sustained schedule. For example,
a 112-frame chunk starts at 80 frames and advances by 80 frames. An
explicit first window must exceed the overlap and fit the chunk, which
cannot exceed the decoder capacity.

Use `--stream-denoise-hops 2` to let each subsequent DiT pass feed two
codec hops. The default is one. With the 128-frame decoder above, the first
pass still takes 112 codes. Later passes advance by 192 codes and keep 32
frames of left context and 16 frames for revision. The decoder still
advances by 96 frames. For 4,500 codes this gives 24 DiT windows and 47
codec windows. The exporter limits each DiT window to 768 frames. Larger
hops reduce repeated overlap work but can increase playback stalls while
waiting for the LM to produce the next group of codes.

To build playback buffer before grouping, combine `--stream-first-frames 80`,
`--stream-denoise-hops 2` and `--stream-startup-hops 3`. For a 128-frame
decoder with 32 frames of overlap, DiT reads through codes 96, 192, 288,
384, 576, 768 and so on, capped at the song length. The codec publishes
64 frames first and advances by 96 frames throughout. Startup defaults to
zero. By default, startup hops only delay grouped denoising.

To keep both the codec and DiT on their smaller initial shapes while building
the playback buffer, add these converter options to the same export.

```sh
--stream-first-frames 64 --stream-startup-hops 5 --stream-reuse-first-window --stream-denoise-hops 2
```

With 32 frames of overlap the first DiT window uses 80 codes and the first
codec window uses 64 frames. This releases 48 frames (1.92 seconds of PCM).
Both stages then advance by 32 frames five times, reusing those shapes.
DiT next advances by 192 codes and the codec by 96 frames per call. The last
window is trimmed to the requested length. Window reuse requires a first
window smaller than the regular chunk and at least one startup hop. It also
works with one denoising hop. The package fixes the transition in advance
and does not measure client playback.

Buffered generation keeps its own schedule. To reuse the learned graphs, pass `--only metadata` to the
[converter](../../scripts/convert_ace_music_v1_flash_mobius_opset29.py)
with your original generation settings. Changing the denoising context
can change the music at a fixed seed. Compare cold and warm playback
stalls as well as first audio when tuning the window.

Shorter hops can bring the next chunk forward but require more solver
and decoder calls on long songs. Check playback stalls over several
windows under the expected concurrency. A change in window size can
change the audio. Use a separate serial PCM reference for each schedule.

#### Referencing SafeTensors weights

Use [safetensor_export.py](../../scripts/safetensor_export.py) for checkpoint
exports. The ACE converter stages one unchanged file per source under the
package root. On supported macOS volumes, `clonefile` shares the file blocks
until either copy changes. Across volumes or on unsupported filesystems the
exporter copies the original file once. Move the whole package together.
The package remains usable after the source cache is removed.

ONNX external data entries store the relative filename, absolute byte offset
inside the file and byte length. The offset includes the eight-byte size field
and the JSON header. Contiguous slices such as a tied output projection can
reference a subrange. Emit every dense Linear projection as
[Gemm-29](../../scripts/onnx_projections.py). Use `transB=1` for stored weights
`[N, K]` and the default `transB=0` for `[K, N]`. Both preserve leading axes
from `[..., K]` to `[..., N]`. Keep dynamic attention products as `MatMul`.
Keep explicit permutations for other layouts such as convolution kernels. Keep
generated constants that have no checkpoint backing inside the graph.
Use a fresh output directory when replacing an older export to avoid keeping
unreferenced `.onnx.data` files.

#### Export precision

Keep each checkpoint weight in its original dtype across slicing, packing and
transposition. Reject unsupported source types. The ACE exporter requires
`--allow-fp32 "ACE state and PCM contracts"` because its workflow uses FP32
activations, recurrent state and audio. This opt-in also permits existing FP32
weights. It never authorizes changing a weight's precision. The reason is
recorded in ONNX metadata as `nxrt.export.fp32_reason`.

New Python checkpoint exporters should use
[`export_precision`](../../scripts/export_precision.py). Register the CLI option
with `add_precision_argument`, enter `export_scope(args.allow_fp32)`, record
the checkpoint dtype with `record_source`, then use `save_model` or
`save_package`. Check all components before publishing a package. Keep
activation casts separate from checkpoint storage. Run
`python -m unittest discover -s scripts -p 'test_*export_precision.py'`
in the exporter environment.

#### Keeping repeated graph calls together

A Native workflow can ask workers sharing one loaded model to finish a
compute loop before another worker starts a loop with the same
`iteration.locality_group`. Use a nonblank name on the innermost loop.
Its body must contain only effect-free graph calls. For example, a solver
with a rank-one iteration counter can declare

```yaml
iteration:
  value: flow.index
  contract: {dtype: int64, shape: [1]}
  locality_group: denoise
```

The interpreter acquires the group after setup and releases it when the
loop exits, including on error. Loops limited to one iteration skip the
wait. Different names and independent model loads do not compete for
the same group. Waiting workers poll cancellation and can proceed
independently after three seconds per acquisition.

A stage producing its first window has priority within its group. Between
iterations, a regular loop can release its turn once for a waiting first
window, then wait up to another three seconds to resume. A first window
or resumed loop keeps its turn until it exits. This applies to window
stages regardless of transport. The hint cannot enforce synchronization
or protect mutable state. Do not rely on it for correctness.

The ACE Music export option `--group-denoising` applies this hint to each
window's solver across the buffered, streaming and render programs. It
can reduce recompilation when workers repeatedly switch between input
shapes that cannot stay compiled together. It leaves code generation
and audio decoding outside the group. Measure both submission orders.
Giving a late stream an earlier first window can delay buffered output
and add graph switches. Measure first audio and total time together.

#### Batching

For throughput, queue independent requests by stage and compatible shape.
The current export is single-row. Concurrent workers can reuse stored codes,
but true tensor batching requires batch-aware graphs and explicit per-row
lengths, masks, state ownership and output trimming. A manifest label alone
cannot make a single-row graph accept a batch. If the tensor layouts stay
identical, a batch-capable graph can reference the same weight shards.

---

## 5. Speculative Decoding

Top-level `speculative:` declares the exact proposer/verifier ABI without
model-family heuristics. Supported `proposal_execution` shapes:

| `proposal_execution.kind` | Technique |
| --- | --- |
| `block` | Independent draft model or self-speculative parallel block |
| `chained` | Autoregressive drafter / EAGLE-3 (with `recurrent` or `folded_carry_output` + `token_embedding`) |
| `recurrent_head` | Multi-Token Prediction heads (`bsh` / `bshc`, `weights`, `ProposalLocal` / `AcceptedPrefix` state) |
| `masked_block` | Parallel masked proposals such as DFlash. Native executes version `"1"` and rejects version `"2"` at admission. |
| `candidate_tree` | Branching tree speculation (Medusa / EAGLE-2 / Sequoia via parent pointers or ancestor mask) |

Always list every state cell that must roll back together in `rollback_state`
and link coupled hybrid groups (e.g., attention KV + SSM + causal conv) via
`recovery.coordinate_with`. Only set `recovery.branch_access: allowed` when an independent child session is authorized.

### Choosing a proposal shape

Each example below is the complete top-level `speculative` section from
a linked metadata file. Keep the matching workflow, component ports,
initializers and state cells in the same package. The model names in
the headings help authors choose a shape. Only the declared structure
determines how a reader interprets it.

#### MTP

The target decoder emits `hidden_states.0`. The runtime feeds that value
to the head's `hidden_states` port and looks up the current token's embedding
for `inputs_embeds`. The head returns `mtp_hidden`. The declared decoder
LM head projects it to token scores. Here the hidden width is 16 and the
head's private state expires after each proposal. The two decoder KV cells
must still roll back together on rejection.

[Full MTP metadata](../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml)

```yaml
speculative:
  identity: onnx-genai.speculative
  version: '1'
  proposer: mtp
  target: decoder
  proposal_execution:
    kind: recurrent_head
    target_hidden: {component: decoder, output: hidden_states.0}
    target_hidden_input: hidden_states
    token_embedding_input: inputs_embeds
    hidden_output: mtp_hidden
    hidden_layout: bsh
    hidden_size: 16
    hc_mult: 1
    weights:
      embedding: {component: decoder, initializer: transformer.wte.weight}
      lm_head: {component: decoder, initializer: lm_head.weight_t}
    state: {kind: proposal_local}
  target_port_bindings: {tokens: input_ids, scores: logits}
  shared_state: []
  shared_weights:
  - {component: decoder, initializer: transformer.wte.weight}
  - {component: decoder, initializer: lm_head.weight_t}
  vocabulary: {kind: identical}
  max_proposal_width: 8
  distribution_preserving: false
  verification:
    target_output: {component: decoder, output: logits}
    accepted_path: {kind: runtime, binding: accepted_prefix}
  rollback_state: [decoder_kv.0000, decoder_kv.0001]
```

#### EAGLE-3

Use `chained` when one draft invocation produces one distribution.
In this Qwen3 example the proposer consumes the token embedding on
`inputs_embeds` and the prepared target features on `fused_hidden`.
The two recurrence bindings feed `next_hidden` and `present_key_values`
back into the next draft step. A draft token index maps to a target token
through `draft_to_target.i64`. Rejection restores both recurrent cells
and the target cache.

The binding `target_hidden_context` names the receiving port. It does
not select or concatenate target layers. For a three-tap EAGLE-3 export,
Mobius must resolve the three target outputs in the order expected by
the head and supply the fused features. Declare separate recurrence
entries if the export exposes separate K and V ports. This example shows
the metadata contract with a combined cache port, not a runnable GGUF sidecar.

[Full EAGLE-3 metadata](../../examples/inference_metadata/catalogue/22-qwen3-chained-speculative-decoding.yaml)

```yaml
speculative:
  identity: onnx-genai.speculative
  version: '1'
  proposer: proposer
  target: verifier
  proposal_execution:
    kind: chained
    token_embedding_input: inputs_embeds
    logits_output: draft_logits
    recurrent:
    - {state: draft_cache, input: past_key_values, output: present_key_values}
    - {state: recycled_hidden, input: recycled_hidden, output: next_hidden}
  port_bindings:
    target_hidden_context: fused_hidden
  shared_weights: [{component: verifier, initializer: target_embedding.f32}]
  vocabulary: {kind: mapped, artifact: draft_to_target.i64}
  max_proposal_width: 6
  distribution_preserving: true
  verification:
    target_output: {component: verifier, output: logits}
    accepted_path: {kind: runtime, binding: accepted_prefix}
  rollback_state: [target_cache, draft_cache, recycled_hidden]
```

#### DFlash

A single draft invocation predicts all masked positions in parallel.
Concatenate the five target taps in the listed order along axis 2. Position
0 holds the anchor and positions 1 through 7 hold the candidate block.
The target verifies candidates with `logits`. After partial acceptance,
select the matching recurrent snapshot along axis 1 and keep only the
accepted history in each sequence cell. The draft history belongs to
the proposer and still participates in rollback.

[Full DFlash metadata](../../crates/nxrt-engine/tests/fixtures/dflash-session-version/inference_metadata.yaml)

```yaml
speculative:
  identity: onnx-genai.speculative
  version: "1"
  proposer: proposer_component
  target: target_component
  proposal_execution:
    kind: masked_block
    version: "1"
    conditioning:
      sources:
        - { component: target_component, output: tap_5 }
        - { component: target_component, output: tap_19 }
        - { component: target_component, output: tap_33 }
        - { component: target_component, output: tap_47 }
        - { component: target_component, output: tap_61 }
      proposer_input: target_features
      combination: { kind: concatenate, axis: 2 }
    block:
      noise_embeddings_input: noise_embeddings
      masked_positions_input: masked_positions
      position_ids_input: position_ids
      attention_mask_input: attention_mask
      anchor_position: 0
      first_candidate_position: 1
      mask_token_id: 0
    outputs:
      candidate_tokens: candidate_tokens
      verifier_logits: { component: target_component, output: logits }
    shared_weights:
      input_embedding: { component: target_component, table: token_embedding }
      output_projection:
        component: target_component
        initializer: lm_head
        proposer_input: output_projection
        layout: hidden_vocabulary
    accepted_prefix_state:
      recurrent: { kind: prefix_snapshots, source: { component: target_component, output: recurrent_prefixes }, axis: 1 }
      token_history: { kind: sequence, source: { component: target_component, output: token_history_out } }
      draft_history: { kind: sequence, source: { component: proposer_component, output: draft_history_out } }
    draft_private_state: [draft_history]
    structure: { kind: base }
  shared_weights:
    - { component: target_component, initializer: token_embedding }
    - { component: target_component, initializer: lm_head }
  vocabulary: { kind: identical }
  max_proposal_width: 7
  distribution_preserving: true
  verification:
    target_output: { component: target_component, output: logits }
    accepted_path: { kind: runtime, binding: accepted_prefix }
  rollback_state: [recurrent, token_history, draft_history]
```

### Supporting Continuous Batching & Speculative Decoding ON/OFF in One Package

One ONNX artifact and one `inference_metadata.yaml` can run with both features
enabled or disabled at runtime (including per request):

- **Continuous batching (ON / OFF)**: Declare symbolic `batch` dimensions with
  `batch_layout: { kind: request_aligned, axis: 0 }` and a `serving` block
  (`active`, `done`, `accepted_len`, `state_service.groups`). Never encode
  batching enablement in metadata — the runtime switches the same loop between
  `IterationPolicy::SingleToken` (off) and `IterationPolicy::ContinuousBatch`
  (on).
- **Speculative decoding (ON / OFF)**: Keep `pipeline.workflow` as the ordinary
  target autoregressive decoder loop, name coordination dependencies in
  `recovery.coordinate_with` on its `state_service` groups, register the
  proposer under `components`, and declare compatibility under top-level
  `speculative:`. Because `speculative:` declares compatibility and rollback
  bounds rather than mandatory enablement, the runtime runs plain decoding
  (`SpeculativeMode::None` / `IterationPolicy::SingleToken`) when off and
  speculative verification (`IterationPolicy::SpeculativeBlock`) when on.
- **Avoid hardwiring `proposer -> verifier` into root `steps`** if you want
  speculation toggleable off; keep the root workflow as the standard target loop
  (or expose the standalone target loop under `pipeline.additional_workflows`).

---

## 6. Generating Metadata Programmatically (Rust Builder API)

Exporters and model-packaging tools should use `nxrt_metadata::builder`
instead of assembling untyped YAML/JSON maps by hand. Every document emitted by
`MetadataBuilder` is self-contained, expands templates, and passes
`validate_metadata` before serialization:

```rust
use std::num::NonZeroUsize;
use nxrt_metadata::{
    HardwareRequirements, LayerIndices, MetadataBuilder, ShapeRecurrence,
    StateAliasing, TensorStateGroupBuilder, StateQuantizationContract,
    StateQuantizationDType, TensorContract, WorkflowBuilder, dim_fixed, dim_sym,
};

let kv_contract = TensorContract::new(
    "float16",
    [dim_sym("batch"), dim_fixed(8), dim_sym("sequence"), dim_fixed(128)],
)
.request_aligned(0);

let full_kv = TensorStateGroupBuilder::full_attention("bnsh")
    .aliasing(StateAliasing::Permitted)
    .quantization(StateQuantizationContract {
        dtype: StateQuantizationDType::Float8E4m3fn,
        group_size: NonZeroUsize::new(64),
        symmetric: true,
    })
    .kv_pair_templates(
        "decoder",
        LayerIndices::Range { start: 0, count: 32 },
        "past_key_values.{layer}.key",
        "present.{layer}.key",
        "past_key_values.{layer}.value",
        "present.{layer}.value",
        kv_contract,
        ShapeRecurrence::Invariant,
    )
    .build();

let workflow = WorkflowBuilder::autoregressive_decoder(
    "decoder.onnx",
    "float16",
    [("full_kv".into(), full_kv)],
)
.build()?;

let yaml = MetadataBuilder::new()
    .hardware_requirements(HardwareRequirements {
        weight_memory_mb: Some(1800.0),
        max_activation_memory_mb: Some(192.0),
        static_shapes_only: Some(false),
        ..Default::default()
    })
    .workflow(workflow)
    .to_yaml()?;
```

---

## 7. Forward Evolution & Custom Extensions

Core `v2` rejects unknown fields so typos fail immediately. Extend it through
declared extension points instead of adding arbitrary core fields. A `v2` reader
that knows the extension mechanism can handle a new extension ID or version
according to its admission rule. An older implementation that predates the
mechanism may reject the `extensions` field or a typed `extension` variant
itself, even when the map entry says `ignorable`.

**Choose the extension point by what the declaration describes:**

| Declaration | Use it for |
| --- | --- |
| Top-level `extensions` | Package-wide settings or a contract that spans components. |
| `extensions` on a workflow component | Settings for that component alone, such as a placement hint. Available in both the root and additional workflows; it is not inherited from the package map. |
| `profiles.<name>` | A versioned task or modality profile selected by name, with its own `kind`, `version`, and `requirement`. Use a profile for task semantics, not an accelerator hint or a new algorithm variant. |
| `StateGroupContract.extension` | A required runtime service for one state group. Supply `identity`, `version` and optional `config`. The extension must pass admission and all built-in state constraints still apply. |
| `SpeculativeProposalExecution::Extension` | A required proposal executor. Supply `kind: extension`, `identity`, `version` and optional `config`. |

Map entries use a namespaced key, a quoted `version` string, an explicit
`requirement`, and an optional `config` map. Use `pkg.nxrt.<feature>` for
NXRT-owned contracts and a namespace you control (such as `com.example.<feature>`)
for third-party contracts. The same convention applies to typed extension
`identity` fields. These names identify metadata contracts, not ONNX operator
domains or standard ONNX features.

Name extensions for a reusable capability, not a model or checkpoint. Keep the
opset in each ONNX graph's imports, numerical algorithm parameters in the graph
that uses them, sequencing and state in workflow steps, and sample rate and
channel count on the emitted audio's `media` contract. If a timing value drives
computation, give it to the graph as a constant or a declared workflow input.
Do not duplicate these facts in an `ignorable` map or make the runtime dispatch
on model names, component names, or artifact filenames.

The requirement controls what happens when the exact contract is unavailable:

- **`ignorable`**: The portable workflow must still work without the entry.
  An extension-aware reader can skip it and use the same declared workflow
  semantics. Ignorable map entries and profiles are excluded from
  `semantic_identity`, even when a consumer recognizes them, so adding or
  skipping one does not change the hash. Do not mark anything that changes
  required behavior as ignorable.
- **`required`**: Unsupported entries fail validation; there is no silent
  fallback. Required declarations, including typed extension variants, are
  included in `semantic_identity`. Values inside a non-empty opaque `config`
  are preserved in the identity, including nested `null` values and empty
  containers.

`nxrt_metadata::validate_metadata` admits no custom pairs by default. A consumer
that implements a custom contract passes its supported pairs to
`nxrt_metadata::validate_metadata_with_extensions`. Matching is exact:
`("com.example.feature", "1")` does not admit `"1.0"` or `"2"`. This is a
**validation admission check**, not a plugin loader or execution switch. Core
validation checks the declaration and its admission, not the contents of
opaque `config`. The consuming code must validate that payload, implement the
contract, and apply it only on an execution path that supports it.

**Exporting DSpark graphs.** Pass `--only lm --drafter /path/to/drafter`
to `scripts/convert_ace_music_v1_flash_mobius_opset29.py` alongside the
snapshot, output directory and explicit FP32 state declaration. The drafter
directory must contain its config and full SafeTensors checkpoint. Ordinary
`lm_*` and `verify_*` graphs share the same target weight ranges. Verification
exposes the selected residuals and returns one logits row per input token.

Use `prefill_*` for the prompt. These stages expose the selected features
without allocating a recurrent state per prompt position. Run `draft_append`
only on committed visits. `draft_block` takes the next anchor, positions and
the resulting cache. Pass each base-logits row and the preceding global
token ID to `draft_condition`. Leave room for one target sample after the
last proposal, shortening the block near the end of a request.

Use `--draft-width 2` alongside `--drafter` to export a shorter proposal
block when acceptance is low. The width must be between one and the
checkpoint block size, inclusive. Omitting the flag uses the full block.
The smaller graph omits trailing mask queries and their sampling work.
Measure committed codes per second over the same prompts and sampler
settings when choosing a width.

With `--planning`, the `planned_dspark` variant also exposes a
`sample_planned` program. Provide two additional float32 vectors of
shape `[frames]`, `accept_draws` and `redraws`. Use independent uniform
draws in [0, 1) for acceptance and residual sampling, indexed by absolute
music position. The root workflow supplies these vectors from the export
seed. The runner generates them per request when given `--seed`.

Run `verify_*` on the anchor followed by the proposals. Give `verify_policy`
the all-row logits, global proposals without the anchor, the committed
codes (including the anchor), and the next output index. Also pass the
`proposal_ids` and `proposal_probs` from `draft_propose`. These hold local
codebook IDs and normalized probabilities for the top 100 candidates per
row, including a final row with zero probability mass for the bonus.

Both policies penalize the preceding 50 codes. Each proposal drawn from
q is accepted with probability `min(1, p / q)` under the target distribution
p. At the first rejection, sample from normalized `max(p - q, 0)`. Full
acceptance yields a bonus sample from p. Either sample becomes the next
anchor. The export seed determines separate acceptance and correction
streams indexed by absolute position. A seed can yield different sequences
in speculative and single-token generation.

`accepted_len` counts the input anchor and accepted proposals. Supply
`rejected` and the corresponding visit's `trace.*` and present KV outputs
to `commit_*` to recover its next inputs without replay. On full acceptance
the ordinary present outputs already describe the committed state. Keep
separate state for every visit to a shared block. Limit draft feature
updates to the accepted prefix.

**Buffered HTTP generation.** With the audio components already present,
use `--only lm metadata --drafter /path/to/drafter` to publish a
`dspark` variant alongside `generate` and `stream`. Set
`"package_variant": "dspark"` on the server model entry for
`/v1/audio/speech`. This variant handles one sequence per invocation and
renders after the score is complete. It keeps each visit’s state separate
and shares the underlying target weights. The default variant stays
unchanged. Acceptance depends on the overlap of the two normalized
distributions. Batched low-precision verification can change individual
samples. Measure acceptance and latency on the intended provider before
deployment.

**Example: ACE-Music V1 Flash DSpark settings.** The top-level entry below
shows a subset of the optional settings for a drafter that works with the
target model. It does not activate speculation or imply that stock `nxrt`
supports DSpark. Without a consumer, skip the entry and run the authored
non-speculative workflow.

```yaml
extensions:
  pkg.nxrt.dspark-block:
    version: "1"
    requirement: ignorable
    config:
      drafter_component: drafter
      block_size: 8
      mask_token_id: 248077
      enable_confidence_head: true
```

Separately, this encoder workflow shows a component-scoped accelerator hint
and a named task profile:

```yaml
schema_version: v2
profiles:
  future_task:
    kind: spatial_audio
    version: "1.0"
    requirement: ignorable
    config:
      ambisonic_order: 3
pipeline:
  workflow:
    inputs:
      input_ids:
        contract: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
        role: { kind: runtime, version: "1.0", role: prompt_tokens }
        source: { kind: request }
    outputs:
      embeddings:
        contract: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
        role: tensor
        stage: pre_adapter
    components:
      encoder:
        implementation: { kind: onnx, artifact: encoder.onnx }
        extensions:
          com.apple.ane-hint:
            version: "1"
            requirement: ignorable
            config:
              compute_units: cpu_and_ne
        ports:
          inputs:
            input_ids: { dtype: int64, shape: [batch, sequence], batch_layout: { kind: request_aligned, axis: 0 } }
          outputs:
            embeddings: { dtype: float32, shape: [batch, sequence, 768], batch_layout: { kind: request_aligned, axis: 0 } }
    steps:
      - kind: invoke
        component: encoder
        inputs: { input_ids: input_ids }
        outputs: { embeddings: out.embeddings }
      - kind: emit
        value: out.embeddings
        output: embeddings
        mode: replace
```
