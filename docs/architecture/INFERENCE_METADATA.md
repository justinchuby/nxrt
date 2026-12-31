# Inference metadata and workflow design

Created `2026-12-31T08:09:45-08:00` · Last updated `2026-12-31T08:37:19-08:00`

**Current wire contract · `schema_version: v2`** · [Normative details](../../specs/INFERENCE_METADATA.md) · [Authoring guide](../genai/AUTHORING_GUIDE.md) · [Generated schema](../../schema/inference_metadata.schema.json)

Give a host a text encoder, a denoiser and an image decoder. It can load
all three and still have no idea how many times to invoke the denoiser,
which estimate to carry forward, or whether to return a latent, an image
or both. These decisions change the result. They must survive a move from
a laptop to a server, even when every kernel and memory allocation changes.

Inference metadata lets the author ship those decisions with the graphs.
A compatible host can inspect a previously unseen composition, bind its
inputs and run it using components it supports. A developer can also call
a bare graph and own the loop in code. That path needs no metadata.

## What travels with the model?

```mermaid
flowchart TD
  A["Author or importer"] --> G["Component graphs and weights"]
  A --> M["Inference metadata v2"]
  M --> W["Workflow programs and shared component registry"]
  M --> B["Assets, profiles and optional contracts"]
  W --> V["Validate and resolve a selected program"]
  B --> V
  V --> I["Discover compatible interfaces"]
  V --> C["Compile control flow, state and effects"]
  G --> P["Prepare component sessions"]
  C --> P
  D["Available providers and budgets"] --> P
  I --> R["Run an admitted turn"]
  P --> R
  R --> O["Publish outputs under the turn contract"]
```

The arrows show dependencies. A host can inspect the interface before
loading weights. It can defer session preparation until a component is
needed. A resolved interface can still fail preparation.

| Question | Authority |
| --- | --- |
| What does a component compute? | The graph and its operator imports, or the registered implementation contract. `graph_weights` locates keyed containers. `model` and `quantization` supply facts and intent. |
| What can the caller supply and observe? | Workflow `inputs` and `outputs`, typed roles, sources, stages and publication families. `package`, `preprocessing`, `generation` and `profiles` describe assets, transformations, defaults and task interfaces where applicable. |
| Which calls make up a result? | `pipeline.workflow` is the root program. `pipeline.additional_workflows` holds programs selected by exact name. They share the root `components` registry and omit local component definitions. |
| What else is required? | Optional `adapters`, `speculative`, `extensions` and `hardware_requirements` declare contracts or matching constraints. Required capabilities must be understood. A declaration cannot install a driver. |
| Which device executes each call? | The host and execution providers choose legal implementations, transfers, batching, residency and replay under current limits. These choices can change between requests. |

The workflow `manifest` records facts that cannot be read off a call.
For example, `streaming_program` names an additional program for incremental
delivery. A `resident_programs` entry can borrow the root worker’s sessions
without running concurrently with the root. `exact_cache_components` and
`prefill_cache_components` declare reuse eligibility under different input
conditions. Neither reserves memory. See the [manifest fields](../../crates/nxrt-metadata/src/schema/ir.rs).

A program name selects a workflow. An application verb such as transcribe
requires a compatible driver and delivery contract. An encoder that emits
logits alone cannot promise live captions. See [SDK discovery](SDK_DESIGN.md)
and the [Rust resolver](../../crates/nxrt-engine/src/application/discovery.rs).

## Why keep explicit control flow?

Consider a speech model that produces a partial transcript, revises it and
then finishes. The same tensor could be an internal hypothesis, a replacement
for the visible transcript, or a new event. Knowing when the tensor becomes
available does not tell a client which of those things happened.

The [cyclic reactive dataflow proposal](https://github.com/justinchuby/nxrt/issues/2337)
explored expressing recurrence through feedback edges. It was closed without
adoption. For review, an author should be able to point to the exact
initial value, stopping rule and publication site. With feedback alone,
the reader would also need to reconstruct firing, termination and visibility
rules. We keep those decisions explicit and let the compiler derive internal
dependencies. There is one authored language.

| Authored `kind` | What the reader can determine |
| --- | --- |
| `sequence` | Which child steps run in order. |
| `invoke` | Which component runs, which values bind its input ports and which fresh names receive results. |
| `branch` | Which case runs for a predicate and how declared case results join at the exit. Local names stay local. |
| `loop` | Which `setup` runs once even for zero trips, what `continue_when` and `max_iterations` bound, and which `carried` values feed the next iteration. |
| `emit` | Which declared output receives an operation, with optional guard, valid length and logical stream. |

### Follow one value

This excerpt is the entire step list from the [protein encoder](../../examples/inference_metadata/catalogue/12-esm2-protein-encoder.yaml).
The full file declares tensor types, shapes and the component artifact.

```yaml
steps:
- kind: invoke
  component: encoder
  inputs:
    input_ids: request.residue_ids
    attention_mask: request.attention_mask
  outputs:
    last_hidden_state: protein.embeddings
- kind: emit
  value: protein.embeddings
  output: embeddings
  mode: replace
```

Read the three names from left to right.

```text
component output port       workflow value             public output
last_hidden_state  ──────►  protein.embeddings  ──────► embeddings
                    invoke                       emit
```

The workflow uses single static assignment (SSA). A produced name has one
definition and can have many readers. A second component could consume
`protein.embeddings` without exposing it. Removing the emit would remove
the publication and leave the declared result unsatisfied.

### Follow a value across iterations

The [converted image workflow](../../tests/fixtures/comfyui_workflows/txt2img_sd15/inference_metadata.yaml#L582-L700)
calls one denoiser with two different conditioning inputs. Guidance combines
the predictions. The solver produces a fresh `latent.body`. A carry gives
that value the role of `latent_state` on the next trip and at loop exit.

```mermaid
flowchart TD
  S["Initialize latent and loop condition"] --> Q{"Active and within bound?"}
  Q -->|yes| N["Denoise with both conditioning inputs"]
  N --> G["Combine estimates and run solver"]
  G --> C["Carry latent.body and loop.continue"]
  C --> Q
  Q -->|no| D["Decode latent_state"]
  D --> E["Emit image and final latent"]
```

A zero-trip loop keeps the initial carried value. A component implements
the solver equation. The interpreter needs no diffusion-specific step.
The same structure can advance [weather forecasts](../../examples/inference_metadata/catalogue/14-weathernext-rollout.yaml).
A scheduler may anticipate the final decoder and prepare its weights early.
It must still respect the selected branch, state dependencies and output order.

## Does cross-attention need its own state kind?

Take a speech decoder. The audio stays fixed while the generated text
changes. Rewinding three tokens must leave the audio intact. Replacing
the recording invalidates cached projections even if both recordings have
the same number of frames. These are dependencies a runtime must preserve.

```text
What crosses the call boundary?
  │
  ├─ A value used only inside the program
  │    encoder ──► hidden states ──► decoder       ordinary SSA value
  │
  ├─ A managed opaque value
  │    graph input ──► ops ──► successor          slot_groups
  │    graph input ──► read only                   no successor
  │
  └─ Managed explicit tensors
       K/V ports, axes, update and access          serving.state_service
                         │
                  v2 tensor binding
```

The operator defines attention and its visibility rules. A provider can
choose a compatible paged or contiguous backing for an opaque cache. Seeing
a sliding mask does not by itself authorize discarding history needed by a
fork or a second reader. A state group coordinates management independently
of either binding. A single turn can commit changes across groups.

**Why the v2 tensor tags remain.** The
[resolved plan](../../crates/nxrt-metadata/src/state_plan.rs) maps
`encoder` and `cross_attention` to the same source coordinates. The
[decoder projection](../../crates/nxrt-metadata/src/decoder_abi.rs)
still needs to distinguish explicit cross K/V pairs. A shape cannot tell
a key from a value or an audio frame from a generated token. See the
[opaque](../../specs/INFERENCE_METADATA.md#121-state-groups-and-opaque-slots)
and [tensor](../../specs/INFERENCE_METADATA.md#122-explicit-tensor-bindings)
contracts for the exact fields.

**Simplification target, outside the v2 wire contract.** Derive a common
plan from proven graph facts and the binding. Keep source identity,
coordinate domain, read and successor relationships, retention and recovery
explicit wherever inference would be ambiguous. Limit pair roles, axes,
write cursors and aliasing to tensor adapters. Retire a tag only when all
consumers can recover its meaning without guessing from names or shapes.
Check a source change, a text rewind, a K/V swap and a mixed opaque/tensor
commit against the same reference. A new algorithm with an existing
feedback contract should require no additional workflow kind.

## What persists and what becomes visible?

| Need | v2 representation | Responsibility at execution |
| --- | --- | --- |
| Carry a tensor | `workflow.state` declares its contract, scope, initializer and recurrence. A loop identifies its next value. | Check shape evolution and preserve active rows. |
| Manage explicit tensor ports together | `workflow.serving.state_service.groups.<id>.binding` owns their axes, aliases and port templates. | Honor the observable tensor interface. |
| Share opaque graph state | `workflow.slot_groups.<id>.binding.slots` binds typed slots to component ports independently of serving. | The caller owns the bundle. A provider chooses physical storage. A managed port cannot also receive an ordinary tensor binding. |
| Coordinate recovery | Group `recovery.branch_access` authorizes branching and `coordinate_with` declares dependencies. | Resolve the dependency closure and check live recoverable positions before changing any member. |
| Order external effects | `workflow.effects` declares retry and speculation safety. Components name the domains they touch. | Lowering orders accesses and joins. Retrying an irreversible action requires an explicit safe contract. |

For example, a prefill call may produce a successor for a cache slot and
a decoder may read that slot through a differently named port. The group
can coordinate it with a recurrent slot. Reading orders the access without
creating a new committed version. A request to rewind both must fail if
either lacks the required history. No static rollback depth or page size
is implied. See [state operators](STATE_OPERATORS.md) and [ownership](decisions/state.md).

An `emit` records an output operation. Its visibility depends on the turn.

- `materialized` is the default family. Replace a value or append along a growth axis. `events` delivers ordered occurrences. Versioned `revisions` supports append, replace, retract and finalize.
- `publication_mode` defaults to `commit_only`. A failed turn publishes none of its pending outputs. An earlier committed turn stays visible.
- `provisional_revisions` requires revision outputs throughout and a consumer that can reconcile commit or abort to the recorded baseline. Closing a stream with `finalize` does not commit the turn.

A transport decides framing and backpressure. An output operation alone
does not guarantee incremental delivery. See [streaming](STREAMING_WORKFLOW.md).

## From a document to execution

1. **Read.** The [version gate](../../crates/nxrt-metadata/src/version.rs) requires the literal `v2` in JSON or YAML. Core syntax, ONNX opsets, package container and optional ABI versions evolve independently.
2. **Expand.** The [parser](../../crates/nxrt-metadata/src/parser.rs) expands compact tensor group wiring such as `port_templates`, invoke `state_groups` and loop `carried_groups`. This avoids repeating every layer's ports in the authored file.
3. **Check.** JSON Schema checks document structure. Semantic validation checks references, types, shapes, effects and state relationships. Package validation also checks artifacts. A session must still verify actual graph bindings and provider support.
4. **Resolve and lower.** [Select a program](../../crates/nxrt-metadata/src/schema/pipeline.rs) and [compile it](../../crates/nxrt-metadata/src/lowering.rs). The compiler derives effect transitions, branch joins, loop dependencies and the resolved state plan. Authors do not serialize effect tokens, device transfers or a second decoder ABI.
5. **Execute.** The [interpreter](../../crates/nxrt-engine/src/pipeline/workflow/mod.rs) drives component calls and turn publication. A specialized path must preserve setup, carried values, effects and observable outputs. If a shortcut cannot prove equivalence, retain the generic path when supported.

## Keeping the contract current

The [schema simplification](https://github.com/justinchuby/nxrt/pull/3592)
removed the ladder of minor-version gates and introduced compact state
wiring. The [operator and state separation](https://github.com/justinchuby/nxrt/pull/4492)
removed `StateGroupProperties`, including per-algorithm variants for
recurrent cells and convolution. The [binding split](https://github.com/justinchuby/nxrt/pull/4816)
moved `StateKind` into `TensorStateBinding`. [Native slots](https://github.com/justinchuby/nxrt/pull/4819)
use the same management contract without those tensor fields.
The [v2 revision](https://github.com/justinchuby/nxrt/pull/5269)
separated group management from typed bindings and recovery. Rebuild old
documents from source using the [migration table](../genai/AUTHORING_GUIDE.md#rebuilding-a-v1-document).
Changing a version string cannot supply missing semantics.

When changing the contract, update the [Rust types](../../crates/nxrt-metadata/src/schema/),
[generated schema and registry](../../schema/README.md), normative rules,
affected examples and validation tests together. Keep this page focused
on decisions that change how a reader understands or executes a package.

From the repository root, validate both documents without loading weights.

```sh
cargo run -p nxrt-metadata --bin validate_metadata -- --metadata-only \
  examples/inference_metadata/catalogue/12-esm2-protein-encoder.yaml \
  tests/fixtures/comfyui_workflows/txt2img_sd15/inference_metadata.yaml
```
