# nxrt inference architecture

**Any Model, Anywhere.** Keep the core small. Make capabilities composable.
Pay only for what you use.

Start with [how NXRT prepares computation and schedules inference](RUNTIME_ARCHITECTURE.md)
for the design rationale, diagrams and target behavior. This overview connects
those decisions to Native execution and the more specific contracts below.

## Principles

- A graph defines computation. A component exposes a callable contract.
  An application can orchestrate calls directly or use a packaged workflow.
- Prepare reusable implementations inside execution providers. The runtime
  admits calls and coordinates live resources across components and sessions.
- Runtime behavior is selected by typed features and capabilities, never model names.
- Reject invalid packages at load time. Malformed input must never cause a panic.
- Side effects, state, RNG, placement, and package boundaries are explicit.

## Execution architecture

**Two entry points.** A workflow owns control flow across components. A graph caller can invoke a session independently.

```mermaid
flowchart TD
  W["Package workflow and typed inputs"] --> I["Interpret control flow"]
  I -->|invoke| B["Bind component inputs and state"]
  B --> G["Graph session"]
  A["Direct graph caller"] --> G
  G --> P["Selected EP regions"]
  P --> O["Resolved outputs"]
  O -->|workflow| N{"More steps?"}
  N -->|yes| I
  N -->|no| R["Return workflow outputs"]
  O -->|direct| D["Return graph outputs"]
```

An authored package workflow declares its typed inputs and outputs, component
registry, state, and control flow in `pipeline.workflow`. Component ports and
state groups define how graphs connect to each other. An execution path
specialized for a single decoder still uses the declared contract. A caller
running an ordinary ONNX graph directly uses the inputs and outputs of that graph.

The interpreter walks declared SSA control flow (`invoke`, `sequence`, `loop`,
`branch`, `emit`). Placement can introduce internal transfers. Authors do
not serialize `transfer`. Components implement sampling, predicates, solvers,
speculative acceptance, codecs and state transforms under declared contracts.
See the [workflow runtime](../genai/PIPELINE.md).

Generate one symbolic decoder per logical component by default. Prompt chunks,
resumed turns, decode and compatible verification calls may reuse it with
different prepared plans. Independently supplied graphs can share a logical
slot through explicit bindings. Check the state contract before handoff.

### Native CPU exact continuation

The admitted Native decoder turn can retain a private exact boundary for
materialized, replaceable CPU attention and recurrent state. The logical
prefix includes the pending sampled token, if any; the materialized cursor
does not. Continuation checks the full saved prefix and feeds only the suffix
starting at the materialized cursor. The exact path does not replay a missing
boundary. Its graph and conditioning roots retain their existing allocation
owners and are published together after validation. It is not a portable
checkpoint.

Named Native CPU sessions can capture an exact `NativeSessionCheckpoint` at their
committed boundary. Active capture and dormant capsule lookup use the same
planner as session fork; neither replays token history. A checkpoint stays
reusable on its original decoder and named session until reset, close,
eviction, or poison. Restoring advances the commit revision and invalidates
pending fork plans without changing the reset epoch. Portable state files
and logical rewind markers are separate from these owner-affine checkpoints.

Host append and conditioning-only rollback use the same state-group restore
preparation as exact restore. Their publication scopes differ: append rollback
restores the rewindable KV cut, while conditioning-only rollback leaves the KV
cursor unchanged.

Native CPU can compact an explicitly opted-in prefix-window Attention when the
graph proves exclusive ownership of its K/V and aligned absolute position
history. Publication and exact restore validate the retained positions and
commit the three tensors together. Graphs with shared or exposed history
remain dense; `sink_tokens` and `head_sink` alone do not establish visibility.

Eligible CUDA sessions can capture an independent, device-resident checkpoint
for the active owner when the entire reported physical KV extent is mapped.
Restore copies into the same live bindings after device
admission. A checkpoint can reactivate an eligible parked decoder only after
restore succeeds in that decoder's original physical generation. Retaining
device bytes alone cannot authorize reuse of retired capture bindings.

For static CUDA weights, a cold decoder candidate acquires its own device
claims from the same authority before construction. The original decoder
keeps its claims without re-reserving them, and a failed candidate cannot
change its bindings. Named turns can park one outgoing owner; an aborted
first turn reinstalls it without a reset. Resume a parked owner by restoring
its checkpoint, or release the parked decoder by resetting or closing the
session. Elastic weight-residency budgets are not transferable.

For materialized CPU attention, an append buffer proves retention only when
its token axis covers the entire cut. This includes global KV, MLA and
sliding attention that has not evicted rows; a shorter sliding buffer does
not identify its sink or window rows. Compressed records and their carries
share the cut but are checked in their own coordinates. Declared encoder
and cross-attention inputs must be frozen request bindings: decoder rewind
does not slice or reconstruct the source.

For hosted Native workflows, a session-scoped encoder or cross-attention
group can retain Host tensors bound directly as workflow inputs or produced by
the first unconditional Native graph invocation from workflow inputs. The
group's seed bindings must identify that invocation's outputs unambiguously.
The runtime checks their dtype, shape, contents, and declared frame extent
before exposing carried state to downstream consumers. Reset the named
session to switch sources. Decoder rewind truncates only an explicitly
replayable prompt history and leaves encoder frames unchanged. The hosted
path refuses ambiguous producers, padded, row-remapped, and device-owned
source state; portable state files do not encode source identity.

## Types and validation

Tensor contracts declare dtype, rank, and symbolic shape. ONNX shape inference owns
intra-component typing; metadata unifies cross-component symbols and checks bounded
state growth. Branch phi contracts must unify. Loop induction values are lexical.
Linear effect tokens order state and output effects.

Each ONNX artifact declares its own operator imports. The metadata revision
versions the workflow. The manifest carries additional requirements such as
adapter ABI versions. Validate the selected program against the available
capabilities. See [metadata versioning](../genai/INFERENCE_METADATA_DECISIONS.md#43-versioning-and-forward-evolution).
Policy graphs use only standard ONNX operators. Wide last-axis `ArgMax`/`ArgMin`
nodes run directly when the loaded CUDA runtime includes the upstream parallel
reduction capability; older or unknown runtimes receive an equivalent tiled
standard-ONNX lowering. Native execution-provider sampling remains independent.

## Runtime services

Admission, batching, placement, memory residency and concurrency are runtime
decisions subject to the selected path's capabilities. Preserve declared row
activity, accepted lengths, state effects and solver math across those choices.
[Encoder batching](../genai/ENCODER_BATCHING.md) distinguishes what a package
can describe from what the runtime groups today.

## Session concurrency

Session handles, execution owners and mutable request state have distinct
sharing rules. Keep thread-affine resources on their owner. Worker count and
concurrent admission depend on the backend and profile. Consult the
[current serving limits](../server/PARALLEL_SERVING.md) before relying on multiple
owners. [Session concurrency](SESSION_CONCURRENCY.md) records the ownership
rationale and migration history.

## Representative lowerings

Autoregressive decoding, VLM, diffusion, masked diffusion, speculative decoding,
nested speech/codec generation and world-model rollout motivate the same
vocabulary of calls, state, effects and policy components. Prefer describing
new combinations with existing contracts. Add runtime machinery only for a
missing general capability. Check support for the selected path separately.

See [MODEL_METADATA.md](../genai/MODEL_METADATA.md) and
[WORKFLOW_POLICY_COMPONENTS.md](../genai/WORKFLOW_POLICY_COMPONENTS.md).
