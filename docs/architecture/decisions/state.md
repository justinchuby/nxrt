# Ownership and recovery across calls

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T07:33:42-08:00`

**Decision.** Make state evolution visible in the graph and keep the storage
private. A read consumes a specific version. A write computes a successor.
The caller or transaction chooses what becomes visible. This lets an EP
change physical layout without acquiring the right to change history.

## Why an object and an operation are both necessary

**Two input routes, one proof obligation.** A failed match keeps the original tensor path. An unsupported opaque region requires a checked lowering or an explicit refusal.

```mermaid
flowchart TD
  A["Standard ONNX + explicit binding"] --> R["Prove tensor region equivalence"]
  B["Native ONNX · opaque state inputs and outputs"] --> V["Validate domain, specs and versioned effects"]
  R --> I["Same proven effects and SSA versions"]
  V --> I
  I --> P["EP claim and private compilation"]
  I --> T["Lower declined regions or explicit export"]
  P --> C["Contiguous, paged or fixed storage"]
  T --> O["Standard ONNX reference"]
```

An opaque handle can hide a page table. By itself it says nothing about
whether an attention call reads the prefix before or after an append.
Conversely, a tensor update can describe the math precisely while exposing
a dense layout to every caller. Use typed opaque ports and operations in
`pkg.nxrt.state` for supported native semantics. The domain is an NXRT
extension. Keep ordinary tensor models usable.

```text
past v0 ───┬──► read v0                         (old reader)
           └──► KVAppend(v0, K, V) ──► v1 ──┬──► KVAttention(Q, v1)
                                            ├──► second reader of v1
                                            └──► candidate graph output
```

An EP can combine append and attention internally if every old reader,
successor and output still has the promised value. Cross-attention may
read without appending. Indexed writes need their own bounds, collision
and ordering semantics. Do not label arbitrary scatter as append.

For tensor imports, trace the actual past, update, reader and present edges.
Check dtype, axes, masks, positions, all consumers and observable outputs.
`Concat`, `TensorScatter` and `ScatterElements` can participate in such a
pattern. An op name alone proves nothing. If proof fails, preserve the
original tensor path. When lowering native values for reference, fallback
or export, materialize only an equivalent tensor contract. Decline if an
observable operation cannot be reproduced.

**Visibility is separate from retention.** A key hidden at this step can be visible later. Providers may lower a proven rule without materializing a dense mask. Explicit masks and score bias still require their declared semantics.

```mermaid
flowchart TD
  S["Causal, window or prefix rule"] --> V["Which keys may this query see?"]
  D["Lengths, offsets and boundaries"] --> V
  M["Explicit boolean mask"] --> V
  V --> A["Attention over a pinned version"]
  B["Additive score bias"] --> A
  A --> C["CPU ranges"]
  A --> G["GPU tile selection"]
  A --> N["Specialized accelerator path"]
```

## Six families, one ownership rule

**Track the successor, independent of its layout.** Hidden tuples also cover recurrent cells. Bounded history covers both causal convolutions and streaming windows.

```mermaid
flowchart TD
  M["Mobius semantic call"] --> S["Typed state input and successor"]
  S --> A["KV update"]
  S --> B["Replace tuple or matrix"]
  S --> C["Bounded history"]
  S --> D["Advance or split RNG"]
  A --> V["Validate bindings, observed outputs and version edges"]
  B --> V
  C --> V
  D --> V
  V --> T["Tensor oracle and optional lowering"]
  V --> F["Native opaque ONNX graph and version edges"]
  F --> N["Native EP claim or checked lowering"]
```

These are semantic families. Availability depends on the selected operator
profile, store and EP.

| Family | Logical value | What a valid recovery point must contain |
| --- | --- | --- |
| Attention | KV cache | Matching rows, positions, valid lengths and any required retained prefix |
| Linear attention | Recurrent accumulator | Matrix and auxiliary state at the same step, from trajectory, snapshot or replay |
| Causal convolution | Input history | Required raw samples, even across an uneven chunk boundary |
| RNN, GRU, LSTM | Hidden state | All coupled values, including both H and C for LSTM |
| Random generation | RNG state | Algorithm, stream and exact successor after the accepted draws |
| Streaming window | Window state | Overlap, cursor, stride phase and flush status |

A sliding attention mask specifies visibility. Eviction needs proof that no
permitted future reader needs a row. Paging describes where bytes live.
For a chunk after P past tokens, causal query i sees keys through P+i.
Overwriting a ring too soon can corrupt earlier queries in that same chunk.

## A handle is not permission to write

**A fork at version 7.** The snapshot keeps the published tail frozen. A writer can reuse sealed blocks while advancing a private tail.

```text
Committed v7    [ sealed 0 ][ sealed 1 ][ frozen tail ]
                    │           │             │
Snapshot v7         └───────────┴─────────────┘  pins logical contents
Candidate v8    [ reuse 0  ][ reuse 1  ][ private writable tail + Δ ]
                                                  │
                                  freeze before publication
```

Keep three identities independent. A logical version changes on publication.
An equivalent new representation can appear without a semantic change.
An allocation generation changes when backing is recycled. A late transfer
must check the exact source version and destination generation before install.

- A **resource group** bounds authorized sharing and accounting. Sessions
  can share immutable weights. Sharing prepared packs also requires compatible
  context, layout and arithmetic. A private request grants no implicit read
  access to peers.
- A **slot** binds component ports to a logical value. A **state group**
  collects related slots and recovery rules. Independent graph edges stay
  visible. A transaction may coordinate several groups.
- A **snapshot** pins a version. Cloning a reference retains the same
  version. A **fork** creates an independently writable lineage. A store
  may share sealed pages and copy only the modified tail. A dense copy is
  also valid if admitted. Closing the producer cannot invalidate a live pin.

For prompt and token sessions, verify effective weights, adapters, positions,
window rules, conditioning and logical geometry. A compatible store can hand
off a lease and readiness dependency. Otherwise price an explicit conversion,
copy or replay. Keep the source live until the consumer can safely proceed.

**Follow the two writers.** Unloading the producer leaves the pinned prefix alive. A failed branch cannot rewind its sibling.

```mermaid
sequenceDiagram
    participant P as Prefill executor
    participant S as Sequence A
    participant R as State store
    participant D as Decode executor
    participant B as Sequence B
    P->>S: Acquire writer at A0
    P->>R: Stage layers
    R-->>S: Sealed and ready
    S->>S: Publish A1
    S->>R: Pin A1
    R-->>B: Fork B0 from A1
    Note over S,B: Both heads pin the prefix
    D->>S: Acquire writer at A1
    D->>R: Stage private x
    R-->>S: Ready
    S->>S: Publish A2
    D->>B: Acquire writer at B0
    D->>R: Stage alternative y
    R-->>B: Cancel or fail
    B->>B: Keep B0
```

## The failure case defines the transaction

**A stochastic step.** Model state and the random draws it consumed must agree on the accepted cut. A retry needs the original inputs.

```mermaid
flowchart TD
  S["Committed model and RNG versions"] --> F["Stage verification or denoising step"]
  F --> C["Candidate model state and draw history"]
  C --> D{"Decision"}
  D -->|"cancel or fail"| A["Discard candidates and retain both inputs"]
  D -->|"accept legal cut"| V["Resolve every state at the same decision"]
  V --> P["Publish model, sampler and RNG atomically"]
  A -->|"retry from identical inputs"| F
```

Suppose four proposed tokens touch KV, recurrent state and the sampler.
The verifier accepts two. A shortened KV cursor cannot recover the recurrent
matrix after step two or infer how many random draws were consumed.

1. Pin the base versions and acquire exclusive write authority. Prepare
   private candidates or prove an overwrite can be recovered.
2. After readiness, evaluate acceptance using read-only evidence. Verify
   the requested cut on every participating store. Keep the pending token,
   materialized cursor, conditioning and sampler aligned.
3. Seal all participants and publish once against the expected base. For
   independent batch rows honor the declared transaction scope. A row
   index alone never identifies a session.
4. On failure, abort unpublished work. Failed recovery must leave a
   clearly unusable owner if safe restoration cannot be established.
   Never advertise partially restored state as committed. Honor declared
   provisional output and cancellation semantics.

Abort discards a candidate. Restore installs a retained checkpoint.
Rewind locates or reconstructs a legal earlier cut. Partial acceptance
selects a cut inside staged work. Each requires its own evidence. Test the
next step against a serial reference, including rejected cuts and stale writers.

## A coding agent gives us a counterexample

**A tool call is outside the invocation.** The application reconciles external effects before resuming. No accelerator slot is needed during the wait.

```mermaid
sequenceDiagram
    participant W as Agent workflow
    participant E as Engine
    participant R as Runtime
    participant T as Tool runner
    W->>E: Initial task and stable context
    E->>R: Execute with bound state
    R-->>E: Outputs and version
    E-->>W: Tool request
    W->>W: Persist intent and call ID
    W->>T: Run build or test
    Note over R: Yield slot and idle scratch
    T-->>W: Result or uncertain outcome
    W->>W: Record reconciled result
    W->>E: Supply validated delta or revised context
    E->>R: Check version or rebuild
    R-->>E: Output and next version
```

After changing A B C D E to A B C′ D E, only A B is a direct prefix
candidate. Even unchanged D E can have different causal state. Check the
actual rendered tokens, conditioning, model and revision before reuse.
The [optional compaction planner](../../../crates/nxrt-context-compaction/README.md)
owns retention, revision and summarization policy. The engine proves the
reusable prefix. The runtime owns version safety. Resume between calls by
binding a new invocation. No general continuation object is required.

Measure time from tool result availability to the first visible token,
including rendering, queueing and restore. Compare full replay, prefix reuse
and version-checked deltas. The [32K trace](../../validation/state-kv/delta.md)
covers 100 tool returns. Also exercise concurrent forks, cancellation after
staging, eviction during a wait and the next append after a failed restore.

## Research boundary: adaptive KV representation

**Hypothetical representation only.** One logical KV version can span regions of different precision. The example bit widths are research choices, never a required graph layout.

```text
Logical KV version, positions [0, 32768)
          |                      |                    |
    prefix [0,128)       history [128,30720)    tail [30720,32768)
K       FP16              INT4 per-channel             FP16
V       FP16              INT2 per-token               FP16
          |                      |                    |
          +----------- EP-specific views -------------+
                                 |
                      one logical attention
```

A high-precision writable tail and more heavily compressed sealed history
may save memory. Independent key/value formats, per-head scales and age
bands need comparative evidence. A sliding precision window can preserve
access to every token while changing its numerical contribution. It is
different from a visibility window.

Compare direct compressed reads, tiled dequantization and a uniform baseline.
Count scales, padding, dictionaries, temporary buffers and copies retained
by forks. Vary chunk boundaries across a precision transition and measure
quality on long-context retrieval as well as latency. Lossy conversion
needs an explicit numerical contract. Keep this research out of the
mandatory state API until it demonstrates a reproducible benefit.

[State operations and conformance](../STATE_OPERATORS.md) ·
[Next decision](host.md) · [Index](README.md)
