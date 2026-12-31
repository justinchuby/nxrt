# 7 · State outlives a call

Created `2026-12-30T22:27:37-08:00` · Last updated `2026-12-31T07:57:07-08:00`

A coding assistant has read a repository. It generates a tool call and
waits. The tool returns a long log. The user then asks to explore two
different fixes from the same point.

The useful object is the history that both alternatives can safely continue.
A pointer to the decoder's buffers leaves important questions unanswered.
Who owns it while the tool runs? Can one branch overwrite a page the other
still reads? What happens if verification accepts only part of a proposal?

## Give a state version a name

Recall the dense history boundary from [chapter 4](04-evolution.md).
For supported stateful computations NXRT can give the graph typed, opaque
state inputs and outputs. For example, a logical append produces a successor.
Attention reads the version selected by the graph. The execution provider
can fuse those operations when it preserves all observable reads.

```text
committed history v0 ── append tool result ──► v1
                                               ├── branch A ──► v2a
                                               └── branch B ──► v2b
```

The arrows describe logical values. An implementation may share sealed
pages, copy a writable tail or reuse bytes after proving that no observer
can see the overwrite. A graph with explicit tensor outputs still owes its
caller those tensors. Conversion requires proof that the observable contract
survives.

## Four responsibilities

**One denoising step.** Conditioning stays available across iterations. The solver update here is part of the model workflow. It is distinct from device scheduling.

```mermaid
flowchart TD
    E["Text encoder"] --> C["Pinned conditioning"]
    C --> N["Denoiser"]
    A["Latent at step i"] --> N
    N --> U["Solver update"]
    H["Solver history and RNG if needed"] --> U
    U --> B["Candidate latent and history"]
    B -->|commit and continue| A
    B -->|after final commit| V["VAE decoder"]
```

- **Graph.** Define which version each operation reads and what successor
  it produces. An opaque type conceals layout while the operation schema
  specifies behavior.
- **Caller or workflow.** Supply initial values and decide how calls connect.
  A direct caller can keep a returned value. A managed workflow can bind
  different ports to the same logical slot across components.
- **Runtime.** Coordinate related slots and publish an authorized update
  atomically. A weight-sharing group grants no access to another user's state.
- **Store.** Own the physical representation and report whether a requested
  fork, restore or partial commit is possible for the actual version.

Suppose a verifier accepts two of four tokens. Truncating a key/value cache
can leave recurrent state and random draws two steps ahead. The runtime
must establish a consistent cut across every participant. If a store cannot
recover it, use an authorized replay from a valid checkpoint or decline
the optimization before exposing an inconsistent result.

The same reasoning applies to a streaming filter retaining recent samples
or a generator carrying a random stream. Context summarization and the
decision to call a tool remain application concerns. The common runtime
needs a precise way to carry state across calls.

**Two possible music workflows.** Each route needs enough state to continue generation and preserve the overlap with audio already delivered.

```text
conditioning → token generator → audio codes → codec decoder ─┐
                                                             ├→ overlap → sink
conditioning → latent refinement ───────────→ audio decoder ─┘
```

Try the [streaming sum](../state/STATEFUL_INFERENCE.md#run-a-streaming-sum).
For the exact limits of each store, see [functional state operators](../architecture/STATE_OPERATORS.md).

## Did the second caption commit?

**Design example.** Return to [the stop button](05a-applications.md#can-we-change-our-minds-halfway-through-a-sentence).
“Good morning” is committed at version 1. The words “how are” are a
provisional display of turn 2. The workflow permits an update only at
a complete turn. The runtime resolves the race between publication
and cancellation.

```mermaid
sequenceDiagram
  participant A as Caption app
  participant W as Workflow
  participant R as Runtime
  W->>R: Stage turn 2 against version 1
  W-->>A: Provisional caption
  A->>R: Request cancellation
  alt Cancellation wins
    R-->>A: Aborted, version 1 retained
    A->>A: Remove the provisional words
  else Publication already won
    R-->>A: Committed, version 2 retained
    A->>A: Keep both captions
  end
```

A retry uses the reported version. The display can settle before the
device finishes reading an old buffer. [Chapter 8](08-scheduling.md#follow-the-resources)
follows that buffer to its last use.

## What did the assistant actually save?

**Measured on Native CPU.** In a [recorded workload](../validation/state-kv/delta.md),
a mock tool returned eight token IDs per turn for 100 turns after a 32,768-token prompt.
Resending the entire prompt with prefix reuse and sending versioned deltas
both evaluated **900 rows**. Each turn also had to materialize the previous
sample. The delta path reduced the input payload at the Rust API from
13,289,000 to 3,200 bytes. The first optimization saved model work. The
second saved communication. Neither counter alone establishes user latency.

[Technical note · State families, forks, consistent recovery and KV compression](../architecture/decisions/state.md)

[Contents](README.md) · [Next — Scheduling](08-scheduling.md)
