# Cooperative scheduling on a shared machine

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T07:33:42-08:00`

**Design target.** An application can run a single graph in-process with
no host adapter. A browser or OS may know that a tab became hidden, an
audio deadline is approaching or a device budget is shrinking. Let it
supply those facts without embedding browser policy in a kernel.

```text
trusted host or broker                 application
    | constraints and grants              | intent and deadline
    v                                     v
admission and scheduling  <─────  ready workflow calls
    | bounded submissions
    v
device queues ──► completion ──► progress, reclaim and deadline reports
```

Here the embedding host can be an app, browser or OS broker. It can
delegate a bounded Resource Manager handle to the [Model Host](hosting.md)
in `nxrt-serving` or directly to an engine. Both must use the delegated
authorities. Host RAM pressure arbitration belongs inside the memory
implementation.

## One budget across independent models

A manager’s scope identifies the shared authorities. Bind it before
loading any expensive payload. An application may create a local scope.
A browser or OS can delegate a bounded child scope from a trusted broker.
Two child scopes cannot spend the same parent capacity independently.

```text
app / broker    policy, limits and grants
                         │
        manager shared by ASR, language model and TTS
              ┌──────────┴─────────────┐
       ready work scheduler      memory authorities
       order ready steps     resident and transient leases
              └──────────┬─────────────┘
                 component / EP → completion → release or retain
```

**Existing building blocks.** The [engine loader](../../../crates/nxrt-engine/src/engine/load.rs)
accepts a [MemoryAuthorityProvider](../../../crates/nxrt-engine/src/memory_authority.rs).
[Serving](../../../crates/nxrt-serving/src/state.rs) implements this interface.
A common process manager coordinates identities. Share the actual host,
disk and compatible device authorities as well. Per-model copies of the
same numeric limit would multiply the budget. The [scheduler](../../../crates/nxrt-scheduler/src/lib.rs)
provides policy mechanisms. The [SDK call gate](../SDK_DESIGN.md#several-models-in-one-application)
alone does not connect these facilities into one multi-model scheduler.

**Integration target.** Consolidate authority resolution in the Resource Manager.
Separate three lifetimes.

| Lifetime | Charge | Release |
| --- | --- | --- |
| Loaded model or retained state | Weights, packs, persistent caches and private history | After last authorized use and actual reclamation |
| Open request or stream | Request quota and bounded queued data | On drain, including outstanding payload leases |
| Ready step | Execution capacity and peak additional workspace, including transfers | After the last dependent device operation completes |

Check the incremental peak against remaining capacity in each physical
memory domain. Count compatible shared backing once. On unified memory two
device views can spend the same physical budget. Use bounded reservations,
unwind partial admission on refusal and propagate an existing grant through
nested calls to avoid waiting on oneself. Arbitrate or queue outside allocator
callbacks. A forecast grants no capacity. Release unused compute slots while
waiting for input where a safe boundary permits. Retain live storage and
never claim a device has yielded before completion.

**Test the integration.** Load models A and B through different SDK paths.
Each fits alone. Both sets of weights fit together but their workspaces
overlap beyond capacity. Admit one step, queue or explicitly refuse the
other, and verify recovery on completion. Repeat with an idle open stream,
a cancelled waiter, a lowered limit and a late completion after closing A.
Check that B still runs, each allocation is charged once, background work
progresses under the declared policy and no private history crosses scopes.

## What does a signal authorize?

**Three signals, three effects.** A busy device changes ranking. A prohibition removes a route. A grant bounds what the caller may request.

```mermaid
flowchart TD
  H["Host signal"] --> O["Observation · GPU busy"]
  H --> C["Constraint · GPU forbidden in background"]
  H --> G["Grant · 2 GiB until expiry"]
  O --> R["Rank legal choices"]
  C --> L["Filter eligible plans"]
  G --> A["Check scoped authorization"]
  L --> R
  R --> P["Check selected plan"]
  A --> P
  P --> B["Acquire a lease from ResourceManager"]
  B -->|"granted"| D["Dispatch"]
  B -->|"unavailable"| W["Wait, replan or refuse"]
```

| Input | Interpretation |
| --- | --- |
| Observation | Pressure, temperature or queue depth can change a cost estimate. It confers no rights. |
| Constraint | A limit or forbidden device narrows legal choices. Reject incompatible work. |
| Grant | An authority delegates a bounded resource to a scope with a generation and validity period. |
| Lifecycle request | Yield, suspend, cancel or trim requests have distinct completion conditions. |

A service authenticates clients and chooses effective priorities. A sandboxed
client cannot grant itself device access or inspect another tenant's cache.
Keep identifiers scoped to the broker. When a client exits, stop admitting work
for that scope. Retire unique resources after outstanding uses complete.
A late message from an old epoch cannot restore a revoked grant.

**A possible browser deployment.** The broker owns identity and permission checks. Only authorized requests enter the service. An embedded app can omit IPC.

```mermaid
flowchart TB
  subgraph Clients
    A["Tab A · Origin A"]
    B["Tab B · Origin B"]
    F["Browser feature"]
  end
  A --> I["Authenticated IPC"]
  B --> I
  F --> I
  subgraph TrustedHost
    I --> H["Browser AI broker"]
    H --> P["Permissions and quota"]
    H --> M["Model registry"]
    H --> S["Scheduling policy"]
    P --> G["Authorized request"]
    M --> G
    S --> G
  end
  G --> R["NXRT inference service"]
  R --> E["Execution providers"]
  R -->|"scoped usage and completion"| H
```

**Sharing across origins.** The broker can authorize the same immutable backing for two callers. Their histories remain private unless independently authorized.

```mermaid
flowchart TD
  A["Origin A"] --> SA["Session A"]
  B["Origin B"] --> SB["Session B"]
  SA --> HA["History A"]
  SB --> HB["History B"]
  SA --> G{"Authorized and compatible?"}
  SB --> G
  G -->|yes| W["Shared immutable weights"]
  G -->|no| D["Private copy if allowed or deny"]
```

## A request to yield in 20 ms

Imagine an audio request arriving during chunk two of four of a background
prompt. The current device command has an estimated 35 ms left. The host
needs a useful answer now.

1. Stop submitting further background chunks. Acknowledge receipt and
   report the estimated safe boundary. Acknowledgement does not mean the
   device is idle.
2. Compare a warm CPU route for audio with waiting or migrating live state.
   Include the overlap peak. If no route can meet the deadline, report it.
3. Finish or safely abort the current chunk. Record the last committed cut.
   If chunk two committed, resume at three after validating the new grant.
   If it aborted, restart at two. Never duplicate a visible effect.

**If chunk two commits and audio stays on the same provider**, chunk three waits. The timeline shows ordering only. It makes no deadline guarantee.

```mermaid
sequenceDiagram
  participant A as Coding agent
  participant S as Scheduler
  participant E as Execution provider
  participant V as Voice assistant
  A->>S: Submit four prefill chunks
  S->>E: Chunk 1
  E-->>S: Work complete at boundary 1
  S->>E: Chunk 2
  V->>S: Urgent request
  Note over S,E: Hold chunks 3 and 4
  E-->>S: Work complete at boundary 2
  Note over S,E: Runtime commits chunk 2 and yields
  S->>E: Run voice inference
  E-->>S: Voice result
  S-->>V: Deliver result
  S->>E: Resume at chunk 3, then run chunk 4
  E-->>S: Completed
  S-->>A: Prefill complete
```

Try bounded queue depth before a migration mechanism. A host cannot preempt
an indivisible provider call by shortening an application timer. Safe
boundaries might be a completed audio frame, diffusion iteration, tile
group or token chunk. Preserve cancellation and publication contracts even
under pressure.

**A provider switch has its own failure path.** A cheaper plan is useful only after the new state has been validated and granted capacity.

```mermaid
flowchart TD
  M["Portable model"] --> P["Validated plan cache"]
  K["Compatible AOT artifacts"] --> P
  P --> G["GPU plan"]
  P --> N["NPU plan"]
  P --> C["CPU plan"]
  G --> S["Select a feasible plan"]
  N --> S
  C --> S
  H["Host limits and objective"] --> S
  R["Residency, queue and migration costs"] --> S
  S --> Q{"Worth switching and safe?"}
  Q -->|"yes"| B["Stage transfer at a safe boundary"]
  B --> V{"State validated?"}
  V -->|"yes"| X["Publish new plan and retire old resources"]
  V -->|"no"| F["Keep old plan if authorized, otherwise suspend"]
  Q -->|"no"| F
```

## A request to return memory

**A ceiling falls below current use.** The last GiB remains charged until the device signals completion. Meeting the new limit leaves zero headroom.

```mermaid
sequenceDiagram
  participant H as Host
  participant R as NXRT
  participant G as Resource Manager
  participant E as Device
  H->>R: Reduce ceiling from 8 GiB to 4 GiB
  R->>G: Stop growth and inspect holders
  R-->>H: 2 GiB idle, 1 GiB reloadable, 1 GiB pending
  H->>R: Approve reclaim including reload cost
  R->>G: Release 3 GiB of backing
  R-->>H: Partial · 5 GiB still held
  E-->>R: Last reader fence complete
  R->>G: Release remaining 1 GiB
  R-->>H: Complete · 4 GiB held, zero headroom
  H->>R: Request another 256 MiB
  R-->>H: Wait for further release or a larger grant
```

Two tabs have access to one authorized model. Closing the first releases
its private history after the last reader. The weights remain pinned by
the second. Summing logical model sizes would overstate reclaimed bytes.

Report requested, immediately reclaimable, pending and actually released
bytes separately. Distinguish allocator reuse from release to the driver.
Prefer idle scratch and unpinned artifacts. Then consider a recoverable
replica, migration or recomputation. Never discard a unique live version
unless the caller authorizes losing it. Revocation prevents new use and
starts drain. It does not make a live pointer safe to free.

For streaming input, bound both items and bytes, propagate backpressure
and retain credits while a consumer holds a result. Closing an input can
request a final flush. Dropping a reader may cancel the stream. Define
which outputs were already observable and wait for owner resolution.

Compare identical foreground arrival traces with the adapter disabled,
bounded submission alone and full adaptation. Record missed deadlines,
background progress, starvation, energy and actual released bytes. Prefer
the simplest policy that meets the objective.

[Streaming workflow](../STREAMING_WORKFLOW.md) ·
[Resource limits](../RESOURCE_LIMITS.md) ·
[Next decision](placement.md) · [Index](README.md)
