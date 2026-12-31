# Where should a routed expert run?

Created `2026-12-31T08:13:27-08:00` · Last updated `2026-12-31T08:13:27-08:00`

**Design target.** A mixture-of-experts (MoE) layer selects logical experts
for each token. The model determines which computations contribute to the
answer. NXRT can choose where to perform them, which weights to keep and
what to prepare before the next route is known. [Implementation evidence](#implementation-evidence)
separates existing paths from proposals.

Suppose a router selects eight of 256 experts. Expert 42 is cold on the
requesting GPU, packed in host memory and busy on a second GPU. Should the
first GPU wait for a copy, send the token elsewhere or use the CPU? A long
prompt and a single decode token can give different answers within one call.

## Three times to decide

```mermaid
flowchart TD
  G["Graph, weights and numerical contract"] --> P["Prepare legal implementations and weight ranges"]
  P --> A["Plan placement, residency and replicas"]
  B["Topology, pressure and resource grants"] --> A
  A --> T["Publish a versioned dispatch table"]
  R["Actual token routes and coefficients"] --> X["Dispatch against one table version"]
  T --> X
  X --> C["Compute and combine in the required order"]
  C --> F["Sample completed work and exposed stalls"]
  F -. "At a safe boundary" .-> A
```

**Preparation.** Recognize routing, grouped projections, activations,
weighting and reduction from the graph. Preserve the mapping from each
logical expert to its complete body, including scales, zero points and
shared operands. Prove which immutable ranges can be bound independently.
A contiguous slice of one matrix alone proves little. If the proof fails,
keep the original legal graph path.

Keep [whole-layer fusion and independent placement](../ROUTED_EXPERT_BODIES.md)
as alternatives when available. An execution provider may claim a region,
lower to private operators or use grouped kernels. A whole-layer candidate
must account for all banks it binds. It cannot silently bypass a bounded
cache. A fully resident device may need only a fused kernel and no telemetry.

**Between windows.** Use completed observations to adjust hot sets, budgets
and replicas. The scheduler can propose a change. The Resource Manager
admits the peak overlap of old and new allocations. The provider prepares
bindings and reports completion. Switch tables only after new copies are
ready. Hold the old table, storage and any captured addresses until the last
user retires. Keep the previous plan if preparation fails. Rebind or rebuild
a replay plan when its guards no longer hold.

**Per dispatch.** Resolve actual routes against a prepared table, group rows
and issue work. Keep this path local to the provider where possible. A host
round trip for every token or a global solver for every expert could consume
the savings. Device-side selection and replay are legal while their binding,
shape and synchronization assumptions hold.

The [inference metadata](../INFERENCE_METADATA.md) describes portable
requirements. A warmup profile or targeted AOT artifact can seed a plan
after identity and compatibility checks. Live device IDs, hotness and
current ownership grants stay local. A cold start must work without hints.

## Move the weights or the token?

Assume three 7168 × 2048 matrices per expert, four bits per weight and a
7168-element FP16 activation in each direction. Ignore packing metadata,
padding and protocol overhead for this example.

| Choice for expert 42 | Payload | What can change the answer? |
| --- | ---: | --- |
| Load the weights and compute locally | 21 MiB once | Many rows or later calls reuse the transfer. Include packing and the cost of displacing another expert. |
| Send one row to a remote replica and return its result | 28 KiB | Fabric startup, destination queue and the slowest return can dominate decode. |
| Compute on the CPU with host weights | 28 KiB across a discrete link for one row | Include CPU contention, conversion and synchronization. A shared-memory system still consumes bandwidth. |
| Replicate on another device | Another 21 MiB of raw weights | A hot queue may shrink, at the expense of space for KV, workspace and other models. |

The payload ratio is 768 to one. At **768 rows** the two payloads
are equal under these assumptions. Latency can cross over elsewhere. Estimate each path's queue, setup,
transfer, compute and return time on the critical path. Count only exposed
time after overlap. For a fan-out, the last required result gates combination.
Measure the actual link and direction. A peer GPU, another Mac over a network
and a CPU sharing unified memory have different costs.

## Which expert earns a resident copy?

Start with static placement and a bounded recency cache as controls.
Track demand per layer and expert over a bounded window. Account separately
for source bytes, converted packs, scratch and transfers in flight. A cached
program does not prove that its weights occupy device memory.

A first ranking heuristic for an additional copy on device `d` is

```text
             expected calls × exposed time saved per call
             − promotion cost − interference with other work
value(e,d) = ------------------------------------------------
                        incremental resident bytes
```

Compare against the fastest legal miss path, including CPU execution.
Use calls grouped by shape and phase to avoid counting one grouped transfer
once per token. Estimate benefits over the same horizon. Compare the gain
with the value of the actual eviction victims, including repacking. Shared
allocations and coupled banks require a joint decision. Skip a redundant
copy with no incremental benefit. This heuristic cannot replace admission.

Decay stale observations. Require enough gain to cover churn before moving
a copy again. Reconsider the plan when prompt processing becomes decode,
the task changes or another model needs memory. Protect required KV,
workspace and transfer capacity before admitting speculative work.

## Predict demand without changing the answer

```mermaid
flowchart TD
  H["Prior routes or intermediate values"] --> P["Optional predictor"]
  P --> B{"Budget and useful lead time?"}
  B -->|yes| F["Start a cancellable fill"]
  B -->|no| S["Skip prediction"]
  R["Model router selects actual experts"] --> M["Resolve required expert identities"]
  F -. "Ready or in flight" .-> M
  M -->|ready| U["Use matching copy"]
  M -->|in flight| J["Join fill if beneficial"]
  M -->|miss| D["Fetch on demand or execute elsewhere"]
  U --> C["Compute selected experts and combine"]
  J --> C
  D --> C
```

A workflow can reveal that the VAE follows denoising. The next MoE route
is uncertain. Both can use the same optional resource preparation path,
with different evidence about need and timing. For example, a speech
assistant might prepare synthesis during recognition. A speculative decoder
might stage KV pages for verification. A host can decline either request
under pressure. Speculating on a read grants no permission to mutate state.

```text
Time →          layer N                    route N+1       selected work
On demand       [compute..................][router]        [load.....][compute]
Timely hit      [compute..................][router]        [compute]
                      [predict][load.....]
Wrong guess     [compute..................][router]        [load.....][compute]
                      [predict][wasted...]
```

The timeline assumes independent transfer capacity. If a speculative load
slows layer N, charge that delay even when the prediction is correct.

| Demand | Information | Execution rule |
| --- | --- | --- |
| Required | Resource identity, compatible representation, destination and dependency | Deliver a valid binding or take a correct fallback. If neither exists, fail before publishing. |
| Speculative | Same identity plus confidence, useful deadline and estimated cost | May be declined, cancelled or superseded. Never block capacity reserved for required progress. |

A provider can batch these requests without a per-token host API.
A fill must match the model revision, layer, expert, encoding, applicable
adapter and target layout. Deduplicate compatible fills. Promote a joined
fill to required priority and retain it through completion. Recover a failed
fill through the ordinary miss path. Cancel unused transfers where possible.
Submitted DMA retains its buffers and budget until completion even on abort.

Start with frequency, recency or transitions between routes. Evaluate
cross-layer hidden-state prediction and draft-model signals only against
those controls. Charge prediction compute and any readback. Disable lookahead
when timely hits no longer offset wasted traffic, eviction and queueing.
A wrong prediction may waste bounded work. It cannot replace a selected
expert, drop a token or change routing coefficients. Approximate routing
would require its own explicit model contract and quality evaluation.

## Expert parallelism and replicas

```text
                        top-k logical routes
                                 │
                 choose one legal copy per contribution
                                 │
              bucket by destination and retain inverse map
                                 │
                   exchange counts and dispatch rows
                       ┌─────────┼─────────┐
                       ▼         ▼         ▼
                    GPU 0     GPU 1     GPU 2
                    1 3 7     2 5 7     4 6 8
                       │         │         │
                      grouped local execution
                       └─────────┼─────────┘
                                 ▼
                 return results and restore token order
                                 │
                  weighted combine and shared path
```

Expert 7 has two physical copies. Each selected contribution counts once.
Choose a replica using queue depth, locality and link cost. Preserve the
original token, top-k slot, coefficient and required reduction order even
when results arrive out of order. Execute any shared expert as specified
by the graph. Test ties, repeated destinations, empty buckets and skew.

All participants must agree on the placement epoch and collective order,
including ranks with zero rows. The [exchange protocol](placement.md#make-failure-and-cost-inspectable)
can use variable-count all-to-all. Budget receive buffers before dispatch.
On overflow, use an agreed split or reject the operation. A rank cannot
unilaterally skip an exchange. On failure, abort the affected work together
and withhold state and output publication. Retry only from a consistent
boundary under the workflow's effect contract.

## How to test the decision

A coding agent alternates repository reading, token generation, tool waits
and large result ingestion. Replay these phases with one agent and several
contending agents. A host may signal pause and expected resumption without
exposing tool semantics. During a pause, let another request borrow capacity
while preserving charged session state. Share compatible immutable copies
within authorized isolation boundaries. Keep route histories scoped and
bound waiting time so locality cannot starve a request.

- Compare fully resident fusion, static partitioning, bounded cache with CPU
  misses, prefetch and replication where legal. Include a constrained GPU,
  unified memory, multiple accelerators and a slower inter-host link.
- Freeze the workload and memory ceiling. Record cold start, time to first
  token, median and p99 inter-token latency, resume latency, throughput,
  peak live bytes, link traffic, queue skew and exposed stalls. Separate
  ready hits, late useful fills and unused bytes. Report predictor cost.
- Hold out new repositories and task transitions. Force wrong predictions,
  pressure, cancellation, stale bindings and failed exchanges. Compare
  routed contributions, outputs and state against the reference under the
  declared numerical contract. Include a predictor-off run to expose overhead.

## Implementation evidence

| Existing evidence | Limit |
| --- | --- |
| [Expert bank descriptions](../../../crates/nxrt-ep-api/src/expert_banks.rs) and [placement options](../../../crates/nxrt-ep-api/src/expert_placement.rs) | Static eligibility, bounded caching and caller-supplied estimates cover specific bodies. They do not discover optimal placement automatically. |
| [CUDA route windows](../../../crates/nxrt-ep-cuda/src/route_residency.rs) and [weight prefetch](../../../crates/nxrt-ep-cuda/src/weight_paging/mod.rs) | Completed route observations and ahead-of-need layer fills are separate mechanisms. Neither establishes learned next-layer prediction. |
| [Communication reference](../../../crates/nxrt-comm/src/lib.rs) | The in-process backend tests collective semantics. Distributed replica selection and production end-to-end transport remain design work. |
| [M1 Max cache experiment](../../benchmarks/2026-12-08-cached-expert-cohorts/README.md) | The fixture did not resolve a timing benefit. A higher hit rate alone cannot justify a default. |

Research comparisons include [ProMoE](https://arxiv.org/abs/2410.22134)
for intermediate prediction, [SP-MoE](https://arxiv.org/abs/2510.10302)
for speculative decoding, [EPLB](https://github.com/deepseek-ai/EPLB)
for redundant experts and [DeepEP](https://github.com/deepseek-ai/DeepEP)
for dispatch and combine. These are independent techniques to evaluate.
