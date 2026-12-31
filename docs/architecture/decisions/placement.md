# Topology and residency

Created `2026-12-30T22:32:49-08:00` · Last updated `2026-12-31T08:13:27-08:00`

**Design target.** Keep three questions independent. Where is the operation
executed? Which part of a logical value is available there? Where are the
bytes resident now? Moving one operation to a GPU, splitting it across
two GPUs and streaming its weights through one GPU answer different questions.

## Begin with the smallest system

**From logical intent to actual ranks.** A configuration can guide partitioning. Deployment must still discover endpoints and agree on the communication schedule.

```mermaid
flowchart TD
  M["Graph and optional ONNX device hints"] --> P["Plan legal partitions"]
  T["Devices, links and memory domains"] --> P
  P --> L["Local execution"]
  P --> H["Heterogeneous regions with transfers"]
  P --> D["Distributed stages or shards"]
  D --> A["Agree on ranks, epoch and collectives"]
  A --> B["Reserve per-rank peaks"]
  B -->|all ready| X["Execute with peer transfers"]
  B -->|refusal| R["Release provisional grants and replan or stop"]
```

| Situation | First plan to compare | Cost that can overturn it |
| --- | --- | --- |
| One device fits the model | One local executable | No communicator or distributed service required |
| CPU and accelerator have complementary kernels | Contiguous regions with explicit boundaries | Synchronization, layout conversion and staging |
| Several GPUs share a host | Split layers, then try tensor or expert parallelism | Link contention and collective latency |
| Four networked Macs | Contiguous stages with local weight loading | Serial dependency of one stream and per-message latency |
| Model exceeds fast memory | Keep reused bytes resident and move cold work selectively | Sustained traffic on the critical path |

A rank is a participant in a communication group. It need not coincide
with a device, process or memory domain. Inventory capacity per domain and
measure directional bandwidth, startup latency, concurrency and staging
requirements. Unified memory removes some copies while retaining bandwidth
competition and page pressure. A shared address space on one Mac does not
extend across the network.

An ONNX multi-device configuration can describe alternative arrangements,
node assignments, pipeline stages and sharded dimensions. Resolve a compatible
configuration against real endpoints. The planner still needs operation
rules, legal transfers and the order of collectives. A local EP owns local
kernels and layouts. The transport owns movement and completion. The
scheduler decides which ready batch or microbatch proceeds.

**A topology is a set of links.** Model the path in each direction. A peer link within a host and an inter-host hop can have very different costs.

```text
Host A                                        Host B
CPU -- shared memory -- GPU / NPU              CPU -- GPU
  \               device events                 /
   +---------- network / staged copy -----------+

GPU 0 ===== GPU 1      fast peer link
  |           |        slower or asymmetric paths
GPU 2 ===== GPU 3      separate memory budgets
```

## Who admits a distributed step?

**Deployment target.** Keep a replica serving independent requests distinct
from a group of ranks required for one request. Replicas can be selected
individually. A sharded step succeeds only as a group.

```text
request → group coordinator → plan epoch + step + required participants
                  │
                  ├─ rank 0 → local admission → local EP ─┐
                  └─ rank 1 → local admission → local EP ─┴─ data exchange
                  ↑                                            │
                  └──────── completion and state decision ─────┘
```

The coordinator proposes placement and an ordered communication plan.
Each participant validates the target and reserves local resources under
its host authority. Include communication buffers and local state shards.
If a participant refuses, release provisional grants and replan or fail
before launching a collective. Bound the wait and use a consistent
reservation order. On success, communicate directly between participants.
Track one group epoch and step through execution and publication. Apply
the failure rules below if membership changes or completion is uncertain.

Compare a local baseline, two GPUs on one host and two networked hosts.
Add ranks only after measuring time to first output, per-step latency,
throughput, link traffic and per-domain peaks. Test an admission refusal
and a rank loss after submission. The [communication primitives](../../../crates/nxrt-comm/src/lib.rs)
and [fleet planning](../../../crates/nxrt-scheduler/src/fleet.rs) address
pieces of this design. Neither establishes an end-to-end cluster launcher.

## Why shapes are insufficient

Consider a two-projection MLP, replicated input X and two ranks. Split
the first weight by output channels and the second by the corresponding
contracting dimension. Each rank can apply an elementwise activation locally.

```text
                    replicated X
                    /          \
          activation(X A₀)    activation(X A₁)
                  |                  |
                × B₀               × B₁
                  |                  |
             partial Y₀         partial Y₁
                    \          /
                   sum contributions
                          |
                    add bias once
```

Each partial result has the final shape. Only their sum contains the full projection. Feeding either directly into a
nonlinear consumer would silently change the answer. Use an all-reduce for
a replicated sum or reduce-scatter for a compatible sharded consumer.
All-gather can reconstruct shards but does not sum partial contributions.
Account for uneven splits, quantization groups and tied weights. Reject
a split that cannot preserve their semantics or admitted numerical bounds.

**What each rank loads.** The logical slice may span multiple storage ranges. Charge conversion or packing separately when it needs extra backing.

```text
logical weight key + global shape/dtype
                 |
       rank-specific TensorRegion
                 |
     storage range(s) / strided reads / quantization blocks
                 |
      local allocation -> optional EP packing -> local kernel
```

Pipeline stages can solve a capacity problem while making one request
slower. At batch one and width 8,192, a single FP16 activation vector
occupies 16 KiB. Three stage crossings move at least 48 KiB per token
in this simple example. Latency includes every startup, return dependency
and live side input. Other requests can fill pipeline bubbles. Contrast
that with a reduction in every layer before picking tensor parallelism.

**Four Macs, one sequence.** The arrows highlight activation transfers in an illustrative 80-layer model. Control traffic and side inputs are omitted. Each stage retains its own layer state.

```text
Mac A                 Mac B             Mac C             Mac D
embedding             layers 20–39      layers 40–59      layers 60–79
layers 0–19  -------> local state ----> local state ----> final head
local state             activations at boundaries             |
     ^                                                        |
     +----------- next token if sampled at the end ------------+
```

## Move weights or move work?

**Two ways to handle a cold expert.** Compare weight bytes in A with round-trip activation bytes and CPU time in B.

```text
A. Stream weights                         B. Execute near the weights

+-------------------------+                +-------------------------+
| GPU attention + router  |                | GPU attention + router  |
| GPU expert compute      |                | GPU shared experts      |
+------------^------------+                +------|------------^-----+
             |                                    | activation | result
             | selected weight blocks             v            |
+------------+------------+                +-------------------------+
| DRAM expert bank        |                | CPU quantized GEMV      |
|                         |                | DRAM expert bank        |
+-------------------------+                +-------------------------+
```

At an ideal four bits per parameter, 671 billion parameters occupy 335.5 GB
in decimal units before scales, metadata, higher-precision layers, state
and workspace. Sparse activation reduces bytes needed for one token without
making the remaining parameters disappear. Four devices of 80 GB each
would still fall short of that ideal payload.

For a cold expert, compare local CPU execution plus activation transfers
against loading its weights and running it on the accelerator. Charge
queue time, staging and any evicted hot expert. Keep routing and reduction
order correct across mixed paths. For a long prompt many rows can reuse
one transfer. For a single decode token a CPU miss path may win. A diffusion
pipeline can often release the encoder and load a decoder once per image,
a much easier transfer to amortize.

A useful lower bound on transfer time is startup plus bytes divided by
effective bandwidth. If 10 GB of uncached experts must cross a 7 GB/s
storage link per token, the ideal transfer time is about 1.43 seconds
before considering overlap with independent work. This hypothetical traffic
is not a measurement of a model. Compare hot pinning, CPU misses and bounded
prefetch before investing in per-token SSD streaming. Measure useful bytes,
page faults, amplification, hit rates and tail stalls with cold and warm
file caches. Treat SSD streaming as research.

**A different reuse pattern.** The denoiser runs many times. The encoder and decoder may occupy the same capacity at different times if no live users overlap.

```text
Stable Diffusion example                         time -->
text encoder    [ encode ] release if idle
conditioning             [ retain through last consumer ]
denoiser                  [ step 1 ... step N ] release
latent state              [ update .......... ] ---> decode
VAE                                     prefetch [ decode ]
```

For a worked comparison of weight and activation traffic, see
[adaptive MoE execution](moe.md#move-the-weights-or-the-token). Its
[replica example](moe.md#expert-parallelism-and-replicas) extends the
exchange below when one expert has several legal destinations.

## Make failure and cost inspectable

**Expert parallelism.** Trace a token out and back. The inverse map restores its original position before combination. Failure during either exchange blocks publication.

```text
hidden states -> router -> top-k (token, expert, weight)
                               |
                    bucket by owner + retain inverse map
                               |
                 exchange counts -> AllToAllV dispatch
                               |
                   rank-local grouped expert computation
                               |
                    reverse AllToAllV -> unpermute
                               |
                weighted combine + shared expert path if present
```

Before committing a large allocation, show a proposed plan with local
weight ranges, peak live bytes including transfer overlap, repeated traffic,
collectives, conversions and rejected alternatives. Count a shared mapping
once and private packs separately. Keep bulk data off the coordinator.
Use bounded queues and version the plan and group membership for each step.

When a rank times out, stop submissions, abort affected collectives and
reject stale completions. Keep backing pinned until safe. Publish a state
transition only when every required participant succeeds. Recovery needs a
consistent checkpoint or a legal replay. A failed rank's stale shard cannot
be combined with a newer step. Demonstrate this with a forced failure
between reduction and commit.

[Native placement today](../../execution/HETEROGENEOUS_PLACEMENT.md) ·
[Expert execution](../ROUTED_EXPERT_BODIES.md) ·
[Offload measurements and limits](../../memory/WEIGHT_OFFLOAD.md) ·
[Next decision](future.md) · [Index](README.md)
