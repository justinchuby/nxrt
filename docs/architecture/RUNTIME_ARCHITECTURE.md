# How NXRT prepares computation and schedules inference

Created `2026-12-30T22:07:20-08:00` · Last updated `2027-01-01T08:16:08-08:00`

**Any Model, Anywhere.**

**Author once. Specialize many times.**

**Keep the core small. Make capabilities composable. Pay only for what you use.**

Author each logical computation once by default. Preserve its observable
contract across devices, shapes and workload phases. A provider can prepare
several plans ahead of time or at runtime. Components with different
semantics keep their own graphs. See [one decoder, several plans](#example-one-decoder-several-plans).

**Design direction.** This is the architectural guide for deciding where a
capability belongs. Examples describe choices a capable implementation can
make. They do not promise that every provider supports migration, replay or
joint compilation. See [implementation boundaries](#implementation-boundaries)
for current paths. This document introduces no API, wire fields or mandatory
compiler dependency.

For concrete examples, [find a diagram by scenario](decisions/README.md#find-a-diagram-by-scenario)
or read the [design decisions](decisions/README.md).
They trace a request across import, preparation, state, scheduling and
placement, including what can go wrong at each boundary.

## Start with two users

One user calls a classifier on a sensor sample. The useful work may be a few
small CPU kernels. Rebuilding tensor views, looking up implementations and
calling a scheduler for each node can dominate a tiny workload. Aim
for the cost of a handwritten sequence of calls into the same kernels.

Another user generates an image while live captions start on the same device.
The text encoder has finished, the denoiser may run dozens more times and
the image decoder has yet to run. The application needs a responsive audio
path. Pinning all three image components and their peak scratch allocations
for the whole request would throw away an important scheduling opportunity.

Both users benefit from the same rule.

> **Compile stable computation. Prepare reusable execution. Schedule dynamically.**

Resolve a decision as soon as its inputs are known. Keep the result only for
as long as those assumptions hold. A device can run a highly specialized
program while the host remains free to decide when to admit the next call.

## The whole system

**Follow one request.** The upper paths differ in who drives execution. They converge on the same component contracts. A bare graph client can enter at the session.

```mermaid
flowchart TB
  A["Application"] --> D["Direct SDK call"]
  A --> H["Optional Model Host"]
  T["Custom server or protocol adapter"] --> H
  D --> E["Engine and task driver"]
  H --> E
  E --> W["Workflow runtime"]
  W --> X["Encoder session"]
  W --> Y["Decoder session"]
  B["Graph caller"] --> Y
  X --> P["Provider execution plans"]
  Y --> P
  S["Scheduler"] -. ready work .-> W
  R["Resource Manager"] -. leases .-> P
  P --> C["Completion and state resolution"]
  C -. next step if needed .-> W
```

```text
                 Application / SDK / CLI / server / OS
                      |                       |
           explicit calls              packaged entrypoint
                      |                       |
                      |          workflow + bindings + assets
                      |                       |
                      |             validate and resolve
                      |                       |
                      +---------> ready component calls
                                          |
  graph + weights                         v
        |                        runtime scheduling <---- host policy,
  prepare eligible plans ------> choose and admit         pressure, load
        ^                                 |
        |                          bind invocation
        |                                 |
        |                        execute provider regions
        |                                 |
        |                       completion and publication
        |                              /        \
        |                          next call   caller / stream
        |
  resource services also govern admission, execution and retirement
  (budgets, residency, workspace, state stores and completion fences)
```

The arrows describe responsibilities. Preparation can be lazy, cached or
performed ahead of time. A direct session can run one region inline without a
workflow interpreter, request queue or state store. The same component can
participate in an offline package with a declared entrypoint and all required
assets. Importers resolve source formats before either path reaches execution.

For [v3 authoring](INFERENCE_METADATA.md#who-writes-the-program), direct
import and export share one checked assembly. A writer binds portable paths.
A reader checks the reopened artifacts. Both feed the same resolution
boundary. The Engine can initiate import without maintaining a second
definition of the model's programs.

| Concept | Question it answers | What survives a call? |
| --- | --- | --- |
| Graph | What values and effects does this computation produce? | Portable operations, typed ports and weight references |
| Component | What independently callable unit does the caller see? | Identity, contract and implementation references |
| Workflow | Which calls, dependencies, branches and publications are required? | Validated structure and resolved bindings |
| Executable | How can a target implement this work? | Prepared operations, guards and resource requirements while valid |
| Invocation | Which inputs, state versions and resources are bound now? | Only explicitly retained outputs, owners and completion obligations |
| State | What information flows across calls? | Committed logical versions under the caller or managed owner |

These are design concepts. Reuse the existing types that carry them. A
scheduler and a resource manager provide services across the table. They do
not need a new object per row, node or model.

## From a package to an invocation

An author describes the model once. NXRT selects an execution where the
requirements hold. An application developer can use the result without
reconstructing its graphs. These are three independently testable promises.

```text
  mobile app       browser / OS        CLI / server       custom host
       |                 |                   |                 |
  typed tasks       dynamic invocation   third-party facade    |
       +-----------------+-------------------+                 |
                         |                                     |
   application contract  inspect → resolve → prepare            |
                         |                                     |
   optional hosting      nxrt-serving manages model lifetimes  |
                         |                                     |
   invocation            direct call or stream + optional history
                         |                                     |
   orchestration         driver → workflow → component calls    |
                         |                                     |
   graph execution       sessions, plans, replay <--------------+
                         |
   providers             CPU / GPU / NPU / plugins

   shared services across these paths, as needed
   admission · scheduling · placement · memory · state · completion
```

This diagram follows ownership. The scheduling diagram above follows work.
An entry can invoke many graphs. A bare session requires neither a package
nor an application driver. Resource checks apply wherever resources are
acquired, including during preparation.

| Workload | Shortest useful route |
| --- | --- |
| Traditional classifier | Direct graph session → CPU |
| Live captions | Typed SDK → streaming driver → workflow → component sessions |
| Coding agent | Generation API → engine with explicit history → scheduled component calls. Tool use and compaction stay in the host. |
| Cloud serving target | Server admission → compatible batches → distributed plans → devices. The host can supply the scheduler. |

### Name objects by their lifetimes

| Name | What it owns or denotes | What reuse implies |
| --- | --- | --- |
| Inspected package | Candidate interfaces for a package identity | Discovery evidence. No device reservation. |
| Selection | Entry, contract version and resolved choices | A target for preparation. Recheck availability. |
| Prepared model | Resources and bindings for one selected interface | Amortized setup. Concurrency depends on its contract. |
| Graph session | Execution of a graph component | Reusable graph execution resources |
| StreamRunner | Execution owner for a prepared streaming driver | A new run can reuse setup without inheriting the previous user's state. |
| StreamRun | Input, output and control endpoints for one invocation | Ends with one authoritative outcome |
| History session | Explicit identity for committed state across turns | A subsequent authorized turn can continue the same history. |
| Turn | Engine transaction over participating state groups | Commit publishes a coherent cut. |
| Packet / publication | Transport unit / logical result | Neither implies a transaction boundary. |

“Prepared model” is a role. Rust's `ApplicationModel` implements the finite
application path with fresh private invocation state. A `StreamRunner<M>`
owns a prepared model of type `M` and serializes finite and streaming calls.
The managed workflow path can invoke the interpreter directly. Avoid a
universal base class or a requirement to construct every object in this table.

See [SDK design](SDK_DESIGN.md) for selection and ownership,
[streaming workflows](STREAMING_WORKFLOW.md) for delivery and
[the application chapter](../whitepaper/05a-applications.md) for the
public consumer test.

### Public consumers test these boundaries

Playground exercises the public SDK. OpenAI-compatible and NVIDIA NIM-style
routes exercise the public serving layer. Let protocol adapters translate
requests, delivery and connection lifetimes. Keep reusable driver, model
admission and execution semantics below the transport. Test the same task
through different callers and different tasks through one loaded package.
The [usage validation matrix](decisions/usage.md) distinguishes a router
fixture from an independent client and a real model run.

## Model hosting is optional

Applications describe the task. The Model Host shares execution resources.
The engine executes the model. The server exposes the protocol.

In the [target architecture](decisions/hosting.md), an application can
own a prepared model directly or register it with the existing Rust
`nxrt_serving::Runtime`. Managed callers share a registry, residency policy
and admission to ready work. A custom server and an offline voice assistant
can both use the library. Neither HTTP nor a background service is required.

A Resource Manager supplies budget authorities before loading. It can span
several hosts and direct engines. Resource groups retain compatible backing
and leases within those limits. Independent histories stay isolated. The
scheduler orders ready work. The manager grants leases against the
applicable limits. Execution owners report completion.

```text
 Caller intent → optional Model Host → ready work → Scheduler
                         |                              |
               estimated demand                    selected work
                         v                              |
                Resource Manager → lease ───────────────┘
                                      |
                             Engine → EP → completion
                                      |
                                retain or release
```

These decisions also compose independently. A direct caller can acquire
capacity without a queue. A static target can settle both at build time.
A plan estimates, a lease authorizes, and a fence proves when a device
has finished. See [decision rights and migration](decisions/hosting.md#breaking-changes-and-preserved-contracts).

## Language bindings and binary boundaries

Choose the narrowest public contract that serves the caller. A binary
interface belongs where independently built consumers need to meet.
Internal Rust boundaries can stay ordinary Rust APIs.

```text
 Swift        Kotlin → JNI        C / C++                Python       Rust
    \              |                /                      |           |
     generated C surfaces, selected by feature            PyO3         |
       graph     workflow      generation                   |           |
         |           |             |                        |           |
         +-----------+-------------+------------------------+-----------+
                    shared Rust APIs at the chosen level
                         |
              graph execution → EP plugin ABI → external provider
```

| Consumer need | Existing boundary | Keep behind it |
| --- | --- | --- |
| Load a graph and run tensors | [nxrt.h](../../crates/nxrt-capi/include/nxrt.h) | Graph planning, kernel selection and execution |
| Discover packaged entries and exchange workflow values or events | [nxrt_workflow.h](../../crates/nxrt-capi/include/nxrt_workflow.h) | Rust resolution, drivers, transport and transaction interpretation |
| Use generation-specific controls | [Workflow decoder operations](STREAMING_WORKFLOW.md) and [sampler example](../../crates/nxrt-capi/examples/custom_sampler.c) | Generation policy and algorithms |
| Bring a separately compiled execution provider | [Plugin ABI](EP_PLUGIN_ABI.md) | Provider-private lowering, layouts and kernels |

The [Workflow SDK](SDK_DESIGN.md#one-application-sdk) owns generation controls
and uses the same model and stream handles for explicit decoder bindings. Graph sessions and provider
plugins retain their independent roles.

The first three surfaces let callers enter NXRT. The plugin interface lets
NXRT call a provider. Keep these compatibility decisions independent.
[Text](../../crates/nxrt-capi/include/nxrt_text.h) and
[Hub](../../crates/nxrt-capi/include/nxrt_hub.h) are optional facilities.
A distribution can link multiple surfaces once. A language may expose
several levels, and each level need only implement the capabilities it
advertises. For example, [Python package calls](../../crates/nxrt-python/src/application.rs)
reach Rust directly through PyO3. They still owe the same observable behavior.

Before adding a C symbol, ask whether an existing value, descriptor or
stream can express the operation. A typed name alone seldom needs a new
symbol. A new lifetime, cancellation channel or data representation may.
Document ownership, thread access, completion, error retrieval and release
in the exporting crate. Keep plan internals, scheduler policy and Rust
object layouts private. Verify public behavior with independent consumers
of the shipped artifacts, including failure and cancellation paths.

## Model boundaries and execution boundaries

A model can contain many components. Default to one symbolic source graph
per graph-backed logical component. The same component can be called many
times, with different shapes, state and prepared implementations. Keep a
genuinely split import when its contracts require it.

```text
Logical components            One possible implementation

   vision encoder             ┌─────────────────────────┐
         ↓                    │ encoder + projector     │
     projector                │ one NPU executable      │
         ↓                    └───────────┬─────────────┘
         ↓                                ↓ transfer
      decoder                        GPU region
       ↑   │                              ↓
       └───┘ state feedback          CPU region
```

A component may span several regions. Conversely, joint compilation across
components is an optional optimization. Prove equivalence of observable
ports, numerical behavior, ordering, state transitions and publication.
Preserve externally visible outputs, cancellation points and required
scheduling boundaries. Include the cost of longer lifetimes and lost
scheduling freedom. Keep independent invocation available when that proof
or benefit is missing.

Prepare alternatives independently and on demand. Ten components with three
targets each give up to 30 component/target pairs before specialization.
Enumerating all 59,049 assignments would bake unrelated decisions together.
The scheduler still checks boundary compatibility and prices the whole path.

| Workload | Stable work | Live decision |
| --- | --- | --- |
| Tabular classifier | A single CPU graph and output bindings | Bind this sample and return scores directly |
| Vision and text | Encoder, projector and decoder | Skip unused modalities when the workflow allows it |
| Music generation | Conditioning, generator and audio codec | Choose a ready chunk subject to carry state and backpressure |
| Coding assistant | Decoder and optional draft or retrieval components | Resume after a tool result, verify a segment or serve another request |
| Speech pipeline | Independent ASR, language and TTS packages | Share a device budget while respecting audio deadlines |

### Sharing a device across packages

```text
microphone → ASR package → language package → TTS package → speaker
                 |                |                |
           ready audio       token steps       audio chunks
                 +----------------+----------------+
                                  ↓
                   shared admission and scheduling
                       /          |          \
                     CPU         GPU         NPU
```

Each package can have its own workflow, version and state. The application
connects their outputs. Admission sees the combined pressure even if the
packages were downloaded independently. For example, an audio deadline can
delay another prompt chunk without exposing either request's history to
the other. A package update must preserve in-flight owners until completion
or cancel safely before retiring them.

The application or an extension owns tool calls, context compaction and
conversation policy. A voice application decides what an interruption means.
The runtime supplies cancellation, scheduling and safe state boundaries.
Sharing a device or immutable weights grants no access to another request's
mutable state.

### Connect independent loads to the same authority

**Target.** An app or embedding host binds a Resource Manager
to each model load or preparation, including optional generation paths.
Its scope identifies the applicable budget authorities. It need not
own the models or implement a new scheduler. Independently loaded models
participate only when connected to those authorities. The diagram above
assumes that connection. Sharing a process alone cannot establish it.

[SDK entry points](SDK_DESIGN.md#several-models-in-one-application) and
[host arbitration](decisions/host.md#one-budget-across-independent-models)
separate today's concurrency control from the broader target.

## Where deployment decisions live

```text
model semantics + target constraints → legal plans and resource needs
                    │
  fixed firmware    ├─ build validates a static fit → linked call + arena
  shared machine    ├─ host delegates budgets → local runtime admits work
  distributed group └─ coordinator proposes a step → each participant admits
                                                    → execute and resolve
```

These are independent choices about **when to specialize** and **who
coordinates live work**. A cluster may run AOT binaries. Firmware with two
concurrent models still needs an owner for overlapping scratch. A direct
local call should need neither a broker nor a communication group.

| Boundary | What to prove before claiming support |
| --- | --- |
| [Fixed target](decisions/future.md#what-would-ship-on-a-microcontroller) | Link a bounded implementation and measure the actual target image, memory and timing. A minimal operator build alone proves less. |
| [Shared host](decisions/host.md#one-budget-across-independent-models) | Competing independently loaded models respect a common budget, make progress and stay isolated. |
| [Several devices or hosts](decisions/placement.md#who-admits-a-distributed-step) | All required participants admit a compatible step. Transfers complete and failure cannot publish a partial state update. |

Keep this choice outside the task API. Deployment tooling or host policy
selects a compatible target. A fixed firmware entry can expose a smaller
interface than the desktop SDK. Preserve the declared outputs, numerical
bounds and state transitions on the supported input domain.

The [deployment thought experiment](../whitepaper/extension-b-deployment.md)
gives a decision rule. Specialize a region where the assumptions can be
checked and expected reuse pays for preparation. Keep a live decision when
no fixed plan covers the supported range. A linked speech recognizer, an
AOT vision variant and a newly downloaded model can all need the same NPU.
The provider supplies a legal implementation and its requirements. The
host still arbitrates overlapping work. A cache hit cannot reserve memory.

See [reuse, invalidation and admission](decisions/future.md#which-result-can-we-reuse)
for the boundary between a stale implementation, a shape miss and a
temporary shortage.

## Three meanings of scheduling

Consider one diffusion request. The text embedding stays live through the
loop even if the runtime evicts the encoder's weights after its last use.

```text
prompt -> text encoder -> conditioning
                              |
                              v
initial latent ----------> denoiser -> solver step -> next latent
                              ^                          |
                              +------- more steps -------+
                                                         | done
                                                         v
                                                    VAE decoder -> image
```

1. **Algorithm.** The solver equations, timestep sequence, conditioning
   and RNG transitions affect the result. Preserve the declared computation.
   A faster queue cannot substitute another solver.
2. **Workflow.** The package or explicit caller supplies bindings, carries,
   predicates, effect order and observable outputs. Preparation resolves
   names to ports and slots, checks dependencies and identifies reuse
   opportunities. The current predicate, active rows and next state remain
   live. A specialized driver must honor the same contract.
3. **Runtime.** The host supplies priorities, deadlines, quotas and device
   restrictions. The runtime chooses among legal placements, schedules
   ready work and manages residency. EPs own kernel and device scheduling
   within admitted regions.

Portable metadata records required capabilities and semantic constraints.
Keep preferences in deployment configuration. A required device restriction
must be honored or rejected. A preference can yield to a cheaper legal plan.
A transfer is explicit in the lowered execution plan. Never serialize the
current machine's transfers, memory budget, page geometry or queue order as
portable workflow semantics. See [inference metadata and workflow design](INFERENCE_METADATA.md) and
[workflow policy components](../genai/WORKFLOW_POLICY_COMPONENTS.md).

### A reusable loop can be an optimization boundary

In the [target workflow design](INFERENCE_METADATA.md), a program can
call a [Workflow Function](../../specs/inference/FUNCTIONS.md). Preserve the
call and its executable body through preparation. A compatible runtime
can specialize a loop, optimize selected children or expand it completely.
An unfamiliar selector need not cost the decoder its optimized kernel.
The scheduler still admits work under current budgets. A function call
creates no implicit session, transaction or resource reservation.

## How much compiler does a provider need?

**Compile the orchestration inside a stable region. Reuse the kernels.**
The outer workflow and resource decisions retain their own lifetimes.

```text
portable graph -> required ingress and validation -> candidate regions
                                                          |
                          +-------------------------------+--------+
                          v                                        v
              shared recognition and proofs                provider compiler
              optional rewrites on private graph           or vendor library
                          |                                        |
                          +---------------> checked executable <---+
```

Keep two representations at this boundary, the graph and the executable.
Use the existing graph for progressive rewrites. An EP can [choose among four routes](FUSION.md#choose-how-to-execute-a-region)
for different regions. It can dispatch standard nodes, emit a typed private
call, bind a source region directly to kernels without changing the graph,
or compile a partition. A provider may use its own internal IR. Ordinary Rust
functions can express pass order. Add an abstraction only when it removes
more complexity than it introduces.

- **Recognize before rewriting.** A proof for a projection can describe
  weight orientation, bias broadcasting, accumulation and observable
  rounding. CPU packing and GPU library selection can reuse that proof.
  Check larger patterns before changing the reader counts they rely on.
- **Keep implementation choices local.** For `MatMul → Add → SiLU`, a
  provider may bind a GEMM epilogue directly if intermediate reads and
  rounding allow it. A reusable fused contract may justify a private op.
  ISA, tile size, packed weights and thread count usually belong in kernel
  preparation. Avoid multiplying graph operators by those choices.
- **Separate legality from profitability.** An optional rewrite can decline.
  Verify the final region, ordered ports, effects, versions, resource needs
  and guards before committing it. A failed candidate leaves the source
  intact. Only compare legal candidates. Include conversion, synchronization,
  memory traffic and compile amortization in the comparison.
- **Plan storage with the kernel.** Prefer writing directly into the final
  destination when the kernel authorizes it. Last use alone cannot prove
  safe overwrite of a borrowed input, shared view or pending asynchronous
  read. A different kernel may win by avoiding a layout copy or scratch.
- **Specialize at the smallest useful scope.** If only the row count changes,
  one prepared projection can choose GEMV or GEMM. Replan a region when its
  layout or workspace changes materially. Specialize a whole graph only
  when a wider decision warrants it.

These lessons draw on MLIR's [conversion legality](https://mlir.llvm.org/docs/DialectConversion/),
[canonicalization](https://mlir.llvm.org/docs/Canonicalization/) and
[bufferization](https://mlir.llvm.org/docs/Bufferization/). No common JIT,
dialect stack, schedule language or search engine is required. A provider
can use code generation when it improves its own implementation.

## Prepared execution without freezing the request

**What survives a call?** Cache the reusable plan. Bind current inputs and state anew, including on a replay hit.

```mermaid
flowchart TD
  M["Logical component"] --> A["Portable graph"]
  A --> V["Validate eligible variants"]
  K["Cached or packaged plans"] --> V
  F["Current shape, effects, device and limits"] --> V
  V --> G{"Compatible plan?"}
  G -->|yes| B["Bind fresh invocation and acquire leases"]
  G -->|no| L["Prepare legal fallback or specialize"]
  L -->|validated| B
  L -->|unsupported| U["Report unmet requirement"]
  B -->|admitted| E["Execute or replay"]
  E --> R["Resolve effects and retire after completion"]
```

For CPU, the reference point is a handwritten call sequence using the same
kernels. Start with the executor's existing node plans, prebound kernel
cache, shape memoization and last-use information. Inspect what remains on
the hot path before adding machinery.

```text
prepared region (reuse subject to owner and concurrency guarantees)
  checks      shape range, strides, numerical mode, resource generations
  steps       kernel + input/output slots + scratch offsets
  storage     alignment, aliases, last uses and capacity
                         |
             +-----------+-----------+
             v                       v
        invocation A            invocation B
        inputs A, state A       inputs B, state B
        writable lease A        writable lease B
```

Conceptually the executor checks the region guards, binds the frame, calls
the prepared steps and publishes completed results. A synchronous CPU step
can use slots to rebind addresses each time. Never cache a caller's borrowed
pointer across runs. CUDA Graph replay may require pinned addresses and
explicit invalidation. An NPU may accept one opaque compiled program. A
thread-affine handle stays on its owner. Share immutable preparation only
where the backend permits it.

Move invariant work out of the per-node loop. Keep a dynamic step at a
data-dependent shape, branch or routing decision and resume prepared work
after it. Check the guards before any observable effect. After a partial
submission, honor the transaction's recovery and retry rules before any
re-execution. Replaying computation never replays an old state transition.

For CPU, measure dispatch separately from worker coordination. Reusing a
worker team across a region can save repeated fork/join costs. Remove a
barrier only if the partition and dependencies prove each worker has all
its inputs. Bound concurrency and idle spinning under shared budgets.
Neither a second interpreter nor a mandatory persistent pool follows from
this design.

### Example: one decoder, several plans

A prompt, a tool result appended to existing state, one sampled token and
several verification candidates can all use the same symbolic decoder.
Segment length does not identify the operation. Bind the actual positions,
valid lengths, state versions and requested logits rows. A last-row
optimization must preserve every requested verification or scoring row.

A growing logical KV length can be a parameter while physical capacity
stays fixed. A new page, changed adapter, incompatible layout or retired
capture may require a fresh binding or another plan. Never use a different
cache entry per token solely because the logical cursor advanced.

For supported native state, graph ports carry typed opaque values and
successors. Managed slots relate calls, groups coordinate recovery and a
transaction publishes the authorized updates together. Check store support
for the actual cut, including coupled convolution, recurrent and RNG state.
A shared weight or component identity alone cannot authorize handoff.
See [state operations](STATE_OPERATORS.md) and [stateful inference](../state/STATEFUL_INFERENCE.md).

### Where a stateful device window ends

A pure materialized program can use `DeviceCompiler` and
`DeviceExecutable` to execute its checked register plan. A streaming
decoder has an additional obligation. A subscriber can stop after the
first publication even when the device has evaluated a second step.
The V3 decoder participant therefore owns the stage and publish calls.
Its Native backend can prepare a connected graph through the session's
provider and retain a private successor until the next publication.

```mermaid
flowchart LR
    A["Committed state and input"] --> B
    subgraph P["One provider invocation"]
        B["Forward and selection"] --> C["Token and state feedback"]
        C --> D["Next forward or target verification"]
        D --> E["Candidate states and publication bound"]
    end
    E --> F["Host checks control and accepted prefix"]
    F --> G["Commit and publish"]
    F --> H["Discard uncommitted suffix"]
    G --> A
```

The backend composes the actual edges. It shares immutable initializer
owners, keeps symbols local to each component and requires a complete
provider claim. The function name alone cannot establish eligibility.
A declined graph can use the individual components before submission.
After submission, a failure must follow the normal rollback path.

On the optional two-step path, ordinary selection computes an EOS bound
and masks feedback on the device. A second state can be used only for
the original state version, input token and sampling draw. Speculative
selection computes a prefix length and correction or bonus token on the
device. The Host retains the exact proposal state through the anchor,
applies accepted target rows and advances only the consumed random draws.
An EP can split either graph into several command buffers. Measure calls,
commands, transfer sizes and throughput separately. See the
[device verification measurements](../benchmarks/device-verification.md).

## Dynamic scheduling and resource ownership

Resolve placement at the cheapest safe boundary. Retain a good choice
while its guards and resource grants hold. Avoid a global search per token.
A pressure notification, higher priority request, shape change, device
loss or invalidated artifact can trigger reconsideration.

```text
ready invocation -> check current plan ---- fits ----> admit and bind
                            |                               |
                       reconsider                           v
                            |                         submit and complete
                      price legal choices                   |
                            |                         publish or abort
                   choose and retry admission,              |
                   queue or report constraint         retire after last use
```

For example, when captions start during diffusion, first consider releasing
idle encoder resources. At the next safe step, compare keeping the current
plan, using a smaller workspace variant, moving work or waiting. Count
transfer, repacking, synchronization and lost cache locality. Check
numerical equivalence, state compatibility, available capacity and the
deadline. Prefer staying put if switching costs more than it saves.
If migration is impossible, respect the host's queue or refusal policy.
Never silently reset the latent, RNG or model history. An indivisible
device call may finish before another request can run.

| When | Responsibility |
| --- | --- |
| Preparation | Report capabilities, costs and resource needs. Account for any retained compiled or packed artifacts. |
| Admission | Check isolation, current grants and peak live storage including handoff. Reserve required capacity before side effects. |
| Execution | Lease buffers and queues, track cross-stream completion and isolate concurrent writers. |
| Retirement | Release pins after completion. Retain compatible idle resources within budget or reclaim under pressure. |

A plan requiring 512 MiB of scratch does not automatically own 512 MiB
forever. Keep tensor lifetime, workspace loan, mapping and physical backing
distinct. A mapped idle workspace stays charged. Evict only after outstanding
uses and captured address dependencies retire. Share compatible immutable
weights once per backing and account for replicas and derived packs.
Budget large resources at admission without per-element accounting.

Default to on-demand preparation and bounded reuse. Warmup and optional
targeted AOT artifacts can move preparation earlier. Validate source and
constant identity, target, compiler/ABI compatibility, numerical options
and guards before reuse. Rebuild on a miss where permitted. Explain the
incompatibility if deployment requires a specific artifact. Never distribute
live request state, addresses or ownership grants as compiled code.

### When the next resource is uncertain

A diffusion workflow can expose the next decoder before its inputs are
ready. In a mixture-of-experts layer, the next weight demand becomes
certain only when the router runs. Both cases can use optional preparation
under the same resource budget. Required work must retain a path to progress.

```text
Preparation       prove legal regions, kernels and weight ranges
                                 │
Between windows   admit residency and replica changes ◄── measured stalls
                                 │                             ▲
Per dispatch      resolve actual routes → compute → combine ───┘
```

In the [MoE design](decisions/moe.md), prediction can start a transfer.
Only the model's route authorizes a contribution. An execution provider
can keep a fully resident layer fused or use a prepared dispatch table
without involving a host scheduler on every token. A model that benefits
from neither prediction nor adaptation needs no predictor or history.

### Which scheduling choices must always be safe?

[Executable protocol models](../../specs/tla/README.md) let the scheduler
choose any eligible device. A device can have free lanes yet lack a replica.
Two individually affordable grants can leave no device able to finish a
request. A new placement can accept work while old readers still own
buffers. Check these cases before comparing latency or throughput.

The implementation must expose the action at which authority changes.
For instance, after a partition, a coordinator may reject old results and
retry against separate storage. Old memory stays charged until completion
or isolation. A timeout alone cannot return it to the pool. See the
[trace mappings and proof boundary](../../specs/tla/REFINEMENT.md).

## Questions for a design review

- Would a direct stateless classifier have to pay for this capability?
- Which facts are invariant across calls, and what invalidates each one?
- Can the decision stay inside a kernel, a region or a component?
- Who owns the live resources, and what proves they can be reused?
- If the optimized path declines, which legal path remains and what will
  the caller learn if none does?

## Implementation boundaries

| Starting point in this tree | Direction and evidence required |
| --- | --- |
| [Component contracts](../genai/AUTHORING_GUIDE.md), [Native execution](NATIVE_ONLY.md) | Compare a direct call with the same component inside a package. Check bindings, state and outputs at every observable boundary. |
| [EP preparation](EP_GRAPH_PREPARATION.md), [fusion](FUSION.md), [placement](../execution/HETEROGENEOUS_PLACEMENT.md) | Preserve source ports and compare optional rewrites on/off. Joint component compilation and live placement changes require separate proofs. |
| [Node plans](../../crates/nxrt-executor/src/selected/mod.rs), [dispatch](../../crates/nxrt-executor/src/selected/dispatch.rs), [CPU workers](../../crates/nxrt-ep-cpu/src/decode_spmd.rs) | Compare current execution, prebound steps, planned scratch and worker reuse separately. Check guard misses, changed addresses, cancellation and concurrent owners. |
| [Resource limits](RESOURCE_LIMITS.md), [parallel serving](../server/PARALLEL_SERVING.md), [CUDA capture](../execution/CUDA_GRAPH_CAPTURE.md) | Exercise tight budgets, interleaved models, graph invalidation and safe fallback. Report cold preparation, warm latency, tail latency under contention, throughput and retained bytes. |

Use real workloads alongside small dispatch tests. Compare identical kernels
and precision to isolate scheduling overhead. Check the next invocation
after recovery to expose hidden state drift. Require a measurable benefit
on the target before making a more complex path the default.

See [how much runtime a deployment needs](decisions/future.md) for the
trade-off between ahead-of-time specialization and live scheduling.
