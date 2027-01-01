# EP-owned graph preparation

See [the runtime design](RUNTIME_ARCHITECTURE.md#how-much-compiler-does-a-provider-need)
for the boundary between graph rewrites, kernel choices and prepared regions.
A provider can bind an existing implementation directly. A new tile size,
ISA or weight pack alone does not require a new graph operator.

## Authored graphs

First-party importers and graph builders use `nxrt_ir::TARGET_ONNX_OPSET`
(29) for the standard ONNX domain. This covers Mobius, its GGUF function
bodies, PyTorch import and generated expert subgraphs. Dense Linear layers
use Gemm with the original weight layout. Custom domains keep their own
versions.

An external ONNX model retains its declared operator semantics at ingress.
A missing import on a newly authored graph gets the authoring default when
serialized. This default does not convert an existing model. Use explicit
conversion tooling to upgrade imported models.

## Native inference

Choose providers, numerical requirements and placement constraints. Sessions
validate the source and [lower eligible Microsoft operators](MICROSOFT_DOMAIN_LOWERING.md)
at ingress. They retain authored imports for placement. Each Rust EP receives
a private candidate through `ExecutionProvider::optimize_graph`. The default
hook leaves the candidate unchanged. A failed ordered probe cannot change
the graph seen by its successor.

The pre-release session keys `optimization` and `opset_conversion` are removed.
Omit them for inference. Unknown keys fail at build time. To create a converted
model, use [ONNX conversion tooling](ONNX_RS.md) before session construction.
For an explicit CPU comparison use
`builder.execution_provider(nxrt_session::CpuExecutionProvider::unfused()?)`.
This skips optional portable passes. CPU still prepares required operator
versions and selects kernels, so it does not guarantee reference arithmetic.

EPs can compose portable folding, dead-node elimination and fusion through
`nxrt_ep_ops::optimize`. A provider implementing only the current schema
converts privately. Export preserves serializable boundaries, and a priced
region must retain the work used to select it. Matching uses source node IDs
and ordered boundary values even when an EP expands a node into several ops.

An eligible flat Host graph can use a closed cover
if an exact source-node pin assigns a live call to a compile-only owner.
An ordinary Host peer can supply a compiler fork if needed. When all
eligible Host providers are compile-only, pins may name any source nodes
or be omitted, including when exclusions leave just one provider.
The cumulative portable expansion audit charges every call. All nodes,
including other custom-domain operators, still need eligible region offers.
If the compiled cover declines, ordinary function legalization still
provides the fallback diagnostics.

Ordered Host placement can also retain live calls beside independent custom
operators without pins when eligible compilers offer a complete cover after
the same expansion audit. This includes a compile-only Host primary with a
configured CPU fallback. A single compile-only provider can also cover the
graph with several regions after declining ordinary whole-graph preparation.
Provider order and whole-graph priority still apply.
Without a configured or provider-declared fallback, the implicit CPU cannot
form a split on its own. The sole compile-only Host path preserves legalization
diagnostics but skips standalone classification when the legalized source
needs no compatibility leaves. When ordered compile-only Host providers
decline an audited cover, the configured CPU can likewise begin whole-graph
preparation without a standalone classification if legalization leaves no
compatibility operators.

## Derived weights

An EP may call the bounded evaluator in `ExecutionProvider::prepare_weights`.
The default makes no request. CUDA and ungoverned AMD accept their private
candidate. Exclusive QNN can fold before compilation. For a direct Host
fallback QNN asks its partitioner which consumers it owns. A veto propagates
through shared derivations. The evaluator stages the result and verifies
ownership again with the new initializers before committing. Failed proof
leaves the source intact. HTP preserving Float32 with fallback and nested
staged accelerators retain the original program.

The evaluator excludes control flow and public outputs, preserves standalone
widening casts consumed by kernels, and caps extra materialization at 64 MiB
above dead initializer storage. CPU expert placement keeps original bank
views for its own preparation passes.

## Shared expression recognition

`nxrt-optimizer::expression` supplies read-only proofs to the Mobius graph
audit and portable passes. The audit runs on authored graphs before any
rewrites. The test harness owns comparison scopes and source parameter names.
An optimizer match alone does not grant permission to remove a value.

- `SimplifyViews` bypasses private same-dtype casts and proven identity views,
  then composes private transposes. An exact Shape of the same tensor works
  for symbolic dimensions. A peer with the same rank is insufficient.
- Constant folding resolves static Shape spans, selected axes and Size. It
  preserves unresolved dimensions and distinguishes scalar and vector indices.
- `StandardOpFusion` checks activation and projection patterns against opset
  policy. Explicit narrow rounding and escaping intermediates remain visible.
- `ShareExpressions` numbers deterministic expressions in dependency order.
  Exact attributes, missing input slots, versions and value contracts matter.
  Only small anonymous inline numeric constants can share initializer storage.
  Public results, lexical captures, named weights and mutable defaults remain
  independent.

Offline `standard_fusion_passes` runs sharing last. Providers using
`standard_fusion_passes_with_rules` choose their own sharing point. CPU runs
it after standalone compute fusions because changing fanout earlier can break
a private projection, normalization or state pattern. Keep folding-only mode
independent of these optional passes.

## Provider API

Use `onnx_std::pipeline::GraphPipeline` on a validated graph in its owning
scope. The source stays borrowed until a stage needs a private copy. Select
versions per domain and apply canonicalization only where the consuming
compiler accepts padded signatures. A provider can inspect the current graph
between stages and stop on any error.

```rust
let converter = onnx_std::VersionConverter::for_runtime();
let ready = onnx_std::pipeline::GraphPipeline::new(source)
    .convert(&converter, onnx_std::OpsetDomain::Standard, 29)?
    .canonicalize(onnx_std::canonical::Canonicalization::ALL)
    .infer_shapes()?
    .finish()?;
let source_region = ready.claim(&matched_node_ids)?;
```

An explicit `fuse` consumes a closed replacement. Each new node projects to
the union of its original nodes. A general `pass` accepts an IR optimization
pass and context, including constant folding. Such a pass can arbitrarily
recycle arena IDs. Treat its scope as indivisible and use `claim_whole` on
the selected partition, even if it folded entirely to initializers.
Use `nxrt_ep_api::source_region::SourceRegionView` for boundary validation
and convex partitioning. It uses only the Rust graph and is available with
the ORT bridge disabled. The plugin bridge exposes the same view as
`OrtGraphView` with additional plugin discovery methods.

A source claim is a set of source nodes and SSA input/output IDs. Providers
must still validate executable support and order ports according to the
source ABI. Inline subgraphs must be indexed before partition projection.

### IR belongs to ingress. Opsets belong to providers.

```text
ONNX source ──┬── source IR / inspection / round trip (authored versions)
              └── loader ──┐
programmatic NXRT graph ───┴── execution IR (DEFAULT_IR_VERSION)
                               │   original operator imports and overrides
                               ├── EP A keeps its supported opsets
                               └── EP B converts its private candidate
```

Execution preparation normalizes the graph before provider probes and
partitioning, even for custom domains and graphs without operators. The same
conversion handles in-memory graphs, embedded graph attributes, indexed
subgraphs and retained function bodies. It checks all version declarations
before editing inputs. Crossing IR 4 removes immutable initializer inputs.
Overridable defaults from IR 4 onward remain inputs. An unversioned native
graph already has modern semantics and uses the current IR for cache identity.
A future declaration alone does not reject an otherwise supported model.
Source-preserving reads and model metadata retain the original declaration.

Use `nxrt_loader::DEFAULT_IR_VERSION` for the execution IR and
`OpsetDomain::latest()` for a provider that chooses the latest operator
revision. Loading does not perform an opset upgrade. A provider may run
`current_domain` or `current_opset` on a private candidate. These preserve
IR and publish only successful conversions. For explicit tooling,
`GraphPipeline::upgrade_ir` shares the loader's transactional IR conversion
and composes with `GraphPipeline::convert` without modifying the source.
This does not rewrite model files or training graphs.

## Native provider integration

P0 [#4049](https://github.com/justinchuby/nxrt/pull/4049), P1
[#4051](https://github.com/justinchuby/nxrt/pull/4051) and P2
[#4054](https://github.com/justinchuby/nxrt/pull/4054) established the
ownership rules, generated schema facts and private graph pipeline.
P3–P6 in [#4056](https://github.com/justinchuby/nxrt/pull/4056) moved preparation
into placement. [#4059](https://github.com/justinchuby/nxrt/pull/4059) replaced
the policy query with the Rust hook. [#4063](https://github.com/justinchuby/nxrt/pull/4063)
moved basic folding into the same hook.

| Entry point | Default behavior |
| --- | --- |
| Native CPU | Convert the standard domain to opset 29 unconditionally, then call `nxrt_ep_ops::optimize::standard` for per-domain conversion, folding and portable fusions. Refresh inferred facts through `GraphPipeline`. |
| Native CUDA, AMD GPU and ANE mixed | Run node admission and kernel creation through `nxrt_ep_ops::current_node::route`, which converts each node privately to opset 29 and declines a node whose conversion adds nodes or operands, so another provider runs it. CUDA and AMD fold and fuse at authored versions with `nxrt_ep_ops::optimize::fold_and_fuse` and separately allow accelerator weight precomputation. CUDA fallback restores the pre-rewrite graph and runs the replacement provider’s own optimization code. |
| Drift, ANE and MLX | Receive the source graph like every other provider. Each converts a private copy to opset 29 with `nxrt_ep_ops::optimize::current_opset` inside its own claim and compile entry points and maps claims back to source nodes, so a decomposition is never split. Drift's per-node kernels and graph-op claims convert one node at a time like CUDA. Match GGUF and projection patterns before applying literal attribute defaults to the private region. The Drift plugin checks the resulting executable partition against the original boundary. |
| QNN | Exclusive QNN requests supported private upgrades. Mixed QNN matches the source. |
| Default provider hook | Keep the source versions and topology. |
| External plugin | No new C ABI dependency and no declared capability. The host hands every plugin the source graph and never converts on its behalf; a plugin that implements fewer versions converts privately, as Drift, ANE and MLX do. Source discovery preserves each returned region and its ordered boundary. Preserve the existing composite contract for dedicated fallback boundary passes. Keep fallback compute fusions after plugin claims. Never inherit the fallback's native optimization passes. |
| Ordered and heterogeneous placement | Give each ordered probe an independent source candidate. A provider that cannot prepare its candidate reports `OptimizerError::RequiredRewrite` and the probe moves to the next provider. Mixed priority placement selects convex offers from each EP before querying the next EP for uncovered nodes. The selected partitions must cover each source node exactly once; their membership determines node ownership. Prepare each extracted partition with its IR, domain imports and ordered ports intact. |

The configured CUDA Device plugin can privately lower a closed tensor
region before leaf admission. Ranked symbolic ports require caller-supplied
extents, input-bound output symbols, and leaf kernels whose output shapes do
not require tensor payloads. Discovery and compile check the same boundary
and run the lowered kernels through the existing partition runner. The provider
retains unchanged immutable source initializers and seals them together with
conversion-introduced literals at compile time. Neither becomes a caller port.

The configured AMD Device plugin can opt into host-governed HIP allocation
for pointwise graphs. Immutable initializer payloads are sealed in governed
device storage before compilation publishes an artifact. It can privately
lower a closed legacy region containing `Unsqueeze` when conversion supplies
inline axes. The HIP leaf checks shape from that immutable proof and does not
read axes back at invocation. This profile does not admit graph-backed kernels.

Rust source-region discovery checks members and ports against the same source
graph without reordering them. Offers can overlap; only the selected cover
must be disjoint, complete, and schedulable. Mixed execution checks its selected
ports against source dependencies and graph outputs before ordering regions or
planning transfers.
Host plugin placement with CPU fallback applies its existing region cost
threshold after discovery and before compilation. Declined offers do not
allocate plugin execution artifacts; strict and staged Device policy is unchanged.
Native mixed priority placement selects complete offers provider by provider.
The leaf compatibility adapter offers convex regions among still-uncovered
nodes; the host retains the ordered ports and does not regroup selected offers.
Graph-backed offers still require a matching mixed-region execution contract,
and cost-aware placement still uses its existing assignment policy.

The CPU cdylib exposes only compiled regions, including singleton offers.
Its leaf descriptors still validate dtype and opset admission inside the
plugin; the host does not need ORT's optional kernel registry callbacks.
For closed Host regions, the CPU compiler can privately upgrade standard
ONNX and bind introduced helpers without changing the model's opset or
external ports. Discovery and compile use the same lowering proof; an
unproved rewrite does not replace the ordinary plugin program.
Keep the in-process CPU implementation for allocation, reference execution,
and existing Native session paths while migrating the default graph provider.
Before switching that default, preserve managed strings, dynamic and mutable
ports, control-flow state, and caller-owned resources across the new boundary.

CUDA releases provisional capture pins and permits another recording only
after the owning thread settles the active recording. A stale token or
an abort of an idle slot cannot disturb another owner's active capture.
The Native executor's owned capture interface also declines providers that
expose only legacy slots. It does not synthesize an owner or generation
for a slot-scoped backend.
Configured CUDA fixed-pair replay owns its native executable with the
recording, not in a provider slot registry. The host can order and drop
independent recordings. Releasing one keeps the others and their stream valid.
The executable keeps both the binding-issued workspace view and its backing
owner, releasing the view first after stream completion.
The same detached recorder can return an owning set of ordered CUDA
segments. The caller supplies context-validated pins and replays the
segments in order around any eager work. A stream's admission prevents
overlapping registered capture and graph submission without serializing
submission threads. Dropping detached handles and unfinished prefixes during
another capture defers their retirement, including the pins and runtime,
until capture settles. An explicit reset declines before synchronization
if a registered capture is active or pending. A failed segment cannot
publish a partial set.
Native providers accepting capture must return a sealed executable.
Session installations require a thread-safe `SharedDeviceGraphExecutable`.
A fixed Device sequence uses the same `DeviceGraphExecutable` interface
on its recording thread. Its completion receipt owns the executable and
bindings until the stream is fenced.
CUDA's in-process handle owns one exact generation,
so replay does not resolve a mutable slot. The existing token still orders
binding retirement and revokes that generation, even if a stale handle
remains live as a Rust object. CUDA's external plugin ABI negotiates an
optional executable tail, while older hosts and plugins keep token replay.
CUDA's factory callbacks retain provisional buffer pins until the exact
recording settles. A rejected finish does not clear the recording, and a
factory whose work cannot be settled refuses teardown rather than freeing
its buffers.
The host leaves a failed capture attempt armed until the backend confirms
recording shutdown. It declines to eager execution only after retiring the
attempt; when cleanup cannot be confirmed it reports an error and keeps the
retirement token attached to the affected bindings.

CUDA's closed Device-region lowering can use immutable reduction axes
introduced by an opset upgrade. The shared shape planner checks the exact
initializer owner, and the compiled kernel consumes the proven axes without
a device-to-host read. Runtime axes do not gain that proof.
For non-last-axis `Softmax-11`, CUDA can also fold a conversion-introduced
static `Shape` into the literal used to restore the result's rank. The
converter's origin map limits this required preparation to its own helpers.

`ExecutionProvider::optimize_graph` receives a private mutable graph and an
IR pass context. The host calls it for every candidate during preparation. The default implementation leaves the graph unchanged.
An EP that wants only version conversion can call
`nxrt_ep_ops::optimize::upgrade(graph, ctx, self)`. The legacy Native CPU
leaf path calls `nxrt_ep_ops::optimize::require_current_opset` instead, which
is required for execution. A compiled
CPU Host root upgrades and prepares its own candidate, including when CPU is
one choice in an ordered provider list. Other EPs convert privately: a
per-node EP routes each node through `nxrt_ep_ops::current_node::route`, and an
EP that compiles claimed regions converts a private copy inside `claim_graph`,
`admits_whole_partition` or `compile_claimed_partition` with
`nxrt_ep_ops::optimize::current_opset`. It checks inferred facts on the
converted topology for concrete conflicts with the source ports, even if a
symbolic refinement prevents publishing those facts under the existing port
contract. Each provider applies its own admission checks. The optional
`onnx-passes` feature in `nxrt-ep-ops` supplies the shared native helpers.

CPU plugin factories created for a foreign host leave Native's persistent
decode-pool default alone. Their unscoped kernels do not use that pool unless
the caller explicitly enables it; Native kernels keep their existing worker
policy even when both CPU variants are linked into one process.

The in-process Host compiler can lend nonempty, fixed-width, statically shaped
output buffers to a straight-line tensor body for one certified synchronous
invocation. It checks the compiled output ports and rejects overlapping
destinations before running the body. Empty, dynamic, forwarded, and
control-flow outputs require kernel-owned storage.

The linked CPU provider can opt in to compile-only Host region placement
with `CpuExecutionProvider::with_host_region_compiler`. It exposes selected
region artifacts to the executor, not its leaf registry. The private CPU
fork shares the original worker and allocation context and upgrades the
region without changing the source graph. Governed execution lends the
outer executor's prepared resource envelope to the compiled body; binding
the same initializer sources again preserves that envelope's identity.
An ordinary Native session can select this provider when it compiles a
complete Host cover. It prefers caller-sized regions, then offers remaining
byte-addressable numeric regions with kernel-owned outputs so sizes can vary per
invocation using Native shape and dispatch rules. Native CPU `NonZero` can
publish its actual `INT64` coordinate extent through that path. If private
lowering infers different symbols for a kernel-owned output, the Host runner
checks the actual result against the original ordered port shapes, including
shared dimensions and declared bounds, before publication. A claim declines
this relaxation if any changed source symbol also needs validation outside its
ports. Caller-provided outputs and Device regions still require their existing
exact boundary proofs.
Mixed Host placement continues to require caller-sized outputs.
For explicitly selected CPU graphs, the private Host body inherits the
caller's rewrite limits. A constant-folded result retains its output slot and
is copied from its immutable backing into the verified non-overlapping caller
buffer before any internal consumer runs. After checking the complete source
offer, the selected compiler may retain immutable initializer operands that
are private to the region and borrow the caller's exact admitted bytes.
The parent omits those runtime slots and removes the now-unreferenced
declarations. Public or shared weights and mixed Host inputs stay runtime-bound.
The enclosing selected session supplies overridable initializers on every run,
using the model default only when the caller omits the input.
Selected kernel-owned Host bodies can use the native control-flow runner for
`If`, `Loop`, and `Scan` with byte-addressable tensor ports and captures.
The compiler rejects nested managed values, runtime artifacts, and stateful
random streams in its offers and rechecks prepared child graphs before
dispatch. It validates actual geometry against the source ports before
publishing results. Caller-buffer bodies still require straight-line computation.
A straight-line kernel-owned body may also use private tensor sequences and
optionals. The source and compiled ports must still be tensors, including
ports whose managed result kind is inferred from its producing operator.
If a whole owned Host offer mixes these temporaries with control flow and
declines, discovery tries closed flat and control-flow groups before
singleton offers. It does not split a managed dependency across region ports.
Selected straight-line tensor regions can own random streams under an exact
executor scope. They keep stream state across shape changes, but a compiled
stateful artifact cannot be reused in another executor or replace a stream
in an inherited logical inventory. Portable state capture does not yet
include these private streams.
Incomplete covers or portable export requests decline before any source
nodes are replaced. An operational failure compiling an accepted region is
reported to the caller, not retried on the next provider. An eligible session
with an initialized linked CPU provider and typed tensor ports probes one
complete Host region, even when the caller explicitly selects the provider.
This applies to files, encoded models, and IR with its original weights.
The session requests the root through the same provider hook rather than
looking for a particular implementation. Providers without a complete
Host offer decline the probe.
The default probe does not replace an installed graph compiler or an explicit
routed expert policy. The compiler checks the tensor ports and private graph
bodies when deciding whether to offer the root; the session chooses when to
request a whole program. The whole source can contain
disconnected components; ordinary mixed-region discovery still partitions them
separately. The offer describes node-produced ports, while the root can also
return caller inputs and initializers in their original output order.
Symbolic dimensions, initializer defaults, tensor
control flow, and portable state for top-level or nested random streams
remain part of the session interface. Straight-line roots can resolve unknown
tensor ranks from the current invocation; roots with nested bodies still
require known ranks at the public ports. Straight-line roots may also keep
fixed-width tensor sequences and optionals private; public ports must still
be tensors. The session adopts the compiled executor as its root instead of
wrapping it as an opaque node, preserving graph inspection, bindings, and
sibling executors. If the offer lacks coverage, the original
standalone single-provider build runs unchanged; the root probe does not
try partial regions. Flat root programs also support managed string tensor
ports through the ordinary executor. Strings in nested graphs, container
ports, explicit providers, and export builds are unchanged.

For example, implement this method on a concrete Rust EP to use the same
pipeline as native CPU on its private graph.

```rust
fn optimize_graph(
    &self,
    graph: &mut nxrt_ir::Graph,
    ctx: &nxrt_ir::graph_rewrite::PassContext,
    _execution_resources: Option<&std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    _scope: nxrt_ep_api::GraphPreparationScope,
) -> nxrt_ir::graph_rewrite::Result<()> {
    nxrt_ep_ops::optimize::require_current_opset(graph, self.name())?;
    nxrt_ep_ops::optimize::standard(graph, ctx, self)
}
```

Custom pipelines must respect `ctx.required_only()`, `ctx.folding_only()`,
`ctx.preserves_opsets()` and `ctx.requires_serializable_graph()` for optional
rewrites.

`Canonicalization` also implements the IR
`OptimizationPass` interface for existing provider pass lists. Apply it to a
private scope. Optional input and output padding remain independent because
some kernels inspect physical operand counts.

The host validates source structure before placement. Versioned checks run
after automatic conversion and before folding. An ordered raw candidate may
decline BF16 TopK-23 while a later candidate can safely upgrade it. A
complete Host cover proves placement on the original graph. The EP must
preserve its boundary and execute every claimed source operation.
Export suppresses optional upgrades even in mixed partitions.

## Native compiled graph replay

**Replay is conditional.** A stable source region can still need new bindings or preparation. A provider may decline capture and execute prepared steps.

```mermaid
flowchart TD
  A["Prepared steps and current bindings"] --> B{"Replay supported and safe?"}
  B -->|no| E["Submit prepared steps"]
  B -->|yes| C{"Capture guards still hold?"}
  C -->|yes| D["Replay with validated bindings"]
  C -->|no| F["Rebind or rebuild before use"]
  F -->|ordinary route valid| E
  F -->|new capture validated| D
  D --> G["Wait for completion before releasing uses"]
  E --> G
```

A compiled partition belongs to the session graph that uses it. Two sessions
can bind different binaries with identical graph names through one provider.

```text
EPContext occurrences -> resolve and group by source and bytes
                      -> EP.bind_context(graph, context, session_guard?)
                      -> one private node per occurrence
                      -> normal preparation and kernel dispatch
```

The executor checks ordered ports and stages every replacement before
rewriting the graph. References inherit their primary's target and require
an unambiguous source and partition name. The explicit provider-level
`load_context` API can change the active context. Session binding keeps this
state untouched. ORT plugin providers continue to own their compile passes.

For QNN, select one compiled node from `session.graph()` per exported
partition and pass its `qnn_graph_name` as `partition_name`. Export reads
the pinned kernel's context. Restore requires QnnSystem metadata to verify
the backend, named graph, positional tensor types and static dimensions.
Provider validation outputs stay internal. Each executable holds the
restored context until its last use. The vendor still checks device support.
This path requires a matching compiled artifact. Automatic replanning on
a cache miss requires a separately available source graph.

A session can opt into replay sharing through its weight group. QNN checks
the exact group owner, provider namespace, live runtime and target tags.
It validates the requested graph and ports on every bind. A SHA-256 digest
of the whole binary identifies all its named graphs. Only static context
tensors, directional graph I/O and graphs without updateable tensors qualify.
Incomplete tags or uncertain tensor roles keep the binary private.

Each session leases the binary independently of the provider's compiler
context. Live users of one graph synchronize access to its execution buffers.
State slots, candidate outputs and publication rights stay with the caller.
Cancelling a completed forward discards that candidate without invalidating
a sibling session. The group evicts the binary on its last session release.
Its encoded byte count does not measure physical device residency.

## Verification and retained paths

Direct kernels and plugins which keep the original revision validate it.
Prepared siblings and the mixed coordinator skip repeat portable preparation.
No graph conversion runs in token execution.

The following measurements cover the #4056 implementation, before #4059
and #4063. The ignored `graph_preparation_cost` release test builds a 64-node opset-11
Relu/Softmax chain and checks its outputs against the legacy flattening
semantics. The reference was 3b06eb036 with the identical test. The candidate
was rebuilt from 508dc6d8a after the export and accelerator policy checks. The machine reported Apple M5 Ultra (Virtual). ORT was unavailable.
Both graphs compiled to 72 nodes. For the final build, five ABBA blocks ran
serially under the default `tq run` queue. Each of ten processes per arm
used five warmups and 30 builds with 20 timed executions per build. Values
are medians of process medians, with ranges. RSS uses macOS `/usr/bin/time -l`.

| Metric | Reference | Provider-selected |
| --- | --- | --- |
| Build, ms | 2.560 (2.537–2.621) | 2.583 (2.511–2.722) |
| Execution, µs | 23.558 (23.320–23.968) | 23.558 (23.216–24.404) |
| Median process maximum RSS, bytes | 17,571,840 | 17,375,232 |

The timing ranges overlap. This small CPU test cannot establish a throughput
gain or predict GPU behavior, large-model memory or multi-provider placement
cost. Projection, normalization and routed MoE tests cover fusion behavior
separately. Hardware-specific kernels require their respective device suites.

### Verification scope for #4056

- Native session tests passed 580 cases with 30 ignored. The current
  three-partition regression keeps the source at IR 9. The routing graph
  and all partitions use the current IR. Both simulated accelerator partitions
  keep opset 17 while CPU selects its current opset. The test checks two
  transfers and byte-identical output.
- CPU library tests passed 2,903 cases with 31 ignored in a serial run.
  The native Bitwise dispatch assertion failed once under concurrent tests
  and passed on its own and in the serial suite. No kernel change was made.
  Executor, EP API, loader, ONNX tooling and plugin library tests passed.
- CUDA library tests passed 914 cases with 62 ignored. The GPU test targets
  compiled. The coverage inventory and parity profile now include existing
  ML registrations. Drift passed 103 cases with 118 ignored. The Linux-only
  AMD GPU provider and tests passed cross-target checking and Clippy for
  x86_64-unknown-linux-gnu. These are host and compile checks. No CUDA,
  ROCm, Metal, ANE or QNN hardware result is asserted.

## Measuring fusion on identical graphs

This section describes the current implementation. The
[fusion target architecture](FUSION.md) tracks the migration from the central
test catalog to provider-local registration and optional discovery. Today
`--list` reads the compiled catalog and cannot prove device availability.

Use the opt-in Cargo feature `fusion-ablation` in Rust tests. A control
clones the source graph and passes an `Ablation` to a fresh provider. The
candidate passes the default policy to the same provider factory. Keep
folding, view simplification, required lowering and memory planning active.
A Reshape is a data operation and cannot serve as an optimization barrier.
In particular, the optimizer and Mobius audit recognize private static
Reshape round trips after resolving both literal shapes independently.

```rust
use nxrt_optimizer::ablation::{Ablation, Fusion};

let single = Ablation::default().without([Fusion::AffineMatMul]);
let group = single.without([Fusion::PackedBias, Fusion::PackedSwiGlu]);
let all_enrolled = Ablation::ALL;
```

### Registering a fusion path

Declare shared IDs in `nxrt-optimizer/src/ablation.rs` and private IDs in
the owning provider's `src/fusion.rs`. The diagnostic-only
`nxrt_optimizer::fusion_rules!` macro generates local constants for direct
selections and a catalog. The header lists shared rules explicitly, for
example `Rules, "example", [LocalSwish, PackedGather];`. Omit unimplemented
passes. Family-only entries cannot be selected with `--exact`.
The provider attaches its own pass descriptors
with `with_registry(Rules::RULES)`. Each pass uses its stable name within
that registry. Register the ordered list with `policy.register(&mut passes)`,
use `policy.run` for individual passes and stage speculative compiler work
with `policy.staged()`. Use `propose` before consuming producers and `changed`
when the lowering survives. Publish a partition and its observations after
successful compilation. Preserve fallback when a choice is disabled.
Mandatory lowering, cleanup and opaque compilers remain enabled.

CPU, CUDA, AMDGPU and ANE accept `with_ablation`. Drift uses
`open_provider_with_ablation` and QNN uses its configuration. Only enabled
adapters can list rules. The catalog includes eligible families and portable
tools. Use the session report to establish what actually ran.

MLX and independent host plugins can opt into the
[V1 diagnostics extension](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h).
Use `--ep mlx --library PATH` or `--ep NAME --plugin --library PATH` with a
trusted library. Query zero lists descriptors. Before building each session,
the host sets `nxrt.fusion.v1` with a unique positive ID and disabled
owner/name pairs. Query that ID while the session is alive for counters and
committed partition plans. The host copies the data before releasing the
library. An absent callback makes the experiment unsupported. Production
plugins need no new entry point.

On Linux, use a trusted first-party AMDGPU library built with
`fusion-ablation`. List the strict Device catalog without initializing HIP.

```sh
cargo build --locked -p nxrt-ep-amdgpu --features fusion-ablation
cargo build --locked -p nxrt-bench --features fusion-ablation --bin nxrt-bench
target/debug/nxrt-bench ablate --ep amdgpu --plugin --library target/debug/libnxrt_ep_amdgpu.so --list
```

For a static model, replace `--list` with `--device 0 --model model.onnx
--fusion amdgpu-fuse-swish-mul --exact --verify-only`. The default mode
uses HIPRTC when available. Select `--amdgpu-profile masked` for region
recording or `--amdgpu-profile aggregate` for cooperating projections,
recurrent and shared-mask calls. Both arms must run on the same strict
Device profile. A source graph without a supported unfused Device path
cannot substantiate a speedup. The private partition inside the plugin
is separate from the session graph exported by `--verify-reload`.

Use `--fusion owner/name` to disambiguate names. The default disables family
alternatives. Add `--exact` to disable just the selected sites. An explicit
unmatched request fails validation. The all sweep uses exact selections.

### Comparing plans

```sh
cargo build --release --locked -p nxrt-bench --bin nxrt-bench --features fusion-ablation
target/release/nxrt-bench ablate --ep cpu --list
target/release/nxrt-bench ablate --model net.onnx --fusion Activation --verify-only
tq run target/release/nxrt-bench ablate --model net.onnx --fusion all --runs 15
```

Add `--verify-reload` to qualify the active graph after the comparison.
The command appends a `reloaded` JSON record only after a new session
reproduces the graph calls, execution plan and exact output bytes.
Inspect the control status separately. An explicit request can produce
a successful reload record and still exit with an error. For example,
a provider may decline the disabled graph to keep packed weights bounded.
A completed control with no verified change must still pass the requested
output checks. Neither control qualifies for timing. A run error or
failed reference check can abort before replay.

The [replay check](../../crates/nxrt-bench/src/bin/ablate/reload.rs)
compares top-level wiring twice, after decoding and after execution.
It numbers edges from the ordered public ports and then each call's
ordered slots. Repeated uses share a number and absent slots stay empty.
Export may name an anonymous edge. Existing names and initializer roles
must survive. Boundary checks include tensor dtype, rank and static
extents. They do not establish symbolic dimension equivalence, nested
graph identity or equality of all attributes and weight payloads.

Optional graph rewrites are disabled on reload. Physical compiler choices
stay available. The check serializes the final graph with inline weights
in memory, so use bounded fixtures. It requires host-readable output
tensors and does not measure replay latency. A plugin whose internal
lowering is opaque can only demonstrate replay of its visible graph.

Use `--feedback sequence.json` for a fixed-shape state trajectory. The
manifest maps input names to previous output names. Frame zero uses
ordinary model inputs. Subsequent frames can replace any non-state
input. Unspecified non-state inputs retain their original seed values.
Every frame requires one raw little-endian file per output, relative to
the manifest. File sizes follow the concrete first-run dtype and shape.
For example, a model with one state result can use

```json
{
  "state": {"past": "present"},
  "frames": [
    {"outputs": {"present": "expected-0.bin"}},
    {"inputs": {"position": "position-1.bin"}, "outputs": {"present": "expected-1.bin"}}
  ]
}
```

Each arm feeds its own returned tensors forward and compares all outputs
byte for byte, regardless of tolerance. The fresh session repeats the
same sequence when reload is requested. For timed sequences `default_ms`
and `disabled_ms` are medians of sums of Session run times across
`feedback_steps` calls, including the seed call. The benchmark prepares
bindings and reads outputs outside the timer. Validation between calls
can affect subsequent cache behavior. The startup report still measures
only the first invocation. Use bounded fixtures with host-readable
outputs since all reference frames stay in memory.

Use `ablate-cuda`, `ablate-amdgpu`, `ablate-drift` or `ablate-ane` for the
corresponding direct adapter. Supply a trusted `--library` for Drift or MLX,
or an SDK directory for AMDGPU or QNN. Select `--backend htp` or `gpu` for QNN.
Build MLX separately with `fusion-ablation`. ANE uses a CPU host and controls
only its own passes. Availability depends on the hardware and EP profile.

`all` sweeps individual observed rules. `all-off` disables optional rules
together. Comma-separated names or groups form a single arm. Disabling a
family also suppresses its registered alternatives. Use `--exact` to isolate a single site as in the `all` sweep. Explicit requests fail if the arm cannot be verified. Supply dynamic dimensions
with `--shape ids=1,128` and representative little-endian data with
`--input ids=ids.bin`. Defaults are deterministic floats and zeros for other
types. Both sessions see the same source graph and inputs.

JSON lines distinguish pass attempts, proposals, changed invocations and
skips. A skipped pass can be filtered at registration. A proposal alone
does not prove a committed rewrite. The benchmark requires different final plans and
evidence the requested rule was skipped. Internal compiler choices also need
two distinct nonempty partition reports. The benchmark then checks output
shape, type and values before timing. Unsupported, unverified and unmatched
cases carry no speedup claim. Timings alternate execution order after warmup.
Speedup is disabled median divided by default median. The activation estimate
covers the session memory plan only. Vendor compiler internals remain opaque.

The `rules` array describes the requested control. `observed_rules`
lists disabled sites with a committed default change and a
corresponding skip in the control. A grouped result measures the whole
group. It cannot attribute a speedup to each member. Empty partitions
and blank operations contribute no compiler evidence. A control with
any disabled site still reporting a committed change is unverified.

Timed results include `default_startup` and `disabled_startup`. Each
records three wall-clock observations in milliseconds.

| Field | Scope |
| --- | --- |
| `provider_ms` | Construct the selected EP after discovery. |
| `session_ms` | Build the session on an already cloned graph and weights, including eager compilation. |
| `first_run_ms` | Run the parity inputs once, including deferred provider work. |

The default startup is measured once per invocation and reused across
controls. Model loading, catalog discovery, input generation and report
import are outside these intervals. Caches can carry across sessions.
For kernel compilation alone, collect the provider's own trace separately.
`default_ms` and `disabled_ms` remain medians after the indicated warmup
count. Verification-only, mismatched and unverified arms omit timings.

For the packed CPU probe, run from the checkout root under the default
shared queue. For CUDA add `gpu-tests` and select `packed_fusion_cuda_release_ab`.

```sh
tq run cargo test --release -p nxrt-session --features fusion-ablation \
  --test packed_fusion_perf -- --ignored --exact packed_fusion_cpu_release_ab --nocapture
```

The fixture has inline weights, one target and one output. Reject fallback,
different devices, quantized activation preferences and missing or duplicate
target operators. Check output shape, dtype and numbers before timing.
Inspect both printed plans for downstream changes. A difference measures
the whole resulting execution chain, including host output reads. CUDA
64-row prefill is an A/A control. When the unfused path cannot execute
with the same semantics, report the comparison as unsupported.
