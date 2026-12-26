# EP-owned graph preparation

## Authored graphs

First-party importers and graph builders use `nxrt_ir::TARGET_ONNX_OPSET`
(29) for the standard ONNX domain. This covers Mobius, its GGUF function
bodies, PyTorch import and generated expert subgraphs. Dense Linear layers
use Gemm with the original weight layout. Custom domains keep their own
versions.

An external ONNX model retains its declared operator semantics at ingress.
A missing import on a newly authored graph gets the authoring default when
serialized. This default does not convert an existing model. Use the
conversion policies below to upgrade imported models.

## Session options

Use `SessionBuilder::option` to limit portable graph rewrites. The defaults
are `optimization=all` and `opset_conversion=auto`. Each Rust EP chooses its
passes in `ExecutionProvider::optimize_graph`, which the host always calls on
the provider's private candidate. The default implementation
leaves the graph as received after ingress. External plugins need no ABI change.

| `optimization` | Before placement | Shared native helper on a private candidate |
| --- | --- | --- |
| `all` | Apply explicit strict conversion if requested, then [lower eligible Microsoft operators](MICROSOFT_DOMAIN_LOWERING.md). | Try permitted upgrades, fold constants and eliminate dead nodes before and after portable fusion. |
| `basic` | Skip ingress lowering. | Fold constants and eliminate dead nodes. Preserve opsets and skip portable fusion. |
| `none` | Skip ingress lowering. | Skip every optional rewrite. The hook still runs so a provider can make the graph executable. |

- `opset_conversion=auto` lets the shared helper try `ai.onnx` 29 and
  `ai.onnx.ml` 5 independently under `all`. A declined upgrade preserves that
  domain on the candidate. Export suppresses automatic upgrades.
- `opset_conversion=none` pins authored versions. For example, use it with
  `optimization=basic` to keep bounded folding on CPU without upgrading.
  Explicit placement can select closed covers on that authored source when
  the eligible Host providers are compile-only. Excluded standalone Host
  providers do not take part. On eligible flat Host graphs without runtime
  compatibility operators or live model-local calls, a required compile-only
  owner can cover authored custom source, and a pin to a compile-only provider
  can use a compiler fork from an ordinary Host peer. Required private
  lowering does not change the source imports.
  Governed Device providers and their registered compile-only Host compiler
  can likewise offer a complete cover of the authored graph, ignoring
  excluded registrations without renumbering provider slots. Exact pins
  can also fix every node to that compile-only Device/Host pair. If the
  Device declines a proposed grouping, it can offer smaller closed cuts
  for the same pinned nodes within the existing probe budget. Complete
  pins still charge portable Host function expansion cumulatively and
  exempt only Device calls whose native retention is verified. A fixed
  compile-only Device owner can offer a complete cover even when other
  registered providers have standalone kernels.
- `opset_conversion=strict` requires `optimization=all`. The session checks
  conversion against the configured providers before placement and fails
  the build if it cannot complete the upgrade. Subsequent passes keep those
  imports. For a controlled compile-only Host cohort with exclusions, that
  check uses only eligible providers. An eligible exclusive primary still
  supplies the evidence alone. A caller-fixed compile-only Host owner can
  supply that evidence on flat source with independent custom operators;
  all nodes still need a complete cover. See [conversion semantics](ONNX_RS.md).

With `auto` or `none`, an eligible flat Host graph can use a closed cover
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

All levels retain structural validation, required partition handling and
provider-specific compilation. Ahead-of-time folding remains compatible with
the existing bounded folding in the native helper. The runtime never runs
that helper globally on behalf of a provider. The levels limit only optional
rewrites. A provider that implements one operator revision, and so cannot
execute the source graph, converts it in its own hook regardless of level.

## Migration plan

## P0 — Establish ownership

Document these boundaries here and in the crate instructions. Inventory session construction, provider queries, heterogeneous fallback, plugins, nested graphs, shape replay and export. Keep schema interpretation and version changes in ONNX tooling, reusable passes in compiler libraries and provider policy in the EP. Keep the EP API independent of concrete providers.

## P1 — Canonicalize by schema

Expose independently usable, idempotent passes for optional inputs, optional outputs and static attribute defaults. Resolve the actual operator revision using the domain import and node-local override. Represent omitted optional slots as None, including trailing slots. Preserve positional holes, variadic lengths, captures and actual zero-length tensors. Never fabricate a required argument. Preserve unknown domains, function references, explicit values, dynamic defaults, and attributes whose absence has meaning. Test omitted, empty and explicit forms against one another.

## P2 — Share the pipeline and track origins

Allow providers to compose conversion, normalization, inference, bounded constant folding, dead code elimination and fusion. Keep domain targets independent (standard 29, ML 5). A target import resolves each operator to its own schema revision. Convert IR features separately from operator versions. Never upgrade by editing a version number alone. Support source matching before preparation. Keep optional rewrites such as axis resolution, constant normalization, commutative ordering, identity or cast elimination and function inlining conditional on semantic proof.

Track source node sets and boundary values through decomposition, helpers, folding and fusion. Use scope-local identities. Return claims in source coordinates. Reject partial decompositions and changed boundary contracts. Declined or failed speculative work cannot leak changes to another provider. Preserve weight backing and avoid graph copies during execution.

## P3 — Migrate CPU first

Use an explicit provider policy and the shared tools. Verify legacy Softmax, OneHot negative indices, reductions, Clip, Split, DFT, mixed types, string Equal, dynamic shapes and fusion parity. Retain a source path where conversion cannot preserve behavior or loses provider support. Keep strict, disabled and EPContext paths distinct.

## P4 — Migrate other providers

Exercise CUDA, Drift and other first-party providers with explicit choices. Keep unmodified third-party plugins on the source form. Match before lowering when the provider needs the original topology. Ensure a composite provider cannot impose a fallback's changes on its own claims. Test competing providers, control-flow captures, whole-graph claims and EPContext serialization.

## P5 — Remove default global rewrites

Remove session-owned automatic upgrades and global fusion. Keep public optimization settings as constraints on opted-in pipelines. Preserve required ingestion, structural validation, metadata inference, execution and explicit export contracts. Verify a no-op provider observes source imports, optional slots and attributes. Check that failed claims and retries see the same source.

## P6 — Retire duplication and verify

Remove obsolete checks and legacy paths only where every supported entry point has equivalent coverage, including eager calls and disabled conversion. Review the final dependency graph and documentation. Run focused tests at each stage, then native suites with ORT unavailable, formatting, lint and platform checks. Compare preparation time, execution, memory and fusion coverage against the source path. Serialize local performance runs through the default tq queue. Report skipped hardware checks separately. Record reviewed merges and remaining limitations here.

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
A source claim is a set of source nodes and SSA input/output IDs. Providers
must still validate executable support and order ports according to the
source ABI. Inline subgraphs must be indexed before partition projection.

New runtime graphs do not need an ONNX IR version; they still declare the opsets
that define their operators. Exporting a new ONNX model defaults to IR 14. ONNX
ingress retains the source version for legacy interpretation and round trips.
`upgrade_ir` is opt-in and supports inference graphs from IR 3 through 14.
Crossing IR 4 removes immutable initializer declarations from formal inputs;
modern overridable defaults remain inputs. This API does not rewrite model
files or training graphs.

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
| QNN and providers using the default hook | Keep source versions and topology for their own matching and compilation. A provider can still request custom passes. |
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
The Native segmented executor retains a sealed replay executable when the
provider supports it. CUDA's in-process handle owns one exact generation,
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
IR pass context. The host calls it for every candidate at every optimization
level. The default implementation leaves the graph unchanged.
An EP that wants only version conversion can call
`nxrt_ep_ops::optimize::upgrade(graph, ctx, self)`. The legacy Native CPU
leaf path calls `nxrt_ep_ops::optimize::require_current_opset` instead, which
ignores the caller's limits because it cannot execute without it. A compiled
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
Both `auto` and `none` can request the root. The `none` policy suppresses
optional opset updates, not the compiler's required lowering.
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
pipeline as native CPU under both enabled levels.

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
rewrites. Accelerator weight precomputation
separately requires host and provider permission.

`Canonicalization` also implements the IR
`OptimizationPass` interface for existing provider pass lists. Apply it to a
private scope. Optional input and output padding remain independent because
some kernels inspect physical operand counts.

The host validates source structure before placement. Versioned checks run
after automatic conversion and before folding. An ordered raw candidate may
decline BF16 TopK-23 while a later candidate can safely upgrade it. Ordinary
placement checks explicit strict conversion against the configured order
before placement. When conversion can use only one provider and it requires
closed Host regions, the offers for changed nodes within a scope must be
disjoint and schedulable together. This check does not require offers for
unchanged nodes. One validated offer covering all changed nodes that lack
singleton offers is sufficient without searching combinations.
An exact whole Host offer on unprepared standard source can prove changed
nodes inside its private control-flow bodies without querying those bodies
as standalone graphs on that provider. This also works in a compile-only
Host provider order without a configured fallback.
After strict conversion, explicit placement controls can select a closed
cover from an eligible compile-only Host cohort on the converted source.
Those compilers must preserve the converted opset imports. On unprepared
standard source, when exclusivity or effective exclusions leave one eligible
compile-only Host owner in a Host-only order, the conversion evidence comes
from that owner alone, even if excluded registrations support standalone kernels.
Other cases still use the configured provider order before region placement.
Opt-in compiled Host placement proves provider coverage
by selecting a complete cover of the converted source instead of probing
changed nodes individually.
Export suppresses automatic upgrades even in mixed partitions. The host
optimization level caps portable passes. Provider-specific compilation,
required boundary handling and state legalization keep their own contracts.

## P6 verification and retained paths

Keep source-version checks for direct kernels, unconverted plugins,
unproven conversions and callers selecting `opset_conversion=none`. The
automatic converter checks only the current candidate. Only explicit strict
conversion can report changes across the configured provider order.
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

- Native session tests passed 580 cases with 30 ignored. A three-partition
  test retained opset 17 on both simulated accelerator partitions while the
  CPU partition selected 29. Disabling conversion kept all three at 17.
  Both runs preserved IR 9, two transfers and byte-identical output.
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
