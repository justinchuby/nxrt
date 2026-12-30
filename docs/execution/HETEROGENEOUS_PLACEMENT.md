# Heterogeneous CPU+CUDA Placement

> Automatic heterogeneous placement is enabled by default for eligible
> static top-level graphs. Set `NXRT_HETERO=0` to disable numeric splitting
> across providers.
> Native CUDA requests with top-level managed strings still attempt mixed
> placement when CPU fallback is allowed. `NXRT_REQUIRE_CUDA=1` rejects CPU
> placement.

## What exists today

Native sessions use one `SessionPlan`. Its `NativeRegions::drive` loop
activates Native workspaces, advances batches and retires completed steps.
A single Native executor can bind the caller's ports directly through
`IdentityPorts` without allocating a routing table. `RoutedPorts` maps
ports and tracks intermediate values for multiple regions or even one
opaque Device invocation. Both implement `RegionSchedule`.

`nxrt-session::hetero` plans topologically ordered convex partitions.
`HeterogeneousPlan` determines node assignment, partition boundaries and
cross-provider transfers. Each program step references a Native executor
or carries a prepared Device invocation. The shared loop preserves the
provider's submission strategy. Binding a direct port, projecting a port
into a region and recording a Device sequence still require different
ownership proofs.

Explicit assignments enter `SessionBuildEnvironment::build_assigned`
directly. For ordered search, `session_build::ordered` tries whole
registrations first, then `OrderedRegions` considers mixed covers.
`build_native` handles Native candidate admission for all three modes.
Only a clean coverage decline can lead to `replace_declined`, which
compiles the authorized replacement once against the original source.

Ordered Device probes share the session's immutable graph. A selected whole
or mixed Device cover keeps that same source through compilation and execution.
Candidates that need mutable preparation still get an independent graph.
The public Device entry points that borrow a graph take an owned snapshot
when they have a cover to bind, so the caller can release the original.

Ordered and constrained placement classify the current source before choosing
a cover. Standard and custom operators without live calls can skip standalone
probes for closed providers. Live calls require a function audit. A prepared
artifact or EPContext in the same scope takes precedence so its provider can
report binding errors. Expansion produces a new snapshot with its own checks.

Automatic, ordered and assigned placement check the source load limits before
probing standalone operators. Without live model-local calls they borrow
the graph, including any unused function catalog. Live calls get a private
working copy for lexical inheritance and bounded expansion. Only expansion
changes the node IDs used by a placement plan. Execution uses the expanded
snapshot when present and otherwise keeps the session's original graph.

The session owns a distinct identity and keeps the original allocation
provider for session-level grants. It reads the legalized graph and canonical
weights from the mixed plan. No empty CPU graph is compiled. Native statistics
and workspace diagnostics come from real regions. Their local value IDs are
private, so the primary-buffer visitor does not report them as source values.
A persistent binding can target an individual Host region.

A routed plan keeps recordings on the thread that owns the execution lane.
This also applies to a single opaque Device region. On a healthy routed plan,
`try_capture_with_device_bindings` returns a graph-level `NotCapturable` before
running the step. Callers may execute once with the same inputs and bindings
or retain an `execution_lane` for region replay. Calling `replay_device_graph`
without an installed graph is an error. Only `DeviceGraphReplayResult::NotExecuted`
permits a retry after a replay request. A retired executable may already
have completed the step.

A whole replay and a replay with eager segments both wait for the final
submission and consume its validation receipt before returning success.
Only eager runs with persistent outputs may defer validation to an output
read. A launch failure revokes the schedule immediately. The executor
retires the executable after the same fence, including when an eager suffix
finished a changed control-flow branch. If completion cannot be confirmed,
keep the bindings alive until reset succeeds.

On a routed plan, capture, replay, reset and changes to lane recordings
first resolve outstanding transfers and Native validation and check Device
fences without opening a stream. A completion failure takes precedence
over reporting a missing graph and blocks the retry. A clean routed reset returns `false`
because there is no session recording to retire. Call `reset_device_graph`
on the execution lane to retire every installed recording in that context.
It resets the session graph for direct plans. For routed plans it checks the
same completion boundary and verifies that all selected sequences belong
to the lane's exact recording stream. One runtime reservation covers every
release, including sequences separated by Host regions. A foreign stream
or refused reservation leaves all recordings installed. Fixed addresses,
pending recording requests and sibling lanes survive the reset.
To retire one region recording, call `retire_fixed_sequence_capture` on its lane.
Enabling or disabling fixed sequences, retiring a region and requesting
recapture check the same completion boundary before changing lane state.
If a sibling loses a fence on a shared runtime these calls return an
error, even for an already retired region. Dropping the lane remains
possible and does not clear runtime quarantine.

BlockQuantizedMoE traffic observation requires a direct plan and its
original Host arena. Arming checks the workspace assignment before
touching the graph or counters. The observer borrows the plan for
preparation, warmup, bound execution, capture, replay and reset. It
keeps the request exclusive until the counters are disarmed.

### Persistent engine bindings

At executor construction a provider can request eager shape snapshots
for device graph capture. This keeps the final resolved shapes and binding
signature instead of memoizing the eager decode plan. Capture still checks
the exact bindings and kernel eligibility. Scoped bindings never seed a
later call. Without this request a memo miss leaves no capture snapshot.

Decode, the single-trip inline sibling, verification and paged readers
use the same bound forward policy. Each keeps its own warmup and recording
phase. A capture decline disables further recording for that owner and
runs once with current bindings. A replay that completed and retired its
graph consumes the step and requires warmup next time. Only a retirement
before submission permits a new eager forward to warm the next recording.
A submission error never permits an automatic retry.

Verification retains its recapture limit. A paged reader requires every
output to be bound, including on the eager path. Its ports remain unavailable
after a failed launch or download. Rebuild the reader before another upload.

### Interleaved verification

`execution_lanes_with_verify` returns a primary lane and a verification
lane. Routed plans share the selected program, ordered ports, release
schedule, original weight store and stateless Device invocations. Each
lane records on its own stream. Retiring a recording or dropping a lane
releases only its resources. A failed fence still quarantines the shared
runtime.

Workspace preparation, dispatch and recording operations settle outstanding
transfers and check each distinct Device runtime before reserving scratch
or executing any region. A previously lost fence on a later Device region
therefore blocks even the first Host writer on retry. Separate runtimes on
the same registration and ordinal remain independent. This check opens no
stream and grants no submission rights. Each actual submission still checks
its runtime. A failure during the current run can leave earlier writes
visible, so publish candidate state only after the entire run succeeds.

The program indexes input names, required arguments and exclusive boundary
ports once. Persistent bindings reuse the region-local port names. Each
context owns its argument positions and symbolic dimensions. Each invocation
binds current shapes and storage. A rejected bind clears both tables and
leaves the other context unchanged.

Typed map arguments use the same name, key type, value type and duplicate
checks for direct and routed calls. A routed `run_outputs_with_maps` binds
each caller map to its source value before dispatch. Host regions can consume
it with `DictVectorizer` or `CastMap`. Only their tensor results cross
device boundaries. A forwarded map keeps its declared output position.
This does not enable intermediate map transfers or arbitrary container ops.

Verification, single-trip Scan specialization and fixed append share one
preparation boundary. Before reserving storage they check the original Host
arena, settle outstanding transfers and validation, and reject quarantined
Device calls. Only then do they check the primary plan for implicit node
state, including nested graphs.
One sibling builder reserves the Host headers once for the admitted layout.
The first Native executor fits inline. A spilled vector needs space for all
its Native executors. A Device-only cover still needs routing storage.
Verification and state inspection traverse the same ordered mapping of
Native executors to source regions. Each executor can reuse a certified
source or must recompile from its own selection. A compiler error cannot
trigger new placement. A changed region count or ordered port list rejects
the context before installation and releases its funding.
The session checks rebuilt executors again before recording a graph or
warming boundaries. Direct and routed plans both require a complete, empty
inventory because a rejected step cannot roll back an implicit cursor.
The same inventory checks apply to single-trip Scan specialization so a
switch from prefill to decode cannot restart a hidden random stream.
A routed decode sibling specializes visible Native Scan bodies in place
in the region order. Its new executors retain caller-provided outputs and
must preserve ordered port names, types and shapes. Opaque Device programs
keep their original claims. If no Native body can be specialized,
`enable_decode_inline` returns false.
The primary writer's in-place authorization stays private. Bind a separate
verification output.
Use `session.bound_program(ProgramTarget::Verify)?` for one-shot execution
without retaining a lane. The same borrow supports workspace preparation,
eager submission, capture and replay on `Main`, `DecodeInline` and `Verify`. An unprepared target
fails before accessing the caller's bindings. Resetting an absent target
returns false and leaves the other recordings intact. When CUDA grows KV,
each program reserves its workspace on first use after growth. Verify does
this with its padded ports installed. A failed reservation remains pending
for retry even if the next call fits the new KV capacity.

### Host fallback

When a mixed plan needs a compiled Host fallback, the session either uses
the configured provider's compiler or asks it for a compiling fork of the
same execution context. The fork must retain the device and resource domain;
a configured fallback is never replaced with an independently funded CPU.
Automatic and ordered Host discovery prepare that fork only to complete
a partially covered graph. With no accepted region from the preceding
providers, the runtime keeps the ordinary whole-provider policy.
After whole attempts decline on eligible flat Host source, the ordered path
can use private compiler forks from multiple requested providers to complete
a prefix of closed offers. On source without live calls, a prefix of
standalone-capable compilers can also let the next requested provider
compile the complete tail. If that fork cannot finish, ordinary discovery
retains that provider's standalone priority. A leading provider such as
Native CPU can also use a fork to offer the prefix when a later compile-only
provider can finish the cover. The planner prepares each fork only when work
reaches its slot and stops discovery once the cover is complete. Requested
forks contribute only compiled offers. On sources without live calls,
a complete installed prefix is reused without a second discovery pass or
preparing any forks. If the requested providers cannot finish a cover that
uses a requested fork, an eligible Host fallback can complete it in its
original slot. The implicit CPU only completes covers with work from more
than one requested provider.

Ordered and controlled discovery apply the same resource check to Host
registrations. With prepared execution resources, the registration and its
private compiler must share the model domain of those resources. A configured
fallback can complete the plan under that same condition. An unused implicit
CPU outside the domain cannot take over publication. Without prepared
resources, the fork trial cannot introduce a governed allocator.

Automatic and ordered placement use the same priority selection as explicit
planning. Classification can select direct ports without checking static interiors.
For a split, the session checks whether each selected claim permits extraction.
A closed region can recover an indivisible claim or a symbolic interior.
An invalid tensor boundary never authorizes that retry. All admitted splits
go directly to the session plan builder.

On a flat source without live calls, ordered discovery can finish a split
entirely with standalone regions. When the original provider list has
already offered its kernels in priority order, the session keeps the
selected regions, checks graph-backed claims and builds them directly.
A filtered provider list or a skipped compiler's standalone kernels cannot
establish that order. Those cases keep independent discovery available.

The planner queries the fallback only after the requested providers have
had their existing recovery opportunity.
Each requested fork can retry its own overlapping offers to finish the
remaining work before a lower-priority provider is queried.
An exclusive provider queried before any work is retained must offer a
complete single-provider cover. Its incomplete offers cannot block a later
provider. Once work is retained, an exclusive provider cannot reserve part
of the remainder in ordered Host discovery.
A declined compiler or cover leaves the original ordered fallback path
available; the new trial does not select a whole-provider replacement.
Flat sources with live model-local calls may use this trial after a
cumulative portable-expansion audit. Providers still offer regions on
the original calls. A failed audit leaves existing load-limit diagnostics
in charge. If an audited Host-only compile-only cohort declines with no
authorized whole fallback, placement still legalizes live calls for shape
validation. When the legalized source contains no compatibility operators
or remaining calls, it returns the primary decline without standalone
classification; the implicit CPU cannot win alone.
For automatic CUDA fallback, a raw-source coverage decline in that case does
not veto required CPU graph preparation. A viable mixed placement still
cannot silently run whole CPU.
After all ordered providers decline, an unsupported raw-source operator also
does not veto an explicitly configured whole fallback. Legacy boundary
incompatibility can decline a provisional split only when the executor
explicitly rejects the caller-provided boundary of an extracted region.
Automatic and ordered candidates check those ports before compiling any Host
offers. Selected plans and verification contexts propagate the same refusal
as an error. Failed rollback, missing handlers after admission and other
build failures always stop the build.
Automatic and ordered Host covers retain the same source graph and
initializer store from discovery through compilation. A declined cover
returns the untouched source to ordinary placement.
With retained work, a Host plugin can query uncovered source cuts even if
it offered nothing on the full source. New offers must reproduce the same
ordered claim at Compile. Projected cuts keep immutable initializers in the
source boundary without promoting them to graph inputs. One discovery
runtime per Host registration serves those probes; each callback gets a
fresh graph projection and support-info handle.
An unused symbolic input can remain in a Host session's signature without
being bound to a region. Calls still supply and validate it. Inputs read
through lexical captures, inputs forwarded as outputs, and inputs sharing
symbols with region results still require fixed ports.
When pins fix every Host node's owner, controlled discovery also reserves
nodes pinned to a different provider before requesting residual offers.
The reservation does not authorize execution or require those nodes to
belong to one fused region.
For partially pinned, region-only cohorts, controlled discovery tries the
original offers first. If none forms a complete cover within the modeled
ceilings, it can retry with the other providers' pins reserved.
Explicit resource-admitted Host placement can make the same retry before
its admission callback sees a cover. A resource veto or error does not
start another discovery pass.
Host covers can use compiled fallback regions alongside legacy extracted
regions. Legacy regions still require static geometry. Public planning and
classification, ordered execution and cost-based assignment apply the same
ownership checks to a standalone split. An exclusive provider cannot share
that split. An extracted region cannot contain a graph-backed kernel claimed
by its selected provider. Claims for nodes assigned elsewhere do not block
it. The same check admits standalone copies between Host-accessible
endpoints or with a CPU endpoint. A matching device ID across providers
does not authorize a private peer copy. Closed Device regions prove their
own transfers through compiled Host ports.
An incompatible cost-based split fails without reassigning the node.
An assignment to just one provider still runs the whole graph on that provider.
A fixed Host assignment (including pins or exclusions) may select one
exact, whole-graph offer for a graph with private control-flow bodies and
fixed tensor ports. One effective top-level pin is enough to fix the owner
when the graph cannot split; all effective pins must agree. Explicit resource
admission can compare such offers across providers without splitting the
graph. The provider compiles the bodies under the same Host resource scope.
A partial offer cannot turn a control-flow body into a region boundary.
A Native CPU leaf executes an eligible whole offer directly in the region
executor. It preserves the names that nested bodies use for lexical
captures. Child compilation stays on the selected leaf and inherits its
resource envelope. The executor checks each If, Loop and Scan result
against the caller's port before copying. A rejected result prevents
publication, and a later invocation can use the same program.
The native graph compiler treats a single control-flow owner and its nested
bodies as one closed tensor region. Discovery and compilation use the same
private lowering before checking leaf support. Newly introduced literals
stay private. For kernel-owned results, actual shapes must satisfy the
original port constraints, including the ABI slots of lexical captures.
In Host cover planning with pins or exclusions, a hardware limit on a required
owner is reported before asking for offers when there is no standalone
alternative. An unassigned node can still be covered by another provider.
Automatic and ordered selection bind the same region plan as an explicit
assignment. When a Host candidate has a fallback, the builder checks
extracted boundaries before compiling any accepted Host offer. A refused
boundary can then release the candidate and retry placement. Failures in a
selected plan or an accepted compiler propagate to the caller. Device
regions enter the same builder with their compiled calls and initializer
grants already bound. Each selected call must consume exactly one kernel.
Priority selection skips offers with non-static or unaddressable Host ports
or a cut through source shape equalities before reserving their nodes.

A routed session exposes the source graph through `InferenceSession::graph()`,
even for a single compiled Host region. For whole-program metadata,
`whole_native_graph()` returns the direct program or a sole compiled Host
region. Port names and IDs are local to that program. To check a KV update,
resolve the actual writer with `host_alias_writer` using the session's port
names and check the plugin's declaration for the exact row count. Check the
plan for provider and transfer counts. A single provider may also have a
placement report.

Standalone Rust callers can configure initialized native EPs with
`SessionBuilder::execution_providers(ExecutionProviderOrder::new(primary).then(secondary))`
or `InferenceSession::from_graph_with_providers`. Built-in and caller-supplied
providers use the same `ExecutionProvider` contract. The session does not search
for additional accelerators. CPU-only and exclusive-provider sessions still
use a single provider. An exclusive Host plugin must cover every node the
executor does not own before any of its offers are compiled.

The selected executor checks source structure before provider passes.
A provider may replace an ordinary operation or a model-local function call
even if it has no standalone kernel for the original node. The executor
can expand remaining portable calls within the model's load limits.
After private preparation, EPContext restoration and function expansion, the
executor checks the remaining kernels using the prepared graph's input
metadata. Graph claims own their private bodies. An ordered candidate that
lacks a required kernel declines before dispatch, so the next candidate
starts from the original graph. A failed compile still stops selection.

The ordered path selects the first configured EP that covers the whole graph,
including managed strings and the bodies of control-flow nodes executed by the
runtime. In eligible default sessions, each Host candidate can compile the
whole source graph privately before its legacy compatibility path is tried.
Eligible roots can borrow prepared execution resources. The adopted executor
must retain the same envelope, including its validated initializer mappings.
Fixed dimension overrides are applied to the source before the root compiler
sees it. Runtime inputs must match the resulting fixed input dimensions.
Adopted roots retain caller-declared varying boundary axes, resolved against
the final graph after shape inference.

The plan retains the selected provider for session allocations and residency
accounting, even when a Host compiler supplies a private executor. Verify and
decode-inline contexts retain that allocation authority while preparing their
own workspaces. This also applies when the terminal fallback compiles the root.

After a root decline, check the same registration's closed Host offers.
A complete cover can consist of one or several compatible regions, including
when mixed placement is disabled. An exact whole offer takes priority over
overlapping fragments. For private control-flow bodies only an exact whole
offer qualifies. A complete cover wins before ordinary graph preparation or
a later registration. If the offers are incomplete, the same provider can
still prepare a private graph. An invalid claim or a failure to compile an
accepted region ends selection.

For a later mixed search the session retains incomplete offers from the
original source by slot and provider identity. A compiler fork must supply
its own offers. After another region has been retained, the session asks the
provider about that precise cut. With mixed placement enabled, the cover can also span configured EPs and the CPU
fallback. By default a provider must offer ordinary source work as a
closed region. Only providers that explicitly return an independent kernel
registry from `independent_regions` can also offer standalone source nodes.
A wrapper can delegate that registry to its configured fallback. Private
kernel support cannot admit source work during scoring, strict opset
conversion or portable function retention. Exclusions and exclusive
controls still constrain these offers. Prepared runtime artifacts and
EPContext markers are checked against the owning provider itself. For Host
extraction those offers must include all required source inputs and escaping
results. Providers that report privately lowered runtime ports keep their
existing binding contract.
A plugin with a compiling-only CPU fallback still permits a mixed cover, but
cannot offer standalone CPU leaf kernels for unclaimed source nodes. QNN also
requires region offers when it has no standalone Host fallback. When asked for
alternatives around retained regions, QNN lowers only the uncovered source
cuts and keeps immutable initializers out of the invocation inputs.
If an ordered list includes a discrete device and legacy discovery
finds only the implicit completion CPU, the Host providers can still offer a
complete cover in their original slots. This does not replace a whole
fallback or a caller resource scope. Managed-string splits for a CUDA primary
still use the existing CUDA/host placement path. Control-flow and sequence
graphs cannot split. If ordinary ordered whole probes decline, a provider can
still offer one exact Host region owning the complete control-flow graph
and its private bodies, with fixed addressable ports. This stays eligible
with mixed placement disabled or a matching prepared resource domain.
The existing CUDA and configured fallbacks and single-opset export rules
still apply. Only a capability decline advances provider selection; other
provider build errors and runtime errors are not retried on another provider.
An exclusive Host
candidate with incomplete coverage is a decline, not a compilation failure.
A strict Device candidate that wins an ordered probe keeps its original
provider slot and registered hardware ordinal. A governed candidate with
independently compilable regions can win with a complete Device-only cover
when a single program is declined. This also applies with mixed placement
disabled. An automatic standard-factory registration configured for a
governed retry can also use a complete Device-only cover after its whole
program declines. Ordered candidates with that same opt-in can make a
Device-only retry on the original ordinal when no caller resource scope
is attached. A clean coverage or zero-free-memory decline advances to the
next provider; a failed probe or accepted Compile is terminal. The
`built_in_rocm_discovers_and_executes_a_mixed_device_cover`
fixture checks automatic governed retry across a Device/Host/Device chain
and preservation of its original source opset.

All Device covers that need resident inputs require a
stream-aware factory, including mixed covers and those that reuse an upload.
Placement checks this before compiling any selected region. An incomplete
cover cannot enlist Host regions during the ordered
probe. After all whole candidates decline, an opted-in governed Device can
retry with closed Host regions if legacy discovery cannot cover the graph.
The same retry is allowed when legacy discovery only finds the implicit
completion CPU or proposes an unusable split: one that requires an unsupported
transfer or assigns a graph-backed claim to a standalone kernel. A refusal
from the legacy splitter's static geometry requirement also permits a retry:
the governed cover must prove that symbolic extents stay private behind fixed
ports. These recoveries require no configured whole fallback or CUDA primary
and do not supplant an executable legacy split.
The `governed_rocm_retries_ordered_cover_with_private_symbols` hardware test
checks the unpinned route on ROCm: an `Abs` region hands one fixed tensor to a
Native CPU `NonZero → Shape` region. The coordinate count can change at run
time without becoming a transfer port.
The retry uses the Device provider's original CPU context. If a fallback is
configured, it must be that exact context; otherwise the context must be a
provider in the caller's ordered list. The implicit completion CPU is not
eligible as the Host context.
After the Host cover search, a plain-source ordered list made entirely of
compile-only providers with Host-facing bindings can try the governed
Device/Host cover before legacy mixed discovery. Such a list cannot form an
extracted split, and its implicit completion CPU is not authorized to execute
alone. This shortcut requires no terminal whole fallback. If no closed
cover is admitted, the session reports the primary provider's whole-graph
decline without retrying per-node discovery.
An equivalent custom-domain source can try the Device cover before legacy
discovery as well, including private symbolic shapes behind proved fixed cuts.
After a decline, a symbolic interior cannot produce a standalone split.
A static source keeps the first missing operator diagnostic. When all
earlier slots require closed regions and no work is retained, only the
last slot can cover ordinary source operators. The planner checks it up to
the first gap in source order, without grouping a partial assignment.
This check never authorizes an implicit CPU to run alone. Live functions
still undergo expansion and shape validation when required. Runtime
artifacts exposed by expansion retain their provider admission checks.
For an unprepared custom-domain graph with known-rank tensors and without
live function calls or a resident Device candidate, there is no such retry.
Once all compile-only Host offers fail to cover the graph, the original
primary decline is returned without running legacy leaf classification
against the implicit CPU.
When ordered Host cover discovery is eligible on plain source and all
requested candidates offer only compiled Host regions, an explicit Host
fallback can still complete retained regions. If that closed cover declines,
the fallback tries the whole graph directly: no requested provider can
contribute a standalone region to a legacy split or retry a resident Device
cover. The same rule applies to unprepared custom-domain source without live
function calls.
Source claims use the same dependency walk for construction and validation.
It includes lexical captures and initializers, preserves the provider's port
order and distinguishes exact subsets, exact whole graphs and closed regions
that expose extra results. An exact whole offer must cover all live nodes
and expose only required results. Missing inputs, unused input ports and
duplicate members invalidate the boundary. Host placement retains this fact
with the original claim. Backtracking still checks overlap, shape compatibility
and scheduling against the current selection. A new source or a new residual
offer requires fresh validation.

A provider selects a `HostRootOffer` containing a complete source claim
and a `NativeHostRegion`. Whole and routed regions move the admitted
private graph and its execution leaf into the selected executor. The
optimizer receives the converted graph, so it can reuse mandatory opset
rewrites. A current source still gets a private copy before optimization.
The Native compiler checks the claim and tensor facts against the original
graph. A root preserves the backing of overridable input defaults and
keeps declared symbolic output axes even when conversion infers a
branch-local constant. Conversion may discover the rank of a previously
unranked computed model output. Routed boundaries retain exact ranks.
The session retains the source, prepared resources and rewrite policy.
The claim lists computed outputs. The public interface also preserves
forwarded ports and overridable initializer defaults in source order.
The CPU provider supplies a private execution leaf.
The in-process ANE composite supplies its own registration. It converts
the private graph to the current standard opset before specialization.
Its projection cache and counters stay with that composite. The configured
Host provides storage and kernels for the remaining work. With an explicit
fallback, a complete root can absorb that role only for a graph without
children and only for the same CPU registration, selected directly or
through the composite. A shared device or resource
domain alone is insufficient. Persistent roots retain their allocation owner
so verification siblings can fund their headers independently.
A complete Host claim alone says nothing about which projections ran on the Neural Engine.

An eligible terminal Host fallback can supply a closed root or a complete
cover of its own regions. The configured provider remains the allocation
owner. A selected compile failure is terminal. If neither option is
available, ordinary preparation can still own the full graph, without
reopening mixed placement.

When the requested providers and the configured fallback are compile-only,
an eligible governed Device can first offer a cut with its exact Host
context. This includes unprepared custom-domain source and known-rank
symbolic tensors whose dynamic dimensions stay private to a region. The
session checks the requested Device before the terminal Host, just as for
static tensors. The Device cannot claim an unproved boundary. Other
unsupported geometry keeps the whole-fallback path.
`governed_rocm_uses_fixed_cuts_before_terminal_host_preparation`
exercises this path with the configured fallback in the final Host slot.
Ordered Device/Host recovery keeps both original provider slots and requires
mixed placement. A private Host compiler joins the same weight group before
offering the uncovered regions. An already governed Device may
complete a cover under the caller's resource scope: its original Host context
and all compiled regions use the same prepared envelope without opening a
replacement Device factory. The GPU-free
`ordered_governed_cover_keeps_the_caller_resource_envelope` regression checks
this path separately, including rejection of a different Host context in the
same resource domain.
The built-in ROCm and listed-CPU mixed-cover fixtures compare both routes
against Native CPU on a real ROCm device. They verify the two cross-provider
edges, changed-input execution, and that returned Host outputs remain valid
after the lane and session are dropped. The governed fixture also checks
Device lease retirement. Both routes stay eager. A GPU-free fixture checks
the ordered placement trigger, mixed opt-out, exact context matching, and
explicit whole fallback.

Plain sources can use the default ONNX and `ai.onnx.ml` domains without
model-local function calls or runtime artifacts. Unused function declarations
remain in the source catalog and count toward source load limits. Function
legalization queries only live call sites to decide which functions to expand.
Placement and selected-execution admission check ordinary operator coverage.
Exposed managed strings introduced by expansion still require Host storage,
even when their shapes are symbolic.
The Native Host compiler can expand declined straight-line calls inside
an isolated offer, including calls inside existing control-flow branches.
The outer graph keeps its source IDs and ordered ports. A child uses its own
function catalog if present and otherwise inherits the enclosing catalog.
The compiler checks storage and state on the source and on the expanded
private program. A function that introduces a graph body cannot use this
expansion path.
Explicit placement can compare closed Host covers for unprepared custom-domain
source when all eligible providers are compile-only. Owners and pins still
apply to the original source nodes. A fixed or exclusive compile-only Host
reports the cover's boundary or coverage error instead of falling back to a
generic missing-leaf diagnostic. A fixed strict Device likewise reports
unsupported source geometry after validating the caller's pins.
An unpinned or partially pinned governed Device and its exact compile-only
Host context can also compete for such a cover, using the Device's confirmed
claims. Partial pins propagate across non-fixed edges that cannot be cut;
conflicting owners on such an edge still decline before compilation.
With mixed placement disabled, one effective compile-only owner pin can
instead require that provider to prove a complete custom-source cover.
The `governed_rocm_selects_unpinned_custom_source_cover` hardware test checks
this path with ROCm `Abs` feeding Native CPU `pkg.torch.aten::linalg_inv`.
`governed_rocm_keeps_authored_unsqueeze_before_a_custom_host_tail` adds
`Unsqueeze-11`. ROCm privately lowers the
original attribute form, and the authored graph retains its imports and
single planned ROCm-to-Host edge.
The `governed_cuda_completes_partially_pinned_custom_source_cover` test checks
partial CUDA/Host pins with a private symbolic coordinate tensor on Host.
Run it with mixed placement enabled.
Under explicit placement control with no pins, compile-only Host providers
can select closed offers for a flat graph with model-local calls before
compatibility legalization. A budget-only expansion check charges the
live calls cumulatively against the session's limits without changing the
source or querying providers. A clean decline or an unproven budget leaves
the compatibility path available.
An exclusive Native CPU cover can retain a verified GGUF call without
charging its unused portable body expansion.
For nested graphs, the legalization budget counts one catalog copy per
inheriting child; a child with its own catalog does not copy its parent's.
Explicit node-ID pins can constrain these Host covers in the original source
coordinates. Pins based on structure retain their compatibility path because
they may match nodes introduced by expansion. With mixed placement disabled,
one effective compile-only Host pin can select a complete cover on that owner.
Ordered placement checks each eligible compiler's complete cover in its
own turn. It shares the cumulative expansion proof across trials on the
same source. With mixed placement enabled, eligible compile-only Host
compilers can also combine closed offers after all single-owner attempts
decline.
A sole compile-only Host provider with no configured fallback can offer
a complete cover directly on the original source, including custom domains
and audited live calls. This works with or without mixed placement. An
exclusive provider may supply only its own regions. On eligible flat
sources without live calls, the session checks the source expansion limit
without constructing an implicit CPU for placement.

With mixed placement enabled and an explicit CPU fallback, an eligible
compile-only primary can offer a prefix and the CPU can complete it. On
flat sources without live calls the same applies to a Host accelerator with
standalone kernels and a compile-only CPU. If either provider requires
closed regions, selection uses the ordered Host search before ordinary
preparation. If both allow standalone execution, selection uses the same
region search and cost checks as a provider-selected pair.
Neither path overrides a provider-selected fallback or authorizes
the CPU to take the whole graph.

Automatic and ordered placement exhaust alternative closed covers first.
If the completion compiler is unavailable or cannot cover the remainder,
the original CPU can offer standalone regions for just the uncovered work
when its policy allows it. In an ordered plan this requires an explicit
fallback or retained work from at least two distinct requested providers.
Several regions from a single provider count as one owner. The planner
keeps the requested regions and discards a partial CPU compiler tail as
a unit, so a fork and its original never share a provider slot. For
example, two compiled projections can feed a CPU random operator without
probing either projection again. A selected Compile failure remains terminal.

Outputs, inputs that a region reads or uses to constrain shapes, and cuts
must prove fixed geometry. Symbolic values may stay private to a compiled
region.
If the caller supplies execution resources, every selected region and
the Host allocation owner must use that prepared resource scope. An
incompatible selected provider fails before any region compiles.
On flat graphs with live model-local calls, closed discovery audits the
cumulative portable expansion and keeps the original call in placement.
An explicit Host pair reuses the expansion audit during discovery.
Private control-flow bodies require one exact whole offer.
This includes standard operators and calls to visible model-local functions.
The planner checks the total expansion cost across branches against the
session limits before querying offers. Ordered candidates share that check.
The selected owner retains the prepared resource envelope for all children.
Partial offers cannot split the bodies.
For a fixed strict Device owner, the plugin can verify live function calls and
offer the original whole source without going through legacy leaf admission.
Unverified calls and structural pins keep the compatibility path.
With mixed placement disabled, one effective source-node pin can fix the
whole strict Device owner for a verified function graph.
The fixed ROCm Q8 source-budget tests check exclusive and exact node-ID
assignment with a sole strict ROCm provider, against Native CPU.
`partial_rocm_pin_keeps_a_verified_q8_cover_under_the_opt_out` checks the
single-owner rule with a competing CPU and an unpinned tail.
With mixed placement enabled, a compile-only cohort can also compare closed
split covers if every live function call is pinned to one Device that verifies
it natively. The Host remainder has no calls to expand and can keep private
symbolic values behind proved fixed cuts.
`governed_cuda_keeps_a_pinned_q8_function_with_a_private_host_tail` checks this
CUDA/Native CPU cover against the source budget and one fixed transfer.
If live calls are pinned to both owners, the compile-only cover audits the
Host calls cumulatively while leaving verified Device calls unexpanded.
A failed audit leaves compatibility placement available.
`governed_cuda_charges_only_portable_host_calls_in_a_pinned_q8_cover` checks
this boundary with two Host calls on a physical CUDA/CPU cover.
With no pins, a compile-only cohort can search closed covers of a flat live
function source after the full portable expansion audit. Whole and Host-first
priority remain unchanged; no unassigned call is exempted from the audit.
Verified packed calls with ownable initializer metadata can appear in raw
Device proposals. These proposals still need exact region confirmation.
Device-first recovery can leave an entire raw offer to Host when its ports
cannot bind static Device tensors or its members violate a pin or hardware
constraint. It still checks the complete cut and never splits a provider offer.
Host completion filters out offers that expose symbolic ports or split
private shape relations. It can retry overlapping Host offers without
requiring every interior value to have a fixed shape.
Raw Device proposals that are not schedulable as indivisible regions fail
with an error before any offer is filtered out or confirmed.
First-party exporters group ordinary proposals around existing packed offers
so the two sets remain schedulable together. In this proposal-only mode, a
node that fails dtype, shape, or source initializer ownership admission does
not discard a supported neighbor. Ordinary ORT claims keep their existing
admission rules.
An optional Host-first trial skips a cut before reserving Device confirmations
if its ports or private shape relations are invalid, or if a live call cannot
be retained on Device. Another Host cut can still be tried.
Within a partially pinned Host-then-Device search, a clean exact decline is
reused for later complements and identical raw cuts. Only the cut that
actually declined is skipped; untried cuts can still confirm. A decline
matches ordered invocation ports, not the position of an owned initializer
in the source claim.
Exact confirmations before that decline stay available to later compatible
covers, including raw recovery. Reuse requires the same source members and
ordered source ports, including owned initializer positions. It does not
spend another confirmation slot.
When pins fix every owner, a clean Device decline can trigger a bounded query
for smaller offers inside that cut. The provider must offer and confirm a
complete cover of those same pinned members. Other confirmed cuts stay
intact, and explicitly selected region boundaries are still exact.
The pinned plan retains the selected Device admissions. Compile consumes
the selected graph, partition order and transfer schedule directly. It
rechecks the issuing registration, initializer store, source ports and
stream capability before publication. Whole programs and cuts carry the
same pair of port lists. Placement includes referenced immutable weights.
Stream checks and execution use only the ordered invocation inputs that
the plugin confirmed. A partition retains its slot in the compilation
batch even if scheduling reverses the offer order. Each slot binds exactly
once before Host compilation. The executable drops discovery evidence
after binding.
The exact batch must fit the remaining budget before confirmation starts.
A clean decline returns slots for cuts that were not attempted.
A clean exact decline can likewise leave that raw offer to Host while
confirming the rest, provided the batch fits the remaining probe budget and
the resulting cover still honors every pin. When there are more raw offers
than confirmation slots, keep those required by pins or hardware constraints
and fill the remaining slots in provider order. A single whole-source offer is not
reprobed here. Several disjoint offers may cover the entire source and spend
one confirmation probe per offer even if all confirm and leave no Host remainder.
When Device-first offers overlap a Host pin and no earlier offer completes
the cover, reserve Host-pinned nodes and let the Device provider explore
convex source remainders. These queries spend the same probe budget as
other optional proposals. Exact confirmations and clean declines from the
first raw batch still apply to matching cuts in the retry.
Query remainders with required Device nodes before optional remainders,
and protect the confirmation slots needed by eligible required offers.
Automatic Device discovery retains the legacy singleton probe for unadvertised
regions. Neither singleton recovery nor coalescing retries a declined raw
offer with identical membership and ordered invocation ports. Reordering
provider-owned initializers alone does not change those ports. For
static Device registrations, a boundary without a nonempty, addressable
static Device tensor representation does not spend an exact confirmation
probe. Private symbolic interiors can still be part of a fixed cut.
If automatic discovery's initial Device offers leave a hole the Host
cannot fill, a governed provider can offer multi-node regions inside
uncovered cuts. Confirmed Device offers stay intact. The residual
proposals and exact confirmations spend the remaining probe budget.
An accepted whole Device graph needs one capability callback before Compile;
only a pre-Compile decline can start an automatic cut search.
Automatic discovery skips a whole-membership hint when it would repeat
that decline with the same ordered invocation ports and initializer scope.
Ordered Device-only and mixed selection share one discovery result for the
same source graph, weight store, model path and governed registration.
Host completion first sees the confirmed original cuts. Only if these leave
a gap does it see confirmed remainder offers. A completed empty search
stays empty. A whole-only decline still requires exact cut discovery once
the source permits splitting. Discovery retains no runtime or kernel, and
Compile still checks the selected invocation on its actual runtime.
The cut search opens its exact Device runtime only when a candidate passes
geometry checks. Device-first batches and governed static discovery reuse
that runtime across confirmations, including retained remainders. Each
callback receives a fresh projection, and discovery never invokes Compile.
The generic source-region query can also return the independently confirmed
offers of a mixed-capable governed static provider after a whole-graph
or retained-remainder decline. A confirmed remainder stays intact even if
another remainder declines. Raw discovery sees only the declined remainder;
raw queries across several declined remainders share a proposal-only
runtime. Each new offer confirms on its exact source boundary using a
separate ordinary runtime. Even an offer for all
the same nodes can confirm when its invocation ports differ, such as when it
does not bind an unused declared input. This recovery does not synthesize
singleton cuts.
An unused symbolic input can remain in a governed mixed session's signature
without being bound or transferred to any Device cut. Calls still supply
and validate that input; used inputs and exported outputs keep their
fixed-port checks. `governed_rocm_discovers_mixed_device_cover` exercises
this boundary on ROCm with two input extents and unchanged transfer edges.
Explicit whole-program discovery and EPContext export continue to require
a complete Device offer, including for the primary provider when using a
disk cache.
Automatic discovery and controlled Device-first recovery also skip offers
containing a live function the strict Device ABI cannot retain, before
spending exact confirmation probes.
Governed first-party Device adapters also try private lowering for up to eight
older standard ONNX singletons not already claimed, in source order. This
check uses only the declarations of owned source initializers, not their
payloads. A supported node that needs a bounded immutable shape operand
can be offered separately from its neighbors. Exact confirmation reads and
validates the operand before Compile. Governed ROCm uses this path for
`Unsqueeze` with authored axes, preserving the source initializer slot.
Earlier attribute-based schemas still use private conversion.
`governed_cuda_recovers_an_unpinned_q8_call_with_a_retained_host_tail` checks
this recovery on hardware with a retained-only portable Native CPU call.
After whole providers decline in an ordered cohort of compile-only providers
with no terminal fallback, a flat live-function source can also try a governed
Device/Host cover after a cumulative portable expansion audit. Device cuts
may retain only calls whose canonical declaration and body the exact image
verifies. Within each projected scope, or one batch of flat exact cuts,
repeated calls without attributes reuse this verification for the same
function identity and effective opset. Each cut still confirms separately.
Other calls can stay in closed Host regions. A clean miss leaves
the original compatibility path available.
After function legalization, legacy priority and scored discovery skip
compile-only leaf queries for ordinary source nodes. Only runtime
artifacts and markers, including `EPContext`, use provider leaf admission so
missing or invalid artifacts retain their diagnostics. The artifact does not
enable leaf probing for its source neighbors.
With one provider and no preselected
regions, executor-owned structural operators still work, but do not grant the
provider standalone coverage of adjacent tensor operators. Preselected Host
regions must be disjoint and schedulable and declare a closed, addressable
boundary before any fallback provider is queried. An output consumed by an
unassigned node must still be declared. Symbolic values and their shape
relations can remain private but cannot span a retained region and its
unassigned remainder. The final cover still checks every region, with no
change to compiled-cover pricing.
When an explicit placement control applies to plain source and all eligible
Host providers are compile-only, there is no standalone assignment to preserve.
Complete closed covers can compete without independent singleton offers.
With `NXRT_HETERO=0`, an eligible unpinned compile-only Host cohort can still
select a complete cover, but every selected region must use the same
provider. Effective pins to a single compile-only Host provider likewise
restrict the entire cover to that slot, even if the pins name only part of
the graph. The same ownership rule applies to a pin on an exclusive Host
provider even when mixing is enabled. With fixed source geometry and an
unconstrained Host allocator, a modeled ceiling on the pinned owner can
reject the entire assignment before discovery; other owners' budgets retain
their existing behavior.
If the bounded search hits its limit, an exact whole offer can still win
from a provider allowed by the ownership rules, including a fixed owner
with mixing enabled. The opt-out does not make individually offered pieces
into a cross-provider cover.
An unpinned governed Device cohort with its original CPU owner can
likewise compare complete all-Host and all-Device covers under the opt-out,
without querying mixed alternatives. Missing costs still preserve priority.
In an unpinned priority search, an admitted cover does not depend on
independent Compile certification from later Device slots. If the search
reaches an uncertified Device proposal, it keeps compatibility placement
rather than skipping that slot.
The trusted CUDA and ROCm whole-cover fixtures can run with `NXRT_HETERO`
unset or set to `0`. Their synthetic calibration checks owner selection,
not throughput. `governed_cuda_whole_cover_keeps_default_capture` checks
warmup, recording, and replay for a selected all-Device cover without an
explicit capture request.
`governed_rocm_prices_a_mixed_cover_with_a_host_negation_tail` compares an
unpinned whole Host offer with a mixed ROCm/Host cover. If Host-first search
finds no split in an unpinned priority or calibrated search, the planner can
use Device source proposals and ask Host to offer the remainder. It confirms
the exact cuts before Compile and uses the existing Device probe budget.
Priority search never replaces an admitted Host-first cover.
It tries Host-first across all eligible Device candidates before starting
Device-first recovery, which uses the remaining budget for that candidate.
The same priority phases apply to partial pins; a Device-first proposal must
honor every resolved owner.
A fully pinned Device/Host cover for a flat, statically sized source can
also honor a modeled ceiling on the Device owner. An oversized assignment
is rejected before Compile without redistributing work. The modeled ceiling
does not replace the Device's governed allocation check or override
the Host allocator's own limits.
For unpinned or partially pinned placement on the same kind of source, an
effective Device ceiling (caller limit, reported capacity, or sampled
remaining bytes) lets the planner skip over-budget covers before pricing and
try the next offer without moving pinned work. Where Device-first
recovery is enabled, a rejected Host-first cover does not suppress it.
For unpinned priority search, a whole-Device assignment that already exceeds
the modeled ceiling does not query the plugin. Mixed alternatives for that
Device remain eligible.
Once the cohort is certified, an over-budget required assignment is
rejected before querying candidate cuts: adding more nodes cannot reduce
deduplicated initializer bytes or peak modeled activation bytes.
A raw proposal and its exact-cut confirmation consume separate probes.
Recovery does not query the Device when only one probe remains.
The `governed_rocm_recovers_unpinned_custom_source_after_host_first_declines`
test runs this recovery on ROCm with a retained-only Native CPU compiler.
For calibrated partial pins, that proposal may also discover a Device
region around a Host pin or extend a Device region beyond pinned nodes,
even if a Host-first split was admitted. The alternative must honor every
resolved pin and must not duplicate an admitted cover. Already confirmed
Device cuts can be reused without treating different Host partitions as
equivalent.
When the current best cover is fully priced, Device-first discovery also
requires calibrated Device dispatch overhead: an unpriced dispatch
cannot displace that cover.
The fixture's synthetic link costs distinguish the one public upload and
the one Device-to-Host edge; missing calibration or an expensive readback
keeps the whole Host cover.
On a strict Device plan, effective partial pins to one Device slot also
require that slot to cover the graph when mixing is disabled. A modeled
ceiling on that governed owner can reject the entire assignment when the
source has fixed geometry; it does not enable a split. The original factory,
geometry, and resource admission rules still apply. The plan cannot enlist
Host regions to complete its cover.
The placement report distinguishes explicitly pinned regions from regions
that inherit the pinned provider because mixed placement is disabled.
The session test suite runs these opt-out cases in a separate process so the
rest of the suite retains its normal placement settings.
For example, dense FP32 `Relu` and `Sqrt` can carry comparable lowered work
from both the CPU Host compiler and a governed CUDA registration. For CPU
and ROCm, comparable work includes dense FP32 `Abs` and `Sqrt`, plus dense, equal-shape
FP32 `Add`, `Sub`, and `Mul`. The CPU Host compiler also reports dense FP32
`Neg`.
If that comparison cannot admit a cover, it reports the region discovery
or selection failure instead of retrying standalone placement.
An intermediate with symbolic extents does not force whole-graph placement:
it can stay private to a selected region with fixed ports. A symbolic port
or a shape symbol or relation spanning regions still prevents that cut.
Without an explicit lowered-cost comparison, a compile-only cohort keeps
its first admitted cover and does not request optional work estimates, even
when pins constrain the cover. During cost comparison, if the first admitted
cover has unknown or lower-bound cost, it keeps priority even over a later
priced cover; missing work is not estimated from the source nodes.
Resource, geometry, and graph-ownership checks still
apply. A partial pin filters incompatible offers; unpinned nodes in the
selected fused region stay with the pinned node. If a partial pin rules out
an exclusive provider, a compile-only cohort can still choose a closed
cover without proving independent node assignments. The existing resource
checks and standalone comparison safeguards still apply.
A sole compile-only Host already fixes ownership: default explicit control can
select its complete cover, including multiple regions on that provider with
mixed placement disabled. It reports a rejected tensor cover directly,
including when exclusions leave one compile-only Host. When exactly one
provider is configured, the executor can still handle its own structural
operators through the existing whole-session path.

A whole-graph assignment from the
planner is binding. Only the assigned provider may offer a private Host
root or compile the graph. A standard Device factory may enumerate its own
ordinal during whole-Device compilation. The placement report records that
compiled device rather than the plugin's Host tensor binding, without a
separate probe or replacement factory. A caller-bound ordinal is still
checked, and unreported lowered work stays unknown. An already
governed Device registration can satisfy that assignment with a complete
Device-only cover on its original ordinal and provider slot. Assignment
does not authorize a new factory, Host completion, or another provider.
A standalone plan records the assignment before compilation. When the
session compiles that source into regions, `placement_plan().heterogeneous`
and `heterogeneous_plan()` refer to the same execution plan. Each compiled
region has its own source nodes, pin rationale and footprint. The provider
still pays once for each distinct initializer and for peak activation across
its regions. A restored EPContext keeps the caller's source assignment
separate from the cached wrapper's graph.
A fixed, compile-only governed Device owner can also accept a modeled
ceiling for a flat, statically sized source with an unconstrained Host
allocator. The planner checks the fixed assignment before requesting cuts, without
changing the governed allocation limit or inferring ownership while mixed
placement is enabled.
A strict static Device may admit a whole program with fixed public ports,
static initializers, and private tensors with symbolic extents or undeclared
rank. The plugin owns that internal geometry. A tensor of undeclared rank
must have a known element type and cannot cross a cut.
If the caller fixes a strict Device owner for a plain tensor graph without
a caller byte ceiling, an incompatible public boundary is
reported before querying region coverage.
If the whole program declines, an
already governed static registration can look for cuts, but compiles only a
complete cover with fixed ports and no source shape symbol or relationship
spanning regions. The same proof applies to caller-selected exact cuts and
to the Device remainder derived around selected Host regions. A private symbol
does not authorize a replacement factory.
When hard pins fix every source node to an already governed static Device or
its exact Host context, explicit placement can admit closed offers for
those assignments without asking for standalone kernels. This path requires
fixed cut ports, region-local symbols and shape relations, and the original
provider resource authority. Modeled ceilings can veto an assignment before
Compile. Pinned work stays with its owner. Partial pins need not name both
owners when the Device requires closed regions and its CPU provides or can
install a compatible compiler. An all-Host cover needs
no Device capability query. In an all-Device cover, the exact Host context
supplies allocation and transfer authority without executing any regions.
Pins keep non-fixed tensor edges together. If pins in a compile-only cohort
would cut one of these edges, placement names the value and conflicting
providers before querying region coverage. If pins fix a Device/Host cut,
placement reports incompatible hardware or geometry, a declined Device offer,
an incomplete Host remainder, or a resident value needing an ordered stream
directly. A trial cover can still decline so
another owner or cut can be considered. For work still
unassigned, the planner tries the entire remainder with each provider in
order. With an explicit cost model, it compares
complete lowered region and transfer totals for both whole-remainder
assignments and bounded split alternatives when those totals are known.
Explicit placement can also use this search without pins or with multiple
governed static Device registrations. For work not fully pinned, every
non-excluded provider must be the original CPU or a governed static Device
configured for mixed placement with that exact CPU. Pinned and calibrated
comparisons certify independent Compile batches before searching. Unpinned
priority searches certify each Device when they reach its proposal.

When the CPU has no region compiler installed, the first proposal needing
Host work can request a private compiling instance from that registration.
The planner checks the device, resource domain and graph ownership policy
before querying offers. The same instance serves subsequent proposals and
compiles its winning claims. The original CPU retains allocation and
publication authority. A priority search that selects the whole Device
program first never requests a CPU compiler.

The planner tries whole-remainder owners in provider order, then searches
each eligible Device's split alternatives in order. Every proposal uses at
most one Device registration and never introduces a Device-to-Device
transfer. If no comparable costs are available, the first admitted cover
wins without standalone scoring.
The totals include pageable uploads and readbacks for ordinary Host-facing
Device I/O. A public result already materialized for a Host consumer uses
that mirror; it does not incur another readback. Missing or lower-bound
estimates cannot replace the priority winner. The plan reports public copies
and a cost-selected cover separately from inter-provider transfers and
partition pin rationale.
The split search covers Host pins before adding optional Host offers, then
asks Device to confirm the exact complement. Device pins reserve nodes
without forcing them into one region. Recovery can try other Host selections
covering the pins or leave optional work to Device. Without a comparable
priority cover, the first admitted cover wins; the split search then runs
only if no provider can take the entire remainder. Split alternatives for
each Device share its probe budget, and no region compiles before selection.
When the placement planner has only one possible owner, a Device provider
with a bound ordinal and no separate planning budget or resource scope
proves coverage during session construction. This includes a sole configured
provider, the survivor of exclusivity or exclusions, and effective pins that
assign every source node to the same provider. Partial, split, or
not-yet-valid source pins do not fix the whole-graph owner by themselves.
The planner records a fixed owner without asking for standalone kernels
or estimating work from source nodes. An incomplete assigned cover
declines before compilation, without falling back to another provider.
A standard factory with a caller-supplied hardware candidate already has
a bound ordinal and does not authorize a probed replacement. Under an
explicit whole-graph assignment, a standard factory must claim the whole
graph on its original registration.
An eligible exclusive Host assignment can keep a complete set of declared
regions instead of probing standalone ops. For a compile-only, non-governed
Host owner with a flat, statically sized source, a finite ceiling still uses
the placement estimate (deduplicated initializer bytes plus modeled peak
activation bytes). Exceeding it rejects the assignment before querying offers;
it never spills pinned work or promises an actual allocation bound. Pins must
name the assigned provider. The planner validates their source references
before discovery without splitting offers. The session compiles those same
offers against their original source and initializer store. A compile-only
assignment reports an incomplete or incompatible cover without retrying
standalone kernels. Forwarding-only graphs and sole-provider structural
execution retain their existing executor paths. Placement reports
price declared lowered work under required-only preparation;
without matching work and calibration, estimates remain unknown rather than
per-node guesses.
Pins or exclusions can also fix the assignment to one provider. Its complete
Host cover does not require mixed placement or a calibrated estimate.
A fixed-shape provider can keep symbolic intermediates inside a declared
Host region with static, addressable ports. A symbolic value that crosses
a region boundary still requires specialization before placement.
With mixed placement enabled, a pinned Host assignment can also use this path
when every eligible provider can compile closed offers and no governed Host
allocation applies. A fully pinned graph queries only assigned providers.
Latency and KV preferences rank competing owners. They leave fixed Host,
Device and mixed assignments eligible for region compilation. The active
phase can reset either preference to its default. Pins and exclusions for
that phase protect source coordinates just like base controls.

For a governed Device and its Host compiler the planner applies preferences
to complete, admitted covers. It first minimizes the number of freely placed
attention nodes on the nonpreferred side. A hard pin or a required static
cut takes precedence. The resource summary reports the selected execution
device even when the plugin binds Host tensors at its public boundary.
The default bias keeps calibrated latency ordering. With fixed geometry,
zero latency bias minimizes modeled Device bytes. Other explicit biases
use the same budget-relative pressure adjustment as singleton scoring
when complete prices exist. Without a cost model a bias below 0.5 favors
the smaller footprint. Unknown and lower-bound durations cannot win on
latency. The report keeps raw time estimates separate from policy choices.
Closed compilers sharing only unified Host memory retain normal cover
selection when neither preference can distinguish their owners.
For flat source without live model-local calls or
prepared runtime artifacts, a compile-only Host cohort can retry a failed
search around partial pins, including for custom-domain operators. If the
offers still cannot cover the graph, the planner reports the cover failure
instead of retrying standalone kernels. Flat graphs with audited model-local
calls can also retry around exact source-node pins; if no cover is found,
legacy function legalization still owns their fallback diagnostics.
For a flat, statically sized source
with non-governed compile-only owners, a finite ceiling on a region owner uses
the same modeled footprint check. When owners compete, the tightest of the caller ceiling,
reported capacity, and sampled remaining bytes rejects over-budget complete
covers before pricing or compilation so another cover can win without moving
pinned work. Controlled Host placement checks the required owners' minimum
footprint before requesting offers. If no cover fits the modeled ceiling,
search may retry discovery once around partial pins. A caller resource veto or error does not start
another discovery pass. The bounded search still gives unreached exact whole
offers a trial if it exhausts its ordinary search.
Bounded Host cover search counts identical offers from the same provider
only once. Offers with incompatible boundary geometry do not consume
trials, even if the provider supplies different work estimates for them.
Different ordered members, ports, or lowered-work estimates
remain alternatives for cost comparison. Priority-only Host search and
searches allowing optional rewrites use one candidate per invocation.
Unpriced last-provider completion and priority recovery do the same.
Priority recovery retains its existing node search order.
Residual discovery keeps distinct known work estimates for the first
ordered invocation when required-only preparation allows pricing.
Host-first mixed discovery also counts each distinct Host invocation once
before searching for Device complements. A work estimate alone does not
create a different invocation.
For a flat, statically sized graph with compile-only Host providers and
either ungoverned storage or matching prepared resources, the first CPU's
modeled ceiling applies to its own assignments
when every output is produced once by a region. Each producer publishes
through its own provider. The first CPU may own no regions at all. A
forwarded input or initializer, or a repeated output, can require a separate
copy from the shared output allocator. Those graphs retain the shared
allocator restriction, as do governed allocators without matching prepared
resources and excluded CPU owners.
When an eligible static cover is fixed to that compile-only provider, it owns
all regions and the allocator is not shared. Its modeled ceiling can reject
the required assignment before discovery; a real Host governor still keeps
its existing admission policy.
An eligible fixed compile-only Host owner also keeps allocation custody when
the caller excludes the first CPU registration. That excluded CPU's modeled
ceiling does not apply to the fixed cover. Its governed and mixed allocation
restrictions are unchanged.
For unpinned work, every non-excluded candidate must meet the same eligibility
requirements. When multiple providers compete for a partially pinned graph
that still has standalone alternatives, the planner requires an independent
closed offer for every hardware-eligible assignment of unpinned nodes to
providers with a standalone path. For unprepared source, compile-only
providers can compete using only the regions they can actually compile.
Pinned nodes can use a schedulable set of closed
offers containing only work pinned to each offering provider. Repeated
invocations do not spend extra trials in that proof. Without that
baseline, the existing planner remains in charge. A cover admitted this way
instead of through independent pinned offers must also have a complete cost
estimate to replace legacy placement.
On eligible flat, unprepared source, a hard pin to a compile-only Host
provider leaves no standalone assignment to preserve. A valid offer may
keep unpinned work with the pinned node, and a complete unpriced cover can
win by priority. For statically sized source, modeled ceilings on compile-only
owners also work alongside Host compilers with a standalone path and no
modeled ceiling of their own. These compilers must use the same prepared
domain or operate without governed resources when no scope was supplied.
The planner still checks the mixed allocation owner separately.
An eligible Host registration without an installed compiler can supply a
private compiler fork for these mandatory covers. The planner prices and
compiles the same offers using that fork, while the original registration
keeps its provider slot and allocation ownership.
The controlled search requests missing lowered
work only after a complete, schedulable cover clears admission. An unpriced
priority cover does not trigger work queries for lower-priority alternatives.
Unpinned Host graphs can also use this comparison when explicit placement
supplies a cost model. On flat standard
source eligible for split comparison, registrations such as Native CPU can
supply a private compiler fork, including when only part of the graph is
pinned. That comparison needs both the independent-offer baseline and a
complete calibrated estimate, not just a lower bound. If the optional
compiler or either proof is unavailable, standalone placement remains
available. A graph with private control-flow bodies uses exact whole offers
without cuts or transfers, even when mixed placement is disabled. A missing
whole offer only keeps the existing planner in charge when there is a
standalone baseline to preserve.
When standalone alternatives must be preserved, an unpinned graph without
model-local function calls or exclusive candidates can also compare exact
whole offers when its Host ports are fixed and a private dynamic edge
prevents independent offers. Exclusive providers retain their
existing whole-offer path. An unused symbolic result does not disable split comparison.
That whole-offer shortcut keeps budgeted or governed allocation on its existing
path and can run with mixed placement disabled. An unpriced priority cover
leaves legacy placement in charge on that path. Compile-only cohorts can still
select an unpriced split cover by priority.
With mixed placement enabled, providers requiring exclusive ownership can
also compete on an unpinned graph with exact whole offers. Their partial offers
never enter a mixed cover. On unprepared source, a compile-only exclusive
provider without an exact offer declines without blocking other covers, even
when another provider has a standalone path. A missing exact offer from a
provider with a standalone path keeps legacy placement. Other providers with
standalone paths still require independent coverage. If mixed search
reaches its trial limit, it gives each unreached whole-program provider one
trial. When there is no standalone assignment to preserve, the search
also reserves one extra trial per eligible provider whose exact whole offer
has not been tried. The offer must honor all pins and exclusions, whether
mixed placement is enabled or not. Only a strictly better comparable
estimate displaces the best cover already reached.
An effective pin to an exclusive Host provider fixes the whole owner unless
another effective pin conflicts. When pins target only nonexclusive
providers, an exclusive Host cannot participate. In that case, any cover
that still has competing owners must have a complete cost estimate before
replacing legacy placement. Inferring ownership from these pins does not
displace a budgeted or governed Host allocation context; reported hardware
capacity also counts as a placement budget.
A strict Device session runs a validated EPContext wrapper, embedded
context or cache hit as one primary Device region. Cache misses and
explicit exports keep the serializable source graph and use the same
whole-region plan. Native writes the accepted plugin context and its
compatibility information after plan construction succeeds. A failed
explicit plugin export fails session construction. A failed optional
cache write leaves the compiled session usable.
Compiled EPContext artifacts are restored on the primary and do not participate
in ordered selection. The disk cache keys the specialized graph, including
declared types, rank presence and caller-declared varying axes. Before plugin
preparation, a reload checks the ordered port names, ONNX types, concrete
dimensions and shared symbolic dimensions across inputs and outputs. A mismatch
falls back to compilation from the source. A hit reapplies the caller's varying
axes and keeps the original model metadata. State contents and live device
bindings stay with the caller.

SessionBuilder holds a shared lock per cache key through reload. A writer
needs exclusive access before it can replace the wrapper and sidecars.
Contention falls back to local compilation without a cache write. If a plugin
supplies compatibility data, the host commits it before publishing the wrapper.
Unreadable or malformed data forces a miss. A plugin without a compatibility
callback still validates the compiled context during its own load.

The loader still uses the primary EP to decide which
model-local calls to retain for fusion; secondary-only function retention is
outside this slice.

When a numeric graph or boundary cannot split safely, the automatic path keeps
whole-graph preparation and its existing fallback rules. Accepted compilation
failures are not retried on another provider. A Native control-flow owner passes its placement
policy to each body. A direct child can borrow the parent workspace only
from the same provider instance. A split body retains its region schedule
and independent workspaces in the shape cache. Stateless bodies require a
complete empty inventory on every region. For a stateful body, each extracted
region maps its prepared nodes back to the original operations and ordered
results before kernel creation. A mutable node must keep its provider
instance and state codec. All cached shapes borrow the same logical state,
so capture and restore use the parent path even after eviction. Missing
or ambiguous mappings and changes of state owner fail before execution.
Private compiled Host bodies stay with their original compiler.

Even with mixed placement disabled, a complete compiled Host cover can
contain multiple regions from one provider. The session keeps their original
boundaries rather than requiring a fused whole-graph artifact or probing
standalone kernels again. Edges between these regions do not need a
cross-provider transfer. The sole provider owns output storage, including
forwarded outputs; ordered placement only prepares the fallback compiler
if the requested providers leave work uncovered.

Host-only ordered discovery omits a declined strict Device slot without cuts,
including whole-only and EPContext-configured Device registrations.
Its Host-facing tensor binding does not confer Host offers or standalone
kernels, so it cannot interrupt search across alternate Host cuts. A Device
registration that can still offer cuts interrupts alternate Host recovery
even if it requires exclusive graph ownership in the ordinary whole-graph path.

`PlacementPlanner::plan` and in-memory sessions use the same region discovery
for eligible source graphs. Pass `Some(&weights)` with an `Arc<WeightStore>`
to use the original mapped initializers. `None` gives an estimate using
only inline graph data. Use the session's own report for file-backed
discovery that requires a model path or a session-specific resource policy.
A supplied cost model requests comparison of unpinned covers, even when the
calibration lives on the individual candidates. Without a model the planner
preserves provider order for closed covers.

### Shared initializers and placement budgets

A shared weight group canonicalizes matching inline initializers before
discovery. Controlled placement can select closed Host and Device covers
when every allowed provider requires closed regions and has a compiler.
A closed offer does not identify which packed leaf artifacts it will use.
Count its full initializer footprint even when a sibling has packed the
same bytes. The sessions can still retain the same Host backing.

The same session guard covers sole, ordered and caller-admitted Host
regions. With `compiled_host_placement`, the builder filters exclusions
and resource-domain mismatches before attaching the eligible compiler
instances. Retrying around partial pins reuses those instances. A deferred
fallback joins the group only when discovery reaches it. A failed attachment
stops discovery before any selected region compiles. Vetoing all candidates
releases the session's initializer references.

When a candidate can prepare standalone kernels, the planner preserves
leaf scoring and pins credited artifacts through preparation. If a proposed
Host leaf changes the artifact namespace, decline the root and let the
selected provider prepare the graph directly.

Both selected executors and complete Host programs pass their existing
session guard to nested bodies. Sibling branches and shape specializations
share one parent build context. Each body keeps its own node state scope.
Preparing a compatible constant in another branch reuses the packed
artifact without opening a new session or attaching the provider again.

Mixed placement is not a speed guarantee: numeric splitting needs
transfer-cost and end-to-end measurements across representative graphs and devices.
`PlacementPlanner::estimate_lowered_cover` prices a finalized cover from
the sequential lowered work attached to each selected offer, one separately
calibrated dispatch per region, and the actual boundary copies in the plan.
Compilation and pricing use the original offer and its provider instance.
For strict Device regions, calibration and transfer pricing use the physical
device bound to the cover, not the plugin's Host-facing tensor binding device.
The host does not substitute source-node estimates for missing work; the
current ORT plugin ABI does not report it. A copy needs a link profile
even when both providers report the same device; only a borrowed
boundary has no copy to price for nonempty tensors. Host-to-host copies and
strict Device edges with ordinary Host storage use pageable calibration.
Missing work or link rates leave the total unknown.
An unmeasured dispatch or launch cost yields a lower bound, not a point
estimate for choosing a cover. The placement summary uses the physical
copies selected after any budget-driven reassignment.

For required-only explicit Host covers, the linked CPU provider reports
modeled tensor traffic and work for privately prepared bodies consisting only
of dense FP32 `Add`, `Sub`, `Mul`, `Abs`, `Neg`, `Relu`, and `Sqrt`, which the
required CPU passes do not fuse in these bodies.
The report lists each kernel in execution order with no Device launches.
After private function expansion, unused declarations do not prevent
pricing the lowered body. Any live function call still leaves the offer
unpriced.
Broadcasting, unknown geometry, or an unmodeled kernel leaves the entire
offer unpriced.

`HostRegionOffers::query` binds discovery to a source snapshot, its model
path and initializer store, and the configured provider instances.
It preserves the original offers. If a candidate claims across preferred
higher-priority cuts with fixed ports and private shape relations, discovery
also asks it once for offers around those cuts.
The public query collects missing required-only work as part of this snapshot.
For example, linked CPU can offer both the whole graph and the residual after
an accelerator region, letting the same search price either cover.
When using hard placement controls, `query_with_control` applies them to
discovery too: it skips disallowed providers and doesn't retain offers that
conflict with pins as cuts. Pass those same controls to the comparison.
`HostRegionOffers::plan` compares complete covers of those offers after
the caller admits their memory and residency. Its `PlacementControl` applies
pins, exclusions, and exclusive placement, including the active phase's hard
overrides. A provider that requires exclusive graph ownership can only be
selected in a cover it owns entirely. An incompatible cover is skipped, never
split or reassigned.
Discovery and comparison reject memory ceilings. Non-default latency or
KV preferences require all nodes pinned or only one allowed provider.
Comparison neither rediscovers nor compiles the offers.
A calibrated alternative must be strictly faster
to displace a priced priority cover; missing work, lower bounds, and ties
preserve priority. An explicit placement report sets `selected_by_region_cost`
only when a complete calibrated cover displaces the first admitted one.
Direct pins still explain ownership in the partition rationale.

Independently movable kernels use the same cover accounting for dispatch,
transfers and public Device copies. Their work estimates come from admitted
source kernels. Compiled regions use only provider-reported lowered work.
Each final cut pays one dispatch. A missing dispatch measurement makes the
estimate a lower bound, while a measured zero is exact.

With a pure latency objective and automatic KV placement, the planner also
compares the independent assignment after budget enforcement with complete
single-provider alternatives. It reuses the admitted kernels, respects pins
and credits resident weights against each provider's budget. A candidate
must be strictly faster after pricing the actual cuts. Incomplete estimates
and ties preserve the initial assignment.

`HostRegionOffers::search` can enumerate alternatives from
the same snapshot, using provider order at each uncovered source node. It
bounds the additional trials, skips unschedulable covers, and checks memory
and residency with the caller's admission callback before comparing costs.
Both methods return a `SelectedHostCover` that exposes the selected estimate
with its lower-bound flag (or no estimate when the cost is unknown). The
`cost_breakdown()` keeps the individual region and copy estimates in plan
order, including any unknown components. These are the estimates used for
selection, not a second pricing pass, residency, or measured latency.
The cover keeps the exact source, weights,
and provider instances alive. `into_session()` compiles only its chosen offers
and reuses those executables across calls to `run`; it does not rerun placement
or require that the discovery snapshot stay alive. The first selected
provider in candidate order owns session-level Host allocations, including
byte-backed forwarded and repeated outputs. Only a forwarding-only graph
uses a separate CPU owner and requires unscoped construction.
Use `into_session_with_resources()` to pass the same prepared resource envelope
to every selected Host region. Domain mismatches fail before any region
compiles.
This explicit search does not change ordinary session placement.

`SessionBuilder::compiled_host_placement(admit_resources)` opts into this
search for a normally loaded model. Configure an explicit Host provider
order. A selected, priced cover uses required-only preparation to keep the
compiled work consistent with its estimates. Placement and admission use
the complete source cover. Providers perform required conversion privately.
An eligible linked CPU provider can supply its compiling fork on the original
allocation context; callers do not need to install a graph compiler on it.
The builder uses `placement_control` and `placement_cost_model`, retains the
model's metadata, and exposes the result through `heterogeneous_plan()` and
`lowered_cover_cost()` rather than the legacy `placement_plan()`. It checks
prepared resource domains before discovery and calls `admit_resources` before
requesting missing lowered-work estimates or pricing a cover. It reuses any
estimate collected for the same offer during the search. It honors
`NXRT_HETERO=0` without spending search
trials on mixed covers and never retries a failed accepted compile on another
cover.

Native priority placement selects whole offers in provider order.
Unsupported-by-all errors report the node/domain/opset, provider order, and
each provider's decline reason. Quantized GEMM prefill is no longer a forced
CPU case: implemented CUDA prefill kernels remain on CUDA, and CPU receives
only work that the selected accelerator provider genuinely declines.

For independently executable work, `nxrt_ep_api::source_region::independent_source_regions`
streams alternatives in source and provider order. Ordered placement groups
the uncovered offers into convex regions. The terminal provider can stop at
the first gap in live source order. Model-local call placement can stop at
the first accepting provider. Costed placement consumes the complete row in
topological order before scoring it. None of these queries needs a table of
all nodes against all providers. Excluded slots and executor-owned work
never invoke a provider kernel probe.

Only these independent offers can move between providers during budget
reassignment. Compiled claims stay intact. The planner can coalesce adjacent
work on the same provider and uses the same allocation proof and physical
copy rates as a complete region cover.
A repeated operand and subsequent consumers on the same destination share
one inbound copy. Only a selected consumer establishes that destination,
including when the caller pinned it. Trying a candidate never stages data.

With calibrated compute and automatic placement, candidates with measured
or unnecessary transfers rank ahead of candidates with unknown link cost.
Budget reassignment prefers comparable losses per byte and still permits
an unpriced fallback when necessary. An unmeasured link cannot
erase the comparison between other priced candidates. Explicit KV preferences
still apply when an attention placement cannot be fully priced.

Providers that require closed regions must supply a graph-backed offer
to retain an ordinary model-local call before portable expansion. Private
preparation of an already selected provider can still use its own kernels.
An explicit opset comparison can supply `NativeLeafNodePolicy::AtOpset`
without changing the source graph or bypassing closed-region requirements.
For Host extraction, an offer must have both a complete source boundary and
schedulable membership; ports alone cannot justify an opset upgrade.
Grouping preserves existing claims and keeps offers separate if joining
them would create a cycle. A provider that requires closed regions gets no
standalone probe for ordinary source nodes.
Prepared runtime artifacts and exact EPContext markers keep their runtime
compatibility checks.

The compile-only CPU also validates each batch before retaining it for the
next storage mode. If the batch would create a cycle, it keeps the first
schedulable alternatives in provider order.

A caller with a `hetero::HeterogeneousPlan` can consume it with
`plan.into_session(&graph, &weights, &providers, &limits)`. Pass the same
source, initializer store and provider instances used for discovery. Keep
the returned session across requests and use `session.run(&feeds)` for
each invocation. This keeps compiled artifacts and workspaces alive across
input changes.

Whole Device programs and selected cuts bind their runtime inputs in
discovery order before scheduling. A successful whole probe supplies a
compiled kernel. Only a pre-Compile decline can start a search for cuts.
A selected batch checks stream support before compiling any region.
The stream check belongs to the immutable offer slice. A batch cannot
reuse that proof with changed offers. The factory must still confirm its
actual capability when loaded. Source validation can be reused only while
placement borrows the same graph. A legalized copy requires fresh validation.
Both paths verify registered device ordinals and bind execution resources
before assembly. A pending EPContext is published only for an accepted plan.

For Host graphs with fixed ports, `hetero::plan_with_selected_host_regions` accepts
whole offers from providers exposing a Host region compiler. It keeps those
providers restricted to their selected offers, then asks other providers for
closed regions around them. Only providers without a Host compiler use the
leaf adapter. It validates the full source cover
before execution. The mixed executor confirms each selected offer against
discovery before compiling it, then runs the artifact through the same
partition executor and transfer plan. Call `hetero::plan_with_host_region_discovery`
to select whole Host offers in provider priority order instead of supplying
them explicitly. Discovery uses the original graph and its weight store,
without expanding model-local functions. When the plan retains compiled
Host offers, pass the same `Arc<WeightStore>` or a clone of that handle to
execution. Replacing the store or the retained graph requires new offers.
The executor rejects either change before compiling a region.
If the source contains private control-flow bodies, both APIs require one
exact whole Host offer. Discovery skips partial or inexact offers and keeps
provider priority. An explicit selection cannot combine partial offers or
expose extra outputs. The selected compiler owns every child and lexical
capture. Automatic discovery can select the primary compiler's whole
program. A completion provider cannot take the graph by itself. The
caller's expansion budget still applies before discovery.

For splittable graphs the first compatible offer wins. Missing boundary ports, overlaps, and cycles leave the affected nodes eligible
for later offers or leaf providers. If the last Host provider's greedy
selection leaves gaps, a bounded search tries its alternative whole offers
for the remaining nodes without changing earlier assignments. A complete
greedy selection that exposes a symbolic boundary or violates shape
relations can also backtrack to another complete set of offers.
This also applies when completing automatic Device offers with a Host fallback.
When automatic or ordered Host discovery uses only Host compilers and
greedy placement is incomplete, a bounded retry can keep a contribution from
the earliest retained provider using its other offers. It asks later
providers for unseeded offers rather than reusing claims issued around the
discarded prefix. It does not prepare a fallback again or change a complete
greedy cover.
A fully compiled Host cover may keep a
symbolic or data-dependent tensor inside a region. Its shape relations must
stay private to that region. Graph I/O and region ports still need fixed
shapes; covers with legacy leaf regions still need a fully static graph.
Default Native sessions can use this runner for numeric graphs with fixed ports
when the Host compiler opts into automatic placement with a CPU fallback.
Absent offers and offers below the configured cost cutoff go to CPU. The
cutoff uses the source offers before isolated preparation, and the session
keeps its existing whole-provider path if the plugin wins none of the nodes.
Once automatic placement selects a whole Host offer, it binds and compiles
the offer exactly once, just as it does for each region in a split cover.
This also applies to providers that can execute standalone kernels. Only
plans with extracted regions retain a separate fallback for those regions.
Compilation and rollback errors remain terminal.
Eligible CPU fallback regions reuse the configured provider's installed
compiler or a compiling facade over the same allocation context. The
compiler must honor the session's source initializer resolver and resources.
If discovery cannot form a complete compiled cover, the prior leaf-based
split can still be selected before any Compile.
A mixed session reports the original graph, not its private compiled regions.
These plans have the same direct-binding and capture restrictions as
other mixed sessions; set `NXRT_HETERO=0` when single-provider execution is needed.
For file-backed models, discovery and compilation use the same source model
path and initializer store. The linked CPU compiler applies the caller's
optimization limit to its private Host program without changing the source
offer or its ordered ports. Model-local calls, export and general cost-aware
placement do not use this automatic Host path yet.

Automatic, ordered and explicitly controlled Host covers can use prepared
execution resources. Controlled selection compares closed Host compilers
when every candidate belongs to the prepared model domain.
Native binds the model's retained initializer mappings once and checks the
domain of every participating provider before compiling the first selected
Host region. All regions share that bound resource object. An unused implicit
CPU fallback needs no quota. A compiled plugin region rejects missing or
replacement resources, even in the same memory domain. To change arenas,
build a new plan from the source graph.

Explicitly ordered Host compilers can cover the source on their own or
contribute regions to an eligible mixed plan before standalone placement.
Explicit order bypasses the automatic Host-offer cost cutoff.
In both automatic and explicit Host covers, a crossing borrows the producer's
immutable buffer when either Host compiler certifies sharing with the exact
peer. The planner excludes those edges from transfer cost and rechecks the
allocator proof before compiling. Other provider pairs still copy across the
boundary, even if they report the same device ID.

### Assigned Native regions

The placement report reads ownership directly from the selected regions.
Hard pins, exclusions and hardware limits still apply. Each provider's
budget counts an initializer once across its regions and uses the largest
modeled activation footprint. A fixed owner cannot spill individual nodes.
Only independent singleton offers can move individually to fit a budget.
The planner prices their direct operands. For example, an FP16 MatMul
consuming the output of an INT4 dequantization needs FP16 inputs. The
dequantization accounts for its own packed weights and scales. A provider
can claim the entire projection and price its private fused kernel. Without
such a claim, pinning MatMul leaves the other operators independently
eligible. The final report records the resulting cuts and transfers.

Whole-provider candidates and assigned Native regions enter the same selected
executor build transaction. Each transaction prepares exactly one provider.
Session owns the search order, speculative factory policy and any decision
to compile a replacement. A single coverage walk checks the final private
graph, skips claimed bodies and applies the chosen diagnostic policy. A
factory probe can collect multiple declines while a direct build fails at
the first unsupported operator.

After the provider accepts a concrete layout or a graph, a missing handler
fails kernel creation for both whole and split assignments. The error names
the provider, node and opset and preserves the underlying provider error.
The C API reports `EpFail`. An ordered candidate probing factories may
decline a missing handler before assignment. Other factory errors stop
ordered search. A required factory probe treats either failure as terminal.
The session translates strict CUDA selection into that requirement.

When placement controls select a single provider for the
entire graph, that assignment has the same authority as a region in a split.
Even with a configured CPU fallback, a missing kernel fails the assignment.
The executor opens the kernel factory during compilation without a speculative
factory call. An assigned region compiles against its own executor ID and
generation. Its input layout, constant specialization and output policy
come from the actual compiled kernel after private preparation.
Host offers compiled before that transaction still require unscoped artifacts.

The final root coverage result carries graph-kernel ownership and each
accepted leaf's workspace policy into compilation. This evidence belongs
to the exact provider transaction and frozen graph. Source diagnostics and
nested probes contribute no entries. A child or independently prepared
verification lane resolves its own contracts. Semantic-state inventory consumes the
same ownership decision as dispatch for each selected control-flow node.
Uncompiled child templates and independent logical roots resolve ownership
in their own scopes. A failed claim leaves the inventory uncertified for
portable state. A deferred symbolic check still uses workspace metadata.

A caller-provided region has a final owner. Its boundary carries no
candidate probe or session child compiler. If control flow survives private
preparation, the executor validates fixed tensor ports and keeps those bodies
on the selected Host compiler. Kernel-owned programs borrow a compiler
factory during preparation and instantiate it once only when the final
graph retains bodies. Flat graphs retain no child selection state.
A recompiled sibling of an adopted Host root keeps private child compilation
even when it cannot borrow the original graph. The new executor owns its
child cache and mutable state.

A provider requests concrete kernel checks with
`requires_candidate_kernel_probe`. The default skips speculative creation.
The native CUDA provider opts in. A Host plugin carrying the CUDA label
still owns its compiled artifacts and uses Host ports. Only the binding
determines whether managed strings need Host storage. An automatic search
can retain a private retry copy for a configured CPU or when the provider
also permits an implicit CPU retry. An exclusive claim, a pinned assignment
or strict CUDA policy cannot use that retry. Ordered search retains its
own source and controls the next candidate.

For a static candidate, probing can create concrete leaf kernels before
selection finishes. The build transaction hands each kernel to the ordinary
cache exactly once on a matching executor, artifact generation, node, opset
and ordered input shapes. Constant preparation, state binding and readiness
publication still happen in the cache. Child graphs, graph kernels and
runtime specializations do not consume these leaves. Declining the candidate
drops unpublished kernels and drains that generation. A rollback failure
stops selection. Session retains the primary coverage report while trying
later providers. If whole fallback wins, Session compiles the replacement
from the original graph in a new transaction and records the actual
provider and assigned operators. It never recompiles the primary for its
report. When placement already considered the same candidates, replacement
reuses the resolved CPU without repeating source discovery. A provider's
choice of Host for split completion cannot authorize whole-graph replacement.
If the actual fallback was not considered, the split guard still applies.
Ordered search shares the prepared source graph, including when managed
strings need Host routing. Automatic CUDA selection
saves a private copy before provider preparation, and strict CUDA selection
needs no fallback snapshot.

For a region with parent-supplied output buffers, the executor checks
resolved kernels during construction and skips eager allocation of the
parent's output buffers. A synchronous Host region can resolve a
private tensor at run time. For example, NonZero can produce a varying
number of coordinates when only their fixed-length Shape crosses the cut.
Every specialization, including one compiled after a private extent becomes
known, checks the actual kernel before cache publication. A private view
can feed another kernel. A boundary producer must materialize independent
outputs and cannot determine their cardinality at dispatch. Rejected
specializations remain unavailable on retry and in temporary arenas.

The Metal check `mlx_fixed_cut_keeps_data_dependent_host_intermediate_private`
runs MLX Relu followed by CPU NonZero and Shape. It checks the selected
regions, shared CPU graph, changed values and eight GPU evaluations across
the primary and verification lanes. Each lane must hit the MLX cache after
its first invocation even when the private coordinate count changes.

### Supported graph subset

The mixed executor accepts:

- acyclic top-level DAGs;
- fixed tensor ports with private extents allowed in compiled Host covers;
- tensor values only;
- ordinary named tensor inputs and outputs;
- independent contiguous numeric output buffers at region boundaries;
- immutable initializer inputs;
- model-local functions already legalized by the bounded fixpoint from #602.

Nodes that read or produce `tensor(string)` stay on a string-aware host
provider. Managed strings can be returned as host outputs or shared with
another partition on the same host provider; they are never raw buffers or
cross-provider transfers. Fixed-size numeric results of text operations can
cross to CUDA. Text-only graphs still use single-provider CPU fallback; mixed
graphs with runtime-sized outputs (such as the token output of `StringSplit`)
are outside this slice and fail at session creation.

A routed Native region checks its output count and binding coverage before
submission. Numeric outputs go to prebound storage. Only managed strings
need owned results, in the order of their planned slots. The region publishes
them after successful validation and completion, including repeated outputs.

An explicit mixed plan rejects the following at placement or at the
first kernel specialization that exposes the incompatibility:

- symbolic or runtime-sized boundary outputs and shape relations across cuts;
- control-flow bodies split across regions and sequence operators/values;
- view-producing boundary kernels or strided partition boundaries;
- EPContext repartitioning;
- external writes without an exclusive terminal owner and aliases that
  mutate values shared across regions;
- attribute-parameterized model-local functions that still need overload-safe
  identity and call-site attribute binding.

A routed plan cannot install a single session graph across providers.
The session capture API declines before submission. A retained execution
lane can record, replay and reset eligible Device sequences within the
same plan. Host regions stay in the regular schedule. The trusted CUDA
tests `selected_mixed_cuda_lane_replays_with_host_consumers` and
`selected_mixed_cuda_lane_retires_and_recaptures_one_sequence` check
these guarantees with a separately built plugin on NVIDIA hardware.

## Ownership and transfer semantics

Whole and mixed plans use the same input-name indexing, dense-layout checks,
dimension checks and duplicate detection. A mixed run validates the full
tensor boundary before opening an automatic Device stream or running a region.
Both plans reuse storage for argument positions and symbolic dimensions.
Each call clears and repopulates the tables, including for any input
returned directly as an output. Device submission, fixed append and readback
use the dimensions bound by the same call.

A Native executor keeps the last eligible decode dimensions with the cached
shape plan. On a hit only varying dimensions change. Each recorded input or
output must still have the same role, dtype and declared shape, and the total
port count must match. The executor builds that list only when it builds
the plan. Shape reuse grants no permission to replay a Device graph or reuse
an address.

`run` and `run_host_inputs` bind against the same graph inputs before
the first region executes. Mixed regions borrow the current call's fixed-width
Host views for one invocation. Padding stays
outside the logical span. A forwarded view becomes an owned graph output.
Ordinary executor staging and planned Device uploads still apply.
`run_scoped_host_inputs` checks direct readers before dispatch. Synchronous
Host regions borrow eligible aligned views with the original backing proof.
A private Native reader without a scoped binding contract rejects the run.
Compiled Device calls copy the logical bytes into runtime-owned staging
before upload. Fixed replay and append refill from the current call. Only
the private Device ports can enter a recording, and a failed transfer can
quarantine its staging without keeping a caller pointer. These uploads
still count as transfers.

Device calls acquire the runtime reservation before allocating readback
destinations or staging Host inputs. A busy or quarantined runtime cannot
consume a new Host allocation through these calls. The reservation does
not hold the transaction mutex across allocator callbacks. A preparation
failure releases the reservation without submitting work.

A caller can loan a dense external allocation with
`run_with_external_tensor_bindings`. Both single and routed Host ports
require explicit CPU access through `ExternalDeviceAllocation::is_host_accessible`.
The default is false. All Host access declarations are checked before
requesting the first address. Plugin tensors and pooled buffers preserve
the allocator's answer from the shared tensor ABI. This grants no import
rights on a Device stream. A direct private Device port retains its own
device access contract.

In a routed plan the input must belong to a single synchronous Host region
and the output must be terminal across regions. The scheduler checks each
port, static shape and dtype before borrowing its address. The executor
checks capacity before dispatch. The caller keeps the allocation valid and
synchronized for the loan.

A single loan loop binds current addresses and retires descriptors for
both layouts. Identity ports use one stack-local group. Projected ports
record a transfer permutation only when a group's indices diverge from
caller order. After successful synchronous execution each temporary
descriptor retires its own validation registration without waiting again.
A retained owner keeps its independent registration. Failure or unwind
still runs conservative cleanup and a lost completion invalidates the
retained backing. Only the caller can publish a written buffer after the
full run succeeds.

The ignored Metal test
`mlx_mixed_borrows_drift_external_tensors_in_both_directions` exercises
Drift → CPU/MLX → Drift with two caller-owned plugin allocations.
Run `mlx_mixed_reuses_registered_drift_output` in a separate process to
compare the same graph with Drift writing into a retained Host tensor.
The retained allocation lets MLX import the first output once and reuse
it across subsequent writes. A scoped raw pointer only authorizes access
for the duration of the call. Both cases return the product through a
Drift allocation and check changing values at fixed addresses.

Configure `NXRT_MLX_PLUGIN_PATH`, `NXRT_ML_DRIFT_TEST_PLUGIN` and
`NXRT_ML_DRIFT_BACKEND_LIBRARY` for the built Metal libraries. Use a
fresh `ONNXRUNTIME_EP_MLX_TRACE` file to inspect `managed_copied_bytes`
and `full_copyout_bytes` separately from the binding transfer counters.
Stable addresses alone do not prove zero-copy GPU access.

Reservation and execution enter the same region binding scope. A single
region activates its assigned workspace through the identity schedule.
The routing context checks each exclusive source input and terminal output
against one set of bound value IDs. Reservation validates the same provider,
shape, alias and storage constraints as execution without creating region
loans. Each call returns an empty ID set to its own context, including on
failure. A supplied port can change or disappear on the next call.

Each context also retains a slot for each region that has accepted a
projection or an external loan. On return, including a rejected call, it
drops all projections and loans and clears the transfer-statistic order.
Only empty vector capacity and the region-to-slot index survive. A previously
used slot with no current binding does not block independent CPU execution
during a Device submission. Reservation skips this table entirely.

A sole Native region reserves its workspace directly, including when it
sits between opaque Device calls. The same reservation checks and publishes
metadata for both direct and routed ports. Multiple Native regions first
collect demands for each physical lane and admit every serial peak before
publishing metadata. Deferred diagnostics identify the routed executor.

Workspace reservation, eager execution and replay share reusable port maps
keyed by region-local value and role. Each invocation claims its slots again,
including projected device ports and scoped Host inputs. Persistent ports
require the consuming region's provider instance and device, except for
uncaptured read-only Host inputs from a certified sharing peer. Check these
before reserving workspace, attaching validation recipients, or changing a
capture. A sibling sharing the original provider can reuse the binding.
A device ID alone grants no access. Duplicate owners
are rejected before execution. Unclaimed slots are removed before shape
binding. Only map and geometry storage survives in scratch, with source
indices, byte extents and addresses cleared. The same scope guard owns the
table through direct and routed eager dispatch, reservation, capture and
segmented replay. Rejected preflight and unwinding also return the table.
The executor and parked Host arenas cannot store the invocation's source
slices. Reservation uses capacity for growing axes
and execution refills the current kernel-visible shape.

When multiple capture slots or executors record the same binding, each
installation registers its own generation with that binding. An explicit
reset retires only that generation. Dropping a binding retires all remaining
registrations before releasing its address. An unsuccessful retirement keeps
the allocation quarantined and permits another participant to retry.
Registration and retirement take place outside steady replay.

Whole graphs and mixed native regions use the same eager completion boundary.
An independent region owns validation even inside another executor's kernel.
Lexical control-flow bodies share the parent's submission. A temporary binding
may disappear before a caller reads it, so validation must succeed before the
next region can consume that output. Only persistent bindings can defer
validation to a later read on providers that support it.

### Explicit tensor feedback across regions

Automatic and ordered Device placement can complete a partial Device claim
with a compatible Host compiler in the same weight group. The session keeps
one group membership across the complete plan. Each Native region receives
that session guard when preparing its constants. Whole-only placement still
requires a complete Device program.

`InferenceSession::bind_state` can then bind a graph input to a final output
across a Device-to-Host edge. Device invocation preparation certifies an
empty semantic inventory. Tensor feedback, fixed append retries and independent
CPU work overlapping Device submissions still require stateless participants.
A portable codec alone cannot roll back an advancing generator.

For ordinary capture, reset and restore, the session checks all Native
inventories before lending the first codec. Both identity and remapped
ports use one ordered inventory of lexical paths. Initial capture builds
all fresh codecs before callbacks, so a later factory failure cannot expose
a partial reset. No registry lock is held during a callback. Extracted regions use compact
local node IDs. A live codec must match its original member slot, operation
and ordered source results after private preparation. The session visits
codecs in source node order even if regions execute in a different order.
Unknown inventories, mutable private bodies, ambiguous mappings and mutable
opaque artifacts fail before callbacks. Direct execution retains its lexical
graph paths. Inventory visits do not serialize payloads or undo a visitor's
own changes on failure.

The feedback owner publishes the complete replacement after execution,
readback, output validation and caller acceptance. Aborting the decision
or failing submission or completion keeps the previous version visible.
This gives explicit feedback the ordinary tensor transfer plan. It does
not grant access to a private Device port or alias a committed buffer.

For [temporary synchronous Host replay](../architecture/SESSION_HOST_ARENA.md),
the whole session shares a bounded ticket. The normal region scheduler handles
both borrowed inputs and caller-bound outputs. Private execution preserves
the ordinary plan's prepared scratch and never writes its warmed boundaries.

### Caller-owned Host state

Whole and mixed plans take the same `RegionInputs` alongside external state.
`Tensors` accepts ordinary inputs including strings. `Host` accepts contiguous
views with ordinary upload and borrowing rules. `ScopedHost` lends eligible read-only views to synchronous Host regions
for the duration of the call, including when the writer receives bound outputs.
An unaligned view is staged. A forwarded output must own its storage when the
loan ends. Bind each graph input exactly once, either as a feed or through an
external binding. Reusing the tables never retains a borrowed address.

The Drift workflow's manual `metal_boundaries_only` option checks the
Native CPU / Metal handoff on one macOS runner. It verifies shared bindings
for compatible funded backing and explicit transfers when the CPU allocation
context differs, even if both providers report the same `DeviceId`.

For stable addresses, allocate through the session with the original graph
names. The session selects the actual region allocator. Pass these bindings
to `run_with_device_bindings` on the session or its execution lane. A bound
input must belong to one synchronous Host region. A bound output must be
terminal. For an in-place pair, that region must own both ports. Call
`prepare_host_alias(input, output, slot, axis, rows)` before allocation.
Only an exact declaration from the compiled writer authorizes that pair in
this plan. Otherwise use a separate output. Use the
full static shape and fully committed storage. Private Device ports still
use planned transfers or a certified fixed sequence.

Each invocation checks the allocator, device, extent and port roles before
dispatch. The region borrows the original binding with local names, preserving
its allocation, validation registration and retained input owner. Name
translation leaves the caller's names and addresses intact. Other regions
may submit Device work. The scheduler completes outstanding Device work
before a dependent Host write. A completed write cannot be rolled back if
a later region fails. Use separate storage for transactional replacement.

Both the session and its execution lane accept `run_with_external_tensor_bindings`.
In a mixed plan an exclusive, contiguous Host tensor can be lent to the
synchronous Host region producing a terminal graph output. Other regions may
submit Device work. Use `Tensors` or `Host` for ordinary inputs in that case.
A private Device output cannot take a Host binding, even when publication
would read it back. A lane retains its own stream and workspace across runs.
It never records the caller's Host addresses in a Device capture.
An `alias_host` pair requires that same region to be the only reader of the
past input. A forwarded input, initializer or value still consumed by another
region cannot be used this way. The session checks the complete binding set
before dispatch and translates graph port names to the writer's local names.
Bound positions return `None`, including repeated outputs. Unbound positions
keep graph order and transfer statistics keep caller binding order.

For a fixed KV append, call `InferenceSession::host_alias_writer` with the
original input, output and position names. A mixed plan uses the binding
route to find the writer. A region compiled from a source offer retains the
original names in its plugin artifact even when its executor uses local names.
Pass the original names to `plugin_supports_host_alias` and require a positive
answer for the exact axis and row count. A static two-row approval grants
nothing for a one-row step. Keep independent buffers if the position input
comes through another region or the compiled writer cannot be identified.

At request reset the Native decoder can keep the same fixed Host KV and
recurrent addresses when shared outputs or registered KV owners are available.
It checks the entire replacement map for exclusive ownership, completion,
writability and exact seed geometry before the first write. A live snapshot
forces independent storage. Reset restores nonzero seeds in full. Zero-seeded
fixed KV uses the same checked per-head byte ranges as append undo and
checkpoint rollback. An unknown dirty extent clears through capacity.

For speculative verification, `allocate_retained_kv_tail` reserves just the
draft rows on a certified Host writer. `run_host_inputs_with_retained_kv_tails`
uses the same writer lookup as allocation and checks all pairs before
dispatch. Ordinary bindings and compact outputs enter the same bound
invocation. Temporary external loans use the same region selection and
always require synchronous completion. Ordinary device tensor feeds may
still use a persistent submission. The invocation holds the original
feeds and exclusive destination loans from admission through execution. Each history must have
a live aligned original owner and exactly one consuming input slot. The
separate terminal output must match the draft width, heads, channels and
storage dtype. The plugin sees
the original port names. Each proof is attached to its caller binding before
grouping by region. A projected port borrows the proof and checks the actual
executor, local output ID, dtype and draft shape. Both direct and routed
plans mark the validated output with the full history capacity at binding.
Dispatch reads this local port without indexing the caller's binding list.
A retained execution lane accepts the same compact calls and can reuse its
private Device resources across steps. The marker expires with each loan,
even after an error. The graph retains its full shape,
so ordinary execution refuses a short routed destination. A downstream CPU
region may consume logits while the caller decides which rows to publish.
Discard all candidates after failure and retry from the committed history.

Only the port map survives the invocation. The caller owns the address and
must establish alias legality on the actual compiled path. A failed execution
can leave writes in the supplied storage. For atomic replacement, bind a
separate next-state tensor with `output_host` and commit it only after success.
An optimization that copies a smaller interval cannot authorize rollback.
That requires an explicit write-range guarantee across success and failure.

### Fixed Device append

For two static writers separated by a stateless Host region, bind both on
the same session lane. The group order is independent of execution order.

```rust
let mut lane = session.execution_lane().bind_fixed_append(
    &[
        [("past_k0", "k0"), ("past_v0", "v0")],
        [("past_k1", "k1"), ("past_v1", "v1")],
    ],
    1,
)?;
let outputs = lane.run(RegionInputs::Tensors(&feeds))?;
```

Each compiled Device writer must authorize private, in-place updates of
both buffers. The ordinary binding plan tracks both ends of each pair.
Omit past tensors from the feeds. Supplying a private input a second time
fails before any upload or writer runs. Private results occupy their original
output slots and return `None`. Each writer checks its own
positions against its committed length. Supply the same contiguous range to
each. When writers share one position input, the first uploads and seals it
once. Later writers borrow that exact read-only Device allocation after its
fence. Each requires the same runtime, certified position ports, position
capacity and current row range. Distinct graph inputs keep independent
uploads even if their values match. The lane rejects other shared Device
inputs, uncovered writers and unknown or mutable Native state. It never
duplicates a planned upload or inserts an extra Host bridge.

For both whole and mixed graphs, the compiled writer identifies its one
Host output. Replay reserves that destination inline and returns its slot
and owned readback after the fence. The session routes it directly to the
next consumer without building a per-writer list of private output slots.
The caller still receives every graph output in its original order.

Only after all regions, fences and output conversions succeed does the
lane publish a common prefix. A failed step can leave bytes in the private
suffix. Retry at the previous committed length to overwrite them.
`lane.truncate(rows)` checks every writer before discarding a suffix.
Zero starts a new request. Unconfirmed completion quarantines the affected
writer and prevents reuse of the group.

A single append writer keeps its turn on the stack. With multiple writers,
the lane reuses the turn vector across calls. Each call discards all position
proofs, including on preparation, dispatch or commit failure.

### Live boundary payload

Call `InferenceSession::enable_region_activation_memory_plans` before a
diagnostic run. On a routed plan, `region_boundary_memory_stats()` reports
the largest live payload sampled after a batch completes and before its last
uses retire. A failed dispatch preserves the previous successful sample.
For example, a 16-byte producer, its separate transfer destination and a
16-byte result occupy three slots at that point, for 48 bytes total.

Each live slot contributes its logical payload, even when two slots alias.
Moved readbacks contribute only at the destination. A sample with private
ports, unknown string payloads or overflow sets `complete` to false.
External bindings, provider workspaces and allocator capacity are outside
this measurement. The result cannot be added to per-region activation peaks
or used to infer process RSS.

### Region inputs and transfers

Once the regions are ordered, preparation resolves each input to the
caller's current input, a resident value, or a planned transfer. Only the
first consumer on a destination requests a copy. A shared Host edge keeps
the producer's allocation and owner. Standalone, pinned and compiled
Host regions use the same allocation-context check. Both directions
require an explicit sharing guarantee for the actual pair of providers.
The session rechecks that relationship at build time, even when every
region uses standalone kernels.
The shared mock plugin exercises the same closed cover with both allocator
relationships. A fork of the plugin's configured CPU context borrows both
boundaries with no planned transfers. An independent CPU at the same device ID
plans two Host boundary copies.

Native regions borrow dense interior buffers directly from their owners.
The compiler checks output order before slot-based writes. Inputs carry the
original backing proof where available. Interior edges share the executor's
validation receipt and complete before publication. Only public device
bindings need independent validation recipients.

A failed or unwinding kernel drains its provider before any interior range
can be recycled. If that drain fails, the execution context holds affected
inputs, unpublished outputs and outstanding copy endpoints until recovery.
An invalidated registered input stays quarantined. Persistent external
bindings retain their own completion rules.

For a private, fixed-size value crossing a single Host provider pair,
the plan can use the plugin's shared tensor allocator in either direction.
Both endpoints must share the allocating context and the same Host funding
authority and process manager. The allocator must certify CPU access and
the dtype. The runtime checks the extent and alignment before binding.
Graph outputs, transfers and multi-destination values keep their ordinary
storage. An unavailable optional grant also leaves the ordinary path intact.

A fresh shared allocation holds a step workspace grant through its last
reader. Explicit session warmup can instead retain a fixed allocation and
one session workspace grant per physical slot and execution context.
The planner reuses a slot only after the last synchronous reader releases
the producer's allocation. Both values must have the same ordered provider
pair, dtype and static shape. A region receives all its outputs before it
releases inputs. An overlapping Device submission cannot retire a Host slot.
The program negotiates allocator and geometry once. Decode and verification
keep independent leases whether verification is enabled before or after
warmup. A later warmup retries missing grants and preserves retained addresses.
An allocation error unwinds both sets of new leases. An optional budget
refusal leaves only that slot without a lease. A new writer requires
exclusive access. A failed run never publishes the private bytes. A shared
Host address alone does not guarantee direct GPU binding. The backend can
still stage an incompatible layout.

When neither side offers a shared allocator, a producer can declare a
managed Host input granule. Explicit warmup can retain private edges covering
whole granules under the original allocation's charge. The provider must
certify stable backing for that exact allocation. The consumer receives the
original owner with its scoped loan and can revalidate cached imports.
Retaining the owner grants lifetime only. A failed completion revokes reuse
before another producer write. Ordinary runs without warmup and partial
granules keep invocation-local bindings.

The planner assigns each (source value, owning EP) pair a slot. Shared
readers use the producer's slot. Transfers name separate source and
destination slots. Ordinary submissions and fixed replay use the same
indices for binding, release and publication. Each execution context
retains a position table and storage sized to peak live values. Only
empty storage survives a call, including a failed call. Unfinished
transfers keep their owners in recovery until completion.

For fixed Native tensor ports, the plan also records one checked shape,
dtype, logical byte count and allocation layout. Copies share that metadata
across slots while keeping independent buffers and completion lifetimes.
A zero-element tensor reserves a one-byte placeholder and transfers zero
bytes. Shared storage still requires compatible owners, matching geometry
and a completed prior use. Device-only regions retain their provider layout.
A terminal Device readback resolves any symbols from the current inputs
and checks the actual byte span before publishing an owned tensor.

The plan records the last consumer of each realization independently. When a region
completes, the owner can release a source even if a copy still has readers.
Graph outputs and their Host mirrors stay live through publication. The
compiled output list records the owning region, a materialized Host mirror
when available for a Device result, or a forwarded caller input or
initializer. Whole and mixed plans index the first position of every output
when the graph is finalized. Only that position consumes the producer.
Later occurrences get independent writable tensor storage or share immutable
payloads such as strings and map rows. A bound value leaves every occurrence
empty. The result list keeps the original indices without rebuilding an
output permutation per invocation. Each unique Device output is read back
at most once during publication, including fixed-sequence replay.

Compiled Host roots and routed plans use their admitted session allocation
owner for byte-backed copies of repeated outputs, forwarded inputs and
initializers. Routed Device readback uses this owner too. Moving a produced
buffer into the first output keeps its original allocator and costs no copy.
A private compiler fork can execute a region without becoming the session's
allocation owner. Verify and decode-inline siblings share the same authority.

Verification settles pending work and checks the parent's state inventory
before reserving a new executor header. A direct Host leaf can certify that
its finalized graph needs no per-executor preparation. For a flat graph
without runtime artifacts or a provider fallback report, verification then
borrows the exact immutable graph and initializer backing. Each lane has its
own artifact transaction, kernel bindings, buffers and capture owner. CPU
and the ANE composite over an eligible Host support this contract.

A changed Scan body or a graph without that proof needs private preparation.
The selected leaf builds it through the same assigned-region entry point
as a routed Native region, with the original weight group and resource
envelope. A failure leaves the primary usable and verification unpublished.

Routed verification applies the same proof to each selected Native region.
Each selected Host offer has one compilation call. The provider returns
a privately lowered graph with its exact execution leaf or an unscoped
artifact node. Both use the region executor's caller-bound buffers. A
failed compilation cannot trigger a second attempt through another
representation. For a Native graph, the executor checks the ordered
source ports before and after optimization and keeps immutable weights
inside the region. A folded output consumed by another node is copied
into its disjoint binding before dispatch.
Verification shares the finalized graph while keeping separate mutable
execution resources, including shape-dependent kernels. Both a directly
adopted Host root and a routed whole Host offer can share an immutable
child compiler context for a stateless tensor tree.
Each lane builds its own child executors, workspace and state scopes.

Temporary Host replay checks its funding before replacing workspace and
keeps the original output allocator. Exhausting its budget fails the call
without redirecting allocations to standalone Host memory.

The executor and the mixed scheduler publish directly into the requested
tensor, typed value or externally bound result collection. Synchronous
The device port pass records whether current input shapes use logical
extents, physical capacity or both. Only a mixed set needs to reconcile
shared non-batch symbols. It uses the resolved input IDs and the same
binding indices as retained storage. Cached geometry without a current
owner cannot supply a symbol. Capacity reservation keeps its own bounds.

Host calls, routed numeric regions, capture and segmented replay use the
same count of distinct bound outputs. Repeated positions share one writer.
Owned results, including control-flow bodies with external storage for
interior values, cannot defer completion to a binding read.
The executor checks required destinations and feeds before registering
a submission. Rejected inputs need no new receipt or recovery fence.
Capture checks output coverage once, outside the recording retry loop.
All-bound runs skip the result list and the walk over kernel outputs when
every output has a producer. Producerless outputs still receive their
values before completion. Only successful capture materializes the public
list of bound positions. Managed strings keep their
ordered ownership transfer. A lexical body
uses its parent's submission and publishes tensors through the same writer.
The plan records the first sequence or map output during preparation.
Tensor calls and graph capture decline that output before kernel dispatch.
Use `run_outputs` for containers. An empty map input list has the same
placement requirements as ordinary inputs. Only a successful invocation
returns its collected values. Caller-owned storage still follows the
separate write and rollback contracts.

Once all scoped bindings have ended, a completed, contiguous Host allocation
can move directly to its output tensor. The allocation must be owned, agree
with its provider's device and have the exact storage length. The tensor
keeps the original allocator alive through its own drop. Other buffers use
the copy path. Caller inputs and initializers retain their original owners.

- Native numeric boundaries use provider-owned `DeviceBuffer` storage.
  Pricing and binding resolve transfers against the selected region
  devices and port kinds. Binding indexes each copy by value and receiving
  provider. Only the first consumer stores the copy action. Later consumers
  use the same resident slot. Uploads and asynchronous buffer copies order
  the receiving provider's compute queue with transfer fences. A Host reader or a different provider instance needs
  a completion check for the batch before reading. On the same private
  device queue, the scoped region's completion covers the transfers.
  D2H copies write into the destination Host buffer.
  If submission or a wait fails, the session drains the destination before
  retiring either endpoint. A failed drain quarantines the affected buffers
  and their grants. A later invocation must complete that drain before
  dispatch. If teardown still cannot establish completion, the session
  retains those allocations for the lifetime of the process.
- Compiled Device ports use opaque plugin tensors, including on unified
  memory. The selected port contract determines whether an edge needs
  an upload or a completed Host readback. Publication can reuse a readback
  from the same producing EP. An uploaded Host output stays on its original
  Host allocation for publication. A hardware ordinal alone cannot authorize
  sharing between plugin instances.
  Placement normally samples the Device tier for opaque resident bindings
  and the Host tier for Native Host buffers. On shared memory, a caller can
  explicitly delegate a Host `SessionWorkspace` grant to a governed Device
  factory. Placement then samples the remaining capacity inside that grant.
  The grant pays for port admission once, independently of the execution
  ordinal. It does not grant CPU access or remove transfer fences.
  With prepared execution resources, closed Device candidates can compete
  alongside their original CPU provider. Each must retain that exact CPU
  instance, even if the CPU supplies a private compiler for the plan. The planner checks its resource domain before Device discovery.
  The same search handles partial pins, fully assigned cuts and unpinned
  work. A modeled Device ceiling may rule out an assignment before Compile.
  With mixing disabled only a single provider can own the graph.
  Mixed Device placement still requires governed static registration and
  independent compilation for automatic selection. The standard MLX
  Device factory retains whole-program execution. The [governed MLX
  factory](../../crates/nxrt-ep-mlx/README.md#resident-device-tensors)
  supports both whole and mixed plans. The Metal regression compares
  Neg → Relu → Neg as a single MLX region and with Relu pinned to CPU.
  For four Float32 elements the single region uploads and reads back
  16 bytes each with one Flush. The split plan transfers 32 bytes each way
  with two Flush calls. These are plugin ABI counts. Separate fixtures cover
  failed readback, capture and refusal to share opaque peer storage.
  Synchronous uploads move their descriptors directly into the Compute context.
  The lane reclaims the ports after all readbacks succeed. Synchronous,
  streamed and replayed calls use the same readback loop. Each call funds
  only its Host destinations and borrows the compiled slot order. A complete
  Host readback can publish its table directly. Region feeds
  and feedback sessions iterate in compiled order without a second input
  table. Ordinary feedback uploads reuse the stream's Host staging buffer.
  Forwarded and resident inputs use the same runtime, descriptor and geometry
  checks. Only nonempty Host inputs need upload storage. A single external
  producer stays alive through the fence, including on acquisition failure.
  The runtime registry checks all new allocations for duplicate addresses.
  Calls also check their own bindings for conflicts with borrowed storage.
  Retained lanes reuse the empty Host tables for output slots and
  eager ordered calls. Binding moves exclusive loans into the pending work.
  Reusing a table never releases a Device allocation before its fence.
  A dynamic scratch list belongs to its region and contains only the loans
  actually requested on its last completed invocation.
  All Device calls share one scratch refusal policy. Synchronous calls with
  no stream bind an empty loan list and check it before any readback.
  Even if Compute reports success, a rejected request prevents publication
  or forwarding. A failed fence still quarantines all outstanding loans.
  A fresh invocation starts with a clean record and the last committed state.
- Managed strings stay in Host tensors and never use raw byte transfers.
- Adjacent Device regions on one EP share a fence while each compiled
  call certifies the exact stream. Eager and fixed submissions stage external
  inputs and completed Host results at their first reader before enqueue.
  A scheduled Device release or a declined certificate ends the eager
  sequence. Each submission binds prior
  results as residents and uses precomputed producer ports for results within
  the sequence, including non-adjacent producers. Admission checks all links
  before enqueue. A single certified call uses the same admission checks
  and the same inline pending storage and completion as a single call with
  dynamic scratch. Only longer eager batches need a dispatch table. Dynamic
  calls retain per-call scratch budgets and fences. The `session.device_sequence`
  trace records the number of certified calls in `calls`. Ordinary `run` stays eager.
- After a successful stream submission (including a single call with
  dynamic scratch) or any fixed-sequence replay, the calling thread
  runs consecutive compiled CPU regions with a complete, empty semantic
  state inventory and external or already local inputs. Unknown or mutable
  state waits for completion, as do imports, transfers, caller-bound writers
  and subsequent Device submissions. A failed Device
  fence therefore cannot expose writes by a later bound region. The plan
  never moves a later region ahead of a blocked one. The `session.independent_cpu_regions` span records the
  planned count in `regions`. A CPU error still drains the stream. A partial
  submission skips CPU work and fences all submitted calls. If completion
  is unknown, the runtime retains buffers and any captured executable.
  Cold capture and recapture keep their preparation fences.
- Call `InferenceSession::heterogeneous_plan` to inspect mixed placement.
  Explicit and automatic placement share `InferenceSession::execution_lane`.
  A lane borrows the session exclusively and retains the Device stream across
  runs on the same thread. Retained lanes reclaim exact-size eager port
  allocations after the last consumer or readback and recheck dynamic scratch
  requests on every call. A Device result consumed privately by Native
  regions can reuse a Host readback port on this lane. For a synchronous
  kernel the planner binds a private result with one Host destination
  directly to that destination during Compute. Several readers on the
  same provider share it. Public results and multiple destinations keep
  the normal publication path. Synchronous, streamed and fixed-sequence
  downloads borrow only exact-size backing from the same provider. The
  transfer owns it through the fence. The final reader returns it to the
  lane, a size or owner miss releases incompatible idle ports, and an
  ambiguous transfer quarantines the loan. Host-only plans never open a
  stream. Temporary Host arenas still require a fully synchronous plan
  without Device calls.
- A completed Device download has one owner. The same Rust port carries
  the allocation and its provider through eager execution, replay, fixed
  append and reserved state export. An earlier reader or a different
  provider gets its own copy. Only the last matching reader can move the
  backing into a tensor. A graph result stays independent of the lane
  even when a Host region also reads it. Immutable snapshots and retained
  uploads can still share their owners.
- Retained lanes automatically reuse fixed bindings when one eligible
  certified eager batch already contains all Device work. This doesn't
  lengthen the eager submission or allocate a second set of ports.
  The first successful run warms those bindings. The next valid run attempts
  graph capture once; a clean backend decline keeps prepared eager dispatch.
  Warmup and recording each finish before the first replay. Independent
  CPU regions can run after that launch and before the replay fence, just
  as on subsequent replays. A recording decline keeps the warmup result
  and leaves CPU work in its ordinary schedule.
  Other plans keep liveness-scheduled eager dispatch. A one-shot session run
  doesn't retain these bindings. Use `lane.disable_fixed_sequences()?` to
  return to ordinary eager dispatch. Reset and disable both check pending
  completion and runtime quarantine before retiring lane recordings. Reset
  keeps the bindings. Disable releases them only after retirement succeeds.
  A failed completion check leaves the recordings, bindings and policy intact.
  Disabling fixed sequences never removes a direct session recording.
  Switching between ordinary and bound Host
  ports preserves the fixed Device sequence. Only private Device addresses
  enter its capture. A fixed append owns separate Device ports and ends
  automatic reuse on that lane. The consumed lane releases its bindings
  before the new private ports draw on the same device budget.
  The `built_in_cuda_batches_only_liveness_safe_device_sequences` fixture
  checks default recording and replay on real CUDA, and verifies that a plan
  split into multiple Device batches stays eager by default. It also checks
  that explicit capture can combine three calls with two distinct inputs.
  `built_in_cuda_verify_retirement_keeps_primary_replaying` checks that
  sibling lanes record independently on the same mixed program. Retiring
  and dropping the verify lane leaves the primary replaying, and outputs
  already returned to the caller remain valid.
  The GPU-free `declined_verify_recording_keeps_primary_replay_and_allows_explicit_retry`
  fixture checks a separate case: a clean verify recording decline leaves
  the primary replaying, while an explicit verify retry reuses its prepared
  bindings and does not change outputs published by either lane.
- `enable_fixed_sequence_reuse` cancels a pending default recording and
  keeps fixed eager execution, including eligible cuts that cross an earlier
  eager release. It does not retire already captured graphs.
  `enable_fixed_sequence_capture` also schedules an initial recording for
  eligible sequences that have not tried recording, preserving any already
  prepared bindings. A warmed sequence checks the lane policy at its next
  dispatch. Changing the policy does not rewrite individual recording attempts.
  Both use a nonempty prefix of a liveness-safe
  ordered sequence.
  A single compiled call can represent the entire graph. It must pass the
  same stream, scratch and lifetime checks as a longer sequence.
  Each region in an explicit sequence can introduce an external input
  or a completed Host result. The region program records first uploads and
  public readbacks in region order. Each streamed region stores its port
  ranges. Each lane selects its own certified prefix and stores its call
  count. The first and last calls bound the port ranges for the prefix.
  The lane refills each input once before dispatch or replay. Later readers
  reuse the same allocation. The Host source keeps its original last use,
  including publication when it is also a graph output.
  Resident inputs identify their producing Device port when available.
  Eager batches forward outputs within the batch and bind completed slots
  for earlier producers. Fixed sequences must include all Device readers
  of their private bindings. They may cross the eager
  release of refillable private ingress or a private output produced and
  consumed entirely in the sequence. These allocations remain charged to
  the governed Device allocator. Other releases, an input that needs an
  outside Device producer, or an intervening Host region end the sequence.
  One-shot eager submissions release idle loans at completion.
  If the extra retained backing does not fit, the lane reports the allocation
  failure and disables the fixed sequence at that start. A later invocation can try the
  ordinary submission without those retained bindings.
  At build time the eager port map and last-use schedule identify the
  earliest binding and latest Device reader required by each call. A lane
  checks the actual stream and retains only a prefix containing all of its
  bindings and readers. A decline can leave an independent suffix eligible.
  Replay keeps internal outputs private and registers only the output
  slots needed for Host copies or publication.
  A later Host reader uses the planned Device-to-Host copy after the
  fence, including on internal edges. This same copy can serve publication.
  `built_in_cuda_replays_a_mixed_cover_with_a_host_consumer` checks the default
  CUDA path: CPU `Cast` and `Sqrt` consume a captured `Relu` result, which is
  also published without a second readback. Replay uses a different input
  backing, and outputs from the capture run remain valid after teardown.
  The lane refills inputs in place, owns private Device storage, and releases
  captures on drop. Ineligible sequences
  keep their ordinary placement. Explicit capture can warm and attempt
  recording on the first eligible run. A clean recording decline
  publishes the completed warmup once. Later calls refill the same buffers
  and submit the certified sequence with one fence. Only successful captures count toward
  `captured_device_sequence_count`. A failed submission, recording or replay
  fails that run and disables the sequence in that lane.
  The `session.fixed_device_sequence_prepare` span includes the warm-and-record
  attempt and records `recapture` and `captured`. Subsequent calls use
  `session.device_sequence_replay`
  or `session.fixed_device_sequence_run` according to the retained execution
  mode. Each trace records the number of submitted regions in `calls`.
  `retire_fixed_sequence_capture` takes the sequence's first region index
  from the mixed plan. It releases that executable only; its bindings still
  stay live for certified eager dispatch and other captures keep replaying.
  Drop the lane to release its retained ingress and outputs and restore eager lifetimes.
  Once capture is enabled, `request_fixed_sequence_recapture` schedules one
  warm-and-record attempt when a retired or previously declined recording's
  prepared sequence next runs. It does not recreate its bindings or retry
  a recording decline automatically.
- Placement estimates charge an inbound realization to its first consuming
  partition. Unknown link rates or symbolic transfer sizes remain unknown,
  rather than appearing as free copies or one-element estimates.
  Matching device IDs and unified memory alone do not certify shared storage.
  Measured bandwidth without measured latency gives only a lower bound.
- Each Native region sizes workspace from its own kernel metadata.
  Regions running serially on the identical provider instance can share
  scratch when the funding scope matches and the provider declares
  synchronous Host completion. Each
  lifetime uses the largest minimum, preference and alignment in that lane.
  Separate provider instances retain separate lanes even on one device.
  The execution scope returns the whole lane on success, error or unwind,
  including its pressure registration. Captures, pins and private arenas
  cannot borrow a shared lane.

One scheduler advances both identity and remapped ports. It checks the
executor instance against the workspace plan before each Native submission,
including independent CPU work during a Device batch. It retires crossing
values after completion. A single identity region stores its assignment
inline and needs no crossing values or Device lane. Only scoped regional
bindings may run with a borrowed workspace.

Direct workspace preparation accepts partial metadata. All plans reject
duplicate names and competing Host and external owners before reserving
workspace. Shape checks on the supplied tensors take precedence.

Call `prepare_with_device_bindings` with a complete routed invocation before
running it. Preparation validates the feeds and bound ports, reserves known
workspace and leaves outputs untouched. The report sums the capacity bounds
of independently funded lanes. A later preparation after pressure must
readmit physical allocations even if kernel metadata still matches.
Each context refills its peak table on preparation. It stages only changed
metadata and publishes those changes after all owners admit their peaks.

For a static region with no child graphs, preparation and execution share
the same workspace metadata. Binding a dense output with exactly its declared
type and shape leaves the metadata unchanged. Prefix views, physical strides
and unresolved output extents remain part of the cache key. A deferred site
still needs its live inputs. Estimates involving symbolic bounds or child
graphs cannot replace exact execution queries.

A session call reports Device scratch as deferred. Preparing on a retained
execution lane can open its stream and check the scratch-free declaration
of each compiled call without uploading tensors or launching kernels.
Dynamic requests stay deferred. Dispatch checks the actual stream again.
Even a complete report grants no permission to record or replay a graph.

`InferenceSession::heterogeneous_placement_report()` exposes assigned node
counts by EP and planned cross-provider transfer counts. Session warmup,
trace configuration and intermediate release policy reach each Native
executor in the plan. Cache and control-flow counters sum those executors.
They exclude the private caches of opaque Device dispatches.

## Correctness invariants

1. Every accepted leaf node has exactly one selected EP.
2. Planning validates the entire supported subset before dispatch.
3. Every partition input is materialized on the selected EP before its kernel
   reads it.
4. Transfer fences complete before destination consumption.
5. A buffer is released exactly once by the EP that allocated it.
6. Mixed execution never masquerades as a single-EP capture key.
7. All-numeric sessions with automatic splitting disabled retain the single-EP
   path unless given an explicit mixed placement plan.
8. Unsupported state/control-flow/sequence/dynamic/view/capture cases fail
   closed with actionable diagnostics.

The merged acceptance tests lock a fake accelerator/CPU
`Relu -> Abs -> Neg` chain to two accelerator nodes, one CPU node, three
partitions, two transfers, and byte-identical output. A delayed fake async copy
proves that removing `wait_fence` corrupts the output. The real CUDA test locks
the same placement and transfer shape on the RTX 4060 path.

## Remaining phases

The remaining work is explicit:

1. Dynamic/shape-keyed placement and safe runtime-sized tensor outputs.
2. Persistent external binding, KV/state authority, and alias semantics across
   EPs.
3. Child heterogeneous executors for `If`, `Loop`, `Scan`, and sequence values.
4. Materialization of strided/view boundaries instead of pre-execution refusal.
5. Overload-safe function identity and correct call-site/`ref_attr_name`
   attribute binding.
6. Extend recording reuse beyond certified fixed sequences when safe.
   Measure invalidations, transfer overlap and retained bytes on each device.
7. Cost-aware region selection, pinned D2H staging, peer/multi-GPU copies, and
   end-to-end measurements of split versus homogeneous execution.

Issue #603 is **closed**. It tracked the older function-inlining phases: #602
landed the bounded legalization fixpoint, and #2095 exposed the first public
opt-in execution slice. The remaining list above is the current scope; the
closed issue's old “public wiring is deferred” wording is no longer current.

## Validation commands

The CPU-only planner/executor contract:

```powershell
cargo test --locked -p nxrt-session hetero::tests -- --nocapture
```

The real CUDA acceptance test on a configured CUDA 13.1 host:

```powershell
$env:NXRT_REQUIRE_CUDA = "1"
cargo test --locked -p nxrt-session --features gpu-tests `
  --test hetero_cuda_gpu -- --test-threads=1 --nocapture
```

Do not infer dynamic graph support, stateful decode support, or mixed capture
support from either test.

### Device plugin execution and readback

The commands above skip the ignored plugin tests. On each Linux host, keep
ORT unavailable, use the same Cargo profile for the plugin and test binary,
and check the test names and nonzero pass count. Cross-compilation alone
checks only the Rust callers.

On NVIDIA hardware, check the shared runtime, Host consumers, replay refusal,
private bindings and recapture. The last command measures capture cost and
should run separately on an idle GPU with tracing disabled.

```bash
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
cargo build --locked --release -p nxrt-ep-cuda
export NXRT_CUDA_PLUGIN_PATH="$(cd "${CARGO_TARGET_DIR:-target}/release" && pwd)/libnxrt_ep_cuda.so"
cargo test --locked --release -p nxrt-session --test trusted_cuda_plugin -- \
  --ignored --test-threads=1 --nocapture selected_mixed_cuda_lane_ \
  governed_cuda_selected_regions_share_one_device_runtime
cargo test --locked --release -p nxrt-session --test trusted_cuda_plugin -- \
  --ignored --exact --test-threads=1 --nocapture mixed_cuda_capture_cost_probe
```

On AMD hardware with ROCm, check placement across a Host region, bounded
workspace and pointwise Device I/O. The test binary finds the AMD plugin
in the Cargo profile directory. These checks do not establish HIP graph capture.

```bash
export NXRT_ORT_LIB=/nonexistent/nxrt-no-ort
cargo build --locked --release -p nxrt-ep-amdgpu
cargo test --locked --release -p nxrt-session --test trusted_amdgpu_plugin -- \
  --ignored --test-threads=1 --nocapture governed_rocm_pointwise_ \
  governed_rocm_orders_device_regions_around_a_listed_host \
  governed_rocm_runs_budgeted_fixed_device_cover
```
