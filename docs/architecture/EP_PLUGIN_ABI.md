# EP Plugin & External Memory ABI Architecture

This document defines the single authoritative plugin wire contract for `nxrt`.

## 1. Execution Provider Plugins: Standard ORT EP C ABI + Versioned nxrt Extensions

Every EP plugin `cdylib` speaks the **standard ONNX Runtime Plugin EP C ABI** as its base layer:

- Required base symbols: `CreateEpFactories` (and `ReleaseEpFactory` for factory teardown), returning standard `OrtEpFactory` / `OrtEp` / `OrtNodeComputeInfo` vtables.
- **Third-party compatibility**: Any standard ORT EP plugin loads into `nxrt` with zero nxrt-specific exports.
- **Upstream compatibility**: First-party plugins (`nxrt-ep-cpu-plugin`, `nxrt-ep-cuda`, `nxrt-ep-drift`) remain standard ORT EP plugins usable inside upstream ONNX Runtime.

The Rust wire declarations live in [`nxrt-api`](../../crates/nxrt-api/README.md)
and are shared by the Native host and plugin exports. They retain the ORT wire
names and callback layout without requiring the ORT SDK, a reference runtime,
or build-time binding generation. `nxrt-ep-api::abi` implements the Native
host side; the ORT reference adapter is a separate consumer of the same
declarations. For C or C++, the nxrt extension headers forward-declare opaque
handles. Code that accesses the full `OrtApi` table must include the matching
ABI header explicitly.

### Single Extension Discovery Entry Point (`nxrt_ep_query_extensions_v1`)

Plugins that opt into nxrt-native capabilities export **one** additional C symbol alongside `CreateEpFactories`:

- C header: [`crates/nxrt-ep-api/include/nxrt_ep_extensions.h`](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h)
- Rust contract: `nxrt_ep_api::abi::extensions` (`NxrtEpExtensionsV1`, `QueryEpExtensionsV1`)

Design invariants (fail-closed):
1. **Size & version negotiation**: The host initializes `struct_size = sizeof(NxrtEpExtensionsV1)` and `version = 1`. Mismatched `version` or truncated `struct_size` fails load immediately.
2. **Explicit capability bitmask**: Every optional callback has a dedicated `CAP_*` bit (`configure`, `create_governed_factory`, `cuda_legacy_stream_fence`, `validate_external_device_range`, `retain_model_function`, `get_shared_tensor_allocator`, `query_unload_readiness`, `probe_device_available`, `query_offload_telemetry`, `device_argmax`, `query_device_graph_api`). Unknown bits outside `CAP_KNOWN_MASK` fail closed; advertised bits with NULL pointers fail closed; unadvertised slots are ignored.
3. **Panic containment & explicit ownership**: Every `extern "C"` entry catches panics before returning across FFI, and every owned handle has a paired release callback (plus optional `query_unload_readiness` for teardown gating).
4. **In-kernel resource envelopes**: Per-invocation host resource/arena bindings flow through the versioned `resources.rs` envelope inside `OrtKernelContext` (preserving raw pointer provenance under Miri Stacked Borrows).

Legacy plugins and C test fixtures that do not export `nxrt_ep_query_extensions_v1` fall back to individual legacy symbol probing; new plugins MUST export `nxrt_ep_query_extensions_v1`.

The shared ABI transports hardware descriptors and factory options. It does not
probe vendor runtimes or choose a provider, library path, or configuration.
Device plugins either register their own hardware or receive an explicit
`PluginHardwareDevice` selected by the caller. Versioned C wire slots retain
their names and layout, including optional vendor interoperability callbacks.

For standard plugin-enumerated strict symbolic Device profiles, a plugin with
configured factory creation may advertise the optional
`CAP_RETAIN_CONFIGURED_MODEL_FUNCTION_V1` tail slot. The pre-factory callback
receives the same pinned `nxrt.pre_factory.*` key/value pairs as factory
creation, with the prefix removed, and no unrelated session settings. It
classifies the declaration and executable body independently without creating
a factory or opening a device. A scoped zero declines the call; it is not
retried with the image-wide `retain_model_function` callback. Existing
profiles and images without the new slot keep the image-wide behavior.

To reproduce the AMD retained Q4_K token-row check, build the AMD plugin from
the same checkout and stage it beside the `trusted_amdgpu_attention` test
executable. The fixture contains its own packed table; no model download is
needed. Use ROCm/HIPRTC and a gfx942 device, and hold the shared host queue and
lock when applicable.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --locked --release -p nxrt-ep-amdgpu
cargo test --locked --release -p nxrt-session --test trusted_amdgpu_attention \
  --no-run --message-format=json > "$CARGO_TARGET_DIR/regional-build.json"
probe=$(python3 -c 'import json,sys
with open(sys.argv[1]) as f:
    probe, = [r["executable"] for r in map(json.loads,f)
              if r.get("executable") and r["target"]["name"] == "trusted_amdgpu_attention"]
print(probe)' "$CARGO_TARGET_DIR/regional-build.json")
cp "$CARGO_TARGET_DIR/release/libnxrt_ep_amdgpu.so" "$(dirname "$probe")/"
"$probe" --ignored --exact --nocapture \
  symbolic_rocm_retained_q4_k_token_rows_feed_masked_flash
```

The test checks signed index boundaries, packed row samples across all three
blocks, retained state after a rejected submission, and actual masked Flash
against CPU. It is a regional check, not a GPT-2 acceptance test.

### Optional CUDA graph executable tail

Rust providers use an executor owner, scheduling role and installation
generation. The role alone grants no permission to replay or retire a graph.
CUDA allocates the lifecycle on first capture. Direct CUDA kernel fixtures
have a separate namespace in the same registry. A numeric owner on the wire
cannot select their recordings, even if both libraries issued the same ID.

The device-graph table keeps its original token callback prefix. A caller
that supplies space for the complete executable tail can retain a sealed,
opaque graph executable, query its segment count, replay by segment index,
and release the handle. Size negotiation never writes a partial tail.
If the tail is absent or incomplete, use the valid token prefix. If token
negotiation also fails, execution remains available without graph capture.

Native requires a retained executable after recording. Both whole and
segmented schedules replay it by index. The executor verifies liveness and
segment count before installing the handle alongside the binding signature
and provider artifact requirement. A failed installation retires the exact
generation without retrying work already executed during capture. The
token-only prefix above remains available to external factory callers.

The handle belongs to the factory and exact capture generation that sealed
it. Resetting that token revokes all its handles; a revoked handle reports
zero segments and cannot replay a later capture in the same slot. Releasing
the handle does not reset the installation. Keep the factory and loaded
plugin alive until the release callback returns. Reset all live installations
for an owner before retiring that owner.

For the synchronous CUDA plugin profile, the owning executable also retains
its replay validation authority. Replay reports device validation flags
before returning. If another validation submission is pending, replay
refuses to launch rather than borrowing that submission's latch.

The CUDA factory host can schedule independently retained executable segments
with `replay_graph_sequence`. Each CUDA factory binds its captures to one
immutable compute stream. Every handle must belong to that same factory;
matching the device ordinal alone is insufficient. The host checks all
handles and segment indices before launching and specifies their order. The
backend still checks liveness at launch; the sequence is not transactional if a
graph is retired concurrently or a launch fails. Callers serialize other work
that touches the same bindings. Capture and resource ownership remain
independent per graph owner.

### Runtime Discovery for First-Party CUDA Plugin (`NXRT_CUDA_EP_LIB`)

`nxrt_session::plugin_interop::cuda::discover_cuda_plugin_library()` locates `libnxrt_ep_cuda.so` / `nxrt_ep_cuda.dll` in deterministic order:
1. `NXRT_CUDA_EP_LIB` (explicit full path override; fails closed if missing).
2. Registered search roots (`set_cuda_plugin_search_paths`, e.g. installed Python wheel roots).
3. Sibling of `current_exe()` (covers `target/{debug,release}` and colocated binary distributions).

### Explicit configured CUDA for authored Native decoders

Rust callers can build `nxrt-ep-cuda` with `--features cuda`, create a
`GovernedDeviceMemory` for the intended CUDA ordinal, and pass their trusted
library path and authored geometry to `nxrt_session::plugin_interop::cuda::configured_device_spec`.
Select that spec through the existing `EngineConfig.native_device =
Some(NativeDecodeDevice::TrustedDevicePlugin(spec))`. The selected image must
advertise `CAP_CREATE_CONFIGURED_FACTORY_V1`; neither a legacy factory nor
CPU/ORT substitutes for this request. The factory uses the supplied authority
for Device allocations, and the complete named decoder retains its state on
Device between successful buffered turns.

For governed Device selection, the Native host sets an internal compile-only
marker at `CreateEp`, independent of the approved factory entry point. The plugin
still checks every claim against its typed registry entries but does not build
an ORT dispatch registry
in a host that cannot use one. It declares statelessness only after inspecting
every compiled kernel for private node state. Use a host and CUDA plugin from
the same build for this path. External ORT retains its dispatcher registry.

The explicit CUDA device selector supports compatible authored token-input
decoders with invariant state and fixed single-row logits in buffered named
and stateless turns, and in named committed-batch streaming. Stateless turns
start from the authored seed, retire their Device state after completion, and
leave named state untouched. Named batches commit one token at a time; callers
can append to the last committed turn or close the session to retire its state.
Buffered named turns also support eager multi-row prefill on authored
text graphs with bounded append KV, separate query/past/present extents,
and a single FP32 last-token logits row with fixed vocabulary width. Prefill uses
Native chunking and keeps fenced KV successors on Device. Symbolic plans are not admitted to
stateless generation or committed-batch streaming.
Authored decoders may declare INT64 position IDs `[1, query]` and a
one-element INT64 logits index. The Engine binds one sequence, passes absolute
positions, and requests the final logits row of each chunk.
An authored INT64 attention-mask input `[1, past+query]` receives the canonical
text visibility mask for the complete prefix at each chunk. This route does
not accept request-static or routed overrides to generated mask inputs.
An authored symbolic decoder may also declare a query-aligned FP32 hidden
output `[1, query, features]`, independent of logits selection. Generation
keeps it on Device outside the KV carry. The existing embedding API reads the
hidden output on request without changing a named session's KV or cursor.
Interpreted workflows, graph replay, weight offload, speculative
streaming, and legacy per-token streaming callbacks remain unsupported.
Explicit Native `--device cuda[:N]`, `EngineConfig.native_device =
Some(NativeDecodeDevice::Cuda { .. })`, and Session
`DevicePreference::Explicit { device_type: DeviceType::Cuda, .. }` use the strict plugin without
fallback. Session's generic GPU preference uses the same strict CUDA
plugin. Session's default remains CPU. Engine auto-detection probes the CUDA
plugin. Engine partition placement, including model-declared CUDA, uses the
staged plugin with the selected ordinal and any governed device budget.
Only explicit direct kernel tests link the Rust implementation.

The configured CUDA route retains canonical FP32 `pkg.gguf::MulMat`
projections and unbatched `pkg.gguf::GetRows` embeddings over owned immutable
packed initializers rather than expanding their portable bodies into dense
weights. `GetRows` takes INT32 or INT64 indices. Native checks the verified body,
ordered operands, types and packed extent before claim and again before
compilation. External ORT admission is unchanged.

Explicit Native CUDA can also prepare a bare GGUF for **named buffered text
generation** when its imported graph proves the indexed token decoder
contract, including absolute positions, a full-prefix mask, query-aligned
hidden output, and bounded, separate-owner FP16 append K/V. The prepared
source pins the configured CUDA plugin and device ordinal; leaving the device
unset when loading that source inherits the pinned route. Incompatible
graphs or policies fail without fallback. Automatic GGUF placement is unchanged.

Configured Native CUDA accepts a Bool mask produced inside the partition, or
a supported floating-point mask, at standard ONNX `Attention` input 3. Q, K,
and V still need matching floating types. Strict Device boundary types and
external ORT admission are unchanged.

### Runtime discovery for the AMD GPU plugin

On Linux, build `nxrt-ep-amdgpu` and install
`libnxrt_ep_amdgpu.so` beside the application. Explicit `Rocm` device
selection in `SessionBuilder` opens this image through the standard dynamic
plugin loader. The factory binds the selected HIP ordinal and uses the same
HIP stream for the shared device allocator, copies, and MIGraphX execution.
ROCm must be installed under `/opt/rocm`; the runtime does not link the AMD
provider or ROCm libraries.

The initial AMD GPU plugin accepts contiguous, rank-2 FP32 `MatMul` at ONNX
opset 29 only. Older graphs can use the Session's standard opset conversion
policy; the plugin itself does not convert them. It uses the strict Device
profile: unsupported graphs fail to load instead of running on the CPU.
`Session::run` stages host
boundaries explicitly; compatible resident plugin invocations can feed a
device result directly into a later invocation.

Native resolves storage access when it loads the registered allocator.
A runtime may permit staging only or also permit resident bindings.
Stream support governs completion independently. A stream-aware staged
plugin still cannot expose resident tensors, accept external Device
producers or enter retained replay.

Each compiled claim carries its own input bindings, compute context and
output allocation strategy. Host outputs are caller-sized or kernel-sized.
Device ports carry static extents or a template resolved for each invocation.
Neither a concrete shape nor a resolved symbolic extent grants access to
Device storage. Ordered submission and capture require their own checks.

For a complete strict Device claim, the Native host verifies that the node
membership and full source boundary match exactly, with no duplicates. The
Compile projection and invocation then use the model's declared port order,
not the order in which the claimed nodes encounter their inputs and outputs.
Source-region discovery uses the same geometry, ownership, and boundary proof
without calling Compile. Given already retained source regions, the provider
can offer complete strict Device claims for the remaining closed components
in the original graph's IDs. `strict_device_region_offers` binds each offer to
that provider, its verified graph projection, and the original initializer
resolver.

An EP can negotiate `GetExecutionProviderApi("nxrt.device_region_work", 1, …)`
and use `add_nodes_with_work` in place of `AddNodesToFuse` for a claim. The
Native host copies the records into the same claim; incomplete Device
proposals are still not executable. Report the exact lowered memory traffic,
compute and launches, excluding host-planned transfers. If lowering work is
unknown or the host lacks the extension, use the standard unpriced claim.
This is cost metadata, not permission to compile, allocate, or execute.
The ORT ABI and ordinary claim callback are unchanged.
ROCm reports nonempty, fixed, equal-shape dense FP32 and FP64 `Add`, `Sub`,
`Mul`, `Abs`, and `Sqrt` when the entire admitted recipe uses those kernels
without initializers. Eligible current-opset source uses the same validated
recipe. Each record describes one actual launch, logical tensor traffic, and
modeled arithmetic, not measured bandwidth or hardware FLOPs. Other ROCm
recipes remain unpriced.
CUDA reports dense, fixed-shape `Relu` and `Sqrt` when the entire admitted
private lowering consists of those attribute-free standard unary calls
without overloads or initializers.
Each dispatch reports a read and write at its FP32, FP16, or BF16 storage
width, FP32 arithmetic, and one launch. Half storage requires both CUDA
half headers. The same validated recipe applies to eligible current-opset
source; partial proposals and other CUDA recipes remain unpriced. For example,
ordinary governed `Abs` dispatch includes a stream drain, which the launch-only
report cannot express.

Compiling a selected offer validates that same complete region
again and never substitutes another offer or provider. Resolve the resident
ports once with `resolve_resident` for the current extents. Use that geometry
for uploads, output sizing and dispatch on the same runtime. A single
`prepare_dispatch` binds completed tensors and earlier outputs in port order.
It checks the input count and propagates lookup errors before taking exclusive
output and scratch loans. Forwarded outputs require ordered submission.
Scratch loans are whole allocations supplied in callback request order,
preserving their device allocator's alignment without suballocating them.
Outside capture, `prepare_budgeted_dispatch` requires completed inputs.
Supply an empty list or exclusive scratch loans from a completed invocation.
Every request consumes
its current byte budget, including a reused allocation. Matching requests
reuse the same whole allocation. On a size change, the unissued suffix is
released before allocating replacement backing. A shorter request list
retires the unused suffix at completion. No request retries Compute.
Prebound dispatch retains its allocation-free contract and rejects a missing
or undersized loan.

Each Native Compute context holds one workspace owner. Host invocations
serialize scratch callbacks and retire pooled loans after Compute. Device
invocations keep the selected allocator, caller loans or replay slots on the
submission thread through the fence. The shared ORT scratch callback checks
the descriptor against that owner. A Host completion cannot release Device
loans, and contexts without a workspace reject allocation.

The caller can also recover an output's original allocation after completion.
Recovery fails without consuming the resident if a prepared or submitted
reader still owns it. A completed input can likewise be reclaimed and
refilled on the exact runtime without changing its Device address. Refill
is a synchronous Host upload outside capture.

`FixedDeviceFeedback::try_refill_from_device` copies a completed resident to
an exclusive ordinary feed on the same live runtime. Both allocations must
be distinct and match the registered memory descriptor and compiled port.
Preflight the Device pair with `CanCopy` before first use. A successful
`CopyTensors` with no streams must complete the copy before returning so
the producer can reuse its output immediately. Cache the transfer separately
from uploads and readbacks. A different runtime or a declined pair returns
`false` before writing. Errors propagate. Uncertain completion quarantines
the runtime with both allocations, the transfer and the captured binding.

`FixedDeviceFeedback::stage_refill_via_host` explicitly bridges a completed
Device tensor into an existing ordinary feed. Check both directions for
external readers and verify source identity, port geometry and the Host
payload limit before readback. Hold the exclusive cycle borrow across the
pause. A staging value owns the completed bytes independently of the source
runtime. Its `finish` reserves the target again and writes to the original
address. Dropping before upload leaves that address unchanged. A failed
copy with uncertain completion quarantines its endpoints on the runtime
that issued the copy. Both transfers are synchronous and outside capture.

For repeated uploads, resolve the invocation once and use its
`upload_input` or `upload_retained_input` with the issuing runtime's
stream. Both use the stream's allocator and synchronous upload transfer.
Each new resident still owns its own backing. A borrowed input uses the
stream's reusable Host staging allocation. A retained, element-aligned
input supplies its own bytes and leaves that staging allocation untouched.
On success the upload releases the retained owner. If completion is
uncertain, quarantine keeps both endpoints and the transfer object alive.
The stream identifies resources here. Copies remain synchronous and
outside replay.

**Who pays for Host staging?** The compiled program supplies a CPU
provider. Its ordinary Host allocator funds private transfer storage,
including replay seeds, borrowed uploads, fixed refills and readbacks.
A governed allocator charges the full capacity until physical release.
A standalone allocator provides no process quota. Explicit output
destinations keep their own allocator. A caller asking for a `Vec<u8>`
snapshot also owns the final vector outside the staging budget.

A stream retains one reusable Host allocation across calls. To return
idle capacity under pressure, call `PluginDeviceStream::trim_host_staging()`.
It reports the released payload capacity, or zero while the workspace is
in use or empty. Growing the workspace retires its old backing before
requesting more. A failed transfer with ambiguous completion retains its
allocation in quarantine. Trimming cannot release those bytes.

**Did a planned transfer reach the plugin?** Use the Native Rust host
adapter to compare admission estimates with the calls that actually ran.

```rust
use nxrt_session::plugin_interop::PluginDeviceIo;

let (result, io) = PluginDeviceIo::measure(|| pending.finish());
let ready = result?;
let waits = (io.flush.calls, io.flush.elapsed);
```

Place the scope around staging as well to count uploads and readbacks.
The scope observes all Native Device plugin runtimes on the issuing
thread. Nested scopes contribute to their parent. Worker threads need
their own scopes. With measurement off, the bridge skips clocks and
counter updates. No plugin ABI extension is needed.

- `upload`, `readback` and `local` count `CopyTensors` requests after
  descriptor checks. Sharing and preflight refusals issue no copies.
  `bytes` counts the submitted logical extent, including failed calls.
  It excludes unused staging capacity and provider-internal traffic.
- `flush` counts explicit stream flush callbacks, including failures.
  Elapsed time measures Host callback duration. A successful streamed
  submission may still fail during a later flush. Always check the
  operation result before using outputs.

Enqueue does not allocate Device backing, stage tensors, or flush the stream
in the Native bridge; the caller explicitly finishes the submission before
using any output. An undersized workspace fails rather than falling back to
allocation. An abandoned submission or unproven fence quarantines the
runtime and retains all in-flight owners. A caller that can certify same-stream
ordering and independent in-flight lifetimes for its compiled kernels can
submit prebound calls on the exact same stream with `run_dispatches`. A call
can borrow an earlier output as immutable Device input within that sequence
when the source and destination port metadata match exactly. The bridge
enqueues in order and fences once. It stops before submitting a consumer if
the producer fails or does not acquire all its outputs. No output is published
unless the whole sequence succeeds. This is not capture admission or ordinary
mixed-session scheduling.

`run_certified_dispatches` admits the same sequence without a caller override.
The single-call form `run_certified_dispatch_during` admits a one-element
slice and returns one completion directly. It leaves the call intact on
admission failure and consumes it on submission, including a failed Compute.
Both forms use the size-negotiated `CAP_ORDERED_DEVICE_COMPUTE_V1` callback from the
pinned image to check every live `ComputeInfo` on the exact native stream.
The host limits this route to prebound, static strict Device invocations.
A missing or declined certificate leaves all preparations usable with
individual fences for calls without forwarded inputs. A forwarded consumer
can be resubmitted with its producer on a compatible stream or prepared
again after the producer finishes. A certified call needs no host-provided Device scratch.
The certificate does not promise that backend initialization never synchronizes.
It is independent of Compile-batch ownership and capture support.

The Rust adapter shares this admission check across CUDA unary and ordinary
HIP pointwise calls. During Compute it also verifies the live
`nxrt.device_submission` stream before allowing a kernel to defer its wait.
Only direct resident bindings qualify. Mapped inputs, staging, routed
intermediates and workspace require the regular execution path. HIP keeps its
per-launch wait for ordinary ORT calls. Native owns the module and bindings
through completion or quarantine, including after a failed enqueue. Retained
Add recording uses its separate graph contract.

An explicitly prepared sequence can change queues inside one runtime.
The first call uses the issuing stream. Each change also requires
`CAP_DEVICE_QUEUE_EDGE_V1` for the adjacent compiled calls and their distinct
native handles. This optional V1 tail certifies nonblocking ORT notifications.
A generic notification that synchronizes the device cannot opt in.
The host creates all notifications before consuming the calls, then runs
`Activate` on each producer and `WaitOnDevice` on the next queue before its
Compute. This orders the entire sequence, including non-adjacent reads.
At publication the host flushes each touched queue once, including a queue
whose wait may have failed after enqueue. An unknown fence retains all
notifications, streams and calls. Ordinary session scheduling, caller-certified
unsafe dispatch and fixed graph capture still use one stream.

`prepare_fixed_sequence` retains the same certified compiled states and Device
bindings across fenced runs. Each submission owns the calls, executable
and bound addresses until completion. A fixed sequence with certified queue
changes retains the transition order and reuses the notification array.
Each run gets fresh one-shot notifications. A failed renewal releases all
partially prepared notifications before returning. The previous fenced
outputs remain readable if no refill has invalidated them. V1 graph recording takes one stream, so
capture declines for these sequences and the fenced warmup remains usable.
The sequence exposes outputs through owned
Host snapshots or scoped reads, so a later run can overwrite its private
buffers at unchanged addresses. A submitted failure invalidates the plan.
A missing completion fence quarantines the retained owners.
The caller can refill resident inputs
at the same address only after outside owners and prepared readers release
them. A refill updates every in-sequence reader of that input and invalidates
the prior outputs. A forwarded input is not refillable.

A resolved input upload, a fixed sequence refill and a scoped `with_readback`
share the issuing stream's private Host staging. The stream must belong
to the exact compiled runtime. These copies complete synchronously, so
subsequent ports can reuse the same allocation. Capacity and alignment
grow to the largest requirements observed on that stream. Only the current
port's initialized bytes are visible to the transfer. A failed copy
quarantines the workspace with the bindings. The last stream or sequence
owner releases idle storage. The stream also retains a separately checked
transfer for readbacks. Cross-runtime handoff uses the source stream's
readback and the target stream's upload. During a scoped read the callback
holds the workspace exclusively. Nested reads need their own storage.
Once the callback returns, the stream retains one idle workspace. Owned
`readback` snapshots use independent staging and leave that workspace alone.

An application can explicitly `capture()` a warmed fixed sequence if the
pinned image advertises `CAP_BOUND_DEVICE_GRAPH_V1` and accepts every compiled
call on that native stream. The CUDA pilot accepts the warmed direct unary
path and returns a retained executable without installing a shared graph slot.
The host uses the same completion receipt for ordered Compute, successful
recording and replay. The recording fence must succeed before the sequence
can install its executable. A failed fence quarantines the executable and
its bound addresses together. Only a completed Compute or replay permits
readback. Inputs can be refilled in place. A clean decline keeps the
completed warmup readable and the bindings reusable. The session lane
publishes that result directly. Later calls still use ordered Compute on the
same stream. `is_captured()` reports whether the sequence owns a replay
executable. An unproven failure quarantines the owners.

`retire_capture` releases only that fixed sequence's fenced executable while
retaining its bindings. The sequence then runs ordinarily and can be warmed
again before recapture. Another sequence on the same stream keeps its
independently owned executable.

An explicitly trusted plugin that supports successive independent `Compile`
calls on the same EP can compile selected disjoint regions into one Device
runtime. Each call still receives one complete region and owns its original
initializer backing. The host publishes no kernels if any selected region
fails, and releases previously staged ComputeInfo batches separately.
Published regions can share a caller-opened stream and forward a completed
resident tensor without copying it between runtimes. This is an opt-in
contract; strict Device registration alone does not certify repeated Compile.

`InferenceSession::from_selected_device_regions` builds a session from
an explicit static cover. The caller selects zero or more compiled Host
regions and the governed Device plugin offers the remaining closed regions.
An empty Host selection requires full Device coverage. The CPU context
provides Host storage but needs no region compiler in this case.
The host validates the complete cover before Compile, orders its partitions,
and issues only the planned inter-provider transfers. Regions on the one
Device runtime can reuse a resident value without a copy. An execution lane
retains the Device stream and the last fenced scratch list for each dynamic
region. Every run still checks actual requests against the per-region limit
and the shared allocator governs physical backing. Ordinary calls without
a retained lane release these loans at completion. Failed submissions never
return loans to the lane. An unproven fence quarantines the submitted owners.
A single budgeted dispatch can run independent Host work between successful
Compute and Flush. The runtime retains the submission and its scratch through
the fence even when the callback unwinds. This grants no right to submit a
second Device call. Ordered sequences and capture require their own certificates.

A retained lane can also reclaim eager Device inputs and outputs after
the final consumer or output readback. Only exclusive, fenced allocations
enter the lane's free list. Both ordered and dynamic calls rebind exact
byte lengths on the same runtime. Each upload still copies the current
input. A miss drops incompatible idle ports before allocating, so the
free list cannot accumulate a separate pool for each port size. Enabling
capture releases idle ports. Private capture bindings never enter the pool.

Output planning selects the exact backing to publish before scheduling last
uses. If a Host region already reads a Device graph output, its Host copy
can serve publication. The Device allocation is then eligible for reuse
after its final transfer or Device consumer. A graph output without such
a mirror keeps its Device backing through readback.

Native requests a private allocation from the receiving Host provider for
each download, including synchronous regions, streams, captured sequences
and fixed append replay. Once the transfer completes, a unique allocation
of the expected byte length can move directly into a Host mirror or a
published tensor in the same allocation domain. A shared allocation or a
different owner requires a copy. The Host charge follows the payload even
if the caller retains it after the lane and session have been dropped.
This removes intermediate Host copies while preserving the Device transfer
and completion boundary. An unresolved submission keeps its destination
quarantined along with the other live bindings.

The session owns one ordered store of Native executors. A direct program
uses its inline slot and needs no routing table. Source covers add a table
with port bindings, Native executor indices and opaque Device calls. Device
calls do not consume Native indices. A cover containing only Device calls
has no Native executor, and a single routed partition can still reorder
ports or forward outputs. Session allocation ownership stays independent
of the first region and its provider.

Workspace pinning applies to every Native region of the main session.
It leaves sibling sessions and the Device lane's private capture bindings
alone. The pin query returns false for an entirely opaque cover.

The opt-in `InferenceSession::try_from_device_regions` entry point discovers Device
offers first and asks the Host compiler to cover remaining source nodes.
The Native governed plugin can report partial proposals on a query-only
registration that refuses Compile; the ordinary ORT publication gate is
unchanged. Proposals are checked as isolated regions on a strict execution
registration. A bounded search tests uncovered source singletons for private
opset rewrites and coalesces adjacent offers only if the resulting whole
region is independently admitted.
A complete Device offer becomes one region, with no Host discovery. A
complete set of disjoint Device regions uses the same planner and preserves
resident edges. Without a complete cover containing at least one Device
region this entry point returns no plan.

A single Device region whose runtime ports exactly match the session boundary
also supports independent resident and external input invocations. Both bind
the existing compiled kernel through its original provider instance. A plan
with additional regions, reordered ports or forwarded outputs requires the
session lane to perform routing and cannot expose an independent invocation.
External producers require a negotiated range validator before preparation
succeeds. The callback checks the actual address and length on the invocation
stream after acquisition. Versioned feedback still requires a shared weight
group and a complete semantic state inventory.

Referenced provider-owned initializers stay in the Compile projection, not in
the invocation input list. Unused initializers are not projected or uploaded.
The plugin still routes its internal kernel slots.

Ordinary strict Device sessions with static or explicit symbolic geometry compile a complete
claim on one factory. The session retains the source graph and declared
ports. The plugin can register its own device during
construction. A preassigned ordinal must match the compiled program.
Single-region execution requires no repeated-Compile guarantee.

A symbolic registration requires a whole claim. Each call binds symbols from
the supplied feeds, validates all boundary extents before the first upload
and sizes output loans from that resolved contract. An empty seed owns a
registered token and skips the copy. Output-only symbols require explicit
bindings through a prepared resident invocation. A lane can reuse its stream
and exact-size loans across calls of different lengths. Ordered static capture
remains unavailable for symbolic calls. A certified fixed append writer uses
its own capacity and publishes the new prefix after all outputs succeed.
Two such writers can share a sealed position input through
`SharedReplayPositions`. The ABI adapter checks both certified port indices
and the exact runtime before allocating the reader. The original uploader's
successful turn must remain borrowed through the reader's submission.
Its latest fenced position span and allocation must match the prepared
binding. The reader supplies no Host override and receives no write loan.
A failed fence quarantines the runtime and retains the shared backing.

Only a typed coverage miss permits split discovery. A malformed claim or
failed capability or Compile callback ends construction. A split requires
a governed factory, `CAP_INDEPENDENT_COMPUTE_INFOS_V1` on the pinned image
and permission to split, for example via
`PluginExecutionProvider::with_mixed_device_placement`. Native requests a
Host compiler only for uncovered nodes. Both whole and split plans retain
their original allocation provider for `host_tensor_allocator()`.

A session with a shared weight group accepts only the complete
Device claim. It retains the original group guard. Preparing that invocation
proves the plugin's semantic inventory is stateless, so explicit feedback can
use the normal publication protocol. Plans with other participants retain
their state inventory restrictions. A graph retaining model-local calls
requires one complete claim. Native checks the pinned plugin's candidacy
tag against both the declaration and the encoded executable body. The
strict Device contract independently checks the canonical operation before
Compile. The source plan retains the original node IDs and immutable weights.
A missing matcher or a mismatched body cannot authorize a packed operation.
An ordered candidate or a whole-graph assignment retains its original EP
slot in the region plan. These candidates must claim the entire graph.
A caller fallback distinct from the plugin's Host context also requires
a complete program. It cannot authorize a compiler fork on the plugin's
Host context. EPContext export and restoration also require a complete
primary region. The session retains the ordered source graph for export,
and the plugin can return a context for the accepted claim during Compile.

Explicit execution resources follow the compiled program. Native checks
the provider domain and binds every admitted mapping before discovery,
including mappings unused by the graph. Device kernels and any compiled
CPU regions receive the same prepared envelope. Device Compute can query
and retain scopes through the existing `NxrtResourceApi`. Scope identity
stays fixed through recording, replay and independent invocations after
session teardown. The scope grants no permission to borrow scratch or
reinterpret a Host allocation as Device memory. The per-call staged
adapter continues to reject caller-supplied resources.

Selected Host regions use the same resource API. Native binds the prepared
resources to the unique compiled kernel before retaining its partition.
Reusing that partition requires the identical bound resources at graph
preparation and Compute. This keeps the scopes alive through state release.
Ordinary unbound Host kernels still validate the domain of each invocation.
The ORT callback signatures and resource table layout are unchanged.

The built-in governed CUDA selector permits split discovery by default and
uses the existing Device memory envelope as the maximum scratch allowance for
one region. A plugin that does not advertise the guarantee remains strict. The
session exposes the actual assignment through `heterogeneous_plan()` even for
one region. `InferenceSession::resident_program` resolves the kernel only
from that plan. It requires a single Device region covering the original
session ports in order. A synthetic plugin node alone cannot authorize
resident execution. The borrowed
`ResidentProgram` exposes the source graph and prepares independent calls
against that same kernel. Call `require_owner` when a specific plugin instance
was selected. The returned invocation owns its runtime and can outlive the
session. Publication remains the state owner's responsibility. Forwarded
outputs, remapped ports and partial regions require the session lane.

Built-in ROCm uses the same single-region lane with its standard factory,
including provider-owned weights and scratch allocation. The compiled
ordinal must match the requested device. Only a coverage decline with
splitting enabled permits a retry. A supporting image reports the ordinal's free
physical memory through `CAP_PROBE_DEVICE_MEMORY_V1`; the same pinned image
then uses a governed factory funded by that snapshot for the mixed retry.
An older ROCm image without the probe remains whole-only.
Disabling heterogeneous placement with `NXRT_HETERO=0` or requiring CUDA
prevents a split. An eligible complete program still uses the
single-region lane. Explicit and automatic placement produce the same session type. `from_selected_device_regions` can discover
the remaining Device regions or confirm exact proposed Device cuts. Exact
cuts must form a complete disjoint, acyclic cover with the Host offers;
each cut is admitted privately before any region compiles.

The runtime records the factory's `IsStreamAware` capability during Device
registration. Ordinary `run` opens a submission lane after input validation
and before the first region executes. For a synchronous Device plugin
without a stream, the plan stages external inputs and completed Host
transfers in compiled port order. Every output must finish downloading
into private Host storage before any consumer or graph result sees it. The same
rule applies to a whole graph and a region between Host producers and
consumers. Preparation rejects resident Device edges when the factory lacks
stream support. Failure to open an advertised stream propagates.

Direct invocations, prepared dispatches and retained replay reserve the
same runtime before invoking the plugin. The transaction mutex protects
only state transitions. Plugin callbacks, including external acquisition,
Compute and Flush, run without that mutex. Reentry on the same runtime
returns a busy error without opening a stream or changing the active
bindings. A retained replay keeps its original stream across invocations.

Immediate calls and retained replay check scratch requests and acquisition
of every output before the first readback. A call counts as complete only
after all requested copies succeed, including when it has no Host outputs.
Single, batched and fixed queued dispatches validate descriptors before
forwarding them. They count all Compute calls together after every touched
queue has fenced. A failed submission or an unwinding Host callback publishes
none. Graph capture and replay use the same fence without counting fresh
Compute calls.

A successful fence permits retirement of a rejected call only when the
binding contract allows discarding its writes. A failed fence preserves
both the original rejection and the fence error and quarantines the live
owners. A later transfer failure still needs its own completion proof.

Both kinds of factory use the same exclusive port loans, bound Compute
call and output acquisition checks. An explicit execution lane can reuse
idle allocations of the required size. A synchronous lane also retains
its allocator and transfer handles. It returns loans to the pool only
after all downloads succeed. A missing completion quarantines the live
bindings and prevents reuse. Dropping a healthy lane releases its idle
storage. Ordinary `run` retains none across invocations.

For stream-aware plugins, `InferenceSession::execution_lane` retains the stream on the calling thread
across invocations. Only `enable_fixed_sequence_capture` requests capture.
The plugin must admit the ordered sequence and capture separately, including
when one call covers the whole graph. Dropping
the lane releases its captures and stream before another thread can run the session.

Strict Device shape planning can specialize `Reshape` and input-based
`Squeeze`/`Unsqueeze` using bounded immutable owned rank-1 `Int64` operands in
both capability discovery and compilation. The kernel still receives its original initializer binding;
runtime and overridable axes are not accepted by this path.

For an explicitly selected Native strict Device partition, the session option
`nxrt.pre_factory.amdgpu.masked_flash_graph=1` opts into the gfx942 masked
Flash region profile. It accepts a closed opset-29 FP16 cache round trip
around causal Attention, including a dense INT64 `[batch, past + query]`
mask's Cast to BOOL and Unsqueeze with immutable axes `[1, 2]`. A private
mask and Flash launch together in one HIP graph. When the mask is shared
by otherwise closed Flash regions in a single partition, one conversion
feeds those regions through invocation-owned BOOL scratch.

The separate value `nxrt.pre_factory.amdgpu.masked_flash_graph=aggregate`
records an admitted shared-mask partition into one invocation-local HIP
graph in its compiled routing order. The private Native
`nxrt.device_submission` v1 capability certifies the active Compute
context, its exact stream and the lifetime of its State and bindings.
The existing invocation fence gates publication and retirement; an
uncertain fence quarantines both the graph and its bindings. These two
per-invocation paths do not retain graph addresses across calls.

Eligible Device partitions can retain their compiled invocation with
fixed or bounded extents and one-to-one past/present port pairs. The
runtime registers each allocation once. The plan pins the input, bank and
scratch owners, including any positions borrowed from the same runtime.
It accepts no external addresses at replay time. Each step checks logical
extents and takes typed scratch slots once in compiled order.

Growing state uses disjoint predecessor and successor banks. A provisional
turn can pin a third bank for rollback. In-place append grants write access
only to the new suffix. The provider can reuse its recorded graph within
the declared extents.

Retained replay can enqueue multiple uploads before the fence. Each
nonempty Host input has separate staging that grows on demand within that
port's admitted capacity. The next step refills the entire logical range
before validation and upload. Signed index checks and append position
checks inspect the exact staging sent to the plugin. Empty inputs skip
upload and release stale staging. Recurrent zero seeds are temporary.
Unproven completion quarantines every outstanding source with the plan.

Replay exposes no Device buffer handles. A turn borrows the committed
predecessor for its first step and keeps the committed bank pinned until
publication or rollback. Later steps read only a fenced candidate.
An empty or failed turn cannot publish. Growing state retains the completed
output shapes. A fixed writer retains the sealed append range and can lend
positions only for that exact range. A shared end position alone is insufficient.
Host results and new KV state are published only after completion and readback succeed. An
unconfirmed submission quarantines its graph and backing instead of reusing
them. Neither retained nor invocation-local execution captures the whole model,
changes ordinary ROCm placement, or permits eager fallback.

### Closed rewrites with strict Device initializers

A Native strict Device factory that already owns immutable initializers can
set `ExportedFactory::device_initializer_rewrites`. The adapter replays the
provider's deterministic `custom_passes().closed_replacements()` in
GetCapability and Compile on the original flat, complete partition. Providers
must prove the replacement's operator semantics and implement its plugin
kernel; the adapter checks region closure, the committed input/output
boundary, and executable routing.

A replacement that needs a nonserialized proof can attach it with
`Node::set_required_runtime_artifact` before returning the detached node. The
adapter rejects artifacts on source nodes, optional replacement artifacts, and
previously bound replacement artifacts. Only the validated target graph issues
the fresh proof, and a node carrying it must be claimed as an unscoped graph
kernel. The provider can check the live node with
`Graph::owns_required_runtime_artifact` and must verify the proof's
configuration and ordered bindings. ONNX encoding still rejects nodes with
required artifacts.

Only immutable, Host-held values in recognized shape operand slots (such as
`Unsqueeze` axes) are copied for matching, with a 512-byte limit per tensor.
Only those shape dependencies may be consumed by the rewrite without a runtime
operand. All Device weight binding still uses the original source initializers
and their provider's existing upload and release contract. Arbitrary graph
passes, new initializer backing, staged Device claims, and CPU fallback are not
part of this opt-in. The ORT and nxrt C ABIs do not change.

Private Device opset lowering can decline a proposal without blocking
ordinary placement. If the provider's `lower_closed_region` hook instead
reports `ProviderOperationFailed`, discovery or compilation returns that
cause in the callback's status rather than trying the legacy leaf path.

## 2. Shape Specialization & One-Model-For-All-EPs Rule

**Portable ONNX graphs and inference metadata remain symbolic and EP-agnostic; static-shape specialization is an EP compile-time responsibility, never a universal model constraint.**

- **Do not enforce static shapes across all EPs.** Dynamic EPs (CPU, CUDA, Metal, ROCm) rely on symbolic dimensions (`batch`, `sequence`, `past_seq`) for continuous batching, ragged `token_packed` multimodal inputs, and paged KV caches whose memory scales with active tokens rather than `max_context`.
- **Static-only EPs own specialization at compile time.** An EP targeting hardware that requires fixed shapes (for example NPUs, CoreML/ANE, or mobile DSPs) **MUST** handle symbolic portable graphs inside its own claim/compile path by:
  1. binding symbolic dimensions (`batch`, `sequence`, `past_seq`) to fixed compile-time shape buckets (e.g., `batch=1`, prefill chunk buckets such as `seq ∈ {64, 128}`, decode `seq=1`, fixed `max_context`);
  2. lowering symbolic attention and growing KV state contracts (`state_service` groups) into fixed-capacity static buffers / masked ring or indexed-scatter kernels without requiring a separate NPU-only source graph; and
  3. padding incoming dynamic inputs to the selected compiled bucket and respecting `ValidTokens` / `padding.valid_lengths` (or declining cleanly with an actionable diagnostic when a shape exceeds compiled bounds).
- **Dynamic EPs may still specialize internally.** Dynamic EPs (such as CUDA Graph capture) may freeze shapes or bucket internally at capture time, while continuing to accept the same symbolic graph and metadata without forcing static shapes onto the package.
- **Explicit static packages remain supported, not mandatory.** When a producer explicitly ships a fixed-capacity graph (`TensorDimension::Fixed` + `StateUpdate::IndexedScatter` + `PortRole::ValidTokens`), every EP honors its declared contract directly; no EP may reject symbolic packages merely because another EP prefers static shapes.

### Host outputs sized during Compute

Host graph kernels borrow their input buffers read-only for the duration of
Compute. Another partition or a graph output may still read the same storage
after the call; a kernel must write results only to its output buffers.

For a synchronous Host graph kernel, `KernelContext_GetOutput` can allocate
a fresh output through the selected provider as soon as the plugin supplies
concrete dimensions. The plugin still borrows the pointer only for the
duration of Compute. Acquiring the same slot twice requires identical
dimensions. The executor validates all payloads before moving unique
allocations into its buffer table. Native graph kernels can transfer an
exact, initialized Host tensor through the same path. By default only the
original provider can take the allocation. CPU compiler forks also qualify
when both providers certify the same live allocation context and device.
Matching device IDs or raw allocators alone do not authorize a transfer.
Guarded, padded, shared and release-required tensors retain their owners
and use ordinary publication. Failure releases pending allocations through
their original provider. Existing destinations, bound outputs, and empty
tensors keep their ordinary publication paths.

The executor phase counter `kernel_sized.moved_host_bytes` reports the
payload bytes moved by ownership transfer. It excludes staging or layout
conversions inside the plugin.

## 3. External Memory Mechanisms (`nxmem`)

External memory allocators (ordinary allocation, optional lazy virtual backing, optional shared physical prefix mapping) are orthogonal to EP graph execution and use the standalone dependency-free `nxmem` C ABI (`crates/nxrt-memory-abi`, `crates/nxrt-memory-host`).

## 4. Retired Parallel EP ABI

The earlier experimental parallel non-ORT EP ABI (`onnx-runtime-ep-nxrt-{abi,export,host,testplugin}`) is superseded by the ORT-extended contract above, which retains its version/size/capability-bit/fail-closed/unload-readiness invariants without maintaining a second incompatible EP wire protocol.
