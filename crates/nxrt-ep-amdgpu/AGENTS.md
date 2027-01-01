# nxrt-ep-amdgpu

Follow the repository [`RULES.md`](../../RULES.md).

## Owns
- The AMD GPU plugin provider.
- Bind configured pointwise Device I/O and workspace allocations to the host governor.

## Device graph replay
- Where the EP and runtime support HIP Graph capture, aim to enable replay by default for eligible steady-state workloads. Warm up kernels and allocate buffers before capture. Require stable shapes and addresses, retain captured resources until graph retirement and in-flight work complete, and keep an eager path for workloads that cannot safely replay or amortize capture.
- Multi-model and multi-component workloads can replay each model or stable stage independently. Keep graph ownership and bindings isolated per session, preserve stream dependencies between stages, and invalidate graphs before replacing or evicting their backing. Combine stages in one graph only when the full boundary and execution order remain stable.
- Before enabling a workload by default, verify output parity, actual replay, and a steady-state benefit on the supported AMD hardware and ROCm stack. For shared-device workloads, also check interleaved model runs and continuation after graph invalidation or model eviction.

## Does not own
- Dynamic factory/ABI registration, CPU fallback, DirectML, model/container import, session orchestration, or serving policies.

## Dependency boundary
- Depends downward on `nxrt-ep-api`, `nxrt-ep-ops`, `nxrt-ir`, `nxrt-optimizer` and shared memory contracts. No production dependencies on peer EPs, `nxrt-session`, `nxrt-engine`, or application crates.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds. Reuse
shared recognition for standard activations and gated products. Keep HIP
layout, cache, replay and kernel admission local. Distinguish provider
selections from opaque vendor compiler decisions.

## Typed lowering

Use optimizer selection for private recurrent edges. Check layout
constraints on the current graph and recheck physical bindings on replay.
Use ordered admission for pointwise fast paths.

Use `closed::select` for fixed multi-node Device replacements. Emit typed
ports and scalar attributes for ResidualRms and SwishMul. Validate the
live graph after reload and the actual operand order before replay.
Count closed proposals separately from applied rewrites. Keep standard
single-node SwiGLU on its native admission path.

Use one closed::Planner per pass for alternative patterns and grouped
replacements. Reserve a shared mask conversion with all its readers and
a recurrent convolution with its readout. Keep packed member validation
in the Device adapter. Decode RotaryPhase with typed positions, frequency,
cosine and sine ports, then validate live layout and retained consumers.

Keep FP16 cache attention, mask conversion and the two recurrent writers
self-contained in the private ONNX graph. Reconstruct the shared mask fanout
and the writer pair from live links. Derive literal values from checked
geometry, preserve repeated input slots and revalidate owned operands during
Device compilation. Do not serialize HIP handles or infer admission for the
separate composed Q8 route from a successful writer reload.

For Q8PairedRecurrentLayer derive all three packed layouts, both state
writers and shape roles from live ports. Check the standalone boundary or
the complete residual and FFN boundary after reload. Keep the source proof
local to proposal generation and recheck owned bytes before recording.

Consume shape operands in first-use order with `operator::Ports`.
Repeated roles must reuse the original slot with the same expected
literal. Reject extra ports even if they contain no value.

Use the shared Contiguous layout constraint for row-major tensor checks.
Keep stricter packed storage and immutable ownership requirements local.

Keep all Device rewrite modes and pass order in `closed::Profile`.
Exercise each private rule through the production list with exact
disablement and independent ONNX reload of both arms. Preserve public
port order and check the surviving private calls against the active mode.
Use the same mask eligibility contract for proposals, graph claims and
kernel binding. Aggregate recording requires a converted mask.
Count capability
proposals separately from successful Device compilation and execution.

Advertise only Device-local controls through the optional strict plugin
catalog. Keep the registration and disable list off shared HIP contexts.
Use Native strict Device ownership for masked recording modes.

Declare `LayoutConstraint::Contiguous` in `KernelSpec::PORT_LAYOUT`
for dense families, including both residual inputs. Keep concrete launch geometry and packed ownership
checks local to the kernel.
