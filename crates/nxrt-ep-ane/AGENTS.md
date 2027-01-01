# nxrt-ep-ane

Follow [RULES.md](../../RULES.md). Owns Apple Neural Engine graph admission,
MIL lowering and IOSurface execution on Apple Silicon macOS.
No model format handling, session policy, or peer EP dependencies.
Production dependencies flow down to ep-plugin, ep-api, ep-ops, ir and the ANE binding.

Convert a private copy of each partition to opset 29, then match it directly. Keep the host provider’s optimization passes out of ANE admission.
The in-process provider owns shape-specific ANE placement for packed projections,
using the supplied host provider for its allocation domain and remaining work.
Shared packed codecs belong to nxrt-quantization and memory contracts to nxrt-memory-api.
Keep fixed IOSurface feedback banks, in-flight leases and layout checks inside the provider.
Share loaded code and immutable feed descriptions across feedback instances. Keep request mappings and grants private to each instance.
Probe live bindings and the minimum IOSurface budget before claiming fixed-bundle feedback. Check compiled padding before on-demand admission and charge actual surfaces at bind.
For funded feedback, reserve page-rounded Host capacity once per bank and lane.
Retain grants through device completion and the last pinned surface. Bind compatible ordinary outputs directly only with a producer lane lease and request mappings scoped to the consumer submission.
Decline a direct binding that would consume the only destination lane. Keep completed outputs readable until the caller chooses a binding or a Host read.
The caller owns version selection, publication and cross-plan transfers.

- Within its admission scope, the EP may select, rewrite, fuse, lower, or compile graph regions in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep ANE-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

For dynamic programs, finish Host binding, weight and destination checks
before evicting a resident variant. Keep borrowed weight storage alive
through compilation. Release the older IOSurfaces before device allocation
and promote a variant only after successful execution. Metadata queries
must leave execution recency unchanged.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds.
Register ANE projection and boundary rules independently of host passes.
Preserve static admission, shape specialization and the host fallback when an
ANE proposal is declined.

## Typed lowering

Check private chain edges through optimizer selection before contracting
prefill regions. Keep mask probe precedence local and preserve a normal
decline when no implementation matches.

Encode activated projection pairs as revision 1 calls in
`pkg.nxrt._private.ane`. Preserve the packed attributes and explicit
FP16 down bank. Check immutable banks, layout, profile and shapes again
after reload. Keep program handles and device placement outside the graph.
Test registration and round trips without hardware. Verify execution on
an ANE separately before making numerical or performance claims.

Use `selection::rewrite_batch` for both projection passes. For packed
boundaries, use `offer_at` with the original projection slot, because the
bank budget is keyed by that slot. Include pre-RMS, residual and post-RMS
ports in the same proposal. Recheck the committed graph with
`can_materialize` before allocating shape constants or attaching rotary
caches. A gate precedes the trailing post scale.

Check dense ports at proposal and reload. Validate concrete shapes at
binding. Extend `prefill/replay.rs` when adding a projection signature.
Use a fresh provider with both passes disabled for replay. Compare both
arms to independent expected values on changed inputs. Check the prepared
region and its bank budget after reload. Keep Host measurements separate
from actual device dispatch. Only count full-tile execution when the
provider reports device calls and the expected number of rows.

Route reconstructed standard nodes through the shared single-node converter
before calling a current-only Host kernel. Test masked Attention on Host
independently of device availability.

Declare shared layout requirements on prefill families through
`KernelSpec::PORT_LAYOUT`. Recheck placement, immutable bank geometry
and the ANE profile on the chosen boundary.

## Module boundaries

Separate prefill region construction, program pooling and projection execution. Keep specialization graph fixtures separate from the assertions that consume them. Name test modules by the admission or numerical property they exercise and avoid shadowing production module names. Keep hardware-only execution explicit.
