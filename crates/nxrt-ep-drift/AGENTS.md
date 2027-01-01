# nxrt-ep-drift

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Check the exact domain and schema version of Native expert projections. Exercise the private call through the loaded plugin with full claims and numerical checks.
- Offer synchronous typed convolution and whole-chain compilation to explicit in-process Rust callers. Keep intermediate signals inside the graph and export chronological histories at the requested cut. Reuse the backend and shader from tensor execution. Keep history publication, placement and fallback outside Drift.
- Treat a filled host input as transient unless the device advertises `NXRT_DRIFT_FFI_RETAINED_FILL`. Reuse only immutable weights on a matching executable, port and span after synchronous success. Invalidate on failure, decline, ordinary run or changed binding. Test a backend without the bit and verify same-address retries.
- Preserve packed activation arithmetic through tile staging. For FP32 dense Q8_0 and grouped Q4_K projections keep both activations and reconstructed weights in FP32. Check grouped prefill and single-token execution against each other and scalar FP64 for ordinary and skipped routes with one tolerance across devices and include a prompt crossing the 16-token threshold. For Q8_0 compare against scalar FP32 across the 64-row and 256-tile thresholds. Register the shader and dispatch geometry together through the EP kernel selector.
- Match GGUF and projection patterns before `region_defaults` supplies literal ONNX attributes for region fusion. Convert privately to opset 29. Keep physical input/output counts because kernel selection can depend on arity.
- MLDrift-backed graph-compiling dynamic plugin EP (`metal` / `opencl` / `opengl_es` / `webgpu`) lowering claimed ONNX subgraphs to MLDrift executables.
- Drift-owned ordinary Host backing shared with its control-flow and portable compact-row leaves.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- New upward dependencies on `nxrt-session` or sideways dependencies on `nxrt-ep-cpu` (keep shared operator reference helpers in lower crates; unclaimed nodes fall back through normal session partitioning).
- GenAI product policies or container file parsing.

## Dependency boundary
- Concrete plugin EP; depends downward on `ep-api`, `ep-plugin`, `ep-ops`, `ir`, `shape-inference`, `optimizer`, `onnx-std` (schema defaults within claimed regions), `quantization`, and `mldrift-sys`.
- Consume the graph compiler through `GraphKernelCompiler`; the factory uses `nxrt-executor` and the compact-row leaf binds portable Host kernels from lower crates. `nxrt-session` and `nxrt-ep-cpu` are test-only.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds.
Separate discovery, conflict resolution, layout selection and dispatch
emission. Use a validated regional plan to own consumed nodes and outputs.
Check the same policy at pass and whole-graph selection sites before consuming
views. Keep distinct-input Sigmoid products separate from Swish and preserve
larger packed, attention and recurrent matches.

Finish private graph mutation in `drift/graph/prepare.rs` before indexing.
Use `selection::Candidate` and `admit!` for closed regions. Include every
non-anchor result the dispatch publishes. Discover paired state writers in
`scatter_pairs.rs`. Use typed signatures for paired scatters. Preserve
shared index expansions and verify the logical broadcast axis before
donating storage. Replay with fresh outputs must work even for calls
discovered with aliases. Test graph and kernel controls independently.
Upgrade competing plans atomically with `selection::combine`.
Recheck contracted dependencies with `upgrade!`. Reserve `dispatch!` for
terminal emission or the final callback of a validated candidate. Stage
observations until compilation succeeds. A declined kernel cannot contribute
a changed count. Test the rejected path as well as the winning dispatch.

Keep [graph compilation](../../docs/architecture/FUSION.md#drift-and-mlx-verification) staged.
Build the typed LoweringPlan on the prepared revision before allocating ports.
Reuse the selection schedule and device limits in planning. Keep late layout
checks in the ordered Emitter handlers. A handler returning true must have
handled the node or proved that its owner will publish its result. Put
temporary tensor handles in emission scratch, never in the discovery plan.
Keep specialization and resident ownership in graph/execution.rs.

Resolve competing candidates in discovery. Freeze ordered typed steps before
binding. Keep operation-specific emission beside its rule family and reserve
physical view ownership through optimizer Selection. Preserve fallbacks when a
larger proposal is disabled. Check plan parity and actual emitted dispatches.

## Typed lowering

Declare private wire names, decoded payloads and selectors together in
`graph/fixed.rs` using `register_kernels!`. Keep schema checks in the owning
module. Use a custom adapter only for conversion after typed admission.
The generated dispatch must reject duplicate names at compile time.
Use `graph/plan/direct.rs` for terminal sampler, state and attention calls.
Pass the selected specification to emission. Rebuild target limits from
the current device on both compiler entries. Keep stronger replay guards
separate from ordinary source eligibility.

Represent semantic contractions as versioned ONNX operators with explicit
ports and checked attributes. Keep discovery records out of the executable
schedule. Use the same typed decoder for reload and first compilation.
Keep the revision immutable in emission. Plan convolution prefixes and
channel parts after token-major and recurrent winners. Check both switches
with --channel-matrix and preserve live history on private replay.
Never serialize a storage view or source arena ID.
Drop the producing graph before exercising the serialized revision.

Use `drift::rewrite::install` for independent graph replacements. Keep
shared projection retirement atomic across every affected reader. Preserve
only logical port roles and operator attributes on indexed attention and
activated normalization. Derive physical dimensions from the current graph
and recheck the target device at lookup. Bind a ComputePrefix graph body
by formal port order. Its values use a separate namespace after loading.
Run the three source controls and the six registry replay fixtures together.
Never store the Rust decoder, a shader descriptor or an arena ID on the node.

Register fixed calls in `drift/graph/fixed.rs` and schedule their full ONNX
signatures with `Schedule::fixed`. Recheck typed admission at dispatch.
Ablating a serialized call must execute its semantics without running source
discovery again. Test the actual serialized winner under both policies.
Keep logical projection operands in the signature, including the result of
any external view. Derive physical bank bindings from the executing graph.
Test both outputs even when the gate precedes the router in the source.

Check intermediate private calls before any larger region consumes them.
For streams and visibility, validate logical row lengths before packing.
Keep BOOL masks internal and test their values through an explicit Cast.

For proposals that a larger kernel can absorb, check policy during selection
and record a change only when emitting the surviving kernel. Test the
combined schedule and an input split that restores the smaller kernels.

Express slice positions in logical elements in private schemas. Check the
complete interval before converting to shader units. Share candidate
validation between provider passes and the whole-graph compiler. Preserve
larger attention readouts when selecting gated normalization.

Register metadata-only runtime kernels with their device requirement, port
layouts, admission and constructor together in `src/registry.rs`. Check the
live target at both admission and construction. Preserve the rank contract
of a specialized GGUF call. Resolve imported runtime revisions on existing
nodes and require explicit revisions on graph-free rewrite proposals.
Test registration and whole-graph replay separately. Count discovery on
the actual reloaded compile and exercise every positional result.
Keep repeated read-only values in the ONNX call. For standalone execution,
isolate each distinct value once and give each repeated argument its own
formal input. Require typed admission and a rebind test before extending
this to another kernel. Preserve distinct outputs and state alias guards.

For routed GGUF sessions, match verified source calls to the prepared
provider of each partition. Only direct executors expose plugin wrappers
on the execution graph. Keep ordinary GroupedMatMul routes nonnegative.
Honor an explicit skipped route only for the exact signed -1 sentinel,
including both INT64 words. Check compact and binned execution, mixtures,
invalid route retry and partial 256-element reduction spans.

For terminal packed heads, share matrix geometry checks with emission.
Use `graph/plan/reload.rs` to check actual use edges across independent
heads, regardless of their order. Preserve exposed logits alongside sampled
tokens. Keep shared activations, joins, gates and half-bias opportunities
in compound selection. Check round trips and malformed ports on the host.
Test a reloaded private producer through actual partition admission,
compilation and reuse.
Keep terminal Int32 sampler outputs tied to the registered target checks.
Do not infer sampler capability from whole-graph support alone.

For packed projection compounds, preserve the GGUF format separately from
activation arithmetic. Check both bank lengths against the logical shape and
validate inherited opsets at placement and kernel creation. Probe the full
provider pass order as well as the compiler. Keep unrelated projections
available to the parallel pass and ablate the graph and kernel separately.

Keep input and output gates distinct when lowering packed projections.
Validate the actual shape tensor before absorbing a view. Preserve live
products and leave stream writeback inputs eligible for shared-down fusion.
Count a gate kernel only when its own dispatch survives the final schedule.

For multi-output packed projections, keep each bias with its own weight
bank and output identity. Let Selection check computed bias availability
before scheduling the pair. Test raw and biased readers together, reversed
result order and counters when a larger QKV program wins.

For grouped Q/gate splits, prove the Slice ranges and final axis from
immutable parameters. Derive widths from the typed outputs on replay.
Exercise both raw and activated gates. A joint QKV dispatch owns its
kernel counter exclusively, even if both component proposals matched.

For mixed Q8 and half pairs, preserve full parallel groups and dependent
stages. Use dense standalone inputs. If one bias requires reordering,
move the weight and its result with it, then select shader order by dtype.
Exercise the runtime binding path as well as compiler replay. The latter
alone cannot detect an absent input passed through the standalone ABI.

For stream RMS, validate both actual Reshape targets and the last
normalization axis. Preserve Add association and expose the residual
only when another reader needs it. Keep internal streams available to
writeback and n-gram programs. Count a flat kernel only if emitted.

For conditioned n-gram gates, distinguish raw and normalized queries by
the optional scale operand. Keep the gated value available to subsequent
residual readers. Check scale, divisor, floor and axis ownership before
specialization. Verify that only fallback normalization dispatches count.

Keep NgramIndex table validation shared between compact host row lookup
and Metal dispatch. Reject overridable constants during specialization.
Count a combined history/index kernel only when history is requested.
Test EOS boundaries and wrapping integer arithmetic after reload.

For DenseSwiGLU, store logical K × N operands. Reconstruct flat bindings
for private inputs in mixed and fully lowered partitions. Probe subgroup
and lane limits before consulting the tile policy. Keep graph selection
and physical dispatch independently measurable.

For paired cache writes, prove independence even when an update Cast is
absorbed. Validate the original and converted writer's ports, normalized
axis and mode before standalone dispatch. Keep alias permission local to
current bindings. Test both cache results, a rejected second batch and
retry, plus the separate-writer control.

For private operators, check the effective domain opset after ONNX reload.
Serialize the planned revision before creating any physical bindings. Require the expected
call, zero new source discoveries and numerical execution after reload.
Keep export pruning and serialization out of normal compilation.

Keep V1 diagnostics behind fusion-ablation. Create fresh policy state for
each diagnostic plugin instance and retain its registration until drop.
Test compiler choices with the dynamic plugin and actual partition plans.
Use the same placement criteria in both arms, including subgroup support,
aligned group geometry and exclusive ownership for spatial Swish.
Select ResizeConv before port allocation. Share direct convolution
geometry checks with private reload and preserve packed half filters.
Check both the private Metal replay and the public --resize-matrix
when changing the sampling, device limits or filter layout.

Keep the [spatial fixtures](../../scripts/check_drift_spatial_ablation.py)
and graph/spatial_matrix.rs in sync. Verify planned signatures and residual
public operators on the host. On Metal run --all with the generic
fusion-ablation bench and a separately instrumented plugin. Keep the
packaged plugin free of diagnostics. Require independent output and history
references, reproducible partition changes and a stable warm kernel cache.

Keep rewrite and physical controls separate in the
[Drift matrix](../../scripts/check_drift_ablation.py). Use the in-process
provider to verify graph changes. Require stable graph operators and a
changed executable plan for compiler ablation on both routes. Update the
host replay cases alongside the generated Metal fixtures. Run prerequisite
passes from the provider pipeline on both arms before checking the target.
Require the exact remaining operators when a public intermediate prevents
an epilogue from moving into a private call.

Register semantic rewrites independently of region formation. Every
intermediate private call must execute when downstream passes are disabled.
Use the effective opset and validate dense ports after reload. Extend
`--region-calls` and the registry host matrix together. Check the exact
disabled plan when multiple rules converge on a single Region.

Decode variable expert and state operand groups with `operator::Ports`.
Keep the original optional slots in the parent signature. Consume each
enabled group in schema order and reject leftover ports before dispatch.

Use `--verify-reload` on the in-process rewrite arm to qualify the
private graph and its compiled partition together. Keep source-only
plugin checks separate. They cannot attest to a private graph export.

Declare shared row-major requirements in `KernelSpec::PORT_LAYOUT`.
Preserve layout checks on source proposals that precede the private
opset import. Check terminal standard operands during direct replay.
Qualify each present port of a reloaded dense call. Perturb one layout
at a time, require rejection, restore the original layout and execute
the restored graph. Keep physical filter packing in the binding stage.

Install disjoint calls and their opset with the checked graph transaction
when editing the caller's graph. Keep multi-stage binding edits on the
isolated compiler revision until final validation.

Use the same terminal primitive decoder for ordinary emission and private
graph replay. Verify residual operand and result shapes on the decoded graph.
Preserve source opportunities when only part of a graph has been lowered.
Validate static views with the emission geometry checks. Only omit a
literal after checking every use is a compile-time parameter slot and
the value is unobservable. Extend the pointwise or view host matrix,
the Metal numerical reference and the exact replay list in drift-ep.yml
together.

Resolve private standalone calls and compute anchors with `fixed::select`.
Keep ABI restrictions after selection. Preserve runtime binding of weights.
For immutable trailing INT64 recipes, prove the parameter from the typed
call, retain its value during isolation and validate every binding before
dispatch. Preserve explicit optional holes. Never bake overridable inputs.
Cover both the direct kernel and an independently authored Native session
in the immutable-call matrix, including changed bindings and retry.

For terminal reductions, scans and normalization, share geometry and
attribute decoders with emission. Preserve ordinary producers for possible
source fusion. Add new terminal families to the host port tests, independent
Metal reference and `check_drift_ablation.py --terminal-math` together.

Keep FP32 cache alias admission and flat layout selection for Attention
readers on the same port proof. Check every use of the cache, including repeated
ports on one node. Exercise the exact same scratch addresses for prefill
and decode with optional masks and external KV lengths.

For terminal out-of-place scatter, a flat physical layout grants no alias
rights. Require an exclusive past input and an unconsumed public result.
Check each side independently on standard nodes and typed private calls.
Run `check_drift_ablation.py --scatter-only` with memory and timed arms
separately. Context bytes exclude external buffers and staging.
Exercise multiple writes with `--feedback-steps`, checking both complete
caches after every call against independently updated arrays. Include
revisits, signed indices, wraparound and distinct batch offsets.

Validate terminal math chains one edge at a time. Only a data input
may consume an intermediate. Keep both the direct fan-out and shared
prefix in the Metal and ablation matrices. Retain a negative test for
arithmetic producers that could still fuse with a reduction. Preserve
computed matrix banks and specialized projection opportunities for source
planning. Test the direct compiler and the Native wire inventory separately
when a provider pass wraps a standard call in a Region. Check the effective
domain revision because ONNX reload drops local node version hints.

When adding a private replay fixture, declare each expected source control
and count in graph/replay/controls.rs and scripts/check_drift_replay.py.
Run mandatory affine decoders through typed GraphKernel bindings for
both policies and reload. Verify exact narrow outputs, failed index
isolation and retry. Never report a required rule as disabled.
Use the provider registry for source passes and compare committed plans.
Include the exact fixture in the Metal CI replay list. Compare every
optional call across enabled, individually disabled and reloaded plans.
Pass mixed inputs via planned_with_inputs in logical port order. Rebuild
physical spans for each plan and validate any private status output
before comparing public ports. Keep independent numerical references.

Keep private replay timing opt-in and test-only. Update the exact Metal
replay list and the replay log inventory together. Time synchronous
execution separately from input preparation and validate every sample.
Report the timing scope and slower variants alongside summaries.

Check strict placement against the compiled partition. The exported graph
can retain the original ONNX nodes. For packed rows keep table, scales
and zero points as separate ports. Test a runtime table and changing
indices as well as initializer residency. Reject a private rewrite if a
row escapes, scalar counts disagree or replay cannot validate the layout.

For externally supplied Attention lengths guard the current vector against
the physical key extent before graph submission. A cached shape does not
certify the next request's lengths. Keep observable score stages separate.
Test masked scores, empty rows and nonfinite gradients with verified model
functions through the selected Host compilation path.

For a standalone GraphOp with a source rewrite, extend the host fixture
matrix and verify the entire active plan and its reload in nxrt-bench.
Require exact source disable. Only partitioned implementations can claim
a compiler partition or a separate physical selector.

For Metal archive changes, keep one process writer per device across
sequential graphs. Filter each snapshot by its own pipeline index before
asking Metal for a descriptor match. Never probe unrelated snapshots on
an index miss. Keep the index and payload in one atomic file and test
byte-copy deployment. Run `.github/scripts/check_drift_metal_archive.py`
and require clean child exits after warm reuse. Rust assertions alone
miss teardown failures.

Keep Metal context memory diagnostics opt-in and separate from timing.
Check live context identities at each qualifying result, retire the old
contexts before replay and compare both intermediate and constant bytes.
Keep pool capacities separate from external ports, driver memory and RSS.

For transposed products, run both --region-calls and --transposed-products
when generating the host registry matrix. Check the linked standalone call
against its Region alternative separately from the raw plugin partition.
Only count a direct projection when the emitted instructions change.

For narrow GroupNormSwish, use Selection's exposed values for the optional
residual and the required normalization edge. Preserve any captured sum
as an explicit input. Test --group-swish alongside --region-calls and
--transposed-products in the host registry matrix. Compare the exact
unfused operators and narrow rounding boundaries on Metal.

Select spatial FP32 GroupSwish before binding. Share geometry checks
between planning and wire decode. Keep standalone partition admission
distinct from eligibility inside an existing partition. Run the spatial
plugin matrix with --group-matrix and verify the private revision through
metal_spatial_group_matches_unfused_rounding separately.

Report invalid expert IDs as InvalidTensorData only before dispatch or
after completed validation. Inspect direct host IDs only on rejection
in whole-graph replay. Retry the same session after malformed routes.
Check every timed projection against a reference-checked warmup and
verify Drift placement before reporting Metal medians.


Select packed expert gate and mixture implementations in
`src/operators/packed_grouped/kernel.rs` using the compilation device.
Account for threadgroup arrays and X-axis limits at discovery and replay.
When changing tiles, update the exact-boundary dispatch checks and run
the FP64 Metal comparison with normal and restricted storage.

## Module boundaries

Keep admission, region construction, lowering and kernel generation in their owning modules. Group decoder and graph tests by operator family. After moving tests, compare workflow filters with the test binary’s `--list` output.

Aim for focused modules around 500 lines. Review responsibilities around 1,000 lines and prefer splitting independent concerns above 1,500. For files over 3,000 lines, document why the unit belongs together, such as a generated table or a single shader source. Preserve public paths and keep shared test fixtures under the owning module.
