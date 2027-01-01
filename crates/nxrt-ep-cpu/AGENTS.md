# nxrt-ep-cpu

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Check worker handoff, temporary outputs and accumulation order when tuning grouped projections. Include odd-width tails and the routed cache sweep alongside direct kernel measurements.
- Recover imported operators from standard ONNX in the provider pipeline. Keep shared shape contracts in the runtime domain and use the same target domains in production and ablation builds. Never register another Microsoft-domain CPU kernel.
- Run expression sharing only after standalone compute fusions have inspected original reader counts. Preserve private projection and state contracts.
- Compile the closed FP32 causal convolution profile over borrowed history spans. Share tensor convolution arithmetic and leave raw prefix retention to the caller.
- Compile the closed FP32 KV row profile for standalone Native use. Read a committed input or staged successor through borrowed rows and leave publication to the caller.
- Convert native CPU candidates to opset 29 with `require_current_opset`, then run `nxrt_ep_ops::optimize::standard_with_rules`, including bounded constant folding. Defer MatMul bias to CPU passes so packed base identity, activation fusion and intermediate rounding survive. Keep fallback boundary passes separate from ordinary CPU compute fusions so a composite provider can claim its own regions first. Native direct calls use only the current standard ONNX revision. Convert older models as graphs before dispatch. Keep other domains versioned independently. The external ORT bridge uses its separate advertised registry.
- Native CPU Execution Provider: SIMD/parallel/portable host kernels, CPU capability dispatch, and CPU-specific claim/fusion passes.
- Runtime CPU feature detection in `src/isa.rs`. A check that needs more than one feature uses a named bundle there, which must cover the gated kernel's `#[target_feature]` list; single-feature checks call the std macro beside the kernel. Dispatch by feature, never by vendor or model.
- The EP may select graph regions and rewrite, fuse, lower, or compile them in its claim/compile path rather than interpret them op by op. Reuse shared IR/optimizer mechanisms for common patterns; keep provider-specific optimizations out of the generic runtime.
- Where applicable, the EP chooses physical KV layout and storage and schedules updates internally. Preserve observable ONNX semantics and declared state, device, and ABI contracts: physical capacity must not change logical KV extents or token visibility under masking.

## Does not own
- GPU/NPU backend code, session orchestration, model/container file parsing, or GenAI policies.
- Hosting shared contracts that other EPs must import (move shared validation, codecs and portable references down into `ep-api`, `ep-ops`, or `quantization`).
- Shared scalar compute domains and dense broadcast strides; import `ComputeDomain` and `broadcast_effective_strides` from `nxrt_ep_ops::arithmetic`.

## Dependency boundary
- Concrete EP; depends downward on `ep-api`, `ep-ops`, `ir`, `optimizer`, `quantization`, `memory-api`, `memory-governor`, and `nxrt-tracer` for profiling settings and traces. Must not depend on `nxrt-session`, other EPs, or `onnx-genai-*`.

## KV storage boundary

Claim typed attention only for supported storage pairs and validated layouts. Fold storage conversions into direct cache reads with FP32 accumulation. Preserve current-row rounding and unit-scale saturating E4M3FN semantics.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds. Reuse
the optimizer's `LocalSwish` and shared alpha reader. Preserve narrow
intermediate stores, public and captured values, packed projection matches
and epilogues. Test both authored and decomposed activation paths.

Use optimizer Selection for multi-output contractions such as Attention with
a log normalizer. Prove graph visibility and scheduling before replacement.

## Typed lowering

Share private-reader proofs with optimizer selection. Preserve protected
values and explicit graph outputs. Register alternative packed dot products
in priority order with a portable scalar fallback.

Keep the selected dense arithmetic invariant across workspace grants.
When x86 FP32 NN panel storage falls short, preserve FMA order and KC
boundaries. Check exact outputs and dispatch at both capacity tiers.

Run block projection recovery before gate/up merging. Match the private
packed dot on CPU. Keep a visible dequantized result available to its
other users. Decode embedding rows after selection, including on fallback.

Keep an imported MatMulNBits bias distinct from a subsequent Add. Lower
the latter to `pkg.nxrt._private.cpu::MatMulNBitsBias` with the public
result unchanged. Reproduce the intermediate output conversion before
addition and include the packed bank in the NBits retention estimate.

Keep every `com.microsoft` key out of the CPU registry and plugin descriptors.
Exercise source files through Native ingress. Let CPU opt into standard
pattern recovery and register its private results with `register_exact` and
`Exposure::Native`. Keep existing plugin-visible calls explicitly visible.
Use `lookup_node` for executable calls including preparation and metadata
hooks. Pass the effective private revision and actual positional slots in
direct provider tests and benchmarks. Use `common::test_call` for dense
single-output fixtures in the benchmark harness. Spell out missing inputs
and extra outputs explicitly. Use catalog lookup for name-only queries.
Test observed intermediates as well as the fused case. Preserve cache alias
checks and lazy weight delivery when replacing a kernel boundary.

Offer closed CPU regions through `selection::rewrite_batch`. Preserve
schema order for sibling projections, state and auxiliary outputs. Record
cleanup only for accepted regions. When changing packed projection passes,
update `scripts/check_cpu_ablation.py` and the reload tests together.
Verify the actual one-call plan, disabled route, hit counts and all outputs.

For weight folding or Split insertion, use `selection::materialize_batch`.
Keep descriptors small, check lengths before the first edit and resolve
only the current group. Preserve public IDs and shared literals. Cover
multiple regions and verify every reloaded output against the ONNX oracle.

Keep standard Conv free of private activation attributes. Represent a
folded ReLU with the revisioned Native ConvRelu call. Validate geometry
at recognition, registry lookup and construction. Preserve intermediate
stores on narrow routes and separate portable Conv and Relu operations.
Exercise both the independent convolution oracle and the reload gate.

Keep every CPU private rule in the dynamic inventory comparison in
`scripts/check_cpu_ablation.py`. Require the active graph to survive
`--verify-reload` even for rules that materialize weights or lower to
several standard operators. Check the exact disabled operator sequence
including smaller surviving fusions. Cover distinct calls, activation
modes and visible output sets even when they share one registered rule.

Derive fixed GGML normalization and reduction arity from the IR wire
operands. Exercise the valid slots and missing operands in the registry
test. A blank call alone cannot detect a missing required weight.

Keep activation arithmetic independent of packed weight storage. For an
FP32 projection, permit split-byte SDOT only after exact reconstruction of
every activation. Otherwise retain the original input for the FP32 kernel.
Test small lanes next to large outliers in both single-row and tiled paths.
Keep explicit Q8 activation policies separate.

## [Prepared execution](../../docs/architecture/FUSION.md#execution-roadmap-after-lowering)

For prepared dispatch comparisons hold the production kernel, precision, worker count and allocation policy fixed. Verify the winning rule and output bytes before timing. Measure worker coordination separately and exercise changed views and workspace grants.

For worker attribution, hold output partitioning fixed between serial and
parallel arms. Share the production loop with a minimal marker control.
Report the paired difference separately from full kernel timings and
identify the actual pool. See the [projection protocol](../nxrt-session/benches/README.md#cpu-projection-forkjoin-control).

For projection epilogues, preserve both MatMul and Add rounding boundaries.
Test strided channel bias, staged broadcasts and overlap on rebinding.
Compare the [classifier](../nxrt-session/benches/README.md#cpu-classifier-application)
at all three batch sizes against both the prior binary and exact ablation.

For small packed projections, compare the four-column strip with separate
columns at the stack capacity boundary. Keep the K accumulation order and
prove SIMD dispatch in addition to output parity. Snapshot Split sizes
before any destination write, including when an output aliases the input
that provides sizes.

When a worker budget changes source fusion, test both sides of the row
and worker cutoffs with and without down projection. Keep the arithmetic
of emitted calls independent of the loading pool. Use
`scripts/check_cpu_ablation.py --q8-selection` on AArch64 FP16+dotprod
to compare the chosen program with the previous sibling control. Keep
plan-changing comparisons separate from same-plan kernel timings.

## Module boundaries

Keep dtype support and memory overlap checks separate from registration. Keep Einsum planning, iteration and execution consistent. Preserve the declared `tests.rs` module tree so dispatch counter reads remain visible to the reachability lint.

Keep the kernel entry point and dispatch policy discoverable from the parent. Separate weight preparation, ISA-specific arithmetic, worker placement and test fixtures. When moving a dispatch probe, keep its manifest declaration path, the lock audit and the reachability check in sync.

Aim for focused modules around 500 lines. Review responsibilities around 1,000 lines and prefer splitting independent concerns above 1,500. For files over 3,000 lines, document why the unit belongs together, such as a generated table or a single shader source. Preserve public paths and keep shared test fixtures under the owning module.
