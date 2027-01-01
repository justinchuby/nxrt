# nxrt-ep-mlx

Follow the repository [rules](../../RULES.md) and the [Metal verification instructions](README.md).

## Owns
- Check the exact domain and schema version of Native expert projections. Exercise the private call through the loaded plugin with full claims and numerical checks.
- Apple Silicon MLX capability checks, private partition conversion to opset 29 and optimization, regional lowering, compilation, Metal kernels and execution. Implement only opset 29.
- The MLX side of Native arena, backing, synchronization and semantic-state contracts. Keep each claim valid for every execution path that can serve it.

## Dependency boundary
- Keep raw MLX bindings and native virtual function adapters in `nxrt-mlx-sys`. Implement custom primitives, shape rules, caches and scheduling in Rust. Store shader sources under `src/metal`.
- Use workspace API types, IR and tracing. Share operator semantics in `nxrt-ep-ops` and ABI contracts in `nxrt-ep-api`.
- Keep session policy, model loading and other providers outside this crate. `nxrt-session` and `nxrt-ep-cpu` are test dependencies only.
- Preserve upstream provenance and notices when updating MLX sources or the scoped allocator patch.

For compiled cross-attention, verify every live host K and V independently
after shadow materialization. A stable address or sequence length cannot
prove that values survived a Run boundary. Keep device inputs on their live
binding path and cover same-address edits and independent V replacement.

## [Fusion target](../../docs/architecture/FUSION.md)

Declare private rules locally and expose them only in diagnostic builds.
Register regional and packed selections before installing certificates.
Preserve grouped-weight certification when a rule is disabled. Decline unsafe
expansion. Keep diagnostics opt-in and isolate reports across plugin instances.

Follow the [provider verification procedure](../../docs/architecture/FUSION.md#drift-and-mlx-verification).
Stage candidate and fallback reports separately. Publish a plan's first
successful Compute only after the operation scope returns. Discard receipts
from failed attempts before retry. Count applied region ranges and actual
handler dispatches. A packed certificate or a cached closure alone cannot
establish a kernel hit. Preserve independent region templates and keep
diagnostic state out of ordinary builds.

Use nxrt_ir::dequantize_packed::Format for bank names and geometry.
Share the canonical IQ tables across Metal readers. Check activation
arithmetic and layout before deferring a decoder. Extend both replay and
source ablation matrices together when adding a format or consumer.

Use optimizer selection proofs for deferred packed edges. Preserve the exact
input slot, capture and external-output checks and require a common compiled
span before suppressing any producer.

Preserve both QDQ operands when replaying a selected product. Decode each
FP8 encoding independently and keep FP8 out of integer accumulation. Check
the full activation and weight type cross product in the strict session.

Count a weight proposal only after proving the consumer signature. Keep
producer reads through private certificates visible to scheduling, pruning
and nested capture checks. Use the engine's lexical capture traversal so
local formals, initializers and body results shadow outer names consistently.

## Typed lowering

Use the EP API registration table for operator handlers and ordered
admission for alternative Metal implementations. Keep descriptor selection
and capture boundaries intact when a physical kernel declines.

Use the provider-local Diagnostics instance for V1 registration and
queries. Hold the registration on the EP. Report successful execution
after lazy specialization and keep compiler policy local to the instance.

Run `scripts/check_mlx_ablation.py` for changes to weight dispatch or
regional receipts. Empty products and gathers must not report a kernel
launch. Keep grouped bank refusal separate from numerical comparisons.

Keep Lookup4MatMul v1 self-contained. Its ordinary inputs carry X, the
immutable packed bank and block scales. Preserve codebook bit patterns,
rounding before transpose and the padded final block. A selected call must
run after serialization without its decoder, matcher or diagnostic flag.
Validate both a selected call and independently authored graphs. Check
execution_region for every routed partition in strict plugin tests.

For encoded consumers, register the v1 signature in `ops/weight_call.rs`.
Use the same private handler for source selections and standalone calls.
Keep standard handlers free of weight fusion branches. Only source plans
can use a logical fallback. Never serialize a route proof, host pointer or
physical stride. Recompute strides from validated axis permutations and
validate live grouped IDs whenever a local TopK proof is unavailable.
Select direct and tiled grouped readers in the shared matmul registry.
When changing their admission, run both sides of the grouped sweep with
live IDs, verify the exact kernel labels and rerun private reload with
invalid IDs followed by valid requests in the same session.

Extend the shared weight cases with a source graph, an independently
authored private call and a numerical oracle. Exercise the selected call
after ONNX serialization and source destruction on Metal. Reject malformed
private attributes via the exclusive Native plugin.

Bind versioned handlers after all descriptor rewrites in each graph body.
Preserve the source registration for semantic state and valid live
fallbacks. Never serialize a binding. Rebind a retargeted descriptor and
keep live shape, routing and device checks in the implementation.
For dispatch changes, compare both plugin builds with the same bench
using the MLX ablation script's `--baseline-library` and `--runs`.

Keep weight fixture inputs and source exports shared between the
portable weight_reference test and strict Metal replay. Compare the
host arithmetic with ONNX before trusting plugin measurements. A
refused disabled path can prove active correctness only. Require actual
device evidence for placement, kernel hits and performance.

Check the complete public graph and partition in both ablation arms.
Require public replay for grouped banks even when the disabled provider
declines expansion, and for empty outputs with no dispatch. Both cases
remain ineligible for timing. Report public ONNX reload as recompilation.
Keep independent private call reload and invalid contract tests in the strict Metal suite.
Do not credit a capture receipt as an individual kernel launch or a
private artifact reload. When adding an exact libtest filter, verify it
matches a test before treating a successful process exit as evidence.

## Module boundaries

Keep shape and quantization registration in their parent modules. Group admission checks and operation implementations by operator family. Use Host geometry tests for metadata-only changes.

Separate input lifetime, capture, evaluation and publication within the engine. Group attention tests by numerical contract. Keep host-only checks independent of Metal initialization when possible.

Aim for focused modules around 500 lines. Review responsibilities around 1,000 lines and prefer splitting independent concerns above 1,500. For files over 3,000 lines, document why the unit belongs together, such as a generated table or a single shader source. Preserve public paths and keep shared test fixtures under the owning module.
