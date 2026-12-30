# nxrt-optimizer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Keep test-only fusion identifiers and explicit optional pass selection in the fusion-ablation feature. Never classify passes by a name suffix or suppress mandatory preparation.
- Verify broadcast targets from exact dataflow or static extents. Keep state writers and their index tensors explicit. Preserve private attention scales, rotary signs and normalization constants unless their values and use boundaries prove the standard replacement.
- Own read-only expression recognition shared with the Mobius authoring audit. Keep rewrite decisions, scope and scheduling separate from matching. Run compound fusions before sharing expressions that would change reader counts.
- Canonicalize closed FP32 linear projections with a channel Add into standard Gemm C. Respect the caller's opset limits and allow providers to defer MatMul bias to larger fusions. Keep low-precision intermediate rounding observable.
- Run caller-selected folding passes, preserve pinned versions and bound shape-driven repeats by node count. Callers supply shape inference so the optimizer stays independent of ONNX tooling.
- Expose reusable passes and their configuration. Keep the choice of portable fusions with the provider and the authorization of required ingress lowering with the caller.
- Device-independent graph-to-graph optimization passes over `nxrt-ir` (DCE, bounded constant folding, `com.microsoft` lowering for ingress and private candidates, structural rewrites).

## Does not own
- EP-specific hardware fusions (those live inside each EP's claim/compile pass per Rule 2), execution, or source-format branching.

## Dependency boundary
- Graph compiler layer; depends downward only on `nxrt-ir` and `nxrt-tracer`.

## Fusion registration

The feature-gated `ablation::registry!` owns stable diagnostic IDs, EP ownership,
families and availability. Keep private matchers, ordering and hardware admission
in their EP. Route pass lists through `Ablation::register`, direct invocations
through `run` and compiler matches through `select` before consuming producers.
Add an entry with each new rule. Classify mandatory lowering, cleanup and opaque
vendor compilers explicitly. Run `python3 scripts/check_fusion_registry.py` from
the workspace root. Keep these controls out of nxrt-ir and shipped builds.
