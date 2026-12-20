# nxrt-optimizer

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Run caller-selected folding passes, preserve pinned versions and bound shape-driven repeats by node count. Callers supply shape inference so the optimizer stays independent of ONNX tooling.
- Expose reusable passes and their configuration. Keep the choice of portable fusions with the provider and the authorization of required ingress lowering with the caller.
- Device-independent graph-to-graph optimization passes over `nxrt-ir` (DCE, bounded constant folding, `com.microsoft` lowering for ingress and private candidates, structural rewrites).

## Does not own
- EP-specific hardware fusions (those live inside each EP's claim/compile pass per Rule 2), execution, or source-format branching.

## Dependency boundary
- Graph compiler layer; depends downward only on `nxrt-ir` and `nxrt-tracer`.
