# nxrt-mobius

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Build conditioned grid and mesh transfers and block-local attention from typed geometry bindings.
- Finalize named single-decoder export workflows using the supplied token facts and actual graph ports.
- Carry explicit recovery dependencies and branch authorization through assembly. Leave snapshot mechanisms and feasible cuts to the runtime.
- Author functional state transitions with explicit SSA dependencies. Keep ordinary ONNX at opset 29 and native state on typed ports. Leave schema validation and tensor lowering to nxrt-ir.
- Proposal head graph options and default port names. Signature inspection consumes graph I/O directly. Keep executor state in nxrt-decode.
- MTP and EAGLE-3 graph recognition, target hidden-output precedence, port binding, cache geometry and model-specific translation into generic speculative contracts. Read typed IR port declarations without constructing a session.
- Typed ONNX opset-29 model graph construction and source-neutral architecture topology.
- Source-neutral functional model operations over values in the caller's graph, including dense Linear, standard RMS and layer normalization, and embedding row lookup. Frontends own source argument interpretation and casts; modules own parameter binding and clipping.
- Graph-local state declarations, portable lowering, and validation of a component's actual feedback ports. Keep source pairing and aliases out of model facts; keep state storage and publication outside construction.
- Preserve the declared primary component through assembly, independent of registry ordering.
- Final validation of portable model contracts against supplied graphs and original immutable weight owners. Model assembly does not discover or materialize assets.
- Optional app-local selection of trusted Rust assembly adapters over bounded caller-owned bytes. No concrete source parsing, discovery, filesystem access or runtime plugin admission.
- Declaring explicit `StateAliasing` on fixed-capacity KV groups emitted into `InferenceMetadata` (checked by `.github/scripts/verify_hotpath_invariants.py`).

## Does not own
- Source-container parsing, weight-role interpretation, inference execution, decode loops, KV scheduling, EP kernels, or emitting `com.microsoft` ops (Rule 2).

## Dependency boundary
- Model-graph builder; production dependencies flow downward to `nxrt-ir`, `nxrt-shape-inference`, and `nxrt-metadata`. Do not add production dependencies on loaders, frontend importers, sessions, or EPs. Use `half` for IEEE FP16 and BF16 scalar literals. Tests may use loaders, sessions and EPs.

## KV storage boundary

Use KvState and opaque graph ports for native full-history FP32 append and read. Declare tensor roles and shapes for explicit tensor contracts such as indexed banks. Validate workflow slot bindings against IR lineage separately from the tensor port inventory. Keep request capacity and publication out of native graph values. Keep physical cache choices, scaling and storage casts out of builders. Preserve explicitly authored external ONNX types.

## Graph quality

Inspect the authored graph before binding weights or running EP passes. Pass new native layer and model execution fixtures through `tests/support/quality.rs` using `quality::checked(graph)`. The normal Mobius test targets run these checks in offline Linux CI. Use `quality::comparison` only for fixtures intentionally evaluating separate implementations on the same inputs. It checks common expressions within each output and still checks liveness across the whole graph.

- Keep every computation reachable from a declared output, including state successors and lexical captures. Reuse deterministic expressions with identical inputs, slots and attributes. Keep distinct draws, state versions and externally observable aliases separate.
- Prefer `op.shape` and `op.shape_span` for dimensions. Use known literal extents and preserve unknown dimensions, zero-sized tensors and runtime validity checks. Avoid identity casts, layout changes and broadcasts.
- Use `op.float_scalar` to emit source FP32 constants at the requested precision. Preserve intermediate activation rounding. Build position indices and mask views only when consumed, and share a masked bias only for the same mask and bias edges.
- Prefer standard opset 29 operations for equivalent decompositions. The gate recognizes private Swish and Mish expressions. Extend it with positive and near-miss cases when adding another pattern.
- Preserve source weight layout and precision. Check numerical results and affected provider fusion matches after changing a canonical spelling. The test audit never rewrites production graphs.
