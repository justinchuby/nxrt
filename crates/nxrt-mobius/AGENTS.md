# nxrt-mobius

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Adapt final graph signatures and defaults to the [v3 Program Builder](../../docs/architecture/INFERENCE_PROGRAM_BUILDER.md). Reuse its scope and name handling in graph helpers. Keep the dependency directed from Mobius to metadata.
- Construct paired encoder and decoder graphs from typed layers. Keep state reads and projected row publication separate when eager rounding prevents a direct append.
- Audit graphs before optimization using `nxrt_optimizer::expression` as a test-only dependency. Keep source-specific parameter naming and comparison-output scope here. Never rewrite a graph to make the audit pass.
- Build conditioned grid and mesh transfers and block-local attention from typed geometry bindings.
- For [v3 assembly](../../specs/inference/AUTHORING.md), verify actual graph ports, opaque lineage and initializer owners after rewrites. Preserve checked products across unchanged direct and export paths. Share decoder helpers across direct import and export using supplied token facts. Leave source parsing and artifact paths to ingress and publication.
- Carry explicit recovery dependencies and branch authorization through assembly. Leave snapshot mechanisms and feasible cuts to the runtime.
- Author functional state transitions with explicit SSA dependencies. Keep ordinary ONNX at opset 29 and native state on typed ports. Leave schema validation and tensor lowering to nxrt-ir.
- Proposal head graph options and default port names. Signature inspection consumes graph I/O directly. Keep executor state in nxrt-decode.
- MTP and EAGLE-3 graph recognition, target hidden-output precedence, port binding, cache geometry and model-specific translation into generic speculative contracts. Read typed IR port declarations without constructing a session.
- Typed ONNX opset-29 model graph construction and source-neutral architecture topology.
- Emit ordinary biased dense and packed `nn::Linear` as Gemm with bias in C. Keep post-scale bias and explicitly rounded products separate. Preserve residual additions.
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
- Prefer standard opset 29 operations for equivalent decompositions. The gate recognizes private Swish, HardSwish and Mish expressions at compatible opsets. Treat lexical captures and exported intermediates as observable uses. Extend it with positive and near-miss cases when adding another pattern.
- Preserve source weight layout and precision. Check numerical results and affected provider fusion matches after changing a canonical spelling. The test audit never rewrites production graphs.


### Verifying graph quality

- Run `cargo test --locked -p nxrt-mobius --test native_layers graph_quality` for the rule fixtures. Include a positive graph and a similar graph that must remain accepted when extending a rule. Run the affected importer and execution tests separately.
- Audit the final authored graph in native importer fixtures with `quality::assert_clean(&graph)` or `quality::checked(graph)`. The helper is shared by GGUF, Transformers and Diffusers tests. Their offline Linux CI tests exercise the calls in those fixtures. New builders need an execution fixture that reaches the helper.
- Check equivalent chains using exact ordered operands and attribute bits. Keep independent random draws, state operations, runtime artifacts and custom operators outside the pure-expression list. A graph input with a default initializer may change at runtime.
- A symbolic extent can be zero. Preserve reshape divisibility and zero-axis checks unless equivalence holds across the full input contract. Resolve known axes directly with `shape_span` even if the rest of a shape is dynamic.

Use the importer test entry points for model coverage. Diffusers workflow tests
use `checked_package` for every component, Transformers Native tests use the
BERT and Llama helpers, and GGUF fixtures call the shared checker before Native
execution. For a new operator idiom, add a failing example and a nearby case
that must stay legal in `tests/native_layers/main.rs`. Dynamic shape identities
require the same source value or a proof covering all runtime extents.

## [Fusion target](../../docs/architecture/FUSION.md)

Prefer the highest-level standard ONNX spelling that preserves source
semantics. Test that authored and decomposed graphs reach the intended compound
EP fusion. Keep provider-specific patterns out of builders.

## Module boundaries

Keep dense model resolution, affine projections, rotary embeddings, attention, decoder assembly and task outputs in the corresponding `models/dense` modules. Preserve the public construction paths and emitted graph semantics when moving helpers.
