# onnx-std

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Preserve complete source protos when saving named models in any loader-supported representation.
- Enable loader ProtoJSON for file paths and share its vendored descriptor and parser with the public JSON codec.
- Share domain discovery across nested scopes and refresh inferred shape facts after folding. Let callers decide when to run each pass.
- `GraphPipeline` composes opt-in opset conversion, inference-graph IR upgrades, schema canonicalization, shape inference and caller-supplied IR passes. Project claims back to source nodes and boundary values. Require a whole-scope claim after passes without reliable replacement provenance.
- Pure-Rust ONNX standard library: ONNX model I/O, textual/textproto/JSON codecs, extensible schema/spec validation, and transactional opset conversion for `ai.onnx` and `ai.onnx.ml` built on `nxrt-ir`.

## Opset conversion policy
- Default automatic conversion (`VersionConverter::for_runtime()`) should accept dtypes added in later revisions when the target supports them and the upgrade preserves behavior. For example, string `Equal` authored at opset 18 can upgrade to 19 or later. Leave kernel support checks to the execution provider.
- Keep source-type exceptions confined to automatic conversion. Preserve existing source checks in explicit conversion and strict mode. Keep schema validation and external conformance rules independent.
- Always enforce target dtype restrictions and relationships between inputs. When input layout, attributes, defaults, or results change, provide a semantics-preserving adapter or decline the upgrade transactionally. For example, `OneHot` changed how it handles negative indices at opset 11.
- Test automatic execution against expected outputs and exercise source-version rejection with the source validator where applicable. Add converter tests for strict checks and verify that failed conversions leave the graph unchanged.
- Provide opt-in, schema-aware conversion and canonicalization for [EP graph preparation](../../docs/architecture/EP_GRAPH_PREPARATION.md). Preserve positional holes, variadic arity, function bindings and absence-sensitive defaults.

## Does not own
- Provider target selection, pass ordering policy, placement, execution, kernels or GenAI serving logic.

## Dependency boundary
- ONNX spec/tooling layer; depends downward on `nxrt-ir`, `nxrt-loader` and `nxrt-shape-inference`. Must not depend on `nxrt-session`, EPs, or `onnx-genai-*`.
