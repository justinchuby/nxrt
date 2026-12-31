# NXRT specifications

| Document | Status | Scope |
| --- | --- | --- |
| [Inference metadata](INFERENCE_METADATA.md) | Normative · v2 | Portable workflow semantics, component contracts, state, effects and publication across model families |
| [Formal specifications](tla/README.md) | Executable models | Bounded safety and progress checks for transactions, resources, placement and distributed execution |
| [Extensible quantization types](RFC_EXTENSIBLE_QUANT_TYPES.md) | Draft RFC | Proposed ONNX type system extension |

## Implementing inference metadata

Start with the [architecture](../docs/architecture/INFERENCE_METADATA.md)
for the design rationale. Use the [specification](INFERENCE_METADATA.md)
to decide what a producer must express and what a consumer must preserve.
The [generated JSON Schema](../schema/README.md) checks document structure.
The [authoring guide](../docs/genai/AUTHORING_GUIDE.md) and
[examples](../examples/inference_metadata/catalogue/) show how to write a package.
