# NXRT specifications

| Document | Status | Scope |
| --- | --- | --- |
| [Inference metadata](INFERENCE_METADATA.md) | v3 design target | Portable programs, components, opaque state and publication |
| [Authoring and publication](inference/AUTHORING.md) | v3 design target | Checked assemblies, portable artifacts and reload equivalence |
| [Components](inference/COMPONENTS.md) | v3 design target | Graph and host sources, resolution and bound calls |
| [Extensions](inference/EXTENSIONS.md) | v3 design target | Independent versions, scope and capability checks |
| [Optional contracts](contracts/README.md) | v3 design target | Tensor feedback, generation, speculation, adapters, speech, audio, tools and decisions |
| [Execution](inference/EXECUTION.md) | v3 design target | Bindings, branches, loops and worked forecast |
| [State and transactions](inference/STATE.md) | v3 design target | Opaque slots, recovery and commit |
| [Publication and batching](inference/PUBLICATION.md) | v3 design target | Visible results and independence |
| [Workflow Functions](inference/FUNCTIONS.md) | v3 design target | Reusable definitions, expansion and specialization |
| [Application Interface Contract](inference/INTERFACES.md) | v3 design target | Typed projections and optional task drivers |
| [Inference metadata v2](INFERENCE_METADATA_V2.md) | Current reader | Contract for existing packages and generated tooling |
| [Formal specifications](tla/README.md) | Executable models | Bounded safety and progress checks for transactions, resources, placement and distributed execution |
| [Extensible quantization types](RFC_EXTENSIBLE_QUANT_TYPES.md) | Draft RFC | Proposed ONNX type system extension |

## Implementing inference metadata

Start with the [architecture](../docs/architecture/INFERENCE_METADATA.md)
for the design rationale. Use the [specification](INFERENCE_METADATA.md)
to decide what a producer must express and what a consumer must preserve.

For packages that run today, use v2. The [generated JSON Schema](../schema/README.md) checks document structure.
The [authoring guide](../docs/genai/AUTHORING_GUIDE.md) and
[examples](../examples/inference_metadata/catalogue/) show how to write a package.
