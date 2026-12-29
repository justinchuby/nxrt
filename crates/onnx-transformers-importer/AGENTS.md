# onnx-transformers-importer

Follow the repository [`RULES.md`](../../RULES.md), especially Rule 7.

## Owns
- Validate WeatherNext 2 geometry, channel layouts and graph roles, and declare the normalized forecast step.
- Resolve decoder export token IDs from the local configuration and delegate workflow construction to Mobius.
- Resolve explicitly supported local Transformers configuration and SafeTensors tensor roles into source-neutral Mobius declarations.
- Admit app-selected architecture/config revisions and validate their returned bindings against the same SafeTensors index as the built-in frontend.
- Describe the original retained storage dtype and layout; reject unsupported or ambiguous configurations instead of substituting model behavior.
- Translate supported checkpoint processor declarations into source-neutral preprocessing metadata, without executing them.

## Does not own
- Container/index range validation, model topology, Hub downloads, execution of custom source code, tokenization, session execution, or EP policy.

## Dependency boundary
- Depends downward on `nxrt-loader`, `nxrt-mobius`, `nxrt-ir`, `nxrt-memory-api`, and the portable `nxrt-metadata` contract. GGUF and sessions are test-only.
