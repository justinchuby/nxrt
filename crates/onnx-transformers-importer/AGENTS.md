# onnx-transformers-importer

Follow the repository [`RULES.md`](../../RULES.md), especially Rule 7.

## Owns
- Resolve explicitly supported local Transformers configuration and SafeTensors tensor roles into source-neutral Mobius declarations.
- Describe the original retained storage dtype and layout; reject unsupported or ambiguous configurations instead of substituting model behavior.

## Does not own
- Container/index range validation, model topology, Hub downloads, execution of custom source code, tokenization, session execution, or EP policy.

## Dependency boundary
- Depends downward on `nxrt-loader`, `nxrt-mobius`, `nxrt-ir`, and `nxrt-memory-api`. GGUF and sessions are test-only.
