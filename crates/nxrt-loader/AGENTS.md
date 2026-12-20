# nxrt-loader

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Keep native source structure checks separate from version-dependent operator checks. A caller using validate_native_source must validate the candidate operators before execution.
- Model and weight ingress: ONNX protobuf/external-data loading, memory-mapped weights, SafeTensors/GGUF container indexing and header scanning, and function inlining into `nxrt-ir`.

## Does not own
- Graph execution, EP kernels, KV caching, HTTP/Hub networking, or GenAI generation policies.

## Dependency boundary
- Graph ingress layer; depends downward on `nxrt-ir`, `nxrt-shape-inference`, and foundation crates. Owns container byte parsing so higher layers stay format-free.
