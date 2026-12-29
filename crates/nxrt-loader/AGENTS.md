# nxrt-loader

Follow the repository [`RULES.md`](../../RULES.md) (especially Rule 7: Separation of Responsibility).

## Owns
- Optional pinned archive member access and graph loading through onnx-model-package. Keep workflow selection and execution outside the loader.
- Encode named top-level weights without storage paths for caller-supplied keyed containers. Keep inline graph constants intact.
- Include supported GGUF model-local functions when externalizing packed weights.
- Write named ONNX artifacts with the same classifier and descriptor as file loading. Preserve external ranges for all representations.
- Classify named ONNX files and package members. Bound TextFormat and optional ProtoJSON input before shared wire admission. Keep untagged byte APIs binary.
- Keep verified external weight digests with the live mapping. Share one computation per typed span and release the index with its backing.
- Share admitted external mappings across source and executable graphs under one immutable directory or bounded package member source. Keep initializer names local to each graph.
- Keep native source structure checks separate from version-dependent operator checks. Pair `validate_native_source` with `validate_native_operators` on the chosen candidate before folding or execution. Use `validate_model_for_native_execution` when no conversion intervenes.
- Model and weight ingress: ONNX protobuf/external-data loading, memory-mapped weights, SafeTensors/GGUF container indexing and header scanning, and function inlining into `nxrt-ir`.
- Confine and pin original SafeTensors members; validate shard key ownership against the caller's declared map without interpreting model tensor roles.
- Opt-in header-derived ownership still requires the exact indexed member and key sets. Both indexed modes reject missing, undeclared, or duplicate keys.
- Project admitted original weight windows into ONNX external-data references using caller-selected relative locations. Do not copy or reopen the backing in the encoder.

## Does not own
- Graph execution, EP kernels, KV caching, HTTP/Hub networking, or GenAI generation policies.

## Dependency boundary
- Graph ingress layer; depends downward on `nxrt-ir`, `nxrt-shape-inference`, and foundation crates. Owns container byte parsing so higher layers stay format-free.
