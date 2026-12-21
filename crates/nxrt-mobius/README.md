# nxrt-mobius

Shared, source-neutral ONNX model graph construction in Rust.
The crate builds runtime graphs with `ai.onnx` opset 29 and canonical inference
contracts in memory. New graphs use IR 14 when serialized as ONNX, not during
runtime graph construction. The caller owns source admission, weight mappings
and execution-provider selection.

`models::dense::resolve` validates shared structural geometry. `DenseDecoder`
retains positional specifications; `lower(effective_context)` produces a borrowed
`DenseForward` module with any context-selected rotary bank fixed once before
nodes are emitted. `CausalLMTask` computes that capacity from its source context
and options and binds public IO. Shared builders accept arbitrary initializer
keys and have no GGUF field or filename conventions. Original factor banks and
whole concatenated gate/up matrices retain their source bindings; only selected
factor roles and actual coefficient consumers become graph initializers.

See the [GGUF importer](../onnx-gguf-importer/README.md) for executable import,
header-only inspection, and architecture-specific source coverage.
