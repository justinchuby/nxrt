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

`nn::TiledFp8Weight` expands original Float8E4M3FN matrix values with a
separate Float32 scale per complete row/column tile. The weight bytes and
scale grid stay external in their original layouts. The returned Float32
matrix is a graph value. `project_dynamic` instead quantizes each token's
column tiles independently to E4M3FN, accumulates the separately scaled tile
products in Float32, then rounds once to the input dtype.

A caller composing a `DenseForward` in its own graph uses
`cache_specs(batch)` to declare each participating layer with `kv_input` or
`indexed_kv_input`. Pass the resulting `Vec<KvCache>` in `DenseInputs`.
Bind each returned successor with `kv_output`. Use
`position_history_input` and `PositionHistory::bind` when the attention
mask needs actual prior coordinates. A self-contained invocation can start
with `transient_kv` and has no persistent feedback ports.

`state` declares graph-local versions. The runtime owns storage. Bind a typed input
and its successor once, then use `finish_component` to retain the feedback
contract alongside the actual ONNX inputs and outputs. The portable profiles
include growing and indexed KV, read-only encoder KV, LinearAttention with
optional per-step matrices, chronological causal convolution history, forward
RNN/GRU/LSTM carries, caller-owned Philox streams for fixed and symbolic tensor draws, and single-stream audio
framing. Fixed KV write offsets control `TensorScatter`, while separately
declared valid lengths control which keys attention reads. Standard sequential
gated-delta layers bind the causal-convolution history and grouped Float32
LinearAttention matrix successors as one replacement group, including an empty
history for kernel width one. Sequential Mamba layers likewise bind convolution
history and the gated (not gated-delta) LinearAttention matrix together. DSA
Mamba-2 keeps its separately declared ports under the existing coalesced state
group. Decision graphs still supply explicit zero Mamba state without publishing
feedback ports. LSTM H and C are bound together. Standard ONNX 29 remains
the default for tensor models. Bounded FP32 KV graphs can declare
[native opaque state ports](../../docs/architecture/STATE_OPERATORS.md#named-invocation-without-a-manifest).
The same artifact supports direct execution and on-demand tensor lowering.

Sparse indexer history appends new index keys along the sequence axis. The
same full key tensor feeds scoring and the declared history output.

Audio framing starts at sample zero with fixed positive width and hop
(`hop <= width`). End-of-stream is explicit, and the final incomplete frame can
be dropped or zero padded. Observe the graph's `accepted` flag: malformed
cursor state or input after EOS does not advance feedback or emit frames.

See the [GGUF importer](../onnx-gguf-importer/README.md) for executable import,
header-only inspection, and architecture-specific source coverage.
