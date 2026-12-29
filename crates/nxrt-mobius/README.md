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

`state` declares graph-local versions. The runtime owns storage.
Use [native opaque state ports](../../docs/architecture/STATE_OPERATORS.md#named-invocation-without-a-manifest)
for full-history FP32 KV, Philox streams, streaming windows,
[linear attention and causal convolution](../../docs/architecture/STATE_OPERATORS.md#linear-attention-and-causal-convolution)
and forward RNN, GRU and LSTM cells. Each LSTM step returns H and C together.
The same batch symbol
binds the input, lengths and hidden fields. Use `NativeStateGraph::lower`
for explicit tensor export. Keep the port map for the projected fields.
Use [`OpBuilder::tensor_loop`](../../docs/architecture/STATE_OPERATORS.md#cancel-and-replay-a-graph-loop)
between a bundle read and replacement to carry fixed-shape tensors through
multiple steps and publish their final values together.

For explicit tensor workflows use `tensor_recurrent_state_input` or
`tensor_conv_history_input`, bind each successor once and call
`finish_component` to retain the local contract. Examples include indexed
KV, read-only encoder KV, LinearAttention with optional per-step matrices
and chronological causal convolution history.
Fixed KV write offsets control `TensorScatter`, while separately
declared valid lengths control which keys attention reads. Standard sequential
gated-delta layers bind the causal-convolution history and grouped Float32
LinearAttention matrix successors as one replacement group, including an empty
history for kernel width one. Sequential Mamba layers likewise bind convolution
history and the gated (not gated-delta) LinearAttention matrix together. DSA
Mamba-2 keeps its separately declared ports under the existing coalesced state
group. Decision graphs still supply explicit zero Mamba state without publishing
feedback ports. Standard ONNX 29 remains the default for tensor models.

Sparse indexer history appends new index keys along the sequence axis. The
same full key tensor feeds scoring and the declared history output.

Audio framing starts at sample zero with fixed positive width and hop
(`hop <= width`). End-of-stream is explicit, and the final incomplete frame can
be dropped or zero padded. [Stage the checkpoint](../../docs/architecture/STATE_OPERATORS.md#stream-checkpoints)
and inspect `accepted` before publishing. A malformed cursor or new input
after EOS returns unchanged fields and no frames.

See the [GGUF importer](../onnx-gguf-importer/README.md) for executable import,
header-only inspection, and architecture-specific source coverage.

## Checking graph quality

Run the offline model fixtures from the workspace root with the dependencies
already cached.

```sh
cargo test --offline --locked -p nxrt-mobius -p onnx-diffusers-importer -p onnx-gguf-importer -p onnx-transformers-importer --tests
```

The [shared test helper](tests/support/quality.rs) inspects the authored graph
before provider rewrites. A failure gives the node ID, name, operator and
reason. Nested failures also identify the owning node and graph attribute.
For workflow tests, start with the reported component name.

| Check | What the test can prove |
| --- | --- |
| Liveness | A standard node has no path to an output, including through lexical captures. Subgraphs are checked in their own scopes. |
| Repeated work | An allowlisted deterministic expression has the same ordered operands, optional slots, effective opset and exact attributes. The check follows equivalent chains. |
| Views and casts | A cast preserves dtype, a permutation is an identity or cancels a private transpose, or a view preserves all extents under the checked broadcast and reshape rules. |
| Static dimensions | A Shape span, Size or selected dimensions of a partially dynamic Shape are known. |
| Standard operators | Private activation chains can use Swish, HardSwish or Mish at the imported opset. Model-specific assertions also check operators such as Attention and RotaryEmbedding. |

The checker deliberately preserves independent draws, precision boundaries,
overridable inputs, externally visible intermediates and shape checks that
can fail for zero extents. It never reads external weights. Fixtures comparing
two implementations on the same inputs can check sharing per output while
keeping whole-graph liveness. Keep those exceptions local to the comparison.

These checks cover the fixtures that call them. An untested model variant
can still generate a different graph. Pair structural checks with numerical
references, state transitions and affected EP fusion tests. Node counts
alone do not predict latency.
