# onnx-transformers-importer

Build a portable ONNX opset-29 decoder from a **local** built-in Transformers
`LlamaForCausalLM` checkpoint. Supply `config.json` and exactly one of
`model.safetensors` or `model.safetensors.index.json` with its original shards.
The loader confines and retains each immutable source file and validates every
index assignment and tensor range before binding Mobius initializers.

```rust,ignore
let imported = onnx_transformers_importer::import_checkpoint(
    checkpoint_directory,
    mapping_admission, // Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>
    Default::default(),
)?;
let graph = imported.model.graph;
let weights = imported.weights; // Keep with the graph; owns the original byte windows.
```

The admitted schema is dense, bias-free Llama with SiLU-gated MLP, RMSNorm,
full causal attention (including GQA), and unscaled full-head split-half RoPE.
Projections retain Transformers' `[output, input]` rows even for square matrices;
GGUF's adjacent-pair Q/K basis is not used. The model uses the same Mobius dense
decoder as GGUF. It has `input_ids`, `position_ids` and append-only logical K/V
ports, and returns `logits`, `last_hidden_state`, and the next K/V. Raw K tensors
from the two frontends use different rotary bases; do not exchange them.

Original storage must be homogeneous Float16, BFloat16, or Float32.
Float32 storage requires explicit `dtype` or `torch_dtype` in `config.json`:
this preserves an original Float32 checkpoint, not a conversion to wider
storage. Mobius emits explicit casts and computes in Float32, so this is not a
bitwise match for a Transformers execution using reduced-precision arithmetic.
Declared dtype must match the files. A tied head uses the embedding initializer;
an explicit `lm_head.weight` is only accepted if its stored bytes are identical.
Untied checkpoints require the head as an independent key.

Unsupported config or tensor fields fail closed. This frontend does not fetch
from the Hub, run custom model code, load tokenizers, or support quantization,
scaled RoPE, bias, adapters, or non-Llama architectures.
