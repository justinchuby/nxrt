# onnx-transformers-importer

Use `nxrt import ./checkpoint -o ./checkpoint/model.onnx` to export a
supported local checkpoint. The Rust entry point `import_for_export` reads
`model_type` from `config.json` and selects the registered graph builder.
Supply an artifact name to include workflow metadata for the graph.
See the [examples](../../examples/) for input preparation and inference.

## Regular grid forecasts

[WeatherNext 2](../../examples/weathernext2/) returns `CheckpointExport::Programs`
for metadata requests. Its public v3 step accepts normalized tensors. A package
also requires matching processor and generation settings and the mesh mask
to expose physical fields through `pkg.nxrt.regular_grid@1`.

## Causal decoders

Build a portable ONNX opset-29 decoder from a **local** Transformers
`ApertusForCausalLM`, `ArceeForCausalLM`, `BloomForCausalLM`, `CohereForCausalLM`, `Cohere2ForCausalLM`,
`Exaone4ForCausalLM`, `FalconForCausalLM`, `GemmaForCausalLM`, `Gemma2ForCausalLM`, `Gemma3ForCausalLM`,
`GlmForCausalLM`, `Glm4ForCausalLM`,
`GPT2LMHeadModel`, `GPTBigCodeForCausalLM`, `GPTJForCausalLM`, `GPTNeoForCausalLM`,
`GPTNeoXForCausalLM` (including Pythia),
`GraniteForCausalLM`, `GraniteMoeForCausalLM`, `GraniteMoeSharedForCausalLM`, `LlamaForCausalLM`,
`MistralForCausalLM`, `MixtralForCausalLM`, `MptForCausalLM`, `NemotronForCausalLM`,
`OlmoForCausalLM`, `Olmo2ForCausalLM`, `Olmo3ForCausalLM`, `OlmoeForCausalLM`, `OPTForCausalLM`,
`PhiForCausalLM`, `Phi3ForCausalLM` (including default-RoPE Phi-4), `Qwen2ForCausalLM` (including Qwen2.5), `Qwen2MoeForCausalLM`,
`Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`, `SmolLM3ForCausalLM`,
`StableLmForCausalLM`, or `Starcoder2ForCausalLM`
checkpoint. Supply `config.json` and exactly one of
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

To supply your own KV history, use
`import_dense_with_history_checkpoint(directory, admission, options, None, DenseHistoryOptions::default())`.
Pass `Some(&resolvers)` as the fourth argument for registered dense architectures. The result contains
a raw graph, its original weight mappings and an effective context limit.
Bind one opaque owner per `past.i` in an `InvocationSession`. Pass the returned
`present.i` values to the next call, or reuse the same prefix for two branches.
The [two-layer example](tests/support/dense_history.rs) checks both branches
against full-prefix evaluation.

The last argument selects the ports. By default the graph returns all logits
and KV successors. Set `output_hidden_state: true` for the full hidden segment.
Use `logits_rows: LogitsRows::Shared("rows")` or `LogitsRows::PerLane("rows")`
to [select segment rows before projection](../../docs/state/STATEFUL_INFERENCE.md#select-logits-before-projection).

The optional INT64 [batch,total_tokens] key mask defaults to absent.
With `attention_mask_input: Some("attention_mask")`
the caller supplies one row per lane covering both past and new keys.
Zero hides a key. Every token still contributes to the next history.
Full and windowed layers reuse the same projected Boolean mask.

The graph derives causal visibility
from the history length independently of rotary position IDs. Each local
layer additionally bounds the keys it reads. Both kinds of layer preserve
the full history. Per-layer scale and softcap
travel with the read. Append-order ALiBi combines key padding with a per-head
bias broadcast across queries. The key index counts physical appends.
Leading padding shifts all visible terms by a constant per head. Internal
holes retain their distance, so this profile does not model a cumulative
count of visible tokens. The [MPT](tests/support/mpt_native.rs),
[Falcon](tests/support/falcon_native.rs) and [BLOOM](tests/support/bloom_native.rs)
tests compare branched native execution with independent scalar evaluation.
Use `import_checkpoint` for other score policies or
component-specific decoders.

OpenAI GPT (`OpenAIGPTLMHeadModel`) uses learned absolute positions,
input-major Conv1D projections, and a LayerNorm after each residual branch,
without a final LayerNorm. Both the original bare namespace and
`transformer.`-prefixed checkpoints are supported. The original `afn="gelu"`
uses tanh-approximated GELU. This profile exposes token IDs and positions,
not optional token-type embeddings.

Standalone `BertGenerationDecoder` supports cached causal generation with the
original embedding normalization after adding learned position embeddings.
Tied and untied vocabulary heads keep their original tensors. Checkpoints
requiring cross-attention or a paired encoder are not supported.

Flat `Qwen3_5ForCausalLM` text checkpoints with `model_type: "qwen3_5"` or
`"qwen3_5_text"` support unpadded batch-one causal generation with explicitly
declared Float32 weights. Attention K/V, convolution history, and the gated
delta matrix are explicit feedback through Mobius state operations. The
original log-decay weights are interpreted in the graph. Multimodal, MTP,
and non-default rotary variants are not supported.

GPT-2 uses learned absolute positions, fused Q/K/V, affine LayerNorm, and
the original biased Conv1D projections. Its native `[input, output]` weights
remain mapped in their original order and use `Gemm` without transposing the
weight. Both bare and `transformer.` tensor namespaces are supported. Standard
causal masking replaces legacy serialized mask buffers. Cross-attention,
layer-index scaling, and reordered upcast attention are not admitted.

BLOOM preserves the original head-grouped biased Q/K/V rows, embedding
LayerNorm, and append-order ALiBi for unpadded input. Both bare and
`transformer.` tensor namespaces are supported. Supply `ImportOptions.context_limit`
as BLOOM has no position table or config-declared positional bound. The
post-layernorm residual and exact tensor-parallel slicing variants are not admitted.

Apertus keeps its per-head Q/K RMSNorm, optional Llama-3 wavelength scaling,
and xIELU activation. The original SafeTensors `alpha_p`, `alpha_n`, `beta`,
and `eps` storage stays mapped; the graph reads them without replacing them
with constructor defaults.

GPTBigCode (SantaCoder and original StarCoder) uses learned positions and
output-major fused QKV. Multi-query checkpoints store Q, K, and V
contiguously, while multi-head checkpoints group Q/K/V by head. Both retain
the original biased projections and run attention in Float32.

GPT-Neo also uses learned positions and affine LayerNorm. It preserves
separate bias-free Q/K/V projections and scale-1 attention. Local layers
use `window_size` keys including the current token; global layers can attend
to the full prefix. The portable graph returns append-only K/V for both.
`attention_types` must expand to `num_layers`, and any saved
`attention_layers` must match that expansion.

GPT-J rotates adjacent feature pairs in the declared head prefix, leaving
the remaining features unchanged. It shares one pre-normalized token state
between parallel attention and MLP branches. The logits bias is independent
of whether `lm_head.weight` is tied to the input embedding.

GPT-NeoX preserves the original head-grouped fused Q/K/V rows and bias.
The graph reshapes and splits projected activations, not weights. It supports
sequential or dual-norm parallel residuals and default partial split-half
RoPE, with matching legacy or nested rotary declarations. Legacy per-layer
frequency and mask buffers are not needed by the graph.

Phi-3 and Phi-4 checkpoints with default RoPE retain the original contiguous
Q/K/V and gate/up projections. The graph splits activations rather than copying
weights and supports full or uniform sliding attention with append-only K/V.
LongRoPE checkpoints are not yet supported; custom-code discovery is not admitted.

GLM and GLM4 text checkpoints use adjacent-pair RoPE over the declared prefix
(half the head by default), Q/K/V-only attention biases, and fused SwiGLU
gate/up weights. GLM4 also applies RMSNorm after each attention and MLP
projection, before the corresponding residual addition.

Falcon's data-only profiles preserve the original fused QKV rows:
legacy multi-query weights are contiguous, while legacy multi-head and modern
grouped-query weights are grouped by head. The graph uses the declared
sequential, shared-norm parallel, or dual-norm parallel layout. With
`alibi: true`, unpadded graphs derive the bias from chronological K/V append
order instead of applying RoPE or using `position_ids` as bias coordinates.
Custom-code discovery (`auto_map`) is not admitted.

MPT's native Transformers profile uses bias-free projections, contiguous QKV,
exact GELU, and append-order ALiBi with the original head slope order. It
honors `clip_qkv` and `softmax_scale`; prefix-LM, Q/K normalization,
sequence-ID masking, and custom-code variants are not admitted.

OPT keeps the complete learned position table,
including its two reserved leading rows. Pass unpadded logical `position_ids`;
the graph indexes the original table at `position_ids + 2`. It supports affine
pre-norm and post-residual norm layouts. When embedding and hidden widths
differ (as in OPT-350M), the graph binds the original input/output projections
and returns the projected `last_hidden_state` used by the language head.

Most remaining decoder profiles use causal attention (including GQA) and split-half RoPE,
with a SiLU-gated MLP except where noted. Llama and Mistral
attention are bias-free. Qwen2 retains its Q/K/V biases; Qwen3 requires an explicit `head_dim`,
retains the declared attention biases, and normalizes Q and K per head before RoPE.
Mistral requires an explicit `sliding_window`: a positive width for all layers
or `null` for full attention. Qwen can mix full and sliding attention with
`use_sliding_window: true`, a positive `sliding_window`, and an explicit
`layer_types` schedule. An unannotated legacy Qwen window schedule is rejected.
Qwen2 MoE (including Qwen1.5-MoE) accepts original per-expert matrices and
grouped banks without repacking. It adds a sigmoid-gated shared SwiGLU
branch independently of the selected experts and their optional normalization.
Granite retains declared attention and MLP biases. Its embedding and residual
multipliers, attention score scale, and inverse logits divisor are represented
in the shared graph.
Granite MoE keeps the same gains, accepts published `input_linear`/`output_linear`
expert banks and newer grouped banks, and applies softmax only after selecting
the top router logits.
Granite MoE Shared also binds the fused `shared_mlp.input_linear` and output
projection when `shared_intermediate_size` is positive. The shared SwiGLU
branch is added to the routed output before residual scaling.
Mixtral and Qwen3 MoE support the current Transformers grouped expert layout: `mlp.gate.weight`,
`mlp.experts.gate_up_proj`, and `mlp.experts.down_proj` in each layer. It keeps
these byte ranges intact and exports top-k routing with standard ONNX. The
original published per-expert layouts are also supported: Mixtral
`block_sparse_moe.experts.*.w1/w2/w3` and Qwen3 MoE
`mlp.experts.*.gate_proj/up_proj/down_proj`. Split experts keep their original
source windows and are not repacked into continuous banks. Auxiliary
router-logit outputs are not admitted.
Qwen3 MoE can mix routed and dense layers and honor `norm_topk_prob`; its
attention window is global, as in the pinned Transformers profile.
OLMoE uses the same grouped expert banks and its declared `norm_topk_prob`.
It normalizes the full Q/K projections before optional Q/K/V clipping and
RoPE. Published split-expert OLMoE checkpoints also keep each original
matrix mapped separately. The graph gathers routed activations and takes
empty weight views for inactive experts before casting, rather than
reconstructing grouped weight banks.
OLMo 2 normalizes each whole Q/K projection before splitting heads, and applies
RMSNorm to both branch outputs before adding their residuals.
OLMo 3 retains those norms and mixes sliding and full attention. Its full
attention can use YaRN with Transformers' truncated correction bounds and cos/sin
multiplier, independently of the local RoPE regime.
Original OLMo uses weightless centered LayerNorm instead and applies optional
Q/K/V clipping before RoPE.
StableLM retains affine LayerNorm, optional Q/K/V biases, partial RoPE, and
the declared sequential or shared-normalization parallel residual. Its
optional individual per-head Q/K LayerNorm weights are not admitted yet.
Llama `llama3` RoPE (as used in Llama 3.1/3.2) is accepted in either
`rope_scaling` or `rope_parameters`. The exporter derives the three frequency
bands from the source configuration, independently of any runtime context cap.
EXAONE 4 also accepts `llama3` RoPE and keeps its per-head Q/K and branch-output
RMSNorms. For hybrid attention, declare `sliding_window` and explicit
`layer_types`; the local layers rotate, and the global layers do not. With
`sliding_window: null`, all layers use full attention with RoPE.
SmolLM3 uses `no_rope_layers` (`0` skips RoPE, `1` enables it) or
`no_rope_layer_interval`. If no explicit `layer_types` are supplied, an
enabled sliding window applies only to its NoPE layers.
StarCoder2 uses affine LayerNorm and original `mlp.c_fc` / `mlp.c_proj` weights
with tanh-approximated GELU. Its `use_bias` applies to both attention and MLP
projections, and `sliding_window` controls a uniform local-attention window.
Phi uses partial RoPE, affine LayerNorm, shared-normalization parallel residuals,
and a plain `gelu_new` feed-forward layer. Its logits bias remains independent
when the head shares embedding weights. Optional Q/K LayerNorm is not admitted.
Dense Nemotron uses partial split-half RoPE and an ungated ReLU-squared MLP.
The graph adds one to the original LayerNorm scale in storage precision
before Float32 normalization, without rewriting the checkpoint.
Dense Arcee AFM uses RMSNorm and ReLU-squared with default or YaRN RoPE.
YaRN accepts matching legacy `type` and `rope_type` fields and keeps
the original configured attention multiplier.
Cohere Command R uses adjacent-pair RoPE, scale-only centered LayerNorm shared
by parallel attention and MLP, and a direct `logit_scale` (default `0.0625`).
`use_qk_norm: true` retains the original `[heads, head_width]` Q/K scales,
with separate query and KV head counts.
Cohere2 shares the centered normalization and logits multiplier, but applies
RoPE only to sliding-attention layers. Full-attention layers do not rotate.
It accepts explicit `layer_types` or the legacy `sliding_window_pattern`
(every fourth layer is global by default).
Gemma uses a tanh-approximated gated GELU (including the original legacy `gelu`
config spelling). The graph adds one to its stored RMS scales and rounds the
embedding multiplier to the original embedding dtype before Float32 compute.
Gemma 2 reuses these rules and additionally keeps its pre- and post-branch
normalization, alternating local attention, query scale, and independent
attention and logits caps. Null caps remain disabled.
VaultGemma keeps alternating local attention and independent caps, but uses
offset RMSNorm only before each sublayer, including the original
`pre_feedforward_layernorm`.
Text-only Gemma 3 additionally applies offset RMSNorm to each Q/K head and
supports independent default or linear RoPE for full and sliding layers.
Multimodal Gemma 3 checkpoints are not admitted by this text profile.
Seed-OSS supports the original gated SiLU causal checkpoint with an explicit
`head_dim`. Its Q/K/V biases and attention output bias are independent, and
the projected query width may differ from the residual width.
Outside the Conv1D profiles, projections retain Transformers' `[output, input]` rows even
for square matrices. The model uses the same Mobius dense decoder as GGUF,
but each importer keeps the checkpoint's own rotary basis. The graph has
`input_ids`, `position_ids`, and append-only K/V ports, and returns `logits`,
`last_hidden_state`, and the next K/V. Do not exchange raw caches across
graphs unless their cache contracts and rotary bases match.

Original storage must be homogeneous Float16, BFloat16, or Float32.
Float32 storage requires explicit `dtype` or `torch_dtype` in `config.json`:
this preserves an original Float32 checkpoint, not a conversion to wider
storage. Mobius emits explicit casts and computes in Float32, so this is not a
bitwise match for a Transformers execution using reduced-precision arithmetic.
Declared dtype must match the files. A tied head uses the embedding initializer;
an explicit `lm_head.weight` is only accepted if its stored bytes are identical.
Untied checkpoints require the head as an independent key.

Unsupported config or tensor fields fail closed. This frontend does not fetch
from the Hub, run custom model code, load tokenizers, or support other RoPE
scaling profiles, quantization, adapters, multimodal variants, or unlisted
architectures.

## Adding a model family

For a decoder that fits the existing dense policies, declare the built-in key
and its source policies in `src/registry.rs`. Keep
shared shape and dtype admission in `src/config.rs`; attention windows,
normalization and gains, rotary parameters, and expert routing each have a
separate module under `src/config/`. Reuse the existing policies where the
checkpoint semantics match.

Otherwise, put the preparation functions and one `FamilyRegistration` in the
family's own module. Add that descriptor to `src/family_registry.rs`; a family
with multiple tasks still has one key. This keeps independent implementations
out of the shared registry. Both registry paths reserve their keys from custom
registration. Keep tensor roles in the importer and graph lowering in Mobius.
For stateful graphs, use Mobius's typed state operations and declare explicit
input/output feedback. Keep the default export portable opset 29; experimental
state encoding is opt-in and must be proved for the specific transition.

## Image classification and features

`CLIPForImageClassification` supports fixed square RGB inputs with explicitly
declared Float32 weights. Its classifier averages final patch tokens, excluding
the class token.

`import_clip_vision_checkpoint` accepts original Float32 `CLIPVisionModel`,
`CLIPVisionModelWithProjection`, standalone `ChineseCLIPVisionModel`, or the
vision tower of a paired `CLIPModel`. The ChineseCLIP route returns unprojected
features and does not import the paired retrieval model.
Supply normalized square RGB pixels at the original size. The graph returns
all final token rows without post-normalization, and either a normalized CLS
pooler row or its raw `image_embeds` projection. These are not L2-normalized
retrieval embeddings.

`import_clip_checkpoint` imports paired Float32 `CLIPModel` checkpoints for
image-text retrieval. Supply normalized Float32 `pixel_values` with shape
`[images, 3, size, size]` and Int64 `input_ids` and binary `attention_mask`
with shape `[batch, sequence]`. The text and image counts are independent.
The graph returns `logits_per_image` (`[images, batch]`), `logits_per_text`
(`[batch, images]`), `text_embeds`, and `image_embeds`. It L2-normalizes the
projected rows and scales their dot products with the exponential of the
original learned `logit_scale` scalar. It does not compute training loss.

`import_siglip_vision_checkpoint` extracts the vision tower from an original
Float32 `SiglipVisionModel` or paired `SiglipModel`. Supply normalized Float32
`pixel_values` with shape `[images, 3, size, size]` at the checkpoint size.
The graph returns post-normalization patch rows as `last_hidden_state` and,
when `vision_use_head` is enabled, `pooler_output` from learned probe
attention and its residual MLP. It does not normalize the pooled embedding
for retrieval or compute image-text scores.

`import_siglip_checkpoint` imports paired Float32 `SiglipModel` and
`Siglip2Model` checkpoints for retrieval. Supply the same text and image
inputs as the individual towers, with independent batch sizes.
`vision_input` distinguishes fixed-grid pixels (`SiglipVisionInput::FixedGrid`)
from NaFlex packed patches with a mask and grids (`SiglipVisionInput::PackedPatches`).
The graph returns
`logits_per_image`, `logits_per_text`, `text_embeds`, and `image_embeds` in that
order. It L2-normalizes the tower outputs and applies the original learned
`exp(logit_scale)` and `logit_bias` to cosine scores. It requires the vision
probe head and returns logits, not sigmoid probabilities or training loss.

`import_siglip2_vision_checkpoint` extracts the Float32 NaFlex tower from
`Siglip2VisionModel` and paired `Siglip2Model`. Supply the processor's
flattened normalized RGB `pixel_values` (`[images, patches, 3 * patch_size²]`),
Int64 `pixel_attention_mask` (`[images, patches]`), and Int64 `spatial_shapes`
(`[images, 2]`, height then width). Grid dimensions must be positive, fit
the padded sequence, and have at least one visible key per image. Different
images may use different grids in one batch. The graph resamples the original
position table with antialiasing and returns post-LayerNorm patch features
and optionally the masked probe pooler output. Use `import_siglip_checkpoint`
for joint scoring rather than raw tower features.

`import_siglip2_image_classification_checkpoint` uses the same packed inputs
for `Siglip2ForImageClassification`. It averages only visible final patch
rows and returns raw `logits` from the original affine head. With zero labels,
the original identity head returns the pooled features as `logits`. The learned
probe is not part of this graph.

Image classification also supports the documented Float32 profiles for BEiT,
Data2Vec Vision, EfficientNet, MobileViT, PVT v2, RegNet, SegFormer, SigLIP, and Swin. These retain each
model's original attention, convolution, and pooling behavior. Supply the
checkpoint's expected RGB geometry: profiles that need a fixed grid reject
unsupported resolutions rather than resizing or changing attention.

SwiftFormer accepts variable-height and variable-width batch-one Float32
images. `import_image_feature_checkpoint` returns the unpooled NCHW trunk;
`import_image_classification_checkpoint` averages logits from the original
classification and distillation heads.

`PvtV2ForImageClassification` supports original Float32 checkpoints with
an affine classification head, optional QKV bias, and the configured LayerNorm
epsilon. `linear_attention=true` uses the source's 7x7 adaptive averaging
windows, pointwise reduction, and additional GELU and ReLU activations.
Use Float32 `[1, channels, height, width]` `pixel_values`; each stage's patch
grid must fit its spatial-reduction kernel when using strided reduction.

`import_image_feature_checkpoint` accepts `PvtV2Model`, `SegformerModel`,
and their classifier checkpoints and returns unpooled final `hidden_states`.
PVT v2 and the default SegFormer profile return `[1, channels, height, width]`.
SegFormer with `reshape_last_stage=false` returns `[1, patches, hidden]`
with a symbolic patch count. This route does not bind the classifier or
return intermediate backbone stages.

`import_segformer_segmentation_checkpoint` imports Float32
`SegformerForSemanticSegmentation` checkpoints with spatial encoder outputs
(`reshape_last_stage=true`, the default). The original decode head projects
each stage, resizes to the first stage's grid with half-pixel bilinear
coordinates, and fuses the maps in reverse stage order. It returns unresized
`logits` `[1, labels, first_stage_height, first_stage_width]`; final resizing
and class selection belong to the caller.

`Data2VecVisionForImageClassification` uses its original `data2vec_vision`
SafeTensors namespace and Float32 `pixel_values` `[1, 3, size, size]`. It preserves
per-layer and shared relative position bias, layer scales, and class-token
or patch-mean pooling.

`import_image_feature_checkpoint` accepts `BeitModel`, `Data2VecVisionModel`,
and their classifier backbones at the same fixed grid. It returns unmasked
`hidden_states` `[1, 1 + patches, hidden]`, including the CLS row. For
mean-pooling checkpoints, these are the raw final block rows; otherwise
the graph applies the source's final LayerNorm to each token. Unused pooler,
classifier, and mask parameters are not retained, and segmentation is not
part of this route.

`import_beit_masked_image_checkpoint` imports `BeitForMaskedImageModeling`
with its learned mask token and original visual vocabulary head. Pass
Float32 `[1, 3, size, size]` `pixel_values` and Bool `[1, patches]`
`bool_masked_pos` in raster order (all false leaves patch embeddings
unchanged). The graph returns Float32 `logits` `[1, patches, vocabulary_size]`
for all patches, excluding CLS. It does not compute training loss or run
an image tokenizer.

The LeViT and DINOv3 ViT feature profiles return final token rows. DINOv3
preserves register tokens and applies rotary positions to patch tokens only.

DINOv3 ConvNeXt imports original Float32 weights and accepts batch-one
NCHW images with symbolic spatial dimensions. `import_image_feature_checkpoint`
returns normalized `hidden_states` with the pooled row followed by the
spatial tokens, plus `pooler_output`. The explicit
`import_dinov3_convnext_backbone_checkpoint` route exports the configured
NCHW feature levels; `feature_map_stem` is the input image when selected.

`import_image_classification_checkpoint` imports `ViTForImageClassification`
and `ViTMSNForImageClassification`.
Supply Float32 `pixel_values` in `[1, 3, height, width]` order, already resized
and normalized using the checkpoint's image processor. The first profile uses
the original square image and patch sizes without position interpolation. The
opset-29 graph preserves the patch convolution, class token and position table,
and returns raw `[1, num_labels]` logits from the final class token. Float32
checkpoints require an explicit `dtype` or `torch_dtype` declaration.
`import_image_feature_checkpoint` returns the full `[1, 1 + patches, hidden]`
sequence for `ViTModel` and `ViTMSNModel` or their classifier backbones,
without retaining unused pooler or mask parameters.

The same fixed-image path supports `Dinov2ForImageClassification` with the
original LayerScale tensors and a classifier over CLS concatenated with
mean-pooled patches. `import_image_feature_checkpoint` returns the full
`[1, 1 + patches, hidden]` sequence for `Dinov2Model` or its classifier
backbone. Resize pixels to the model's declared image size for this profile:
position interpolation, mask tokens and SwiGLU FFNs are not used.
`Dinov2WithRegistersModel` and `Dinov2WithRegistersForImageClassification`
add the original register rows after CLS without adding position embeddings
to them. Feature output includes those rows; classification excludes them
from the patch mean.

`ResNetForImageClassification` accepts symbolic image height and width.
It preserves the original convolutions and inference BatchNorm statistics
for basic and bottleneck stages, then globally averages the final feature
map before returning raw classifier logits.

`MobileNetV1Model` and `MobileNetV1ForImageClassification` use original
Float32 weights and accept variable-size, batch-one NCHW pixels. The feature
import returns the final `hidden_states` map and `pooler_output`; the
classification import returns raw `logits`, or the pooled rows when the source
classifier is an identity (`num_labels=0`). Both preserve the configured
TensorFlow `SAME_UPPER` or symmetric convolution padding.

`MobileNetV2ForImageClassification` uses the checkpoint's inverted residual
blocks with ReLU6 and inference BatchNorm. Its TensorFlow padding mode uses
standard ONNX `SAME_UPPER` for symbolic image sizes. `MobileNetV2Model` and
classifier backbones can also return the unpooled NCHW feature map. The
initial profile supports `output_stride=32` with no dilated stage overrides.

`DeiTModel`, `DeiTForImageClassification`, and
`DeiTForImageClassificationWithTeacher` use the checkpoint's fixed square
RGB patch grid. Feature extraction includes both positioned prefix tokens
before the raster patches. The regular classifier reads CLS; the teacher
variant averages raw logits from the original CLS and distillation heads.
Float32 checkpoints without a precision field must explicitly declare
`dtype: "float32"` (or `torch_dtype: "float32"`) in their local config.

`IJepaModel` and `IJepaForImageClassification` use a fixed square RGB patch
grid without a class token. Features contain only final normalized raster
patches. The classifier averages those token rows before applying the
original affine head.

`PoolFormerModel` and `PoolFormerForImageClassification` support symbolic
image height and width. Patch convolutions, single-group normalization, and
optional LayerScale retain their original weights. Pooling excludes padding
from the token-mixing average. Feature extraction returns the unnormalized
NCHW backbone map; the classifier alone applies final GroupNorm and spatial
mean before the affine head. Input sizes must remain valid at each patch stage.

`ConvNextForImageClassification` and `ConvNextV2ForImageClassification`
also admit symbolic image height and width. They retain the original
depthwise and pointwise weights, with LayerScale for V1 or Global Response
Normalization for V2. Inputs must be large enough for every downsampling
stage.

The feature importer returns the unpooled `[1, channels, height, width]`
map for `ResNetModel`, `ConvNextModel`, and `ConvNextV2Model` or their
classifier backbones. Its `ImageFeatureLayout` distinguishes spatial
feature maps from Transformer token sequences. The convolutional profiles
do not retain classification or pooler parameters for feature extraction.

## Feature extraction

`import_encoder_checkpoint` exports the encoder trunk from local `AlbertModel`,
`AlbertForMaskedLM`, `BertModel`,
`BertForMaskedLM`, `DistilBertModel`, `DistilBertForMaskedLM`, `RobertaModel`,
`RobertaForMaskedLM`, `XLMRobertaModel`, `XLMRobertaForMaskedLM`, `CamembertModel`, `CamembertForMaskedLM`,
`XLMRobertaXLModel`, `XLMRobertaXLForMaskedLM`,
`RobertaPreLayerNormModel`, `RobertaPreLayerNormForMaskedLM`,
`ModernBertModel`, `ModernBertForMaskedLM`, `MPNetModel`, and `MPNetForMaskedLM` checkpoints,
without their pooler or language model head. Their opset-29 graphs take
batch-one Int64 `input_ids` and `attention_mask` (nonzero marks a visible key).
ALBERT, BERT, MegatronBERT, RemBERT, ELECTRA, RoFormer, Data2VecText, and RoBERTa-family
graphs additionally take `token_type_ids`;
DistilBERT, ModernBERT, and MPNet have no segment input. RoBERTa, XLM-R,
CamemBERT, MPNet, and Data2VecText count non-padding tokens from `pad_token_id + 1` independently
of the mask.
These profiles return Float32 `hidden_states`. As with the decoder importer, an
original Float32 checkpoint requires an explicit `dtype` or `torch_dtype`
declaration.

DPR question and context checkpoints (`DPRQuestionEncoder` and
`DPRContextEncoder`) use the same encoder entry point with `input_ids`,
`attention_mask`, and `token_type_ids`. They return `pooler_output`
`[1, projection_dim or hidden_size]`: the first token's final state, with
the original `encode_proj` when present. `DPRReader` is not supported.

FNet supports features, masked-language logits, and sequence, token and
span prediction. It takes `input_ids` and `token_type_ids` without an
attention mask: all positions, including padding, participate in the
two-axis Fourier transform. The graph uses standard `DFT`, then selects
the real part before the original residual normalization.

DeBERTa-v2/v3 supports features, masked-language
logits and sequence, token and span classification. It retains the original
relative embeddings and uses standard ONNX operations for content-to-position
and position-to-content attention, including signed logarithmic buckets.
Its attention mask covers both queries and keys. The optional grouped
convolution mixes the original masked embeddings into the first layer's
output. Projected embeddings apply the original bias-free projection before
normalization; a token-type input is present only when the checkpoint has the
corresponding table.

Original DeBERTa supports the corresponding feature and task profiles with
head-interleaved Q/K/V rows, separate Q and V biases, and query-side attention
scaling. The original Q/K/V matrix remains mapped without repacking.
Talking-head projections are not supported.

`BertGenerationEncoder` SafeTensors are supported for bidirectional features.
The encoder uses sequence-order learned positions and has no token-type input.

SqueezeBERT and ConvBERT support Float32 feature extraction with their
original grouped and content-dependent projections, respectively. The
Float32 Longformer feature profile uses the original local attention windows
and a binary mask; it does not select global-attention tokens.

XLM-RoBERTa-XL and RoBERTa-PreLayerNorm normalize before attention and
feed-forward branches and after the last encoder layer. RoBERTa-PreLayerNorm
also preserves its original embedding LayerNorm.

MegatronBERT and Data2VecText support feature extraction, masked-language logits,
and sequence and token classification. MegatronBERT has no embedding
normalization: it normalizes before both residual branches and after the
last layer. Data2VecText uses the RoBERTa-style post-residual layout and
the original `data2vec_text.` parameter namespace.

RoFormer supports bidirectional feature extraction, masked-language logits,
and sequence and token classification. It uses the original
`encoder.embed_positions.weight` sine/cosine table with adjacent-pair rotary
attention. The checkpoint's `rotary_value` setting controls value rotation;
the attention mask controls key visibility without renumbering positions.

ALBERT sums and normalizes its original narrow word, position and segment
embeddings before the learned hidden-width projection. Its encoder reuses
each original layer group's parameters across the declared logical depths.
Masking and segment IDs retain the same contract as BERT.

RemBERT supports `RemBertModel`, `RemBertForMaskedLM` and sequence and token
classification. It projects normalized input embeddings into the encoder
width and keeps the separate masked-language output embedding width. The
vocabulary matrix is untied and retains its original storage.

ELECTRA supports `ElectraModel`, `ElectraForMaskedLM`, `ElectraForPreTraining`,
and its sequence and token classifiers. Its encoder normalizes the original
embedding-width rows before projecting them to hidden width when those widths
differ. The masked generator projects back to embedding width and uses exact
GELU before its head LayerNorm. The sequence classifier also uses exact GELU.
`import_replaced_token_detection_checkpoint` imports `ElectraForPreTraining`
as raw `[1, sequence]` `logits`, one score per token, without sigmoid. Feature
extraction omits these task heads.

GTE, Jina Embeddings V3, and NomicBERT import token features, masked-language
logits, and sequence or token classification from original Float32 checkpoints.
Jina Embeddings V3 also supports extractive question answering. These use the
shared post-norm encoder with default or linear RoPE and accept original
separate or fused projection layouts without rewriting checkpoint weights. They do not apply
embedding-task adapters or sentence-level pooling in the feature route.

ModernBERT preserves fused Q/K/V and GeGLU weights, with separate rotary bases
for its global and bidirectional local layers. The local mask includes both
boundaries at distance `local_attention / 2` and combines with the padding
mask. Both the legacy periodic schedule and resolved `layer_types` are supported.
Its sequence and token classifiers and span predictor keep the original
dense–activation–LayerNorm transform and classifier weights. Sequence
classification chooses the first row or the attention-mask-weighted mean
before applying that transform, according to `classifier_pooling`.

MPNet uses padding-aware absolute embedding indices and a separate shared
relative attention bias over physical token positions. Both bare and
`mpnet.` checkpoint namespaces are supported.

`import_masked_lm_checkpoint` selects the logits task for the supported
`ForMaskedLM` architectures. It takes the same encoder inputs and returns
per-token Float32 `logits`; the caller supplies mask tokens in `input_ids`.
The original transform, LayerNorm and decoder bias are retained. For tied
heads, an explicitly stored decoder weight or duplicate bias must match the
original tensor it aliases.

Original BERT checkpoints may store LayerNorm as `gamma` and `beta` and
include pooler and sentence weights even when declared as `BertForMaskedLM`.
The importer preserves the original affine pair and omits the unused head
for masked-language logits or features.

`import_bert_pretraining_checkpoint` supports `BertForPreTraining`,
`MegatronBertForPreTraining`, and `FNetForPreTraining`. It returns
`prediction_logits` followed by `seq_relationship_logits`.
`import_next_sentence_prediction_checkpoint`
returns only the raw `[1, 2]` sentence logits from a pretraining checkpoint
or the corresponding `ForNextSentencePrediction` class.
`import_albert_pretraining_checkpoint` supports `AlbertForPreTraining` and
returns `prediction_logits` followed by the raw `[1, 2]` `sop_logits`.

`import_sequence_classification_checkpoint` selects raw `[1, num_labels]`
`logits` for the supported `ForSequenceClassification` architectures. It
keeps the original first-token pooling transform, activation and classifier
projection, and validates the checkpoint's label count and index mappings.
ALBERT uses its original pooler followed by tanh.

`import_token_classification_checkpoint` selects `ForTokenClassification`
checkpoints for ALBERT, BERT, MegatronBERT, DistilBERT, ELECTRA, RemBERT, MPNet,
RoBERTa (including PreLayerNorm), XLM-R, XLM-R XL, CamemBERT, and Data2VecText.
It applies the original classifier
directly to each encoder row and returns raw Float32 `[1, sequence, num_labels]`
`logits` in checkpoint label order. The attention mask controls key visibility;
it does not zero the logits at masked token positions. Feature extraction
can also load these checkpoints without retaining their classifier.

`import_question_answering_checkpoint` selects extractive
`ForQuestionAnswering` checkpoints for BERT, MegatronBERT, RemBERT, ALBERT,
DistilBERT, ELECTRA, RoFormer, MPNet, ModernBERT, and the supported RoBERTa and Data2VecText
profiles. It returns separate Float32 `[1, sequence]` `start_logits` and
`end_logits` in that order. The original two-row prediction matrix remains
intact. Tokenization and selecting spans from the logits are caller-owned.

## Specialized feature components

`import_sam3_vit_patch_stem_checkpoint` imports the bias-free patch projection
and learned position grid from a standalone Float32 SAM3 ViT checkpoint.
Feed prepared NCHW `pixel_values` at the configured image shape. Positions
repeat along each patch-grid axis, without interpolation or a class token.
This component returns `patch_embeddings`, not attention features or masks.

`import_sam3_vit_checkpoint` runs the standalone Float32 vision tower at
its configured square resolution. It returns raster `last_hidden_state`
after the local-window and global axial rotary attention blocks. The
feature pyramid and mask heads are not included.

`import_sam3_vision_checkpoint` composes that tower with the feature pyramid
from `Sam3VisionModel`, `Sam3Model`, or `Sam3TrackerModel`. For tracker
checkpoints, it reads the matching backbone and tracker neck from either
the canonical layout or the original wrapped layout, without renaming the
stored tensors. It returns
`last_hidden_state`, `fpn_hidden_states.{i}`, and `fpn_position_encoding.{i}`
in the configured scale order. It does not run prompt or mask heads or
advance tracking memory.

`import_sam3_tracker_prompts_checkpoint` imports point-only, box-only, or
combined prompts from `Sam3TrackerModel` without an input mask. Use pixel
coordinates: `input_points` is `[batch, sets, points, 2]`, `input_labels`
is `[batch, sets, points]` (0/1, -1 for no point, -10 for padding), and
`input_boxes` is `[batch, sets, 4]` in corner order. Outputs are sparse
prompt tokens and a dense no-mask embedding. This does not decode masks
or update tracker memory.

`import_sam3_tracker_mask_prompt_checkpoint` consumes a Float32
`input_masks` tensor shaped `[batch, 1, mask_side, mask_side]`. It returns
`dense_embeddings` at the tracker image grid and `image_positions`
from the checkpoint's separate image-wide Fourier table. The latter
has a singleton batch dimension for broadcasting.

`import_sam3_tracker_two_way_checkpoint` updates prepared point tokens and
raster image embeddings with the tracker decoder's two-way transformer.
Use `import_sam3_tracker_guided_two_way_checkpoint` with `TwoWayGuidance`
to add either or both Float32 inputs: rank-four `attention_similarity`
(additive bias for per-layer token-to-image attention) and rank-three
`target_embedding` (added to the tokens at each layer).
`import_sam3_tracker_guided_masks_checkpoint` accepts the same guidance when
decoding selected masks from prepared embeddings. Flatten image and prompt
set axes in image-major order, include the learned output tokens before the
sparse prompt rows on any non-singleton guidance token axis, and order
similarity keys by raster position.
Use Float32 `[prompt_batch, rows, width]` inputs `point_embeddings`,
`image_embeddings`, and `image_positions`; repeat image rows and positions
per prompt set. Include the learned output tokens and dense prompt addition
before calling. The two embedding outputs precede mask readouts, selection,
and temporal memory updates. Target-guided attention is not included.

`import_sam3_tracker_mask_decoder_checkpoint` combines the two-way
transformer with mask upsampling and readouts. Feed NCHW `image_embeddings`
and `dense_prompt_embeddings`, singleton-batch NCHW `image_positions`,
and `sparse_prompt_embeddings` as `[batch, sets, tokens, width]`.
Supply NCHW `high_res_features.0` and `.1` at 4x and 2x the image grid,
before skip projection. It returns all `pred_masks`, `iou_scores`,
`mask_tokens`, and `object_score_logits` before mask selection or tracking.
`import_sam3_tracker_selected_masks_checkpoint` accepts the same tensors.
Multimask mode returns the alternative candidates. Single-mask mode uses
the checkpoint's stability threshold when enabled, substituting the
highest-IoU alternative for an unstable mask while retaining the primary
mask token, as in Transformers.

`import_sam3_tracker_image_features_checkpoint` encodes normalized NCHW
`pixel_values` once per image. It returns exactly the three Float32 maps
accepted by the sparse and mask-feedback graphs. Pass them by name.

| Output | Spatial scale relative to prompt grid | Contents |
| --- | --- | --- |
| `image_embeddings` | 1× | Coarse features with the learned first-frame no-memory embedding already added |
| `high_res_features.0` | 4× | Fine features before skip projection |
| `high_res_features.1` | 2× | Middle features before skip projection |

Keep the maps together while editing a single oriented image. Map points
and box corners to `prompt_image_side`, which can differ from the pixel
input side. To refine a mask, pass one selected set and candidate of raw
`pred_masks` logits per image as `input_masks` with shape `[batch, 1, H, W]`.
Threshold only the displayed result. Release the maps and prior logits
together on reset, source or preprocessing change, or memory pressure.
Re-encode before accepting edits after eviction. These maps represent
independent images and contain no temporal tracking history.

`import_sam3_tracker_sparse_mask_checkpoint` composes those selected outputs
with point and/or box embedding, the no-mask embedding, and the learned
image positions. Supply sparse prompts and the three prepared image feature
maps. For first-frame features, include the no-memory addition in the
coarsest `image_embeddings` map. Pixel encoding and temporal updates are
not part of this graph.

`import_sam3_tracker_image_masks_checkpoint` instead takes normalized NCHW
`pixel_values` and sparse points and/or boxes, and runs the tracker vision
tower, adds its learned first-frame no-memory embedding, and returns the
same selected mask outputs. The checkpoint must have three matching 4x,
2x, and 1x feature maps relative to the prompt grid. Use the returned
`prompt_image_side` for prompt coordinates; it can differ from the
pixel input side. Mask feedback and temporal state are not included.

`import_sam3_tracker_mask_feedback_checkpoint` uses the three prepared
image feature maps and a Float32 `input_masks` tensor `[batch, 1, height, width]`.
It accepts mask-only input or additional sparse prompts, resizes masks
to the configured prompt resolution with antialiased bilinear sampling,
and returns selected masks and scores. Feedback is explicit: callers
pass the mask to use on each invocation.
`import_sam3_tracker_image_mask_feedback_checkpoint` accepts the same mask
and optional sparse prompts, but computes first-frame image maps from
normalized NCHW `pixel_values` and applies the checkpoint's no-memory
embedding. It does not propagate video state.

`import_sam3_tracker_memory_mask_checkpoint` imports the Tracker Video mask
downsampler. Feed already prepared Float32 `memory_masks` shaped
`[batch, 1, height, width]`; the graph returns spatial `mask_features` after
the learned strided stages and channel projection. It does not resize,
normalize logits into mask values, or update the temporal memory bank.
`import_sam3_tracker_memory_encoder_checkpoint` also takes Float32
`vision_features` on the configured coarsest grid. It fuses the projected
image and mask features with the learned depthwise residual blocks and
returns NCHW `memory_features` and `memory_positions`. Occlusion handling,
memory storage conversion, and temporal updates are outside this stage.
`import_sam3_tracker_memory_entry_checkpoint` instead consumes raw Float32
`mask_logits`, raster-major `vision_features`, and `object_score_logits`
when occlusion is enabled. It resizes and conditions the mask, then
returns BFloat16 memory features and Float32 positions in
`[pixels, batch, channels]` order. It does not store or select frames.
`import_sam3_tracker_memory_attention_checkpoint` consumes caller-selected
frame memories, including their temporal position offsets, and optional
object-pointer rows. It repeats the current raster's axial rotary grid
for every memory frame and leaves pointer keys unrotated. It returns NCHW
conditioned frame features without storing or selecting frames.
`import_sam3_tracker_pointer_projection_checkpoint` maps a selected mask
token to a frame pointer, using the learned absent pointer for nonpositive
object scores. `import_sam3_tracker_pointer_packing_checkpoint` packs
selected frame pointers and temporal positions into the memory attention
inputs. Temporal offsets, when enabled, must be normalized by the caller
using the selected pointer window size minus one.
`import_sam3_tracker_frame_bank_checkpoint` threads a fixed-capacity
`TensorBundle` of memory features, positions, and pointers between calls.
Seed `prior_frames` explicitly and carry `next_frames` into the next
invocation. Provide initialized `read_slots`, their `relative_offsets`,
independent `read_pointer_slots`, and a `write_slot` for the new entry.
`import_sam3_tracker_frame_selector` resolves these read lists and the
normalized pointer offsets from committed conditioning and tracked frame
indices. The graph reads the parent version and adds the learned temporal
positions. The caller owns slot allocation and publication.
Use `import_sam3_tracker_frame_reader_checkpoint` with the same bundle
owner and capacity to read a committed version before decoding the next
frame. The reader takes only the selection inputs and produces no state
successor. After inference, use `import_sam3_tracker_frame_writer_checkpoint`
to replace one slot and return a successor without read inputs or weights.
To publish a frame atomically, keep frame-to-slot metadata and all bundle
versions in the same `nxrt_session::state::StateHandle` value. Reserve
against the version used for inference and publish only after every
staged write succeeds. Dropping the ticket leaves the prior snapshot intact.
The engine's `pipeline::frame_bank::FrameBankRuntime` implements this
publication boundary over prepared reader and writer sessions. It can
stage multiple slot replacements before publishing their metadata together.
`import_sam3_tracker_video_masks_checkpoint` decodes prepared
memory-conditioned image features using the video checkpoint's own mask
decoder and raw skip maps. Pass `None` for propagation without new prompts.
This graph returns selected mask logits, IoUs, tokens, and object scores;
it does not publish state or turn raw masks into video predictions.
Use `import_sam3_tracker_video_mask_feedback_checkpoint` to re-decode
conditioned features with prior mask logits and optional correction clicks.
This is not the external mask override path.
`import_sam3_tracker_video_mask_override_checkpoint` prepares a supplied
binary mask as the prediction. It returns mask logits and presence scores
without using the decoder's prediction, and returns the checkpoint's
learned downsampled mask input for separate pointer decoding. For that
decode, use the raw coarse map, no sparse prompts, and multimask selection
with `import_sam3_tracker_video_mask_feedback_checkpoint`. Run the normal
frame readout on the decoder outputs, then pass its pointer and the
override preparation's scores to
`import_sam3_tracker_video_override_pointer_gate_checkpoint`. Encode memory
from the override's high-resolution logits, with `mask_from_points=false`,
and commit the gated pointer. If occlusion is enabled, squeeze the
override object scores to `[batch, 1]` for memory encoding.
For the initial conditioning frame, use
`import_sam3_tracker_video_initial_masks_checkpoint` with the raw coarse
map instead. It adds the learned no-memory embedding when `num_maskmem`
is nonzero; it does not read the frame bank.
Use `import_sam3_tracker_frame_readout_checkpoint` to select the best
candidate by IoU, gate absent objects, resize mask logits to the video
input size, and project the corresponding token into a frame pointer.
It accepts one prompt set per batch lane and returns the tensors used
by the memory entry encoder and frame-bank writer.
For staged playback over prepared features, initialize with sparse prompts,
read out the first prediction, encode its memory from the **raw** coarse
features, and commit it. For later frames, select and read committed
history, pack the pointers, condition the current frame, then decode and
encode its new entry before publishing a successor version. Keep the
memory-conditioned map for decoding, not for encoding the new entry.
`import_sam3_tracker_video_components` loads the graphs for sparse
initialization and unprompted propagation together. The returned set does
not choose execution providers, allocate published state, or run a frame.
When frame selection returns no pointer slots, skip pointer packing and
use `attention_without_pointers` with the selected spatial memories.
The engine's `FramePropagation` runs this read-only path from a pinned
frame-bank version through attention, mask decoding, and pointer readout.
Pass the selection's normalized pointer offsets when the checkpoint uses
temporal pointer positions. Apply frame policy before encoding new entries.
For new tracks initialized from detector masks, opt in to
`import_sam3_tracker_video_external_mask_components`. Use the prepared
external mask as the prediction and its `pointer_mask_input` as the
mask-only multimask decoder prompt. Reuse the frame readout to project the
selected token, then gate the pointer with the **external** object score.
`import_sam3_tracker_video_external_mask_checkpoint` composes those stages
into one graph over `input_masks` and the raw tracker image embeddings
and skip maps. Its outputs are the external low- and high-resolution
mask logits, IoUs, object scores, and the gated `object_pointer`.
Encode the high-resolution logits with raw frame features in sigmoid
mode before committing the new memory entry.
The engine's `ExternalMaskFrameInitializer` runs the prepared prediction
and sigmoid memory-entry graphs, commits their slot replacements and
caller metadata together, and returns predictions only after publication.
Pass any already encoded propagation entries to the same batch to publish
new and continuing tracks in one version. Each entry must target a distinct slot.
Use `FrameMemoryEncoder` with raw raster features and the frame planner's
final logits and object scores to prepare those propagation entries.
Encoding alone does not change the bank; bind the result and the associated
pointer to a slot with `EncodedFrameMemory::entry`.
The tracker prompt, decoder, memory, pointer, and frame-bank imports also
accept the nested `tracker_config` and original `tracker_model.*` weights
from a built-in `Sam3VideoModel` checkpoint.
`import_sam3_tracker_video_vision_checkpoint` prepares those features from
normalized NCHW `pixel_values`. It keeps the first three pyramid levels
and returns raw skip maps, the coarse NCHW map, and its raster-major
feature and position rows. On a parent checkpoint it uses the detector's
shared backbone and the separate tracker neck, not the detector neck.
It does not run detection, decode video files, or process prompts. For
parent detection over prepared prompts and detector feature maps, use
`import_sam3_image_head_checkpoint` on the same checkpoint. That route
binds the original `detector_model.*` head weights, not tracker weights.
For detection from normalized pixels and text token IDs, use
`import_sam3_text_prompted_image_checkpoint` on the parent checkpoint.
`import_sam3_text_and_box_prompted_image_checkpoint` also accepts box
prompts. Both use the detector's own neck and leave tracking separate.

For split detector execution, `import_sam3_video_detector_vision_checkpoint`
binds the parent detector's backbone and neck. Use the coarsest retained
feature and position maps and successively finer skips with
`import_sam3_image_head_checkpoint`. Use the separate tracker vision graph
for raw features passed to tracking and memory; the two necks are not
interchangeable.
Use `import_sam3_video_parent` to admit the streaming frame program, prompt,
detector, tracker, external-mask initializer, and frame policy together.
It checks the shared frame geometry and detector prompt width. It does not
create sessions, tokenize prompts, or select storage slots.

The Cargo example runs this composition on Native CPU over ordered PNG or
JPEG frames and prints each frame's visible objects, scores, and pixel boxes.
Pass `--text "prompt"` to use the checkpoint's `tokenizer.json`, including
its special tokens and attention mask, or supply comma-separated token IDs
directly (without padding). The example uses one fixed prompt and
forward-only history.

```text
cargo run -p onnx-transformers-importer --example sam3_video -- CHECKPOINT MAPPING_BYTES BANK_SLOTS SEED_BYTES OUTPUT_PIXELS --text "prompt" FRAME...
```

Replace `FRAME...` with `--video FFMPEG_BIN SAMPLE_COUNT CLIP` to decode a
local container with explicitly configured `ffmpeg` and `ffprobe`. The example
selects exactly `SAMPLE_COUNT` evenly spaced frames (rejecting shorter clips)
and tracks those samples in order. This is an explicit example sampling
policy, not an import of the checkpoint's video-processor settings.

The limits bound retained checkpoint mappings, frame-bank slots and seed bytes,
and total projected mask pixels per frame. Conditioning frames are retained;
increase the slot budget if the stream cannot fit.
`import_sam3_video_frame_program` imports the nested streaming image recipe
from `processor_config.json`. It produces normalized Float32 NCHW pixels for
the matching detector and Int64 `original_sizes` in height-width order.
It does not select frames from a clip.
The engine's `PyramidFrameDetector` binds these split graphs using the head's
`skip_levels` and reuses one detector pyramid for all prepared prompts in a frame.
`TrackingFrameVision` runs both prepared vision paths on one normalized frame
and binds raw tracker features for propagation and external-mask seeding.
Pass no detector prompts on a tracker-only frame.
`TrackingFrameRuntime` combines that preparation with the transactional
frame update. Supply selected histories in track order and use the policy
callback to filter detections, choose writes, and prepare visible results.
For SAM3 policy, call `prepare_update` with filtered detections and raw
selected tracker logits. It derives prompt IDs from committed state and
returns memory rows, external-mask seeds and visible masks from one plan.
Use `select_histories` on the committed SAM3 state to derive propagation
requests in object order, using frame-bank placements from the same pin.
Pass that pin's version as `expected_version`; a stale request is rejected
before decoding or running any frame graph.
For one encoded image frame, `run_encoded` executes the portable frame
preprocessor first and passes the original height and width to the callback.
Use `FrameBankRuntime::new_zeroed` to allocate the shared reader/writer seed
from its bundle schema with explicit batch size and byte budget.
Keep a `FrameBankSlots` map in committed metadata to assign distinct slots
to retained object/frame pairs and record whether each frame is conditioning
or tracked. Use `object_history` for read selection. Retire or evict entries
only in candidate metadata, and publish the map with the corresponding writes.
For forward-only streaming, `forward_stream_eviction_cutoff(next_frame)`
identifies ordinary tracked frames that cannot be read again. Pass it to
`evict_tracked_before` for each object. Do not use this cutoff for reverse
or seekable video.
`import_sam3_prompt_checkpoint` also accepts the video parent. Its
`pooler_output` contains per-token detector features. Use the engine's
`FramePromptEncoder` to pair them with the matching Boolean keep mask and
reuse the resulting prompt across frames.

For each frame and prompt, `import_sam3_video_detection_filter` combines
class and presence probabilities, applies the checkpoint's strict score
threshold, and suppresses overlapping positive-logit masks when enabled.
`select_for_prompt` preserves accepted query indices for box lookup and
returns prompt-tagged, borrowed mask rows for association. `select_prompts`
applies suppression independently on each prompt's detector raster and merges
the rows in request and query order without copying the masks. For the
published Video profile, validate both the
detector and selected low-resolution tracker masks with the planner's
`association_pixels`. Pass that common height-width shape to `plan`;
memory preparation reuses the validated geometry. Do not substitute
upscaled tracker masks.
Apply `clean_low_res_mask` to propagated logits before association and to
new detector masks only for output; detection filtering and external-mask
initialization still use the original detector logits.
Use `output_masks` with the committed frame plan to select visible masks.
`build_output_mask_projection` builds a portable graph that resizes visible
Float32 logits to the original frame dimensions before thresholding at zero.
Pass the original height and width as a rank-one `output_size` tensor.
The engine's `FrameMaskProjector` binds that tensor and checks the combined
output pixel budget before executing the graph.
`finish_sam3_video_results` assembles boxes and scores from projected masks,
drops initially empty masks, and resolves overlap separately for each prompt.
Pass the frame plan's `output_scores` in the same object-ID order as
`output_masks`; detection probabilities persist from admission, while
tracker probabilities come from the current frame.
Boxes describe each mask before overlap resolution; `mask_row` identifies the
updated mask in the caller's buffer.
Use `initialization_masks` to build binary external-mask inputs from the
admitted detections in plan order, before any display cleanup.
It cleans newly admitted masks and uses the original matched detection for
reconditioned output, even when the tracker mask is retained in memory.
Use `import_sam3_video_associator` to compare accepted detections with
existing tracks on a common mask raster. It keeps prompt groups separate
and returns new detections, unmatched and empty tracks, and candidates
for reconditioning. It does not allocate tracks or publish state.
`import_sam3_video_update_planner` uses those candidates to plan new
object IDs under the configured capacity and select a mask source for
periodic reconditioning. The caller owns track lifecycle and state commits.
`import_sam3_video_lifecycle` applies keep-alive counters and hotstart
removal or suppression to caller-owned snapshots. Start with a default
`Sam3VideoLifecycleState` and publish the returned successor only after
the frame succeeds. Streaming tracks the counters without removing or
suppressing tracks through the hotstart policy.
`import_sam3_video_occlusion_policy` compares masks within each prompt
using the prior occlusion times. Replace suppressed masks with logits of
`-10` before encoding memory and commit the returned times with that frame.
`import_sam3_video_frame_planner` combines association, admission,
reconditioning, lifecycle, and occlusion for one frame. Start with a
default `Sam3VideoFrameState`; publish its successor together with the
matching frame-bank versions after running the planned updates.
`Sam3VideoFramePlan::prepare_memory` prepares the batch for surviving
existing tracks and records its row-to-object order and conditioning IDs.
It leaves new-object initialization and state publication to the caller.
After applying reconditioning and memory suppression, use
`prepare_sam3_video_memory_masks` to apply the parent's per-prompt area
rule and derive object score logits for the memory encoder.

`import_sam3_lite_text_encoder_checkpoint` imports the Float32 text encoder
from a standalone SAM3 LiteText text checkpoint or `Sam3LiteTextModel`.
When configured, RepMixer blocks replace the first and last attention
blocks and mix neighboring tokens without an attention mask. Feed Int64
`input_ids` and a binary Int64
`attention_mask` of shape `[batch, tokens]`. The graph interpolates learned
positions to `tokens` and returns `last_hidden_state` plus the projected
`pooler_output` from the first greatest-token-ID position. It does not
apply the image model's separate prompt projection.

For the detector's text features, use `import_sam3_lite_text_prompt_checkpoint`
on `Sam3LiteTextModel`. It returns the same `last_hidden_state`, but
`pooler_output` follows `get_text_features` and has shape
`[batch, tokens, detr_encoder_hidden_size]` rather than one pooled row.
`import_sam3_prompt_checkpoint` provides the same tokenwise detector
interface for `Sam3Model`, using its causal CLIP text tower.

`import_sam3_box_embedding_checkpoint` imports the box embedding stage of
`Sam3Model`. Feed normalized Float32 `boxes` in center-x, center-y, width,
height order, Int64 `box_labels` (0 or 1), and the last detector pyramid
level as `vision_features`. It returns `box_embeddings` before CLS
insertion, prompt masking, and the geometry transformer.

`import_sam3_geometry_encoder_checkpoint` consumes these `box_embeddings`,
a right-padded Boolean `box_mask`, and the paired detector `vision_features`
and `vision_positions` maps. It inserts CLS immediately after valid boxes,
runs the geometry transformer, and returns `last_hidden_state` and a Boolean
`attention_mask` of length `boxes + 1`.

`import_sam3_detr_encoder_checkpoint` runs the prompt-conditioned vision
encoder from `Sam3Model`. Flatten detector pyramid features and positions
into `[batch, vision_rows, hidden]` in the same level and raster order.
Supply the prepared `prompt_features` and Boolean `prompt_mask`. The
encoder returns `last_hidden_state` in the same vision row order for
the detector decoder, which is not part of this graph.

`import_sam3_detr_decoder_checkpoint` imports single-level `Sam3Model`
decoding. Reshape encoded vision rows and matching positions to
`[batch, height, width, hidden]`, and feed them with the prompt rows and
mask. It returns normalized decoder query rows, incoming reference boxes
and presence logits for every layer, plus the last layer's refined
`pred_boxes` in normalized center-size format.

`import_sam3_query_scoring_checkpoint` imports the scoring head of
`Sam3Model` or `Sam3LiteTextModel`. Feed Float32 `decoder_hidden_states`
as `[layers, batch, queries, hidden]`, Float32 `prompt_features` as
`[batch, tokens, hidden]`, and a Boolean `prompt_mask` as `[batch, tokens]`.
It returns clamped raw `pred_logits` for all layers and queries, before
presence weighting or postprocessing.

`import_sam3_mask_decoder_checkpoint` imports instance and semantic masks
from `Sam3Model` or `Sam3LiteTextModel`. Feed BHWC `encoder_features`, final
`decoder_queries`, and prepared `prompt_features` with Boolean `prompt_mask`.
Supply any `skip_features.{i}` in NCHW, from the next finer detector level
to the finest. The import reports the required `skip_levels`. Outputs
`pred_masks` and `semantic_seg` are raw logits at the decoded resolution.

`import_sam3_image_head_checkpoint` composes the standard SAM3 DETR
encoder, decoder, scoring, and masks. Feed prepared prompts with their
Boolean mask and NCHW pyramid maps. Drop the last pyramid level; use the
coarsest remaining level for `vision_features` and `vision_positions`,
then pass finer feature maps from coarse to fine as `skip_features.{i}`.
Outputs are raw final-layer `pred_masks`, normalized corner-form
`pred_boxes`, `pred_logits`, `presence_logits`, and `semantic_seg`.
Image, text, and box prompt preparation remain separate.

For text-only prompts, `import_sam3_text_prompted_image_checkpoint` runs the
`Sam3Model` or `Sam3LiteTextModel` image graph from prepared NCHW `pixel_values`, Int64
`input_ids`, and binary Int64 `attention_mask`. It returns the same five
raw image-head outputs. Image preprocessing, tokenization, box prompts,
and mask postprocessing are not part of this graph.
The result reports `position_rows` for both families. `max_sequence_length`
is set only for CLIP; LiteText interpolates positions to the input length
and runs its configured RepMixer blocks.

For combined prompts, `import_sam3_text_and_box_prompted_image_checkpoint`
also takes Float32 `input_boxes` of shape `[batch, boxes, 4]` in normalized
center-size order and Int64 `input_boxes_labels` of shape `[batch, boxes]`.
Use `1` for positive boxes, `0` for negative boxes, and `-10` for right
padding. Supply at least one box slot; use the text-only graph when no
box prompts are supplied. The outputs are unchanged.

`import_moonshine_streaming_frontend_checkpoint` imports the Float32 waveform
frontend from a local Moonshine Streaming SafeTensors checkpoint. Feed
`input_values` and a binary Int64 `attention_mask` of shape `[batch, samples]`,
padded to a positive multiple of `frame_samples` at the reported sample rate.
The graph returns downsampled `audio_embeddings` and a Boolean
`audio_attention_mask`. Each invocation starts with fresh causal padding;
cross-chunk state, encoder attention, and transcription are not part of this
component.

`import_moonshine_streaming_encoder_checkpoint` composes the frontend with
the acoustic encoder and its configured per-layer asymmetric attention
windows. It returns `last_hidden_state` and `audio_attention_mask` for a whole
prepared waveform. Incremental state and text decoding are not included.

`import_moonshine_streaming_memory_checkpoint` prepares decoder memory
from `encoder_hidden_states`. It adds the decoder's learned audio position
rows before applying the original width projection, when present. The
`cross_attention_memory` result is not a projected key/value cache.

`import_moonshine_streaming_decoder_checkpoint` imports whole-prefix
`logits` from a conditional-generation checkpoint. Feed Int64 `input_ids`
and a binary Int64 `attention_mask`, plus Float32 `encoder_hidden_states`
and a Boolean `encoder_attention_mask` from the acoustic encoder. The
decoder already adds audio positions; pass encoder output, not prepared
cross-attention memory. This route does not expose a KV cache.

`import_moonshine_streaming_decoder_with_history_checkpoint` returns chunk
logits and one opaque self-attention successor per decoder layer. Supply
absolute Int64 `position_ids`, a Boolean causal `attention_mask` with shape
`[batch, 1, chunk, history_after_append]` and at least one visible key per
query, and `past.{layer}` states. Start with empty history and carry
`present.{layer}` between calls. The decoder still projects acoustic memory
each time; this route does not maintain incremental waveform state.

`import_moonshine_streaming_projected_decoder_checkpoint` instead splits
the acoustic projections from the chunk decoder. Run the memory graph once
for a fixed acoustic sequence, then reuse its `cross.{layer}.key` and
`cross.{layer}.value` tensors and the same acoustic mask across text chunks.
Only the opaque self-attention histories advance. Recompute the projections
if the encoder states change; they are not incremental waveform state.

`import_moonshine_streaming_waveform_logits_checkpoint` connects the acoustic
encoder and decoder in one graph. Feed Float32 `input_values`, an Int64
`audio_sample_mask` matching the waveform, and Int64 `input_ids` and
`attention_mask` for the text prefix. The graph feeds the downsampled audio
mask into decoder cross-attention. It returns `logits`, not a transcript.

`import_moonshine_streaming_self_attention_checkpoint` imports one decoder
layer's self-attention as a single graph. Supply `hidden_states`,
`position_ids`, a Boolean causal `attention_mask` and opaque `past`.
Normalization, Q/K/V projections and RoPE stay inside the graph. The
outputs are `attention_update` before the residual and opaque `present`.
This component is not an incremental full decoder.

`import_lxmert_region_embeddings_checkpoint` accepts original Float32
LXMERT weights and projects precomputed `visual_feats` and `visual_pos`
with matching batch and region axes. `visual_embeddings` averages their
independently normalized projections. This component does not run an
object detector, language encoder, or task head.

`import_lxmert_encoder_checkpoint` adds the language and vision towers,
shared bidirectional cross-attention, and the first-token pooler. Feed the
same visual inputs plus Int64 `input_ids`, `token_type_ids`,
`attention_mask`, and `visual_attention_mask`. Masks are binary with one
for visible keys. Outputs are `language_output`, `vision_output`, and
`pooled_output`; task heads and image preprocessing are not included.

`import_lxmert_qa_checkpoint` uses the same inputs with an original LXMERT
question-answering checkpoint and returns `question_answering_score`,
the unnormalized scores over the configured answer labels.

`import_lxmert_pretraining_checkpoint` exposes `prediction_logits`,
`cross_relationship_score`, and `question_answering_score` from an original
pretraining checkpoint. The MLM projection retains the original tied word
embedding when configured; training losses and their visual object heads
are not part of the graph. With `task_qa=false`, the answer port preserves
the source's scalar placeholder.

`import_vitpose_patch_stem_checkpoint` accepts original Float32 ViTPose
backbone or pose-estimation checkpoints. Feed prepared NCHW `pixel_values`
at the configured height and width. `patch_embeddings` contains raster
patch rows with the learned positional table and shared offset added; it has
no class token.

`import_vitpose_backbone_checkpoint` composes that stem with a ViTPose
encoder and exposes the normalized `feature_map_{stage}` patch rows selected
by `out_features` or `out_indices`. `import_vitpose_heatmaps_checkpoint`
uses the last configured tap and the checkpoint's simple or classic decoder
to emit NCHW `heatmaps` from a pose-estimation checkpoint. When the graph
includes ViTPose+ expert layers, both routes require an Int64 `dataset_index`
vector with one dataset ID per image. The original separate expert weights
and biases stay separate; an unmatched ID leaves the expert tail zero, as in
the source model. Flip ensembling and keypoint postprocessing are not included.

`import_lilt_embeddings_checkpoint` imports LiLT's paired text and
bounding-box embeddings from base or task checkpoints with original
Float32 weights. Feed Int64 `input_ids`, `token_type_ids`, and
`[batch, sequence, 4]` `bbox` in left/top/right/bottom order. IDs and box
coordinates must be nonnegative and within the original table ranges;
left must not exceed right and top must not exceed bottom. The outputs are
`text_embeddings` and `layout_embeddings`.

`import_lilt_checkpoint` composes those streams with the full encoder and the
checkpoint's base pooler, sequence classifier, token classifier, or extractive
QA head. Supply the same inputs plus an Int64 `[batch, sequence]`
`attention_mask` (one for visible keys). The base returns
`last_hidden_state` and `pooler_output`, classification returns `logits`,
and QA returns `start_logits` and `end_logits`. This route takes prepared
document inputs, not OCR or tokenization.

These entry points keep each model's original input contract instead of
substituting a text or image-classifier graph:

| Component | Entry point | Inputs |
|---|---|---|
| XLM | `import_xlm_feature_checkpoint` | Unpadded or masked text IDs for the monolingual bidirectional profile |
| LayoutLM v1 | `import_layoutlm_checkpoint` | Text IDs, bounding boxes, mask, token types, and positions |
| Whisper encoder | `import_whisper_encoder_checkpoint` | Checkpoint-sized log-mel features |
| Wav2Vec2 | `import_wav2vec2_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| HuBERT | `import_hubert_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| CLIP text | `import_clip_text_checkpoint` | Text IDs and causal key visibility mask |
| SigLIP and SigLIP2 text | `import_siglip_text_checkpoint` | Text IDs and bidirectional key visibility mask |
| Data2Vec Audio | `import_data2vec_audio_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| WavLM | `import_wavlm_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| UniSpeech | `import_unispeech_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| UniSpeech-SAT | `import_unispeech_sat_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| SEW | `import_sew_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| SEW-D | `import_sew_d_checkpoint` | Preprocessed mono waveform, optionally with a right-padding mask |
| Qwen2-VL visual tower | `import_qwen2_vl_tower_checkpoint` | Packed patches and the matching temporal/spatial grid |

These entry points expose features, not audio transcription or multimodal
generation interfaces. Use the component's documented geometry and input
validation before dispatch.

CLIP text supports explicitly declared Float32 standalone text checkpoints or
the text tower from a paired `CLIPModel`. Supply a binary mask (ones when
unpadded). Pooling selects the highest token ID for legacy `eos_token_id=2`
and the first EOS otherwise. Projected checkpoints return raw `text_embeds`,
not normalized retrieval embeddings or joint image-text scores.

SigLIP text supports explicitly declared Float32 `SiglipTextModel`,
`Siglip2TextModel`, and extraction from paired `SiglipModel` and
`Siglip2Model` checkpoints. This does not import SigLIP2 NaFlex vision or
joint scoring through the text route. Supply Int64 `input_ids`
and binary `attention_mask` (`[batch, sequence]`, ones when unpadded).
The graph returns `last_hidden_state` after final LayerNorm and
`pooler_output` after the learned biased projection. Pooling reads the final
physical position, even when it is padding; it does not search for EOS or
L2-normalize the embedding.

`import_waveform_ctc_checkpoint` accepts adapter-free Float32 Wav2Vec2, HuBERT,
Data2Vec Audio, WavLM, UniSpeech, UniSpeech-SAT, SEW and SEW-D CTC checkpoints. It returns raw
frame logits, the original blank token ID, and the convolution geometry.
Use the valid waveform length to determine the output frame count before
CTC collapse or beam search. HuBERT's positional BatchNorm variant is not
supported. Wav2Vec2, HuBERT, UniSpeech, and UniSpeech-SAT use weight-normalized
positional convolution and support stable pre-norm. Data2Vec Audio uses its original
grouped positional convolution stack with non-affine LayerNorm.
WavLM keeps its shared signed relative-bias table and distinct query-dependent
gates for each layer. Its graph caps quadratic score tensors at 64 Mi elements
per batch; shorten the waveform or reduce the batch if a request exceeds it.
SEW runs attention at its configured squeezed frame rate and restores the
stem frame count with learned upsampling and a zero tail. Supply at least
`geometry.minimum_samples(batch)` samples to fit a complete squeeze window.
SEW-D uses the same stem-rate restoration with shared or separately stored
disentangled relative projections, key-only visibility and independent feature
and Transformer normalization epsilons. It supports the optional grouped
odd-kernel first-layer convolution without moving the raw weighted tap, and
requires relative attention without absolute input bias. Like WavLM, SEW-D caps each
quadratic relative score tensor at 64 Mi elements per batch.

`import_waveform_classification_checkpoint` returns sequence logits for
Wav2Vec2, HuBERT, Data2Vec Audio, WavLM, UniSpeech, UniSpeech-SAT, SEW and SEW-D, or frame
logits for Wav2Vec2, Data2Vec Audio, WavLM, and UniSpeech-SAT frame classification.
It preserves the original softmax-weighted block inputs and outputs when
`use_weighted_layer_sum` is enabled. Sequence pooling averages projected
frames and excludes right padding when a waveform attention mask is supplied.
Weighted SEW and SEW-D classification uses the squeezed encoder taps before
upsampling. Frame logits retain the full frame width, including padded queries. These
routes do not import UniSpeech pretraining heads.

`import_waveform_xvector_checkpoint` supports adapter-free Float32 Wav2Vec2,
Data2Vec Audio, WavLM and UniSpeech-SAT XVector checkpoints. It returns raw
`logits` and `embeddings`, both with the checkpoint's `xvector_output_dim`.
TDNN uses the original dilated kernels; masked statistics use the source's
kernel-count prefix and sample standard deviation. Supply at least
`samples.total_samples` padded samples, and at least `samples.valid_samples`
visible samples per row when using right padding. The training objective is
not part of the graph.

## Scene text recognition

`import_mgp_str_checkpoint` imports MGP-STR from original Float32
SafeTensors. Pass batch-one NCHW `pixel_values` at the checkpoint's fixed
image dimensions. It returns raw `character_logits`, `bpe_logits`, and
`wordpiece_logits` as `[1, max_token_length, vocabulary]`. With
`output_a3_attentions=true`, the graph also outputs the corresponding
attention maps over the CLS and patch rows. Text decoding is caller-side.

`import_rwkv4_step_checkpoint` imports the original Float32 `RwkvForCausalLM`
as a one-token step with explicit recurrent feedback. Feed `input_ids` of
shape `[1, 1]`, initialize the first state from the returned binding
metadata, and feed each successor to the next step. This route does not
perform multi-token prefill in a single invocation.

## Multimodal connectors

`import_superpoint_dense_checkpoint` imports SuperPoint's dense maps
from original Float32 checkpoint tensors. Feed prepared Float32 NCHW
`pixel_values` with three channels and at least eight pixels on both
spatial axes. The graph reads channel 0, returns `score_map` after
dustbin softmax and pixel shuffle, and returns the coarse
`descriptor_map` normalized along channels. NMS and sparse descriptor
sampling are not part of this route.
`import_superpoint_checkpoint` applies the source NMS, score and border
filters, and keypoint cap, then samples and renormalizes the descriptors.
It accepts one prepared image per call. `keypoints` are relative `(x, y)`
coordinates; `scores`, `descriptors`, and Int32 `mask` use the same dynamic
point axis. An image with no retained keypoints returns zero-length axes.

`import_uvdoc_checkpoint` imports the UVDoc document rectification grid
from original Float32 checkpoint tensors. Feed prepared Float32 NCHW
`pixel_values` at or above `minimum_image_side`. The `last_hidden_state`
output has two coordinate channels; each spatial dimension is the input
dimension ceiling-divided by `grid_stride`. Preprocessing and image
resampling are not part of the graph.
`import_uvdoc_backbone_checkpoint` accepts a standalone backbone checkpoint
and returns selected `feature_map_N` outputs. Stage 0 is the common
residual trunk; each higher stage is an independent dilated bridge of the
same trunk. The importer checks `out_indices` against `out_features` when
both are present and does not execute unselected bridges.

`import_cohere_compass_vision_checkpoint` composes the full Compass vision
tower for a parent or standalone checkpoint. Feed flattened Float32
`pixel_values` and the interpolation taps, coordinates, and frame IDs from
`prepare_inputs`. It returns `last_hidden_state`, `pooler_output`, and
`deepstack_features.N` in configured tap order. The graph takes prepared
patches, not raw images, and does not run the text decoder.

`import_cohere_compass_text_checkpoint` imports plain text decoding from
the original Compass parent; standalone `cohere_compass_text` also
works through `import_checkpoint`. Pass ordinary text positions. Full
and sliding attention follow their configured default RoPE or explicit
NoPE independently, with typed KV feedback. Image tokens, distinct
multimodal positions, and DeepStack residual injection are not supported
by this text-only route.
`import_cohere_compass_multimodal_decoder_checkpoint` imports the parent
decoder with Float32 `inputs_embeds` and Int64 `[3,batch,tokens]`
`position_ids` in temporal, height, width order. This route supports the
shared stride-three rotary section layout and preserves NoPE layers.
The caller assembles the prompt and coordinates. To apply the vision
tower's intermediate residuals, use
`import_cohere_compass_deepstack_decoder_checkpoint` instead. Pass a
Boolean `visual_pos_mask` and Float32 `deepstack_features.N` rows in
batch-major mask order. Slot N is added after decoder block N. For
text-only continuation on this graph, pass an all-false mask and
zero rows for every feature input.
`import_cohere_compass_prompt_checkpoint` assembles `inputs_embeds` from
text IDs and separate pooled image and video rows. For an unpadded
prompt, `prepare_inputs` computes three-axis positions, the visual
mask, the interleave order for DeepStack rows, and the first continuation
coordinate. Supply a separate grid for each timestamp-separated video
frame. Tokenization and prompt formatting remain caller responsibilities.

For Compass generation from prepared patches:

1. Run the vision graph for each modality. Feed `pooler_output` rows to
   the corresponding `image_features` or `video_features` prompt input
   in that modality's placeholder order. Use an empty `[0, hidden]`
   tensor in checkpoint precision for an absent modality.
2. For each `deepstack_features.N`, combine the two modalities in the
   planner's `visual_rows` order and convert the result to Float32.
   Feed these rows, the Boolean `visual_pos_mask`, the planner's
   `[3, 1, tokens]` Int64 positions, and `inputs_embeds` to the
   DeepStack decoder along with its empty initial KV state.
3. For the first sampled token, use `next_position` on all three axes,
   not the number of prompt tokens. Run prompt assembly with empty
   media inputs, then feed the decoder its previous KV state, an
   all-false visual mask, and empty Float32 DeepStack inputs. Advance
   the coordinate by one for each subsequent text token.

`import_cohere_compass_patch_stem_checkpoint` imports the biased Compass
Conv3d stem from a North Micro Vision parent or standalone vision
checkpoint with scalar patch geometry. Feed Float32 flattened complete
patches in channel/time/height/width order. The graph returns
`patch_embeddings` in checkpoint precision, before position addition,
attention, and DeepStack merging.
`import_cohere_compass_positions_checkpoint` adds the learned bilinear
positions to projected `patch_hidden_states` in checkpoint precision. Use
`prepare_inputs` to derive aligned-corner `interp_indices` and
`interp_weights` for the packed processor grids and bound the interpolation
intermediate. The result is `patch_embeddings`.
`import_cohere_compass_frame_block_checkpoint` imports a selected zero-based
vision layer using eager attention arithmetic. Feed positioned
`hidden_states`, Float32 half-head `rotary_cos` and `rotary_sin`, and
Int64 `frame_ids` identifying attention segments.
`import_cohere_compass_merger_checkpoint` takes grouped `patch_hidden_states`
in checkpoint precision. Select `Final` to normalize each patch before
flattening, or `DeepStack(slot)` to normalize the flattened group from a
configured DeepStack tap. Both return `pooler_output` through the original
biased GELU projection.

`import_ovis25_standalone_vision_checkpoint` composes the
standalone `Ovis2_5VisionModel` from prepared Float32 patches through
`last_hidden_state`, with one row per patch. Pass the interpolation taps,
`position_yx`, `frame_ids`, and `window_ids` (when returned) from
`prepare_inputs`, which accepts one `grid_thw` row per packed image or video.
Windowed blocks use frame-local windows without
changing processor row order. The visual tokenizer
and language model are not part of this graph.
`import_ovis25_transformers_vision_checkpoint` uses the same tower math
for the published Transformers parent layout (`vision_config`), binding
the publisher's original `visual_tokenizer.vit.vision_model.*` weights.
`import_ovis25_transformers_visual_tokenizer_checkpoint` imports the
matching soft-token head separately. Feed the last encoder block's
pre-normalization rows, not the tower's post-normalized `last_hidden_state`.
`import_ovis25_transformers_vision_tokens_checkpoint` connects the head
internally and returns both `last_hidden_state` and `visual_tokens`.
`import_ovis25_transformers_vision_embeddings_checkpoint` also projects
the soft tokens with the original `vte.weight` table, returning
`visual_embeddings` in `text_config.hidden_size` without loading text weights.
On 12 prepared patches from two unequal grids, the released BF16
`ovis-community/Ovis2.5-2B` checkpoint at `da59606320c7e77f3c167c4ac6436f9f3d4f75c4`
produced the same top visual token at all three merge positions as
Transformers 5.27.1 eager CPU. The soft probabilities still differed by
4.025% relative L2 and the projected embeddings by 3.657%. Matching top
tokens does not establish soft-feature or image-to-text parity.

`import_ovis25_transformers_visual_prompt_checkpoint` assembles decoder
embeddings from text IDs and separate `image_features` and `video_features`
streams. Supply projected rows in batch-major placeholder order and an
empty tensor for an unused modality. Boundary IDs use learned `vte.weight`
indicator rows; this graph does not run the decoder.
For one tokenized prompt with unexpanded image/video placeholders, use
`prepare_ovis25_transformers_prompt_ids` with the prepared grids in
per-modality order and an explicit token budget. It inserts the checkpoint's
boundary IDs and repeats each visual placeholder once per merged feature row.
With the original tokenizer and processor at the revision above, one
video-first mixed prompt matched all 1,788 IDs from Transformers 5.27.1,
including 196 image and 1,568 video placeholders. This checks prompt IDs,
not the associated media features or generated text.
`import_ovis25_transformers_text_checkpoint` imports that prompt assembly
together with the tied Qwen3 decoder. Feed `inputs_embeds` and positions
to the decoder and carry its declared KV state into continuation; use
empty image and video features for ordinary text steps.

On one synthetic PNG with the original `ovis-community/Ovis2.5-2B` shards
at the revision above, Native CPU and Transformers 5.27.1 eager BF16
matched the 231-token image prompt and the first four greedy continuation
IDs. The Native run decoded the PNG, projected 836 patches through the
visual tokenizer and embedding table, and replayed the Qwen3 KV state.
This short generation check does not establish vision-feature parity or
general image-understanding accuracy.

Run the same local CPU path with
`cargo run -p onnx-transformers-importer --example ovis25_image -- CHECKPOINT_DIRECTORY IMAGE RENDERED_PROMPT_FILE STEPS`.
Supply a rendered UTF-8 chat prompt containing one unexpanded image
placeholder. The example applies the original tokenizer and processor,
then prints a JSON array of up to 32 greedy continuation IDs. It does not
render the chat template or serve requests.

For the published image processor's resize geometry, use the
program returned by `import_ovis25_transformers_image_program`, which reads
`config.json` and `processor_config.json` without loading weights. For manual
metadata, use the
`nxrt-preprocess` image transform `mode: pixel_area_adjust_aspect`, with
`min_pixels` and `max_pixels` from `processor_config.json` and
`size_multiple` equal to `patch_size * merge_size`. It expands a short
axis below one merge block and caps extreme aspect ratios before applying
the pixel budget. Set `interpolation: bilinear_uint8_antialias` for the
published processor's batched RGB resize, which rounds to uint8 after each axis.
For the published 2B image profile, normalize the resized pixel codes with
mean and standard deviation `[127.5, 127.5, 127.5]`, then
`patchify` with `patch_size: 16`, `temporal_patch_size: 1`, `merge_size: 2`,
`channel_order: channels_first`, `patch_order: merge_groups`, and
`flatten: true`. Emit Float32 `pixel_values` and Int64 `image_grid_thw`
using the `pixels` and `grid_dimensions` outputs. Pass those patch rows
and grids to the vision import's `prepare_inputs`; the patch count divided
by `merge_size²` is the number of image placeholders for each image.
The image and video programs fold the rescale coefficient into mean and
standard deviation to match Torchvision's Float32 rounding before BF16 conversion.

`import_ovis25_transformers_video_preprocessing` reads the published
single-frame temporal-patch video profile. Compile its spatial program and pass
its frame count, encoded clip, and configured FFmpeg decoder to
`ImagePreprocessor::preprocess_uniform_video`. For already sampled RGB24
frames, use `ImagePreprocessor::preprocess_sampled_video_frames`. The published 2B
profile selects eight frames and applies its pixel budget separately to each.
The resulting `pixel_values_videos` are in frame order. Call `clip_grid`
with the `frame_grid_thw` rows to validate and combine them into one
`[frames, H, W]` grid for the vision input planner. This path does not stack
multiple frames into one temporal patch.
If a whole clip exceeds the dense attention budget, call the vision
import's `prepare_video_frames` with the video profile and per-frame grids.
Reuse its single-frame plan on successive patch slices, concatenate the
projected rows in sampled order, and use the returned clip grid for prompt
expansion.
On a lossless 19-frame FFV1 clip, the released video recipe sampled the
same eight frame indices as Transformers 5.27.1 and matched its
`[8, 22, 38]` grid and all 5,136,384 Float32 patch values byte-for-byte.
The reference processor took the original RGB frames; Native decoded
the encoded clip with FFmpeg 9.1. This compares video preprocessing,
not the vision tower or video-conditioned generation.

On the same clip and with both original Ovis2.5-2B shards, Native CPU
processed each of the eight frames independently, then fed the visual rows
to the Qwen3 decoder and carried its KV state. With thinking disabled,
Native matched the 1,696-token prompt and first four greedy continuation
IDs from Transformers 5.27.1 eager BF16: "The visible pattern is".
This is one short generation check, not general video or vision-feature parity.

`import_ovis25_position_taps_checkpoint` imports the pinned standalone
`Ovis2_5VisionModel` position table. Pass positioned-grid metadata from
`prepare_inputs` alongside checkpoint-dtype `patch_hidden_states`. It uses
16 bicubic taps per patch and rounds coefficients and products in checkpoint
precision before reduction. This is separate from the released parent's
whole-table resize path and does not include the standalone encoder.

`import_ovis25_vision_checkpoint` composes the released full-attention
vision stack from prepared Float32 patches through `visual_tokens`.
Use `prepare_inputs` with one image or video grid to derive the position
and frame inputs and check both element budgets. It also returns
normalized `last_hidden_state`. It does not preprocess images, apply
`vte.weight`, or run the language model.

`import_ovis25_patch_stem_checkpoint` imports the original Ovis2.5
SigLIP2 NaViT Conv2d weight and bias, or the pinned standalone
`Ovis2_5VisionModel` patch projection. Pass Float32 flattened complete
patches in channel/time/height/width order (the parent has time extent one).
`patch_embeddings` retains
processor order and checkpoint precision. This component does not add
learned positions or run the visual encoder or tokenizer.
The explicit importer recognizes the released `auto_map` entries only
as data; it never loads Python code.
`import_ovis25_positions_checkpoint` adds the original learned position
table to projected patch rows for one image or video grid per invocation.
Build `grid_hw` and `position_order` with `prepare_inputs`; it checks the
grid, projected row count and element budget. The graph uses half-pixel
bicubic resize, then repeats and groups the positions in processor order.
`import_ovis25_vision_block_checkpoint` imports a selected zero-based
vision block, preserving separate Q, K and V tensors. Pass positioned
`hidden_states`, Float32 half-head `rotary_cos` and `rotary_sin`, and
Int64 `frame_ids` identifying attention segments for that layer.
`import_ovis25_vision_encoder_checkpoint` also accepts the pinned standalone
vision profile. The standalone path rounds attention scores
and probabilities to the source dtype and uses the original root-level
`layers.*` tensors. Optional diagnostic outputs are not admitted.

The encoder composes all original blocks
for the released full-attention profile. Supply positioned patch rows
and coordinates and frame IDs from `prepare_inputs`. The graph returns
post-normalized `last_hidden_state` and the pre-normalization
`pre_norm_hidden_states` used by the visual tokenizer. It does not run
the tokenizer head or support windowed encoder profiles.
`import_ovis25_visual_tokenizer_checkpoint` takes those pre-normalization
rows in processor order. Supply a whole number of `hidden_stride²` patch
groups. The graph projects each group, applies affine LayerNorm and
Float32 softmax over learned visual tokens, then appends four exact zero
indicator lanes in the checkpoint dtype.
`import_ovis25_visual_embedding_checkpoint` uses the original `vte.weight`
table. Select soft `token_probabilities` or Int64 `token_ids` as the input;
both return language-width `embeddings` in checkpoint precision. Pass
visual vocabulary indices, not negative processor marker IDs. This
component does not splice embeddings into a text prompt.
`import_ovis25_visual_prompt_checkpoint` accepts the vision graph's
`visual_tokens` directly as one soft row per atom marker in batch-major
`input_ids`. It projects atoms and resolves indicator rows with
`vte.weight`, then returns `inputs_embeds` for Qwen3 prefill. Use the
text checkpoint's ordinary assembly for text-only continuation.
`import_ovis25_text_checkpoint` imports the original tied Qwen3 decoder
and its prompt assembly graph. Supply visual atom and indicator embeddings
as `projected_features` in batch-major marker order alongside the original
`input_ids`. Run the decoder with `inputs_embeds`, positions, and its typed
KV feedback. Text-only continuation uses zero projected rows. This route
does not perform image preprocessing, prompt formatting, or sampling.

`import_llava_onevision15_vision_checkpoint` composes the full Rice-ViT
vision tower from either `LlavaOnevision15VisionModel` or its Transformers
parent. The component imports accept both layouts as well. Feed Float32 flattened
`pixel_values` in processor merge order with `position_yx`, `frame_pack`,
`frame_ids`, and `patch_rows` from `prepare_inputs`. The planner validates
`grid_thw` and checks the dense attention budget including CLS rows. The
tower removes CLS rows before returning `last_hidden_state` and applies the
original merger to produce `pooler_output`. This route takes prepared
patches, not images, and does not run the language model.

`import_llava_onevision15_patch_stem_checkpoint` imports the biasless
Rice-ViT patch projection.
Pass Float32 `pixel_values` rows flattened in channel/height/width order
and arranged in processor order. `patch_embeddings` retains row order
and checkpoint precision. CLS insertion and rotary attention are separate.
`import_llava_onevision15_frame_prelude_checkpoint` inserts learned CLS
rows and applies pre-LayerNorm. Pass checkpoint-dtype `patch_hidden_states`,
Float32 `patch_rotary_cos` and `patch_rotary_sin` with half-head width, and
an Int64 `frame_pack` map. For each frame, list zero for its class token
followed by one-based indices into the input patch rows. It returns packed
`hidden_states`, `rotary_cos`, and `rotary_sin` for the attention blocks.
`import_llava_onevision15_frame_block_checkpoint` selects a zero-based
Rice-ViT block and takes these packed rows plus Int64 `frame_ids`. Give
each frame a distinct ID shared only by its class and patch rows. The
block returns `last_hidden_state` in checkpoint precision.
`import_llava_onevision15_merger_checkpoint` takes post-encoder
`patch_hidden_states` of shape `[groups, spatial_merge_size², hidden_size]`
in checkpoint precision and processor merge order, without CLS rows. It
applies affine LayerNorm per patch, groups adjacent patches, and returns
the exact-GELU projection as `pooler_output` in checkpoint precision.

`import_parakeet_subsampler_checkpoint` imports the Float32 mel subsampler
from the original Parakeet TDT parent. Pass Float32 `[batch, frames, mel_bins]`
and a Boolean right-padding mask. Supply processor-padded mel values:
the first convolution reads them before applying the mask. The graph returns
subsampled states and a Boolean mask, before encoder input scaling.
`import_parakeet_attention_checkpoint` imports a selected Float32 TDT
relative-attention branch. Pass already normalized `hidden_states`
`[batch, frames, hidden]` and its Boolean valid-key mask. It returns
`attention_output` before residual addition.
`import_parakeet_encoder_checkpoint` accepts a standalone `ParakeetEncoder`
or the encoder of the original TDT parent. It composes the Float32 subsampler,
relative attention, and Macaron Conformer blocks, returning `last_hidden_state`
and the reduced Int32 `output_attention_mask` from the same mel inputs.
`import_parakeet_ctc_checkpoint` imports a Float32 `ParakeetForCTC` parent
with its original pointwise convolutional head. It returns frame `logits`
and the reduced mask, and reports the CTC blank ID from `pad_token_id`.
The `nvidia/parakeet-ctc-0.6b` release declares BF16 in its config but stores
Float32 weights. This route executes those original weights in Float32
without retyping them. Actual BF16 tensor storage is not supported.
On revision `ad09ba1cc62743fbc9814de5d2016fca9096485a`, Native CPU and
Transformers 5.27.1 forced to Float32 agreed on the argmax of all three
valid frames of a masked synthetic mel input. Relative L2 error over those
logits was `2.14e-7`.
`import_parakeet_preprocessing` reads the original feature-extractor recipe
without opening weights. It reads nested `processor_config.json` when present,
or the legacy flat `preprocessor_config.json`. Execute it with
`nxrt_preprocess::audio::AudioProgram`
to obtain Float32 `[batch, mel_bins, frames]` `mel_features` and an Int64
`frame_validity` mask. Transpose the features to `[batch, frames, mel_bins]`
and convert the mask to Boolean for the encoder's `attention_mask`. Each clip
needs at least two complete hops for sample-variance normalization.
On one 16 kHz synthesized speech clip, the same released checkpoint and
Float32 Transformers reference matched all 36 valid frame argmax IDs after
independent waveform preprocessing. Both collapsed to the same 16 CTC token
IDs and decoded to "the blue lantern is on the kitchen table" with the
released tokenizer. Relative L2 error was `5.23e-7` for mel features and
`1.80e-7` for valid-frame logits. This is a single-clip comparison, not
corpus-level transcription validation.

Run the local CPU example with an original Parakeet CTC checkpoint directory
and a short audio file:

```text
cargo run -p onnx-transformers-importer --example parakeet_ctc -- CHECKPOINT_DIRECTORY AUDIO_FILE
```

The example uses the checkpoint tokenizer and greedy CTC collapse. It needs
neither ONNX Runtime nor a separate feature-generation step, and does not
support RNN-T or TDT checkpoints.

For the transducer checkpoints, use:

```text
cargo run -p onnx-transformers-importer --example parakeet_transducer -- rnnt CHECKPOINT_DIRECTORY AUDIO_FILE
cargo run -p onnx-transformers-importer --example parakeet_transducer -- tdt CHECKPOINT_DIRECTORY AUDIO_FILE
```

The transducer example uses Native `InvocationSession` to carry the original
predictor and LSTM bundles. It runs greedy decoding for one short clip:
RNN-T uses the checkpoint's symbol limit and TDT has a total budget of ten
steps per valid encoder frame.

The released `nvidia/parakeet-tdt-0.6b-v3` checkpoint at revision
`541d1f99c6b0c3cd0b11a95167540bb8edefd82b` uses the nested processor file.
On the same speech clip, the Native CPU encoder and lowered predictor
matched all 16 greedy token and duration decisions from Transformers 5.27.1
Float32 eager, including blanks, across 36 valid encoder frames.
`import_parakeet_tdt_step_checkpoint` imports the separate predictor/joint
graph for TDT. For the Float32 RNN-T parent, use the same encoder and
preprocessing entry points with `import_parakeet_rnnt_step_checkpoint`.
RNN-T returns vocabulary-only logits and the configured blank ID and symbol
limit; the caller advances on blank or when that per-frame limit is reached.
On the same speech clip, the released `nvidia/parakeet-rnnt-0.6b` checkpoint at
`1b6b548f70b93d2410c3d13cc0654cab300f06ef` matched all 52 greedy token and
frame-advance decisions from Transformers 5.27.1 Float32 eager.
The following step inputs and feedback also apply to RNN-T.
Feed one Float32 `encoder_frame` `[batch, 1, encoder_width]` and
one Int64 `decoder_input_ids` token per lane. Initialize `past_prediction`
with zero Float32 `prediction` [batch, 1, hidden] and false `initialized`
[batch, 1]. Give each `past_lstm.{i}` a zero Float32 pair `h`, `c`
[1, batch, hidden]. Feed the complete `present_prediction` and
`present_lstm.{i}` bundles to the next call. The first blank runs the
predictor. Later blanks keep the cached state. TDT `logits` place vocabulary
lanes before configured duration lanes. The caller owns token selection
and frame advancement. Use `nxrt_session::state::InvocationSession` with
`BundleOwner` bindings to replay the opaque state on Native. Use
[tensor export](../../docs/architecture/STATE_OPERATORS.md#forward-recurrent-state)
for consumers requiring ordinary ONNX ports.

`import_omniasr_audio_checkpoint` imports the Float32 waveform tower from a
standalone `OmniASRAudioModel` or the original OmniASR CTC parent. Pass
normalized mono `input_values` shaped
`[batch, 1, samples]` with at least `minimum_samples` valid samples per item.
The masked variant also takes right-padded binary Int64 `padding_mask` and
returns the reduced Int32 `attention_mask` alongside `last_hidden_state`.
`import_omniasr_ctc_checkpoint` uses the same inputs and optional mask but
returns frame-wise Float32 `logits` from the original CTC head instead of
hidden states, with the vocabulary size and blank token ID as metadata.
Waveform normalization and transcript decoding are caller-owned.

`import_fun_asr_nano_encoder_checkpoint` accepts a standalone `FunAsrNanoEncoder`
or the audio tower of the original Fun-ASR-Nano parent. Feed Float32 stacked mel
`input_features` shaped `[batch, frames, feature_width]` and a binary Int64
`input_features_mask`.
Each row needs at least one valid frame; enforce the returned `max_frames`
before running the graph. `last_hidden_state` uses checkpoint precision.
Waveform processing and the text decoder are separate.
`import_fun_asr_nano_adaptor_checkpoint` accepts the encoder's
checkpoint-dtype `audio_hidden_states` and the same Int64 frame mask. It
projects and refines the rows, then returns only valid `audio_embeds` in
batch-major, time-major order.
`import_fun_asr_nano_audio_checkpoint` runs both stages from stacked mel
features and returns `last_hidden_state` and packed `audio_embeds` together.
`import_fun_asr_nano_text_checkpoint` imports the nested tied Qwen3 decoder
and its audio-placeholder assembly graph. Pass packed `audio_embeds` as
`projected_features`, one row per audio placeholder in input order. Pass
zero feature rows on ordinary continuation calls. The decoder consumes
`inputs_embeds`, chronological positions, and its declared KV feedback.

### Cohere Transcribe 2.0 Nano

Use the original [BF16 checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
with its config, processor, generation settings, and **both** tokenizer JSON files.
Keep the source alignment tokenizer in `alignment_tokenizer/tokenizer.json`.

```sh
nxrt import ./cohere-transcribe-2.0-nano --package speech.nxrtpackage
nxrt transcribe speech.nxrtpackage clip.wav --format json --word-timestamps
nxrt transcribe speech.nxrtpackage - --language zh --transcript-mode clean < clip.wav
```

The importer builds a V3 product with four graphs and two public programs.
`import_for_export` returns `CheckpointExport::Programs`. The runtime reads
the same tokenizer, alignment tokenizer, graph signatures and speech roles
from the in-memory product, exported directory or single-file archive.
The “v2” in the checkpoint name identifies the source model family.

```text
mono PCM → normalized log-Mel + mask
                   │
encode         encoder ──→ CTC + boundary logits ─────────────┐
                   ├─────→ encoder mask ────────────┐         │
                   └─────→ prepare → audio KV ─────┤         │
                                                   ↓         │
decode      prompt or token + positions ───────→ decoder     │
                                  text KV ────────↑ │        │
                                    ↑               ├→ logits → text
                                    └── append ←────┘        │    │
                                                   timing ←──┴────┘
```

The encode program computes cross-attention projections once per clip. Each
decoder invocation reads immutable audio and the committed text prefix. It
scores the current rows causally before publishing only the new rows through
`KVAppend`. The separate writer graphs consume projected rows directly,
preserving BF16 rounding and allowing the runtime to validate append inputs.
One state owns one stream. An EP chooses the physical cache layout. The
portable `KVRead` path can materialize history and does not promise zero-copy.

The `speech` interface uses `pkg.nxrt.speech.encoder_decoder@1`. It binds the
frontend, six-token prompt, language and mode maps, generation limits,
state roles and both alignment heads. Each cursor forks the text group
with its acoustic dependency. The model allocates enough capacity for
both groups from the admitted profile.

```rust,ignore
use nxrt_engine::application::InspectedModel;

let mut model = InspectedModel::inspect("speech.nxrtpackage".as_ref(), Default::default())?
    .prepare_speech()?;
// For an in-memory product, use SpeechModel::from_product(&product, "speech", config).
let audio = model.encode(&samples, 16_000)?;
let mut cursor = model.start(&audio, None, None)?;
while let Some(id) = model.step(&mut cursor)? {
    on_token(id);
}
let text = model.text(&cursor)?;
let times = model.timestamps(&cursor)?;
let clean = model.transcribe(&audio, Some("zh"), Some("clean"))?;
```

Use mono samples in [-1, 1] with the source rate (resampled to 16 kHz), or pass normalized time-major features
to `encode_features`. The frontend disables random dither for reproducible
inference. Each clip can be at most 35 seconds. The CLI segments files and stdin, emitting completed segments or timed units. A live application owns
segmentation, overlap reconciliation, partial caption revision and the stream
clock. Encode a new snapshot when a clip changes. Start a fresh cursor for
each retry, even on the same clip. Dropping a cursor cancels that decode.
Read `stop()` to distinguish EOS, no speech and the generation limit.

Timing is optional. CTC alignment uses a separate vocabulary and may split
frames for fast speech. The boundary head refines ordered spans on a 10 ms
grid. Times are clip-relative half-open milliseconds. Chinese and Japanese
use token pieces, other languages use whitespace units. If alignment fails,
keep the transcript. Do not reuse timing evidence across clips.

### Individual speech components

`import_cohere_asr_v2_subsampler_checkpoint` imports the mel subsampler from
the original Cohere Transcribe 2.0 parent. Pass checkpoint-dtype
`input_features` shaped `[batch, frames, mel_bins]` and a Boolean
right-padding `attention_mask` shaped `[batch, frames]`. The graph returns
subsampled `hidden_states` and `output_attention_mask`. The encoder blocks,
waveform preprocessing, and text decoder are separate.
`import_cohere_asr_v2_convolution_checkpoint` imports a selected encoder
layer's convolution branch. Pass already normalized checkpoint-dtype
`hidden_states` `[batch, frames, hidden]` and a Boolean valid-row mask
`[batch, frames]`. The result is `convolution_output` before residual addition.
`import_cohere_asr_v2_attention_checkpoint` imports a selected encoder
layer's bidirectional QK-normalized rotary attention. Feed the same normalized
hidden layout and a Boolean key mask with at least one valid frame per row.
The result is `attention_output` before residual addition.
`import_cohere_asr_v2_encoder_checkpoint` accepts a standalone
`CohereAsrV2Encoder` or the original parent. It composes the subsampler and
all Macaron encoder layers with their final RMS norm. Feed the same mel inputs
and a right-padding mask with at least one valid frame per row. The outputs
are checkpoint-dtype `hidden_states` and the Int32 `output_attention_mask`.
Waveform preprocessing, text decoding, and alignment are separate.
`import_cohere_asr_v2_projected_encoder_checkpoint` also returns
`encoder_memory` `[batch, encoded_frames, decoder_width]`, projected by the
original biasless cross-attention bridge. Its raw states and Int32 mask are
unchanged.

`import_cohere_asr_v2_cross_attention_checkpoint` imports a selected decoder
layer's cross-attention branch. Pass pre-normalized `hidden_states`, projected
`encoder_memory`, and its Int32 `output_attention_mask`, with at least one
valid memory row per batch item. It returns `cross_attention_output` before
residual addition. The graph projects memory each call and has no mutable state.

`import_cohere_asr_v2_timestamp_encoder_checkpoint` adds Float32
`word_timestamp_logits` from the configured intermediate encoder layer, using
the original CTC head. It preserves raw states and the Int32 mask; word
boundary prediction and timestamp alignment are not part of this graph.
`import_cohere_asr_v2_boundary_checkpoint` imports the separate word-boundary
head. Feed checkpoint-dtype `hidden_states` from its reported zero-based
encoder layer before final RMS, the original `input_features`, and a Boolean
mel-frame `attention_mask` with at least one valid frame per row. The
Float32 `word_boundary_logits` contain start and end scores per mel frame;
masked output rows are zero. Timestamp alignment is caller-owned.

`import_cohere_asr_v2_alignment_encoder_checkpoint` emits both
`word_timestamp_logits` and `word_boundary_logits` alongside the original
encoder outputs from a single mel-to-logits graph. The heads read their own
configured encoder layers; boundary masking uses the original mel-frame mask,
not the downsampled encoder mask. Transcription and alignment postprocessing
remain separate.

`import_cohere_asr_v2_decoder_checkpoint` imports the tied decoder. Feed
unpadded Int64 `input_ids` and chronological `position_ids` `[batch, tokens]`,
projected `encoder_memory`, and its Int32 `output_attention_mask`. Initialize
the Float32 self KV ports with zero sequence length and replay their append
successors. Cross-attention projects the same encoder memory each call.

`import_image_feature_checkpoint` accepts standalone Float32
`InternVLVisionModel` checkpoints at their configured square image resolution.
It returns the final CLS and patch rows as `hidden_states`, not the pooled
summary or a multimodal language-model output.

`import_mistral3_projector_checkpoint` and
`import_mistral_large4_projector_checkpoint` import the visual patch merger
and adapter from canonical SafeTensors or, for Large 4, the published
consolidated shards. Indexed checkpoints open only the required shards.
Supply the reported vision layer as raster-ordered `image_features` in the
returned dtype and use `layout.patch_indices` to prepare `patch_indices`
from the original image sizes. Incomplete border windows are discarded.
The result is `projected_features`; the vision and text towers are separate.

`import_mistral_large4_indexer_checkpoint` imports a full indexer layer from
the original dynamic-FP8 consolidated checkpoint. Feed nonempty unpadded
`hidden_states` `[batch, tokens, hidden]`, Int64 `position_ids`, and Boolean
physical-key `visibility` `[batch, tokens, tokens]`. For a rotary layer, pass
the source's per-pair `rotary_cos` and `rotary_sin` in checkpoint dtype. The
Int32 `topk_indices` output pads missing selections with `-1`. This component
does not perform KV feedback, packed-token compaction, or MLA.

`import_minimax_m3_projector_checkpoint` imports the two-stage MiniMax M3
vision projector (including M3.1 Flash) from original parent SafeTensors.
Supply `image_features` in merge-block order and the returned dtype. Every
`patches_per_output` consecutive rows yields one `projected_features` row.
This component does not run the vision or text towers.

`import_lfm3_vision_checkpoint` imports LFM3-VL packed vision. Supply Float32
CTHW patches in merge-block order as `pixel_values` and one Int64 `grid_thw`
row per invocation. Videos may contain multiple frames of that grid. Validate
the patch count and attention budget with `layout.validate_inputs`. A parent
LFM3-VL checkpoint also returns its language-space `pooler_output`; a standalone
tower returns `last_hidden_state` only. Both retain the original weight and
output dtype without loading checkpoint-supplied Python.

`import_lfm3_checkpoint` imports the released LFM3 text decoder, including
LFM3-1.7B, without loading checkpoint-supplied Python. It retains original
SafeTensors weights and uses Float32 graph computation with explicit
positions, full and sliding KV feedback, and short-convolution histories.
Feed contiguous, unpadded batch-one token IDs.

`import_glm5_next_vision_checkpoint` imports the packed GLM-5 Next vision
tower from a standalone or parent checkpoint, including GLM-5.3-Flash.
Supply Float32 CTHW patch rows in merge-block order as `hidden_states` and
Int64 `grid_thw`; check the input and attention budget with `layout.validate_inputs`.
The downsampled and merged outputs retain checkpoint dtype. The text decoder
and multimodal generation are separate.

`import_qianfan_ocr_projector_checkpoint` imports the v2 patch shuffle and
multimodal MLP from the original Qianfan OCR projector shard. Feed
`image_features` as `[batch, input_grid², vision_width]` in the returned dtype,
without the class token. The output `projected_features` contains one row
per merged patch window at language width.
`import_qianfan_ocr_stem_checkpoint` imports the released patch convolution,
class token and learned positions. Feed normalized Float32 NCHW tiles at the
original image size. `patch_embeddings` contains the class token followed by
raster patch rows in checkpoint dtype.
`import_qianfan_ocr_vision_checkpoint` runs the stem and packed-QKV transformer.
Feed its class-free `image_features` directly to the projector; `last_hidden_state`
also includes the class token. Tile selection and OCR generation are separate.
`import_qianfan_ocr_projected_vision_checkpoint` runs the same stages plus the
projector in one graph, returning `projected_features` at language width.
`import_qianfan_ocr_text_checkpoint` imports the nested Qwen3 decoder and
image-placeholder assembly. Pass those projected rows in placeholder order;
the assembly returns `inputs_embeds` for the decoder's ordinary sequence
positions and shared KV contract. The original shard headers supply unique
weight locations when the released index's locations are stale.

`import_step3p7_projector_checkpoint` imports the Step 3.7 Flash stride-2
downsamplers and Linear from the original vision weight shards. Feed
`image_features` as `[batch, input_grid², vision_width]` in the returned dtype,
using pre-downsample raster rows from the vision transformer.
`projected_features` returns the downsampled raster at language width.
This route does not run the vision transformer, combine local crops, or
load the language model.

`import_step3p7_stem_checkpoint` imports the released patch convolution,
absolute positions, and pre-LayerNorm. Pass normalized Float32 NCHW tiles at
the original resolution; `patch_embeddings` returns raster rows without a
class token in checkpoint precision. `import_step3p7_vision_checkpoint`
includes the packed-QKV transformer with column-first interleaved axial
rotary attention. Feed its class-free `image_features` to the projector.
Both routes use the original fixed training grid.
`import_step3p7_projected_vision_checkpoint` also runs both stride-2 stages
and the final projection, returning `projected_features` at language width.
`import_step3p7_embeddings_checkpoint` assembles decoder input embeddings from
the original token table and projected image rows. Pack each image's local
crop rows before its global rows and supply one row per image placeholder.
The routed language decoder is not part of this import.
`import_step3p7_readout_checkpoint` takes checkpoint-dtype `hidden_states`
before the final RMS normalization and returns vocabulary `logits`.
`import_step3p7_feed_forward_checkpoint` selects a layer's dense SwiGLU or
shared MoE expert. It takes normalized `hidden_states` in checkpoint dtype
and returns `ffn_output` before adding the residual or routed expert output.
`import_step3p7_router_checkpoint` selects routed experts from normalized
checkpoint-dtype `hidden_states`. It returns Int64 `selected_experts` and
Float32 `routing_weights`; the bias affects selection but not mixture weights.
`import_step3p7_experts_checkpoint` consumes those routing outputs and the same
normalized states. The graph runs selected experts and accumulates contributions
in expert-index order at checkpoint precision. It excludes the shared FFN
and residual. Validate externally supplied routing with `validate_routes`.
`import_step3p7_attention_readout_checkpoint` applies the chosen layer's
per-head sigmoid gate and output projection. It takes normalized hidden
states and pre-gate attention context; it does not run attention or manage KV.
`import_step3p7_qkv_checkpoint` projects normalized text states and applies
per-head offset RMS to Q and K. Its `query`, `key`, and `value` outputs are
checkpoint-dtype `[batch, tokens, heads, head_width]` tensors before rotary.
`import_step3p7_rotary_qkv_checkpoint` also takes `position_ids` and applies the
configured per-layer split-half RoPE to Q and K, leaving V unchanged.
`import_step3p7_attention_context_checkpoint` consumes these tensors and
explicit Float32 append KV feedback. It returns checkpoint-dtype
`attention_context` for the head-gated readout. Sliding layers mask earlier
keys; the returned feedback retains full history up to the context limit.
`import_step3p7_attention_checkpoint` combines normalized QKV projection,
rotary, causal attention and the head-gated output projection. It accepts
already normalized `hidden_states`, `position_ids`, and the layer's prior KV.
`import_step3p7_dense_block_checkpoint` adds the two offset RMS norms,
residuals and dense SwiGLU for a non-routed layer.
`import_step3p7_routed_block_checkpoint` uses the same inputs and feedback
for a routed layer, combining expert routing, ordered expert execution, and
the shared FFN before the second residual.
`import_step3p7_decoder_checkpoint` combines the main decoder stack and
vocabulary readout. Feed the embedding graph's Float32 `inputs_embeds`,
`position_ids`, and each layer's prior KV. For the published 45-layer model,
set `ImportOptions.graph_limits.max_nodes` to at least 600,000 to allow the
unrolled expert dispatch. The optional proposal layers are not imported.
Use unpadded, contiguous token chunks: causal and sliding visibility follow
KV append order, and the decoder does not accept a padding mask.

`import_voxtral_projector_checkpoint` imports the offline Voxtral frame packer
and multimodal MLP. Feed checkpoint-dtype `audio_hidden_states` in
`[clips, frames, hidden]` order. `audio_embeds` contains all groups in
clip/frame order; the released 1,500-frame encoder output packs four frames
per row. This import does not run the encoder or language model.
`import_voxtral_encoder_checkpoint` imports a standalone offline `VoxtralEncoder`.
It accepts padded checkpoint-dtype `input_features` and returns unprojected
`last_hidden_state` in clip, frame, hidden order.
`import_voxtral_audio_checkpoint` combines the parent checkpoint's offline
encoder and projector.
Pass padded `input_features` in `[clips, mel_bins, mel_frames]` order and
checkpoint dtype. It preserves the original Float32 position table and
returns packed `audio_embeds`; waveform preprocessing and text decoding
are separate.
`import_voxtral_text_checkpoint` imports the nested Llama decoder and the
audio-placeholder graph. Feed `audio_embeds` as `projected_features` in
placeholder order; pass zero rows for text-only steps. The resulting
`inputs_embeds` feed the decoder with ordinary positions and explicit KV.
`import_voxtral_realtime_input_profile` cross-checks the original processor,
Tekken tokenizer, and model metadata before opening weights. Apply its
`padding.offline_plan` to mono PCM at the declared sample rate. To match the
offline reference processor, apply `roundtrip_pcm16_floor` to finite PCM
before padding; it reproduces the processor's default PCM16 WAV conversion
without serializing. Extract
centered, periodic-Hann Slaney log-mel features with the declared FFT and hop,
dropping the final centered frame. Use `LogMelExtractor::extract_with_log_reference`
for a fixed reference (1.5 in the released processor) or `extract` for clip-peak
normalization when the reference is null. Pack the mel-major output as
`[1, mel_bins, audio_tokens, mel_frames_per_token]` in the graph's input dtype.
The text prefix is BOS followed by the planned number of streaming-pad IDs.
Pass the prefix with the same number of leading projected audio rows and the
tokenizer's `delay_tokens` as `num_delay_tokens`. On each continuation step,
feed the generated token with the next projected audio row at its absolute
text position and carry the decoder's returned KV history.

For live input, `profile.streaming_plan()` gives the real PCM prefill length,
left silence, and overlapping continuation ranges. Do not apply the offline
PCM16 round trip. Analyze prefill with the centered recipe above. For each
continuation range, drop its final hop of input, then use uncentered
`CompleteWindows` analysis. This omits the reference's discarded final STFT
frame before log normalization. Advance by one audio token, not by the full
overlapping window length. Feed the returned audio convolution and attention
state into the next audio invocation, and the projected row and previous
text KV into the next decoder invocation. Once the utterance ends, use
`profile.streaming_end(sample_count)` to get the minimum right silence and
total number of continuation windows for an offline-equivalent generation
budget. Count windows already processed toward that total. The Native fixture
closes a short stream before prefill is ready and compares prefill and all
continuations against continuous replay. It does not exercise live request
buffering or scheduling.

Released offline check: Native CPU and Transformers 5.27.1 (PyTorch 2.9.1
CPU, eager attention, `mistral-common` 1.11.7) used the same original BF16
`mistralai/Voxtral-Mini-4B-Realtime-2602` weights at revision
`8160ae27f7475eb76809dc4ac296817a05fc60e8`. For a single 16 kHz Windows
Speech Synthesis clip of "The blue lantern is on the kitchen table", both
runs used 39 prefix IDs, 680 mel frames, and 85 projected audio rows.
All 46 generated greedy token IDs matched, including the streaming control
tokens. On the same clip, Native also matched all 46 IDs from the
Transformers live feature generator, replaying the audio and text state
at each continuation. Both live runs used a bounded zero tail for that
comparison; this does not validate production scheduling.

To run the live-window graphs locally on an already recorded clip:

```text
cargo run -p onnx-transformers-importer --example voxtral_realtime -- CHECKPOINT_DIRECTORY AUDIO_FILE
```

The CPU example takes audio at the checkpoint's 16 kHz rate and prints a
JSON array of greedy token IDs, including streaming control tokens. Add
`--text` after the audio path to decode the original Tekken v7 vocabulary
and omit control tokens. Both modes use the full finalization budget rather
than stopping on a token. Pass `-` instead of a file path to read mono
signed PCM16 little-endian samples from standard input at the checkpoint
rate. In that mode the example reads one overlapping window at a time
and finalizes on EOF. Use `--stream-tokens` instead of `--text` to emit
one JSON integer per line, flushed before reading the next window. This
includes control tokens and emits no final array. The example does not
expose a live request API.

`import_voxtral_realtime_projector_checkpoint` imports the separate Realtime
readout. Feed encoded frames as `[streams, audio_tokens, frames_per_token,
hidden]` in checkpoint dtype. It preserves streams and accepts a dynamic
number of complete groups. The streaming encoder and its caches are separate.
`import_voxtral_realtime_stem_checkpoint` runs the two causal convolutions
with typed history feedback for one stream. Feed checkpoint-dtype
`input_features` shaped `[1, mel_bins, pairs, 2]`; the last axis holds
adjacent mel frames. Initialize the two histories to zero and replay their
returned successors for the next chunk.
`import_voxtral_realtime_encoder_checkpoint` runs the causal frame Transformer
and final RMS norm on these embeddings. Feed `inputs_embeds` shaped
`[1, frames, hidden]` in checkpoint dtype and Int64 `position_ids` shaped
`[1, frames]`. Chunks are unpadded; positions continue from the total previous
frame count, not the retained KV length. Initialize the per-layer Float32
typed KV ports with zero sequence length and replay the returned successors,
which keep at most `sliding_window - 1` frames. Group `audio_hidden_states`
into complete frame groups for the separate projector.
`import_voxtral_realtime_audio_checkpoint` composes all three stages for one
stream. Feed checkpoint-dtype `input_features` shaped
`[1, mel_bins, audio_tokens, 2 * downsample_factor]`, with complete mel
groups and no padding between groups, plus an Int64 scalar `position_offset`.
Start the offset at zero and advance it by `audio_tokens * downsample_factor`
encoder frames each call. Replay both convolution histories and all layer KV
successors. `audio_embeds` is `[1, audio_tokens, text_width]`; the component
does not perform waveform preprocessing or run the text decoder.
`import_voxtral_realtime_text_checkpoint` imports the separate tied text
decoder. For each unpadded chunk, feed Int64 `input_ids` and chronological
`position_ids` shaped `[1, tokens]`, plus checkpoint-dtype `audio_embeds`
shaped `[1, tokens, text_width]` in the same order. Use zero rows only where
no acoustic conditioning is desired. Pass the same Int64 scalar
`num_delay_tokens` across the request. Initialize each text KV port with zero
sequence length, then replay its bounded successor. The graph returns
checkpoint-dtype `logits` for every token in the chunk.

`import_exaone45_patch_stem_checkpoint` imports EXAONE 4.5's biasless vision
patch projection from the original parent. Pass Float32 `pixel_values` as
flattened channel/time/height/width rows from the processor; `patch_embeddings`
preserves row order and checkpoint precision.
`import_exaone45_merger_checkpoint` imports the vision merger from
the original parent checkpoint. Feed `patch_hidden_states` in checkpoint dtype
as `[blocks, spatial_merge_size², vision_width]`, with row-major patches within
each block. `pooler_output` keeps the supplied block order and has
`vision_config.out_hidden_size` columns.
`import_exaone45_vision_checkpoint` accepts either a standalone
`Exaone4_5_VisionModel` or the original multimodal parent. The patch stem
and merger also accept either layout. The tower composes those stages with
the original grouped-QKV transformer. Use `prepare_inputs` with processor
`grid_thw`, the patch tensor shape and a dense attention element budget.
Pass finite, original-order Float32 `pixel_values` and the five returned
Int64 metadata tensors. The graph returns `last_hidden_state` in window order
and `pooler_output` in original merge-block order.

Released vision check: Native CPU without optional fusions and Transformers
5.27.1 (PyTorch 2.9.1 CPU, eager attention) ran the full 28-layer BF16 tower
from `LGAI-EXAONE/EXAONE-4.5-33B` at revision
`570aa4b15a4f45ba1133072b45f50198f6e3b4fd`. The comparison used 44
deterministic prepared patches across two unequal grids, crossing a window
boundary. Relative L2 error was 0.484% for `last_hidden_state` and 1.256%
for `pooler_output`; cosine similarity was 0.9999883 and 0.9999213,
respectively. This is a prepared-patch comparison, not bitwise equality
or image-to-text validation.

`import_exaone45_text_checkpoint` imports the main causal decoder and an
embedding graph. Pass vision `pooler_output` as packed `image_features` or
`video_features` in placeholder order, with zero rows for absent modalities.
The embedding graph produces `inputs_embeds` for the decoder, which uses
ordinary sequence positions and the shared KV state contract. Processor,
tokenization, generation orchestration, and the MTP sidecar are separate.

`import_qwen3_5_vision_checkpoint` imports standalone and parent packed vision
towers for Qwen3.5 and Qwen3.5-MoE with scalar patch sizes, using the same input
layout and outputs described below. It does not compose the text and vision graphs.

`import_qwen4_vision_checkpoint` imports the packed vision tower from Qwen4,
Qwen4-MoE, or Qwen4-Exp standalone or parent checkpoints with scalar patch
sizes. Pass Float32 CTHW patch rows in merge-block order and Int64 `grid_thw`,
after checking the geometry and attention budget with `layout.validate_inputs`.
The original stored dtype is retained for weights and returned patch and merger
features. This interface does not import the parent text decoder or media fusion.

`import_nemotron_rotary_audio_checkpoint` imports the Nemotron 3.5 Transcribe
ASR, diarization, or word-timestamp feature transformer from a standalone or
parent checkpoint. The parent defaults to ASR; choose another tower with
`NemotronRotaryAudioPorts::component`. These graphs consume Float32 mel frames
or encoder embeddings, retain original weight storage, and return final
features. They do not perform transcription, speaker assignment, or CTC
timestamp decoding.

`import_nemotron_speaker_fusion_checkpoint` imports the normalization and
speaker-fusion stage of Nemotron 3.5 Transcribe from standalone audio or
parent weights with the original nested `audio_config`. Supply `asr_states` as `[batch, encoded_frames,
hidden]` and `diarization_logits` as `[batch, encoded_frames *
frames_per_feature, speakers]`, both in the returned Float32 or BFloat16
dtype. The graph averages speaker probabilities before thresholding,
returns fused `last_hidden_state`, and forwards the original inputs.
It does not assemble ASR chunks or produce the diarization logits.

`import_muse_vision_checkpoint` imports Muse Spark and Glimmer vision towers.
Pass Float32 raster-order `pixel_values` and the layout tensors from
`layout.plan`. The merged `last_hidden_state` in checkpoint dtype can feed
the Muse projector; the vision graph does not load the text decoder.

`import_muse_vision_projector_checkpoint` imports the Muse Spark and Muse
Glimmer post-vision adapter from original parent SafeTensors. Feed encoded
image or video rows as `image_features` in the returned dtype. The graph
returns normalized language-width `projected_features` without running
the vision tower or text decoder.

`import_muse_spark_audio_checkpoint` imports the Muse Spark waveform tower
from standalone or parent SafeTensors. Pass preprocessed mono `input_values`
as `[batch, samples]` in the returned Float32 or BFloat16 dtype. Every chunk
must be a nonempty multiple of `samples_per_token`. The streaming graph
takes opaque `past_waveform.{stage}.{block}` ports and returns the matching
`present_waveform.{stage}.{block}` successors for kernels wider than one.
Seed each `history` field with zeros of the declared dtype and shape
`[batch, channels, kernel - 1]`. Use `NativeStateGraph::lower` and its port
map for tensor sessions. The stateless graph pads its own beginning.
Only waveform features are imported from a parent model.

`import_glm_image_vq_encoder_checkpoint` imports standalone `GlmImageVQVAE`
latent encoding from original Float32 SafeTensors. Feed NCHW `hidden_states`
(latent features, not RGB); the graph returns the input features, quantized
features, flat batch-height-width `image_tokens`, and scalar `embedding_loss`.
This route does not import the parent GLM Image model or decode pixels.

`import_idefics3_connector_checkpoint` imports Idefics3's original
bias-free post-vision-tower projection. Pass `vision_features` as
`[images, side, side, vision_hidden_size]` with a positive side divisible
by the configured `scale_factor`. It packs each patch group in row,
column, channel order and returns `projected_features` as
`[images, (side / scale_factor)^2, text_hidden_size]` in the checkpoint
dtype. The vision tower, image-token splicing, and text decoder are not
part of this component.

## Offline trajectory prediction

`import_decision_transformer_checkpoint` imports original Float32
`DecisionTransformerModel` weights. Supply batch-one `states`, `actions`,
`returns_to_go`, Int64 `timesteps`, and Int64 binary `attention_mask` for
the same nonempty trajectory. The graph returns `last_hidden_state`,
`state_preds`, `action_preds`, and `return_preds` from a full causal pass.
The reported `max_steps` counts trajectory steps, not interleaved tokens.
No rewards, external cache, or environment interaction are part of the graph.

## Audio spectrogram transformer

`import_ast_checkpoint` imports AST features or raw audio classification
logits from original SafeTensors. Pass preprocessed `input_values`
`[batch, frames, mel_bins]` at the checkpoint's fixed spectrogram geometry.
When requested, `attention_mask` has shape `[batch, patches + 2]`, including
the CLS and distillation tokens, with one/zero key visibility. The feature
graph returns the full sequence and pooled prefix features. Preprocessing
and class selection are external.

## Audio codecs

`import_dac_decoder_checkpoint` imports the DAC waveform decoder from dense
Float32 SafeTensors. `DacDecoderInput::Codes` selects a nonempty prefix of
codebooks and accepts Int64 `audio_codes` `[batch, codebooks, frames]`.
`DacDecoderInput::QuantizedRepresentation` instead takes Float32
`quantized_representation` `[batch, hidden_size, frames]`. Both return
Float32 `audio_values` `[batch, samples]`. Each transpose convolution
preserves the source's odd-stride geometry: a stage with stride `s`
produces `input_frames * s - (s % 2)` samples. The caller handles final waveform
trimming.

`import_dac_encoder_checkpoint` accepts mono Float32 `input_values`
`[batch, 1, samples]`, at least the reported `minimum_samples`. Select a codebook
prefix or leave it unspecified to use every codebook. It returns Int64
`audio_codes` `[batch, codebooks, frames]`, Float32 `quantized_representation`
`[batch, hidden_size, frames]`, and Float32 `projected_latents`
`[batch, codebooks * codebook_dim, frames]`. A stage of stride `s` produces
`floor((input_samples + (s % 2)) / s)` frames. The graph preserves the
source's L2-normalized residual code search, but does not compute training loss.

`import_encodec_encoder_checkpoint` exports one chunk of EnCodec encoding.
Supply Float32 `input_values` as `[batch, channels, samples]`, with caller
padding already zeroed. Select a supported bandwidth in kb/s or omit it
for the checkpoint's default. The graph returns Int64 `audio_codes` as
`[batch, codebooks, ceil(samples / hop_length)]` and the matching
`audio_scale` for a normalized checkpoint. The importer reports the model's
chunk length and stride when configured; it does not schedule chunks.

`import_encodec_decoder_checkpoint` imports the EnCodec decoder from Float32
SafeTensors, including causal weight-normalized and centered
time-group-normalized checkpoints. Select a nonzero prefix of the
checkpoint's codebooks and pass `audio_codes` as Int64 `[batch, codebooks,
frames]`. The graph returns per-chunk Float32 `audio_values` with shape
`[batch, channels, frames * hop_length]`, starting each invocation with
fresh recurrent state. The caller handles chunk overlap-add and
final trimming. For `normalize=true`, supply the encoder's corresponding
Float32 `audio_scale` as `[batch, 1]`. Time-group normalization includes the
uncropped transpose-convolution samples, matching the source stereo profile.

## Vocoding

`import_higgs_audio_v2_decoder_checkpoint` imports waveform synthesis from
the original Float32 Higgs Audio V2 tokenizer. Feed Int64 `audio_codes` as
`[batch, codebooks, frames]`, using the full source codebook stack or a
selected prefix. The graph returns unclipped mono `audio_values` as
`[batch, 1, frames * hop_length]`.
`import_higgs_audio_v2_quantizer_checkpoint` produces these codes from
aligned Float32 `acoustic_latents` and `semantic_latents` shaped
`[batch, channels, frames]`.
`import_higgs_audio_v2_acoustic_encoder_checkpoint` supplies the acoustic
latents from Float32 mono `input_values` shaped `[batch, 1, samples]` at the
checkpoint's sample rate. When unpadded acoustic and semantic frame counts
differ, apply the source's zero padding of `hop_length / 2` per side before
running the acoustic graph. `import_higgs_audio_v2_semantic_readout_checkpoint`
consumes the original HuBERT `hidden_states` stack as `[batch, layers + 1,
frames, hidden]`, including the input to the first transformer block. It
averages the taps, decimates frames, and runs the learned convolutional
adapter to produce `semantic_latents` for the quantizer.
`import_higgs_audio_v2_hubert_checkpoint` supplies that stack from the
original nested HuBERT weights. Resample the mono waveform to the semantic
sample rate (16 kHz for the release), pad 160 zeros on each side, and pass
Float32 `input_values` shaped `[batch, samples]`. Resampling and text/audio
generation remain caller-owned.

`import_hifi_gan_checkpoint` imports Float32 SpeechT5 and FastSpeech2-Conformer
HiFi-GAN generator weights from dense SafeTensors. It accepts current and
original `hifigan` configs and can extract the vocoder from a paired
`FastSpeech2ConformerWithHifiGan` checkpoint. Pass Float32
`spectrogram` as `[batch, frames, mel_bins]` in the checkpoint's log-mel
format. It returns `waveform` as `[batch, samples]`, with exact sample-count
geometry and the sample rate when specified by the checkpoint or its family
default. The text-to-mel model and PyTorch
`.bin` loading are outside this route.

## Log-mel towers

`import_audioflamingo3_encoder_checkpoint` imports the AudioFlamingo3 acoustic
tower from standalone or parent SafeTensors using the tower's original dtype.
Feed `input_features` as `[batch, mel_bins, mel_frames]` and Int64 binary prefix
`input_features_mask` as `[batch, mel_frames]`, with at least one valid frame in
every example. The graph masks attention keys and averages pairs before final
normalization. `last_hidden_state` includes padded pooled rows.
`import_audioflamingo3_projector_checkpoint` imports the released two-layer
adapter separately. Feed the pooled rows as `audio_features` in the
projector's dtype and pass the same `input_features_mask`. It returns packed
`projected_features` in batch order, dropping rows beyond each valid length.
`import_audioflamingo3_text_checkpoint` imports a separate embedding graph
and the nested Qwen2 decoder. Pass the adapter dtype at import, then feed
`input_ids` and exactly one packed feature row per `audio_token_id`
placeholder to the embedding graph. Pass its Float32 `inputs_embeds` and
explicit `position_ids` to the decoder and feed back its declared KV state.
Ordinary decode passes an empty feature tensor. Tokenization, audio
preprocessing, and token selection remain caller-owned.

`import_moss_transcribe_diarize_audio_checkpoint` imports the exact-GELU
`moss_transcribe_diarize_audio` tower, either standalone or from the nested
audio weights of a `moss_transcribe_diarize` checkpoint. It preserves the
original SafeTensors dtype and accepts the published parent config without
loading any Python code. Supply unmasked `input_features` shaped
`[batch, mel_bins, 2 * max_source_positions]` in the tower dtype.
`last_hidden_state` is the output before frame merging and projection.
`import_moss_transcribe_diarize_projector_checkpoint` takes those untrimmed
rows as `audio_features` and the original Int64 `input_features_mask`, one
row per chunk. Pass chunks in source sample/chunk order. The projector
rounds each valid prefix up to a group, retains the corresponding encoded
tail rows, and returns packed `projected_features`.
`import_moss_transcribe_diarize_text_checkpoint` imports the placeholder
embedding graph and tied Qwen3 decoder. Supply one packed feature row per
audio placeholder, then pass `inputs_embeds`, explicit `position_ids`, and
KV state to the decoder. For ordinary decode use an empty feature tensor.
Callers own preprocessing, tokenization, token selection, and transcript parsing.

## Gemma 4 standalone vision

`import_gemma4_vision_checkpoint` imports a standalone `Gemma4VisionModel`
with biasless projections and Float32 or BFloat16 weights. When configured,
original scalar bounds clamp activations before and after each projection.
Both `axial` and the older Gemma 4 vision `default` label select the same
axial RoPE. Pass
processor-patchified Float32 RGB values in `[0, 1]` as `pixel_values`, and
Int64 XY pairs as `pixel_position_ids` (`[-1, -1]` pads). Validate inputs
against separate attention and pooling budgets before running. The packed
`last_hidden_state` uses checkpoint precision; optional learned standardization
runs in Float32 before the final cast. Kernels larger than one return pooled
rows. Kernel one matches the pinned Transformers behavior: it selects only
zeroed padding rows (then standardizes them if configured), yielding no rows
for an unpadded image. Parent generation checkpoints are not accepted by this route.

## EmbeddingGemma 2 text tokens

Use `import_encoder_checkpoint` for `embedding_gemma2_text` or for the
original `embedding_gemma2` parent's text tower. Supply batch-one text
`input_ids` and a binary `attention_mask`. The graph returns projected
per-token features in Float32 using the original checkpoint tensors.
For the published sentence model, `import_embedding_gemma2_sentence_checkpoint`
reads the original Transformer, mean-pooling, and normalization sidecars
and returns an L2-normalized `sentence_embedding`. Include prompt tokens in
the input and keep their mask bits set, as the checkpoint specifies.
`import_embedding_gemma2_media_projector_checkpoint` imports the audio or
shared image/video connector separately. Feed valid, selected tower rows as
`media_features` in the returned dtype; `projected_features` returns
text-width rows. For multimodal sentence embeddings, pass those rows to
`import_embedding_gemma2_media_sentence_checkpoint` as `image_features`,
`video_features`, or `audio_features`, one row per matching placeholder in
token order. Supply a zero-row tensor for unused modalities. Media towers
and preprocessing remain separate. `import_embedding_gemma2_vision_pool_checkpoint`
builds the weightless spatial readout for the released vision profile. Validate
the input coordinates and pooling budget with `validate_inputs` before running.
It pools XY-indexed patch states into packed rows for the vision connector.
`import_embedding_gemma2_vision_stem_checkpoint` imports the patch projection
and learned XY positions. It takes Float32 RGB patch rows in `[0, 1]` and
Int64 `pixel_position_ids`, returning `patch_embeddings` in the original dtype.
`import_embedding_gemma2_vision_encoder_checkpoint` takes those patch
embeddings and the same XY positions, returning `patch_hidden_states` for
the spatial pool. Validate the dense attention budget before running.
`import_embedding_gemma2_vision_tower_checkpoint` combines these three stages:
pass `pixel_values` and `pixel_position_ids` once and feed its packed
`last_hidden_state` to the vision connector as `media_features`. Call the tower's
`validate_inputs` with both the attention and pooling element budgets first.
`import_embedding_gemma2_audio_stem_checkpoint` imports the two-layer
audio subsampler. It takes Float32 log-mel `input_features` and Bool
`input_features_mask`, emitting checkpoint-precision `audio_embeddings`
and a reduced Bool `audio_attention_mask`.
`import_embedding_gemma2_audio_readout_checkpoint` projects final transformer
states with the original biased Linear and packs rows selected by that mask,
in batch/frame order. The packed `media_features` feed the audio connector.
`import_embedding_gemma2_audio_conv_checkpoint` imports a selected audio
block's offline causal GLU convolution and residual. It accepts
`audio_hidden_states` in checkpoint precision and returns
`convolved_audio_states`. `import_embedding_gemma2_audio_feed_forward_checkpoint`
imports either the pre-attention or post-convolution feed-forward residual.
The post-convolution route also applies the layer's final clip and norm.
`import_embedding_gemma2_audio_attention_checkpoint` imports a selected
layer's chunk-relative attention and residual. Feed the pre-attention
feed-forward output and reduced Bool `audio_attention_mask`. Projected
key and value context is windowed by the original chunk geometry.
`import_embedding_gemma2_audio_encoder_checkpoint` assembles all audio
transformer blocks in one graph. Pass `audio_embeddings` and the reduced Bool
`audio_attention_mask` from the subsampler, then feed `audio_hidden_states`
and the same mask to the audio readout. The per-stage imports remain available.

## Descriptor matching

`import_lightglue_assignment_checkpoint` imports the learned assignment of
one LightGlue layer. Supply Float32 `descriptors` as
`[pairs, 2, keypoints, descriptor_dim]`, and a Bool `mask` if requested.
`matches` and `matching_scores` refer to the supplied rows, not the original
unpruned keypoint indices. This does not run detection or the matching transformer.

## Decision readout

`import_tiny_jev_checkpoint` builds one graph from the original
[Tiny-Jev](https://huggingface.co/lostargon/Tiny-Jev/tree/62449fb3272d68fb8c8fe8a33082566643a76d0b)
configuration and SafeTensors. It keeps the BF16 Qwen3 parameters and FP32
scalar head. No checkpoint Python runs. Feed one unpadded Int64
`input_ids [1, tokens]` prompt, Int64 `opt_positions [1, options]` and Bool
`opt_mask [1, options]`. The only output is Float32 `logits [1, options]`.
The model computes a full causal pass without a vocabulary projection or
persistent KV ports. The caller formats the prompt using the returned
`cue` and `opt_token` with the original tokenizer. Enforce the returned
`max_sequence_length` and any smaller application limit before running.

`import_tiny_jev_decision_head_checkpoint` maps just the two scalar head
tensors when a caller already has hidden states. Supply Float32
`last_hidden_state [batch, tokens, hidden]`, Int64 `opt_positions [batch, options]`
and Bool `opt_mask [batch, options]`. Use the zero-based index of the final
cue token immediately before each marker. Each row must have at least one
valid position. Apply softmax over the last axis of `logits [batch, options]`
once. Logits already include temperature scaling and masked entries are −∞.

Check both the isolated projection and the complete refund prompt with
the unmodified config and weights in `NXRT_TINY_JEV_DIR`.

```sh
bazelisk test //:onnx-transformers-importer-test-bert_native \
  --test_env=NXRT_TINY_JEV_DIR --test_arg=--ignored \
  --test_arg=tiny_jev_published_
```

`import_jev_decision_head_checkpoint` imports a consolidated `JevForDecision`
projection or the original JEV-9B `judge_config.json` and `head.safetensors`
sidecar. Feed batch-one Float32 `last_hidden_state`, one-based `marks`,
`num_options`, and `question_type_ids` (`noul`, `choice`, `score`). The graph
returns flat option logits in question order. It does not run the
backbone, apply LoRA adapters, or format prompts.

## Encoder-decoder generation

`import_whisper_checkpoint` imports a Float32 `WhisperForConditionalGeneration`
checkpoint as a log-mel encoder and a cached text decoder. Pass
`last_hidden_state` from the encoder to `encoder_hidden_states`; the decoder
reads all encoded audio rows and returns logits for the new target tokens.
Supply a decoder mask for the full cached prefix and new tokens, and feed
back the declared self-attention K/V tensors. The caller handles audio
preprocessing, language/task prompts, timestamp policy, and token selection.
Explicit position overrides for long-form decoding are not supported.

`import_absolute_seq2seq_checkpoint` imports tied Float32 conditional-generation
checkpoints for BART, mBART, PLBART, prompt-free MVP, BlenderBot, BlenderBot
Small, and Pegasus as an encoder and cached decoder. It retains each family's embedding normalization
order and original position tables, including the frozen sinusoidal tables
in Pegasus. The same API accepts tied Float32 `M2M100ForConditionalGeneration`
checkpoints, including dense NLLB with `model_type: "m2m_100"`. M2M100 has
no stored position table: the graph generates sinusoidal positions from
non-padding token IDs in each chunk and the physical length of the cached
prefix, independently of the attention mask. The caller supplies language
control tokens; NLLB-MoE is not supported by this profile.

`MarianMTModel` supports shared tied vocabularies and separate source/target
vocabularies with a tied or independent output head. Use `vocab_size` for
encoder inputs and `decoder_vocab_size` for decoder inputs and logits.
The importer retains any saved sinusoidal position table and generates it
with standard ONNX only when the checkpoint omits it.

If a config does not specify a decoder start token and the
architecture has no default, the caller supplies the start sequence.
For PLBART translation, supply the target-language token when no start
token is configured. Learned MVP prompts are not supported.
Pass the original encoder
attention mask alongside its hidden states. The target mask spans the cached
prefix and new tokens; the decoder exposes typed self-attention K/V feedback
and emits logits only for the new tokens. Cross-attention reads the encoder
outputs without retaining a separate cross-attention cache.

`import_t5_encoder_checkpoint` and `import_t5_encoder_batch` accept
standalone `T5EncoderModel` and `UMT5EncoderModel` checkpoints. When both
default weight files are absent, a declared float16 or bfloat16 dtype also
accepts the corresponding Diffusers variant (for example,
`model.fp16.safetensors` or `model.safetensors.index.fp16.json`). Both take
Int64 token IDs and attention masks. UMT5 defaults to gated GELU and
requires a separate relative position bias table in each block. T5 uses
the first block's table throughout the encoder.

`import_encoder_decoder_checkpoint` exports two opset-29 graphs for
`T5ForConditionalGeneration` and `MT5ForConditionalGeneration` SafeTensors
checkpoints. It supports ReLU and
the T5 v1.1 `gated-gelu` profile, which applies tanh-approximated GELU to
`wi_0` before multiplying by `wi_1`.
Supply a positive `context_limit` if the config has no `n_positions`. The
batch-one encoder takes Int64 `input_ids` and `attention_mask` and returns
Float32 `hidden_states`. Pass those states as `encoder_hidden_states` and the
same mask as `encoder_attention_mask` to the decoder. A nonzero mask value
marks a visible encoder key. Supply unpadded target `input_ids` and empty
self-attention KV on the first call; feed the returned KV back for subsequent
calls. The decoder returns raw Float32 `logits`. Original T5 applies
`1 / sqrt(d_model)` before the tied head. T5 v1.1 disables this gain with
legacy `tie_word_embeddings: false` or `scale_decoder_outputs: false`.
Multilingual mT5 defaults to `gated-gelu` and always uses unscaled logits.
An unscaled checkpoint uses a distinct saved `lm_head.weight` when present,
or the shared embedding otherwise. The decoder does not cache cross
projections or take a decoder padding mask.

Keep each graph with its returned store. Both stores retain the same original
SafeTensors mapping for `shared.weight`; explicitly saved tied aliases must
be byte-identical. PyTorch `.bin` checkpoints are not admitted.
