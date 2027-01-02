# onnx-diffusers-importer

## Export one component

`ComponentGraph::into_transformer()` and `into_video_decoder()` produce
checked V3 products. The `main` program invokes one graph, registered as
`transformer` or `vae`, with its original input and output names. The caller
owns scheduling, preprocessing and state outside that graph. Use
`nxrt_model_io::program::write` for directory or archive publication and
select `TensorEntry::Program("main".into())` through the application SDK.
For a by-name directory, supply [component weight bindings](../../specs/inference/AUTHORING.md)
through `program::Inspection` before preparation.

## Export a local pipeline

```sh
nxrt import ./pipeline --package-dir image-pipeline --latent-height 64 --latent-width 64 --steps 20 --guidance-scale 7.5
```

SD3, SD3.5, AuraFlow, PixArt Alpha and Sigma, Latte and DiT export V3
programs. Use `seeded` for graph-generated noise and `supplied` for a noise
tensor. An edit export makes editing the default. Select `--workflow text2image`,
`class2image` or `text2video` for generation from the same package. RGB edit
exports also expose `latent2image` or `latent2video` to bypass the encoder.
The CLI selects the matching program suffix from `--seed` or `--noise`.
Rust callers can select the full name, for example `text2image_seeded`, and
bind tensors by name. Each prompt interface encodes one tower's inputs.
Latte uses `batch` for the requested frame count and `output_frames` for
a decoded subset. The CLI exposes these as `--frames` and `--output-frames`.

The CLI routes unconditional `DDIMPipeline` and `DanceDiffusionPipeline`
snapshots through `import_diffusers` with checkpoint defaults, no text
controls and `NoiseInput::Supplied`. Use `--motion-dir` and `--frames` to
select `import_animatediff` with checkpoint precision. See the
[CLI examples](../nxrt-cli/README.md#video-frames-and-audio).

The CLI calls `import_diffusers` for supported SD, SDXL, SD3, SD3.5, AuraFlow, FLUX, PixArt, Latte and Stable Audio snapshots
with tokenizer assets and a choice of seed or explicit noise.
For SD and SDXL still images, omit either or both
latent dimensions to use the corresponding UNet `sample_size` defaults
(square integer or height/width pair). Supply missing axes explicitly in
latent cells before VAE decoding. Dynamic FLUX exports default each omitted axis to 128 latent cells.
Fixed grids always require both axes.
The CLI defaults to 20 steps. The output limit is 67,108,864 pixels across the batch. For FLUX, SD3 and SD3.5 with T5, AuraFlow, PixArt, Latte and Stable Audio, `--t5-tokens`
sets a default at import or overrides the padded length for one request.
For dynamic SD, SDXL, SD3, SD3.5, AuraFlow, PixArt and Latte prompt packages,
`--guidance-scale` sets a default that each request may override.
FLUX accepts a finite scale only when its transformer declares guidance embeddings.

The export step count is the default for the optional INT64 scalar
`steps`. Each request builds the full coefficient grid and derives its loop
bound in ONNX. Use 1 to 10,000 steps, subject to the training grid length
and configured offset. Skipped-PRK PNDM requires at least two steps and
adds a retry. Edits must retain at least one step at the requested strength.
The default is restored on the next request that omits this input.

On a guided pipeline the export value is the default for an optional
finite FP32 scalar application input. Override it per request on the same engine.
Clients can discover `steps` and `guidance_scale` by their `max_iterations`
and `guidance_scale` roles. The scheduler converts requested steps into
the actual number of denoiser evaluations.

```rust,ignore
// Start with a text prompt. A seed selects the graph's noise generator.
let request = request.with_input("seed", nxrt_model_io::Value::from_raw_bytes(
    42u64.to_le_bytes().to_vec(), &[], nxrt_model_io::DataType::Uint64,
)?);
// Guided SD and SDXL also accept negative text.
let request = request.with_negative_prompt("fog");
let request = request.with_input("steps", nxrt_model_io::Value::from_slice_i64(&[30], &[])?);
let request = request.with_input(
    "guidance_scale",
    nxrt_model_io::Value::from_slice_f32(&[5.0], &[])?,
);
let outputs = engine.run_pipeline_outputs(request)?;
```

Supply a finite value. These dynamic prompt packages default to 1 unless
overridden at export. Values above 1 enable classifier-free
guidance (CFG). At or below 1, only the positive rows reach the text encoders
and denoiser. Explicit token matrices for these packages always contain both
groups, negative first. The workflow selects rows before text encoding.
Batch admission reserves the token budget for both groups.
Fixed profiles retain their exported layout and expose the input only
when guidance is enabled. Dynamic FLUX shares one distilled guidance value across images.
For transformers with guidance embeddings, the default is 3.5 for text generation
and 7 for editing. An edit package retains 3.5 for its `text2image` program.
An explicit import scale sets both defaults. Request overrides affect only
the current call. This scalar controls a model embedding and never doubles
the batch for classifier-free guidance.

SD and SDXL still-image text and token workflows accept
optional scalar INT64 `width` and `height` in pixels. With a seed, omitted
axes default to the exported grid times the VAE expansion. With explicit
noise, omitted axes follow the tensor and supplied axes must agree with it.
Both dimensions must be positive multiples of the VAE expansion. The
exported pixel limit covers the whole batch. SDXL derives original and
target sizes from the request and uses a zero crop.

Dynamic SD and SDXL text and token packages accept an optional positive INT64 scalar `batch`
(role `batch_size`). Explicit noise determines the batch when omitted.
With a seed, B positive rows or 2B negative-first rows determine B according
to the package layout. A single positive row or pair broadcasts to all
images and uses the export default when no size is requested. Both towers must agree and explicit sizes must match.
The limit is 1,048,576 padded tokens per tower across both groups, in
addition to the pixel budget. One Philox draw spans the full NCHW tensor.

Dynamic FLUX text and token packages also accept `batch`. They encode
one CLIP row and one T5 row per request. Each image uses independent
noise. Explicit noise supplies the batch size unless specified, in which
case both must agree. Seeded requests default to the exported batch size.
The batch times the package T5 capacity must fit 1,048,576 tokens.

SD3, SD3.5, AuraFlow and PixArt Alpha and Sigma raw prompt packages accept
`--batch` with the same seed and noise rules as FLUX. They encode the prompt
once and repeat the conditioning for each image. The joint token capacity
times the exported prompt group count times the batch must fit 1,048,576
tokens. The pixel budget covers all images together.

AnimateDiff uses the same batch control for ordered frames. In dynamic
packages the UNet denoises the entire clip together. A second workflow
loop runs the spatial VAE and optional checker in bounded batches of
selected frames. It appends RGB frames and any checker decisions
in order along axis zero. The caller receives the complete clip.
Frame walks and explicit stream profiles retain their exported dimensions.

`--model-format binary|textproto|json` applies to every graph. Use
`--exclude-weights` to supply SafeTensors by name per graph when loading.
The two text encoders may have overlapping names, so bind each to its
own checkpoint. This package needs the caller's bindings to run.
For example, place the original CLIP SafeTensors file in the portable
variant directory and add the following entry to `graph_weights` in
`inference_metadata.json` for binary graphs.

```json
{
  "clip.onnx": [{"path": "clip.safetensors", "format": "safetensors"}]
}
```

Repeat for each learned graph using its exported filename. For RGB edits,
bind both `encoder.onnx` and `vae.onnx` to the same VAE SafeTensors file.
Each graph selects its own tensors by name from that file. Policy graphs
such as the sampler do not require checkpoint bindings. For concurrent
invocation-local Native Host workflows, call `Engine::invocation_worker_factory()`
on the loaded workflow and `build_worker()` on each additional owner thread.
Each worker has its own sessions and shares immutable initializer stores.
This includes Host I/O component plugins configured via `WorkflowPlugins`
(the CLI's `--component-plugins`). The `native-cpu` prefix identifies the
Host execution path. Check the component assignments in
`execution_provider_status()` on each worker to verify accelerator routing.
Dedicated device execution and persistent kernel state are excluded from
this factory.

## Inspect a snapshot

Inspect an immutable local Diffusers snapshot in Rust. The inspection API
reads configuration files only. It never downloads models, runs Python or
maps weights. A successful inventory does not prove inference support.

```rust,no_run
use onnx_diffusers_importer::{inspect_diffusers, Limits, Role};
use std::path::Path;

let model = inspect_diffusers(Path::new("snapshot"), Limits::default())?;
println!("{:?} {}", model.pipeline, model.components[&Role::Denoiser].class);
# Ok::<(), anyhow::Error>(())
```

| Pipeline | Denoiser | Sequence conditioning | Latent input |
| --- | --- | --- | --- |
| Stable Diffusion | Conditional UNet | CLIP hidden states | VAE channels |
| Stable Diffusion XL | Conditional UNet | Concatenated CLIP hidden states | VAE channels |
| FLUX | Transformer | T5 hidden states plus separate CLIP pooled input | Four times VAE channels |

Supply materialized component directories and regular JSON files. The caller
must keep the snapshot immutable. Symlinked members, custom code and unknown
pipeline declarations are rejected. The inspector records declared safety
and watermark requirements. The assembled workflow handles supported safety
processing and rejects a required watermark.

Use `model.inspect_weights(Role::Denoiser, Some("fp16"), WeightLimits::default())`
to pin the exact component files and inspect bounded tensor headers. Passing
`None` selects the unsuffixed checkpoint. An ambiguous single-file and indexed
layout fails. Variant names select files and never control arithmetic or rewrite
storage. Call `admit` with the application mapping authority on the returned
inventory to map its original handles. Tensor bytes borrow those mappings.

## Conditional UNet component

Call `model.import_unet(variant, weight_limits, graph_limits, admission)` for a
validated SD or SDXL denoiser. Supply a mapping authority and explicit Mobius
graph budgets. Pass the result's `graph` and `weights.keyed_files()` together
to the session builder. Storage must have one floating dtype across the UNet
(F16, BF16 or F32). The importer keeps original layouts and rejects unused
parameters before requesting bulk mappings.

The component predicts `noise_pred` for a single model evaluation. Supply
`sample` in NCHW, `encoder_hidden_states` in batch, sequence, channel order,
and an F32 `timestep` vector with one coordinate per batch row. SDXL also
takes projected `text_embeds` and six F32 `time_ids` per row (original height
and width, crop top and left, target height and width). Supply samples and
text in the checkpoint dtype. Scheduling, classifier-free guidance, text
encoding, decoding and safety checks belong to the enclosing workflow.

## Decode-only AutoencoderKL

`model.import_decoder(variant, weight_limits, graph_limits, admission)` returns
a component and its latent contract. Supply NCHW `latent` values after applying
`latents / scaling_factor + shift_factor` in the workflow. The `image` output
is raw NCHW decoder output. The workflow applies final image normalization.
Only SD 1.x can omit the scaling factor in this profile. FLUX requires an
explicit shift. FP16 checkpoints requesting upcast use FP32 graph arithmetic
while retaining FP16 source storage.

The importer skips the encoder namespace and enabled encoder-side quantization
projection. Every other weight must be used. The decoder accepts either the complete
`to_q`, `to_k`, `to_v`, `to_out.0` set or the original SD 1.5
`query`, `key`, `value`, `proj_attn` set. Mixed layouts fail validation.

## Prompt preparation

Call `import_diffusers(root, admission, options)` with `TokenPipelineOptions`
to include fixed-length tokenizer assets in the model artifact. CLIP accepts
a serialized BPE `tokenizer.json` or the pair `vocab.json` and `merges.txt`.
The default per-file configuration limit is 4 MiB. T5 accepts a Unigram `tokenizer.json` with
the standard trailing EOS template. If that file is absent, legacy
`T5Tokenizer` snapshots can supply `spiece.model` and a complete
`added_tokens_decoder` with contiguous, reverse-numbered extra IDs.
This path supports deterministic Unigram with identity or precompiled
`nmt_nfkc` normalization and standard SentencePiece whitespace handling.
The importer packages the resulting tokenizer with the model. The importer binds each application input
to its tower and packaged tokenizer in `preprocessing.text`. Pass
`GeneratePrompt::Text` to `run_pipeline_outputs` along with the noise input
described below. Each tower applies its own padding and truncation.
Dynamic SD, SDXL and AnimateDiff encode a shared prompt once per active guidance group,
then gather the resulting embeddings for each image or frame. Explicit token matrices keep
per-image conditioning. With guidance, the
first half contains the negative prompt, defaulting to the empty string.
When the source declares `force_zeros_for_empty_prompt`, dynamic dual-CLIP
text workflows skip encoding omitted negative rows. They supply zero token
features and zero pooled projections for those rows while retaining both
guidance groups for denoising. An explicit empty string still runs both towers
on the negative text.
Use `with_negative_prompt` or `nxrt generate --negative-prompt` to supply
it. Each tower encodes the same text with its own tokenizer. For different
prompts per image, supply complete token matrices and omit negative text.
Combining explicit matrices with a negative prompt fails before execution.
V3 programs with tokenizer assets expose one `pkg.nxrt.prompt_rows@1`
interface per tower and entry. Its required `layout` is `positive` for one
row or `negative_first` for a negative and positive pair. A fixed leading
dimension must match that count. A symbolic dimension also admits per-image
matrices subject to the program's geometry checks. Pass the selected adapter
names, prompt, optional negative prompt and tensor inputs to
`ApplicationModel::encode_prompts` before dispatch. Each adapter owns its
output names exclusively. For raw tensor calls bypass the adapters and
supply all declared token inputs and any presence flag directly.

Use `import_token_pipeline` for packages without tokenizer assets.
Dynamic spatial SD and SDXL token imports return `DiffusersExport::Program`.
Publish that product with `nxrt_model_io::program::write`. Select the
`seeded` or `supplied` tensor entry with `ApplicationModel::open_tensors`.
Both accept `input_ids` and SDXL also requires `input_ids_2`. A single group
of prompt rows can serve the whole batch. With guidance enabled each negative
group precedes the positive group. An RGB edit package also exposes the
`latent2image_` and `text2image_` peers with either noise source. A latent
edit package exposes the generation peers without a VAE encoder. Use the
direct projection to request normalized RGB and the optional checker flags.

## Token-conditioned reference workflow

`import_token_pipeline(root, admission, options)` assembles a portable model
with a CLIP text encoder, conditional UNet, deterministic scheduler, decode-only
VAE and RGB normalization. Unclipped DDIM and discrete Euler support both
`epsilon` and `v_prediction`. The sampling graph folds velocity conversion
into the state and prediction gains before the denoising loop. DDIM with
`v_prediction` supports `rescale_betas_zero_snr` including a pure-noise
start with trailing spacing. Epsilon DDIM and Euler require positive
signal and reject this rescaling. Skipped-PRK
PNDM requires `epsilon`. SD and SDXL accept F16,
BF16 and F32 checkpoints for the UNet and VAE. Scheduler state and
normalized RGB stay in FP32. Boundary casts adapt activations to the
component arithmetic, including the VAE upcast policy. Original weight
storage stays unchanged.
All components use the unsuffixed checkpoint. The caller supplies pretokenized prompts.

- Provide `input_ids` as fully padded int64 CLIP rows at the encoder context
  length. The mask is all ones. For guidance, provide all negative rows
  followed by all positive rows. Use `guidance_scale: None` for positive only.
  For dynamic SD and SDXL token workflows, `Some(scale)` enables a paired
  layout with a request-time scale. Even with CFG disabled at scale 1 or
  below, supply both groups. The graph selects positive rows before CLIP.
- With `NoiseInput::Supplied`, provide a scalar `seed` or FP32 NCHW `noise` for the original batch at latent resolution.
  The workflow initializes it once, reads actual timesteps from the schedule
  and carries only the original batch between iterations.
- Read `image` as FP32 NCHW RGB in [0, 1]. The output declares the image role and pixel range. Set `max_output_pixels` for the
  whole decoded batch. The step count is a request default.

The offline Native Engine regression serializes the assembled components,
copies each backing file once through the shared package writer, loads a temporary package
and checks every pixel against a two-step synthetic reference.

With skipped-PRK PNDM, N requested steps require N+1 denoiser evaluations.
The correction uses the initial sample, preserves the first prediction and
repeats the second model timestep. Three invocation-local history cells feed
the subsequent multistep estimates. When a checker is declared, the pipeline
requires its paired RGB feature extractor. It computes a quantized bicubic
center crop for the original projected CLIP vision tower, checks special
and ordinary concept thresholds and emits a Boolean `flagged` vector.
Only the checked full-resolution image is published. Flagged rows become
black, and other rows preserve their floating pixel values. The supported
profile uses FP32 checker computation with homogeneous FP32, FP16 or BF16
weights and requires equal scalar resize and crop sizes.

The metadata separates exact RGB preprocessing (`checker_crop`), projected
CLIP vision (`checker`) and filtering (`checker_decision`). The two learned
stages reference the same checkpoint. To accelerate the tower independently,
route `checker` to the desired provider and leave crop and decision on CPU.

For dynamic packages the checker builds bicubic sampling tables at the
requested size. The same checked package can process rectangular images
and changing batch sizes. Each source axis is limited to 65,536 pixels.
The output pixel budget also limits the number of square checker crops,
with capacity for at least the exported batch. For video, each position
in `flagged` corresponds to one ordered frame.

For SDXL, supply a second padded batch in `input_ids_2` with the same row
ordering and sequence length. Both towers contribute their penultimate
hidden states. The second also supplies the projected pooled embedding.
Original and target sizes both equal the decoded size, with zero crop.
Pretokenized guided calls require negative rows for both towers.
When the checkpoint declares `force_zeros_for_empty_prompt: true`, omitting
negative text zeros both negative hidden states and pooled projections.
Passing `with_negative_prompt("")` explicitly still encodes an empty string.
With this option, override both token matrices together or neither.

## Packed flow transformer

Use `import_flow_transformer` with the batch, T5 sequence length and spatial
patch grid. Rows and columns count 2×2 latent patches. Supply FP32 packed
`sample`, normalized `timestep`, T5 `encoder_hidden_states` and CLIP
`pooled_projections`. For checkpoints declaring `guidance_embeds`, provide
one `guidance` value per batch row. This reference graph uses FP32 arithmetic
with the original weight storage. Its `noise_pred` is the flow velocity.

For a dynamic FLUX text package, `t5_tokens` sets the default padded T5
length. Its optional INT64 scalar input has the `text_sequence_length`
role. Pass `--t5-tokens` to `nxrt generate` to override that default.
The maximum is the smallest of 512 and the declared encoder and tokenizer
limits. The tokenizer prepares a full-width matrix. The workflow preserves
the final EOS when truncating, builds the unmasked T5 input and uses its
length for both rotary positions and the split between text and image rows.

For dynamic `import_token_pipeline`, `t5_tokens` is an optional upper bound.
The width of the supplied T5 matrix determines the request length. Fixed
profiles require an explicit export length. Supply padded CLIP and T5 rows as `input_ids` and
`input_ids_2` respectively. The two context lengths are independent. Set
`guidance_scale` only for checkpoints declaring a guidance embedding.
Use the original batch for both text inputs and even latent height and width
for the NCHW noise. When the scheduler declares dynamic shifting, the
schedule graph derives the packed image length from the spatial axes of
the selected noise. It applies the checkpoint's shift interpolation at
request time. For `NoiseInput::Supplied`, request `height` and `width` in
pixels, aligned to twice the VAE expansion. Explicit noise determines omitted
axes. The packing graph computes the rotary tables once per request from
the actual rectangular patch grid. All steps reuse these tables.
The workflow packs once before FlowMatch Euler sampling
and unpacks once before scaling and shifting the decoder input. For SD and
SDXL, leave `t5_tokens` unset.

### Request-local seeded noise

The default CLI export, `NoiseInput::Supplied`, image and latent editing,
pixel DDIM and Dance Diffusion require exactly one of `noise` and `seed`.
Use a UINT64 scalar from 0 through 18446744073709551615. Its low and high
words form the Philox key, with a zero counter and stream label. Each
request starts fresh. Explicit noise bypasses the draw and shares the same
downstream workflow. Frame walks still require two noise endpoints.

Select `NoiseInput::Philox` at import to replace both inputs with a
`stream` input of type UINT32[6]. Use `PhiloxSeed::new(seed).root()` for
a fresh request. The word order is counter, label and seed, each low word
first. A single Philox4x32-10 draw fills the complete NCHW batch in row-major
order, using adjacent lanes for Box-Muller normal samples. The workflow
never retains or advances a stream across requests. Reusing a stream replays
the draw. Use distinct seeds or split labels for independent requests.

Transcendental rounding can vary by provider. Use identical supplied noise
when comparing implementations with different RNG algorithms.

## ControlNet

Supply a precomputed RGB edge or depth map. The CLI does not run a detector.

```sh
nxrt import ./sd15 --controlnet-dir ./sd15-canny --package-dir ./controlled --steps 20 --guidance-scale 7.5
nxrt generate ./controlled "a lake" --control-image ./edges.png --control-scale 1 --seed 42 --output lake.png
```

Use `import_controlnet` with a local Stable Diffusion base, a separate
RGB ControlNetModel directory, and `NoiseInput::Supplied`. Both checkpoints
must have matching encoder layouts and storage precision. This profile
supports single spatial ControlNets such as SD 1.5 Canny and Depth.

The importer returns `DiffusersExport::Program`. Publish it with
`nxrt_model_io::program::write`. Select `seeded` or `supplied` with
`ApplicationModel::open_tensors` and bind the prompt adapter's token rows,
a seed or latent noise and `control_image` as FP32 [B,3,H,W] in [0,1]. Supply the actual control map. The caller
computes edges or depth before the request. Optional FP32 scalar
`control_scale` defaults to 1. Zero removes the residual contribution.
The control image sets the requested batch and spatial dimensions.

The image encoder and control network share one checkpoint. The workflow
encodes the image once, arranges the feature rows for the current guidance
setting and reuses them throughout sampling. Each solver evaluation passes
the projected skip and middle residuals directly to the UNet in checkpoint
precision. The regular decoder and any declared checker still run.

## Inpainting

Use a grayscale mask with the same dimensions as the source. White selects
the area to repaint. Repeat each image option in matching order for a batch.

```sh
nxrt generate ./inpaint "a sailboat" --source-image ./lake.png --mask-image ./mask.png --strength 0.8 --seed 42 --output boat.png
```

For a nine-channel `StableDiffusionInpaintPipeline` or
`StableDiffusionXLInpaintPipeline`, pass a prompt, FP32 `source_image`
[B,3,H,W] in [0,1], FP32 `mask` [B,1,H,W] and a seed or latent noise to
the `seeded` or `supplied` V3 program. The token-only importer accepts
explicit CLIP rows. The text importer publishes an optional prompt
interface per tower. Values at or above 0.5 select pixels to repaint.
The mask and image must have matching batch and spatial dimensions.

The workflow encodes the masked image once using the VAE posterior mode.
At strength 1 it starts from noise. Lower strengths also encode the
unmasked source and mix it with noise at the first retained step.
Only the noisy latent is scaled by the scheduler. The binary mask and
masked latent stay fixed throughout denoising. The SD and SDXL defaults
are 1 and 0.9999 respectively. Both accept runtime `steps` and `strength`.
The four-channel inpainting variant that blends latents after each step
is unsupported.

## Editing RGB or an existing latent

Export with `--edit-strength` from a supported SD, SDXL, SD3, SD3.5, FLUX,
AuraFlow, PixArt Alpha, PixArt Sigma or DiT snapshot. For PixArt, DiT and
AuraFlow the importer composes the image pipeline with VAE encoding and
the scheduler's noise mixing rule. Precomputed caption profiles do not accept these
inputs. For Latte and AnimateDiff video editing, pass one source image
per frame or select `latent2video` for encoded frames.

Saved Diffusers image-to-image pipelines select RGB editing automatically.
The default strength is 0.8 for `StableDiffusionImg2ImgPipeline`, 0.3 for
`StableDiffusionXLImg2ImgPipeline` and 0.6 for `StableDiffusion3Img2ImgPipeline`
and `FluxImg2ImgPipeline`. The supported base model and scheduler restrictions
still apply. SDXL aesthetic score conditioning and IP-Adapter image
conditioning are unsupported. Use `--edit-strength` and `--steps` at import
to set package defaults. Override them with `--strength` and `--steps` on
each generation request without re-importing.

Each request derives the batch and image dimensions from its source.
The VAE expansion converts latent sizes to pixels. The optional `batch`,
`width` and `height` inputs must agree with the source, as must the shape
of any explicit noise. Sources are never broadcast, resized or cropped.
The same pixel, token and patch alignment limits apply as for generation.

Use `NoiseInput::ImageEdit { strength: 0.6 }` for an FP32 `source_image`
in [0,1] with shape [batch,3,height,width] at the decoded resolution.
Supply a `seed` or independent `noise` at latent resolution. The workflow normalizes
the input and uses the deterministic VAE posterior mean. Both directions
share the admitted original VAE files.

An RGB edit export also declares `latent2image` and a source-free workflow
(`class2image` for DiT, `text2image` for prompt pipelines) in the same
package. All three workflows use the same component registry and
weights. Both named workflows skip the VAE encoder. For `latent2image`,
pass `source_latent` in scheduler coordinates as described below.
The CLI reads it from a SafeTensors file with a tensor named `source_latent`.
Select the source-free workflow to omit the source and strength. Use the latent-only
export below when the source snapshot has no encoder weights.

Use `NoiseInput::Edit { strength: 0.6 }` with DDIM, skipped-PRK PNDM, discrete Euler, or flow
matching. DDIM supports leading, trailing and linspace spacing. For training
length N and S inference steps, trailing step i (zero-based) uses
`round((S - i) * N / S) - 1`. Trailing and linspace round to the nearest
integer with ties to even. The DDIM update uses
the training length divided by the requested steps, rounded down, as its
stride even when the gap to the next model time differs.
Euler supports leading, trailing and the default linspace spacing.
Linspace interpolates training sigmas at fractional timesteps before slicing the edit schedule. Supply an FP32 NCHW `source_latent` at latent resolution with a `seed` or
independent standard normal `noise` of the same shape. The source is already in scheduler coordinates
after applying the VAE shift and scale. The workflow adds noise at the first
retained coordinate before any packing. Neither edit mode needs a mask.

SD, SDXL, PixArt and DiT keep `floor(steps * strength)` steps. Skipped-PRK PNDM adds a
startup evaluation and starts with fresh history. FLUX, SD3, SD3.5 and AuraFlow skip the first
`floor(steps - steps * strength)` steps. For example, with seven steps
and strength 0.2, SD retains one step and FLUX retains two.

Both edit workflows expose an optional scalar FP32 application input
`strength` in (0, 1]. Changing it rebuilds the source/noise gains and
all retained coordinates from the requested step count. Overrides use
FP32 arithmetic before truncation. Supplying the exported default
or omitting the input preserves the original FP64 calculation at integer
boundaries. A request retaining zero steps fails before the loop.

## Video frame walks

Set `NoiseInput::FrameWalk` and use the batch as the ordered frame count
(2 to 4096, within the total pixel budget). Supply independent standard
normal `start_noise` and `end_noise` tensors of shape [1,C,H,W] and one
prompt row per frame, repeated for a fixed prompt. CFG still groups all
negative rows first. An ONNX stage mixes the endpoints with cosine and
sine gains over a quarter turn, preserving unit variance for independent
inputs. The `image` output declares the video role and [0, 1] range.
Read it as [frames,3,height,width] at an application-selected
frame rate. This is an image model animation technique. It adds no temporal
attention, optical flow or container encoding.

For SD and SDXL, `NoiseInput::AnchoredFrameWalk` uses the same input and
output layout. At each UNet self-attention layer, all frame queries attend
to keys and values from the first frame of their own guidance group. Text
cross-attention remains per frame. The first frame therefore influences
later frames, and changing the last endpoint cannot affect the first frame.
The joint FLUX transformer requires the ordinary frame walk.

## Dance Diffusion music and sound

Call `inspect_dance_diffusion(root, limits)` on a local
`DanceDiffusionPipeline` with a Fourier-conditioned `UNet1DModel` and
analytic `IPNDMScheduler`. Use the resulting inventory's `sample_rate()`,
`sample_size()` and `channels()` for the audio contract. Call
`import_pipeline(steps, weight_limits, graph_limits, admission)` to assemble
a V3 product. Its default `seeded` program takes a UINT64 scalar `seed`.
The `supplied` program takes standard normal FP32 `noise`. Both emit clipped
FP32 `audio` in [-1, 1]. Noise and audio have shape [1,channels,samples].
Each invocation starts with fresh solver history. Select a program with
`ApplicationModel::open_tensors` and `TensorEntry::Program`. Call
`model.run(inputs)` for the waveform or `model.render_audio(entry, inputs)`
for a buffered PCM16 WAV. The audio interface has the same name as the
program and carries the checkpoint rate and channel count.
The `steps` scalar overrides the exported default for one request (1 to
10,000). The ONNX sampling grid computes all IPNDM coordinates before the
loop. This unconditional profile uses original FP32 SafeTensors weights.
There is no text encoder. Pickle and custom betas are unsupported.

Supply the optional INT64 scalar application input `audio_samples` in
samples per channel. For N downsampling stages let A = 2^N. The request
must be at least 3A and is rounded up to a multiple of A for noise and all
denoising steps. The final graph crops each channel to the exact requested
length. Explicit noise must already have this aligned length. Without an
override the engine uses the supplied noise length or, for seeded requests,
the checkpoint sample size.

The default upper bound is the checkpoint sample size. To raise it at
export, use `--max-audio-samples` or `DanceDiffusion::import_with_sample_limit`
with an aligned limit. Longer clips increase attention memory use. The limit
bounds samples, not the peak memory of the execution provider.

## Stable Cascade prediction

`StableCascade::import` binds a standalone `StableCascadeUNet` prior or decoder.
Supply NCHW samples with dimensions divisible by the patch and enabled sampling
strides, a per-row timestep ratio and configured `sca` / `crp` ratios (zero for
absent conditions), and pooled CLIP text shaped [batch, 1, width]. Supply paired
text and image tokens or explicit EfficientNet and pixel rasters as configured.
The graph returns one noise prediction. Encoders and scheduling remain external.

## Kandinsky 3 prediction

Call `Kandinsky3 { batch, height, width, tokens }.import(...)` with a local
`Kandinsky3UNet` directory and use `into_transformer()` for a standalone
workflow. Supply FP32 `sample` [B,C,H,W], `timestep` [B],
`encoder_hidden_states` [B,tokens,encoder_hid_dim] and
`encoder_attention_mask` [B,tokens] with 1 for valid tokens.
Read `noise_pred` with the latent sample shape. The graph projects and
pools the supplied text states before conditioning the residual blocks.

Use four resolutions, a uniform depth of 2–16 layers per block and latent
height and width divisible by eight. The profile accepts F16, BF16 or F32
weights with FP32 computation. Text encoding, sampling and decoding are
separate stages.

## DreamLite prediction

Use `DreamLite { batch, height, width, tokens }.import(...)` on a
`DreamLiteUNetModel` directory and package with `into_transformer()`.
Supply FP32 `sample` [B,C,H,W], `timestep` [B], `encoder_hidden_states`
[B,tokens,input_width] and `encoder_attention_mask` [B,tokens] with 1
for valid tokens. For time conditioning also pass `time_ids` [B,N],
typically original image height and width. The projection input width
divided by the time feature width gives N. Read `noise_pred` with the
sample shape. The profile uses external prompt states and fixed latent
geometry. Sampling and decoding are separate stages.

The importer accepts original F16, BF16 or F32 weights with FP32
computation. It supports separable residual convolutions, optional
`text_proj_rms`, per-head Q/K RMSNorm, grouped attention, stages
without self-attention and multiple middle layers. Use a scalar
cross-attention width and symmetric transformer depths per resolution.

## AudioLDM2 prediction

Call `AudioUnet { batch, height, width, tokens: [n0, n1] }.import(...)`
on a local `AudioLDM2UNet2DConditionModel` directory, then use
`into_transformer()` to package the standalone noise prediction.
Supply FP32 `sample` [B,C,H,W], `timestep` [B], `encoder_hidden_states`
[B,n0,d0], `encoder_hidden_states_1` [B,n1,d1] and corresponding
`encoder_attention_mask` [B,n0] and `encoder_attention_mask_1` [B,n1].
Use 1 to keep a token and 0 to discard it. Supply all ones for an
unmasked sequence. Read `noise_pred` with the latent sample shape.

The dual-encoder profile reads F16, BF16 or F32 weights directly, with
FP32 computation. In each resolution's `cross_attention_dim` list,
slots 0 and 1 use the first encoder, slots 2 and 3 the second. A null
slot runs two self-attentions. Each active encoder must have a consistent
width across resolutions. Prompt encoding, sampling and waveform decoding
are separate stages.

## Video U-Net prediction

Set `compute: VideoCompute::Checkpoint` on `VideoUnet` to run convolutions,
attention and projections in the stored F16, BF16 or F32 precision.
Choose `VideoCompute::Float32` for FP32 reference computation. Both
modes keep graph inputs and outputs in FP32 and bind the same original
weights. Time features and temporal mixing coefficients are evaluated
in FP32 before casting to the activation type. Lower precision can change
the prediction and the sampled trajectory.

For a saved `AnimateDiffPipeline`, `AnimateDiffSDXLPipeline` or
`AnimateDiffVideoToVideoPipeline`, use `import_diffusers` with `options.batch`
set to the default frame count. The CLI takes `--frames` at import.
The complete `unet/UNetMotionModel` supplies both spatial and temporal
weights. The separate adapter sometimes saved alongside it is redundant.
Omit `--motion-dir`. Video-to-video defaults to RGB editing with strength
0.8. Guidance defaults to 7.5 for SD and 5 for SDXL.

For separate components, use `import_animatediff(base, motion, compute, admission, options)` to build
a text-to-video workflow. The SD or SDXL base directory provides the
tokenizers, CLIP towers, scheduler, VAE and original UNet configuration.
SD also supports its optional checker. SDXL combines both text towers
and conditions each frame on the second tower's pooled projection and
six size and crop coordinates. The motion UNet must match the base
context width and SDXL `text_time` projection dimensions. For a Diffusers `MotionAdapter`, the importer reads spatial
weights from the base UNet and temporal weights from the adapter. Both
checkpoints must use the same storage dtype, block widths, layer counts and
normalization groups. Adapters that replace the input convolution are
unsupported. With `--exclude-weights`, supply both original sets of files
for the UNet graph when loading. A complete `UNetMotionModel` supplies all
UNet weights on its own.

The base scheduler configuration controls sampling. For adapters trained
with DDIM linspace, supply a `DDIMScheduler` snapshot with
`timestep_spacing="linspace"` and the matching beta schedule. The importer
does not choose a scheduler based on the adapter name.

Set `options.batch` to the default frame count (2 through the smaller of 4096 and
the checkpoint capacity). Use supplied TCHW noise or a Philox stream.
With `NoiseInput::Supplied`, the workflow binds the frame
count through the `batch` input (CLI `--frames`). Explicit noise can supply
the count. Width, height, steps and guidance follow the base pipeline request contract.
Dynamic AnimateDiff workflows accept an optional scalar INT64 `output_frames`
between 2 and the actual denoised frame count N. Omission selects all rows.
For K output frames, row i uses the nearest latent to i × (N − 1) / (K − 1),
rounding ties up. This preserves both endpoints and skips VAE and checker
calls for unselected frames. Denoising and admission still use the full clip.
Set the scalar INT64 `decode_batch_size` (CLI `--decode-batch-size`) from 1
through the motion position capacity. The default of 1 minimizes decoder
activation memory. Larger values can reduce decoder calls at the
cost of more live activations. A partial final batch is never padded.
For instance, selecting five frames with a batch size of two decodes
two pairs and a single frame. The denoiser still sees the full clip.

The motion position capacity and the whole-clip pixel and token budgets
apply to each request. Explicit stream profiles use fixed grids.
Pass raw prompt text or explicit token rows in the same order as the base pipeline.
The output key `image` carries a video of shape [frames,3,height,width]
in [0,1]. Choose the playback rate and container in the application.

### Validate a distilled video adapter

For the [four-step AnimateDiff-Lightning adapter](https://huggingface.co/ByteDance/AnimateDiff-Lightning),
use a compatible SD base with an EulerDiscreteScheduler configured for
`timestep_spacing="trailing"` and `beta_schedule="linear"`. Set the checkpoint's
step count and guidance at import so the packaged inference metadata carries
the intended defaults. This example assumes an 8× spatial VAE and a local
Diffusers MotionAdapter directory with its configuration and weights.

```sh
nxrt import ./sd-base --motion-dir ./lightning-4step --package-dir waves \
  --frames 16 --latent-height 40 --latent-width 64 --steps 4 --guidance-scale 1
nxrt --profile-json waves.json generate waves "ocean waves breaking on black rocks" \
  --noise waves.safetensors --fps 8 --output waves.mp4
```

To test an EP, add `--component-plugins routes.json` to the generation command.
For a comparison with Diffusers, save the same unscaled Gaussian draw as
FP32 `noise` with shape `[16, 4, 40, 64]`. Given a Diffusers tensor of shape
`[1, 4, 16, 40, 64]`, use `latents[0].transpose(0, 1).contiguous()`.
Each pipeline applies its own initial sigma. Matching seed numbers alone
does not guarantee matching draws. Compare all frames at the intended
resolution before tuning. A smaller grid can change the subject or produce
abstract shapes even in the reference pipeline.

To measure decoder cost, keep the 16-frame input fixed and vary
`--output-frames`. To measure batching, keep the output count fixed and
vary `--decode-batch-size`. The CLI's `workflow_ms` includes the first
workflow execution and excludes model loading and MP4 encoding.

### Standalone motion prediction

Use `VideoUnet { batch, frames, height, width, tokens, compute }.import_motion(...)`
on a combined `UNetMotionModel` component directory without extra text-time conditioning. Call `into_transformer()`
to package the prediction as a standalone workflow. Supply FP32 `sample`
[B,C,F,H,W], `timestep` [B] and per-frame `encoder_hidden_states`
[B*F,tokens,cross_attention_dim] in clip-major order. Read `noise_pred`
with the sample shape. The graph reads original F16, BF16 or F32 weights
and the saved position buffers. Choose F up to
`motion_max_seq_length`. The profile supports symmetric block depths,
optional middle motion and affine or pointwise spatial projections.
Separate adapters, additional embeddings and asymmetric depths are unsupported.

For Stable Video Diffusion call `VideoUnet::import_spatio_temporal` on
a `UNetSpatioTemporalConditionModel` directory. Use the same packaging
and precision conventions. Supply `sample` [B,F,in_channels,H,W] including
the conditioning latents, `timestep` [B], `encoder_hidden_states`
[B,tokens,cross_attention_dim] and `added_time_ids` [B,N]. N is the
projection input width divided by the additional time embedding width.
Typical IDs encode adjusted frame rate, motion bucket and noise strength.
The prediction is [B,F,out_channels,H,W]. This fixed video profile uses
one context per clip, uniform residual block counts and a scalar context
width. Image encoding, the sampler and video decoding are separate stages.

## Unconditional pixel diffusion

Use `import_ddim(root, admission, PixelOptions { .. })` for a local
`DDIMPipeline` with `UNet2DModel` and an unclipped
`DDIMScheduler` with `epsilon` or `v_prediction` and leading, trailing or linspace spacing. The importer publishes
a V3 product via `DiffusersExport::Program` in the general import API.
Select the default `seeded` program for a UINT64 scalar `seed` or the
`supplied` program for standard normal FP32 `noise` in [batch,3,height,width].
Both share the same components and emit FP32 `image` in [0,1] with that shape.
The corresponding direct projections expose this result as `rgb_nchw_01`
for PNG consumers. Only the seeded program draws a Philox sample.
Optional INT64 controls `batch`, `height` and `width` override the export
defaults for a seeded request. Explicit noise determines omitted extents
and must match supplied controls. The checkpoint `sample_size` supplies
the default square size or [height,width] pair. Each side must divide
evenly across the downsampling stages. Set `max_pixels` for the entire batch. The model uses positional time embeddings, convolutional
resolution changes, optional raster attention and no class labels.
Sampling is deterministic with eta zero. This workflow needs no tokenizer
or autoencoder. The importer interprets the unconditional attention field
as width per head and the SD field as number of heads.

### Packed Bria and FIBO predictions

Use `BriaModel::Bria.import(...)` or `BriaModel::Fibo.import(...)` on the
local transformer directory. Call `into_transformer()` on the result to
package one prediction with named tensor inputs and a `noise_pred` output.
The caller supplies packed `sample` rows in raster order, `encoder_hidden_states`
and raw scheduler `timestep` values. FIBO additionally consumes
`text_encoder_layers` in [block, batch, token, channel] order, dual blocks
first. Both profiles use stationary text coordinates, patch size one and
no guidance embedding. Prompt encoding, sampling and decoding are external.
The offline Native tests compare tiny FP32 predictions with Diffusers
0fe91f0 using distinct time and rotary bases.

`PackedImageModel` extends this interface to FLUX, LongCat Image and Ovis
Image. These three use normalized sigma. LongCat and Ovis use diagonal text
positions. For LongCat the padded text length must equal the tokenizer maximum
used to offset both image axes. Only the single-image raster layout is supported.
LongCat records a pooled dimension in its config but consumes no pooled input.
Ovis normalizes text before projection and uses value-first SwiGLU weights.

### Qwen Image and Qwen Image 2.1

Select `PackedImageModel::QwenImage` or `PackedImageModel::QwenImage21`,
import the transformer directory with `FlowGeometry` and package via
`into_transformer()`. Both profiles accept one raster target, unpadded
`encoder_hidden_states` [batch, text_tokens, context_width], normalized
`timestep` [batch] and packed `sample` [batch, rows × columns, packed_width].
The original uses `in_channels` directly. Version 2.1 multiplies it by
`patch_size²` and requires four target tokens per image slot.

The original returns target rows only. The 2.1 `noise_pred` follows the
upstream full forward pass with text rows first. Use the final rows × columns
rows for denoising. The graph derives the target layout from the grid and
runs separate causal prefix and full target attention. It does not cache
prefix state between calls. Condition images, layered positions and extra
time conditions are outside these single-target profiles.

### Text to images and video with PixArt and Latte

```sh
nxrt import ./latte --package-dir latte-video --steps 30
nxrt generate ./latte-video "A boat sailing past a lighthouse" --negative-prompt "fog" --guidance-scale 4 --width 512 --height 320 --steps 20 --seed 42 --output clip.mp4 --fps 8
nxrt import ./pixart --package-dir still --guidance-scale 4
nxrt generate ./still "An island at dawn" --width 768 --height 512 --seed 42 --output wide.png
nxrt generate ./still "A waterfall" --t5-tokens 64 --width 512 --height 768 --seed 42 --output tall.png
```

PixArt accepts both `PixArtTransformer2DModel` and the original
`Transformer2DModel` declaration for caption-conditioned patches with
`ada_norm_single`. The optional training caption table is checked and left
out of the inference graph. This does not enable arbitrary Transformer2D
layouts or change the scheduler declared in the snapshot.

The DDIM and DPM-Solver++ profiles below also accept raw prompts through `import_diffusers`
when the snapshot includes a T5EncoderModel and T5 Unigram tokenizer JSON.
Import fixes the token capacity. PixArt accepts a
request batch and Latte generates one clip. Set
`--latent-height` and `--latent-width` in latent units at import. Each axis
defaults to the configured sample size and must divide into whole patches.
For example, a VAE with 8x expansion and a 64-by-96 latent grid produces
768 pixels across and 512 pixels vertically. Positions scale independently
on each axis relative to the training grid.

PixArt Alpha, PixArt Sigma and Latte accept `--height` and `--width` in pixels per request.
Each must be a multiple of the VAE expansion times the patch size. With a
seed, omitted axes use the import defaults. Explicit noise determines both
axes and any supplied dimensions must agree. The workflow computes positions
once per request and reuses them across steps. For Latte, the pixel budget covers
the entire clip at the requested frame count.

Default padded lengths are 120 for Latte and PixArt Alpha and 300 for PixArt Sigma.
Defaults are capped by the source. Use `--t5-tokens` at import or generation
to select 2 to 512 tokens within the encoder and tokenizer limits. Each
truncated prompt retains its terminal token. The packaged tokenizer lowercases and trims like the Diffusers
`clean_caption=False` path. No resolution binning or HTML cleanup runs.

The workflow encodes each prompt once. After applying the requested token limit,
PixArt and Latte drop trailing groups of 32 positions that are masked across
all active prompts. The final group is capped at the requested length.
This shortens both T5 and denoiser cross-attention. PixArt masks the padding of each
row independently. For one Latte clip both rows use the positive prompt
length in cross-attention after independent T5 encoding. A guidance scale at or below one skips negative text encoding,
negative denoising and the guidance combination.
Latte accepts `--frames` from 1 through the checkpoint's `video_length`.
Seeded requests default to that limit. Supplied NCTHW noise determines the
frame count and must agree with any explicit override. Each request uses
the corresponding prefix of the sinusoidal time positions, skipping the
offset for one frame. The transformer and decoder process only those frames.
To preserve the full denoising context while reducing VAE work, set
`--output-frames` to a count between 2 and the requested frame count.
For example, `--frames 16 --output-frames 8` denoises all 16 frames, then
decodes eight evenly spaced frames including both endpoints. Omit
`--output-frames` or request the full count to skip latent selection.
Use a directory as `--output` to save individual PNG frames.

### Caption states to images or video with DDIM or DPM-Solver++

`import_conditioned_patch(root, text_tokens, admission, options)` combines
the PixArt Alpha, PixArt Sigma or Latte predictions described below with
a deterministic DDIM or DPM-Solver++ schedule and an unshifted AutoencoderKL.
For `DPMSolverMultistepScheduler`, use second-order `dpmsolver++` midpoint,
epsilon prediction, linspace spacing and a zero terminal sigma. Supply fewer
steps than training coordinates. The package computes the schedule once per
request and carries one previous clean estimate. Startup and the terminal
step use first order. The original unbounded `lambda_min_clipped` is supported.

Choose
`NoiseInput::Supplied`, leave `t5_tokens` unset and supply unmasked FP32
`encoder_hidden_states` with shape [batch, text_tokens, caption_channels].
When exporting with guidance, prepend all negative rows. Use an explicit
sequence of visible caption states. The package does not tokenize raw
prompts or interpret a padding mask.

Supply a UINT64 `seed` or explicit FP32 `noise`. Both profiles accept
the same request dimensions as their text workflows. PixArt uses NCHW. Latte uses
[1, channels, frames, height, width] for one clip. Override `steps`
and, on paired exports, `guidance_scale` per request. The prediction graph drops
the variance half of doubled predictions before restoring spatial patches.
Latte requires a doubled projection. The sampler keeps frames together
through the entire loop and decodes the final state as a batch of frames.
The normalized RGB `image` output is [images, 3, height, width] for PixArt
or [frames, 3, height, width] with a video role for Latte. All frames
count against `max_output_pixels`.

### Class-conditioned images with DiT

Import a `DiTPipeline` with `DiTTransformer2DModel`, `DDIMScheduler` and
`AutoencoderKL`. Supply numeric class IDs and omit the prompt.

```sh
nxrt import ./dit --package-dir dit-package --steps 25
nxrt generate ./dit-package --class-label 4,5 --seed 42 --output images
nxrt generate ./dit-package --class-label 4 --batch 2 --steps 10 --guidance-scale 1 --seed 42 --output variants
```

The workflow accepts an int64 vector `class_labels`. With a seed, multiple
IDs set the default batch size. Supply one ID to share it across images or
one ID per image in order. Explicit noise sets the batch from its first axis.
IDs start at zero and must be below `num_embeds_ada_norm`. The next row is
reserved for unconditional guidance. The default guidance scale is 4 unless
set at import. Values at or below 1 skip the unconditional prediction.
Request dimensions must map to whole latent patches within the pixel budget.

An edit export takes class IDs in all three workflows. Each image needs
one ID unless a single ID is shared across the batch.

```sh
nxrt import ./dit --package-dir dit-edit --edit-strength 0.6
nxrt generate ./dit-edit --source-image bird.png --class-label 4 --seed 42 --output edited.png
nxrt generate ./dit-edit --workflow class2image --class-label 4 --seed 42 --output fresh.png
```

### DiT and PixArt predictions

Call `PatchImageModel::DiT.import(...)` or
`PatchImageModel::PixArt { text_tokens }.import(...)` with the transformer
directory and batch size. Use `into_transformer()` to package one prediction.
Supply FP32 NCHW `sample` at the configured square size and a vector of raw
FP32 `timestep` values. DiT takes Int64 `class_labels` per sample. PixArt
takes unmasked FP32 `encoder_hidden_states` shaped [batch, tokens, caption
channels]. The PixArt profile excludes additional size and aspect embeddings.
The output `noise_pred` retains every channel, including predicted variance
where present. The caller owns the scheduler, text encoder and codec.

### Latte video predictions

Use `PatchImageModel::Latte { text_tokens }` with the configured
`video_length`. Input `sample` and output `noise_pred` are FP32 tensors
in [batch, channel, frame, height, width] order. Provide a raw timestep
and unmasked caption sequence per clip. The fixed square profile uses
single adaptive normalization and approximate GELU with alternating spatial
and temporal attention. It emits one prediction for the entire clip.
Text encoding, scheduling and video decoding remain caller responsibilities.

### Allegro video predictions

Use `PatchImageModel::Allegro { text_tokens }` for a fixed rectangular
NCTHW latent grid with `patch_size_t = 1`. The graph uses the configured
sample dimensions and three interpolation scales for full-grid rotary
positions. Supply FP32 `sample`, raw `timestep` per clip, caption states
`encoder_hidden_states` and a [batch, tokens] FP32 `encoder_attention_mask`
with one for retained tokens and zero for padding. The output is a single
`noise_pred` tensor in NCTHW order. Spatial masks, custom crops, text
encoding, sampling and video decoding are outside this prediction profile.

### Stable Audio from text

```sh
nxrt import ./stable-audio --package-dir audio --steps 50
nxrt generate ./audio "A soft rain shower" --seed 42 --audio-seconds 5 --output rain.wav
nxrt generate ./audio "A soft rain shower" --seed 42 --steps 20 --guidance-scale 4 --negative-prompt "traffic" --audio-samples 44100 --output preview.wav
```

The V3 package exposes `seeded` and `supplied` programs over the same components.
Select the corresponding audio interface for WAV delivery. In Rust,
`app.prompts("seeded_prompts")?.encode("rain", Some("traffic"))?` returns
the token matrix and presence flag for the seeded program. Add a scalar
UINT64 `seed`, then call `app.render_audio("seeded", inputs)`. For the
`supplied` program use `supplied_prompts` and FP32 latent `noise`.
The optional `pkg.nxrt.prompt_rows@1` adapter uses the packaged tokenizer's
special tokens, truncation and padding. Tensor callers can supply INT64
`input_ids` with two fixed-width rows (negative, positive) and a boolean
`negative_present` scalar directly.

`StableAudioPipeline` packages a T5 encoder and its Unigram `tokenizer.json`,
the text and timing projection, the transformer, the configured sampler
described below and the Oobleck decoder. The tokenizer must declare its
maximum length. Use `--t5-tokens` at import to set the default padded length
or at generation to override it for both prompts. The minimum is two tokens.
The upper bound comes from the tokenizer and encoder. If the tokenizer
declares more than 524,288 tokens, supply an explicit import length within
that limit. This also bounds runtime overrides for such tokenizers.
Shortening the sequence can change the result even if both prompts fit.
The package accepts one prompt per request. Explicit negative prompts reuse
the same T5 component. Omission skips that encoder call and zeros the
negative cross-attention context while preserving global timing.
For text requests, a finite `guidance_scale` at or below 1 skips negative
encoding and runs one transformer row per step. A scale above 1 selects
both rows and combines their predictions. The default is 7.

The workflow accepts optional INT64 scalar `start_sample` (zero by default)
and `audio_samples` (length per channel). An explicit interval must fit the
decoded clip. For example, `--start-sample 16000 --audio-samples 8000` selects
the half-open interval [16000, 24000) per channel. The CLI converts `--audio-seconds` to samples at the declared
rate. With no length, conditioning uses the nominal checkpoint duration
and the output extends to the last available sample. Shorter requests
change the timing embeddings and still denoise the full latent sequence.
Before decoding, the workflow selects the requested interval plus the
neighboring frames needed by the decoder filters. It then trims the
waveform to the requested sample boundaries.
Audio-to-audio initialization is unsupported.

### Stable Audio from projected conditioning

Call `import_conditioned_stable_audio` to build V3 `seeded` and `supplied`
programs from a snapshot containing `transformer/`,
`scheduler/` and `vae/`. Supply FP32 `encoder_hidden_states` of shape
`[2, tokens, context_width]` and `global_hidden_states` of shape
`[2, 1, global_width]`, in negative then positive order. These are the
projected text and timing inputs to the transformer. Supply either a UINT64
`seed` or FP32 `noise` of shape `[1, in_channels, sample_size]`.

The workflow takes optional scalar `steps` (INT64, 1 to 10000) and
`guidance_scale` (FP32, default 7). It computes both guidance branches,
uses second-order DPM-Solver++ midpoint with a zero endpoint and decodes
the full latent into `audio` with a WAV output contract.
`EDMDPMSolverMultistepScheduler` uses deterministic EDM updates.
`CosineDPMSolverMultistepScheduler` uses angular time and stochastic updates.
A seeded request uses Philox stream zero for the initial latent and a distinct
stream per sampling interval. Explicit initial noise uses key zero for those
intervals. Repeated inputs replay the same draws. The samples differ from
PyTorch's Brownian tree even when the integer seed matches.
Karras and exponential grids support epsilon and velocity predictions.
Text encoding, timing projection and trimming to a requested interval
are still the caller's responsibility for this entry point.

### Stable Audio waveform decoder

Call `import_oobleck_decoder(dir, config_limits, weight_limits, graph_limits, admission)`
on a local Diffusers `AutoencoderOobleck` VAE directory. The returned
V3 product exposes a `decode` program with one FP32 `latent` tensor of shape
`[1, decoder_input_channels, frames]`. It returns raw FP32 `audio` with
shape `[1, audio_channels, samples]`. Use
`model.render_audio("wav", inputs)` on this program for a PCM16 WAV at the checkpoint sample rate.

Vary the number of frames between requests. Each upsampling stage of
stride S maps length L to L × S − (S mod 2). The workflow binds original
F16, BF16 or F32 parameters and evaluates weight normalization and log-scale
Snake in FP32. Encoder weights are unused. This decoder expects final
audio latents from a sampler. It does not process prompts or denoise.

### Stable Audio latent predictions

Call `import_stable_audio` on a StableAudioDiTModel transformer directory,
then `into_transformer()` to package a prediction. Supply FP32 `sample`
[batch, channels, frames], `timestep` [batch], `encoder_hidden_states`
[batch, tokens, context input width] and `global_hidden_states`
[batch, 1, global input width]. The same graph accepts variable latent lengths
and projects unmasked text and duration embeddings. The graph generates
partial rotary positions including the duration prefix, then removes it
before emitting `noise_pred`. Text and duration encoding, scheduling and
waveform decoding are external.

### Stable Audio 3 latent predictions

Use `StableAudio3::Generate.import(...)` or `StableAudio3::Inpaint.import(...)`
on the same transformer directory, then call `into_transformer()`. Both
profiles use FP32 samples in [batch, channel, frame] order, `timestep`
[batch], `global_hidden_states` [batch, global width], `encoder_hidden_states`
[batch, tokens, context width] and `encoder_attention_mask` [batch, tokens].
A zero mask entry selects the learned padding embedding before projection.

Inpainting also takes `local_add_cond` [batch, local channels, frames],
the mask concatenated with masked latents. Generation omits the local
projections and their biases. Both profiles support ordinary and differential
attention at patch size one, with the checkpoint's own rotary frequencies.
The graphs emit a single latent prediction. Prompt preparation, sampling
and waveform decoding remain external.

### ACE-Step Turbo conditioned audio

Choose the import depth for the available checkpoint components. Each
importer returns a V3 product. It selects its own entry by default and
includes the preceding entries over the same component registry.

| Importer | Default program | Additional components |
| --- | --- | --- |
| `import_conditioned_ace_step` | `conditions` | Transformer, schedule, solver, layout, VAE and peak normalization |
| `import_ace_step_from_embeddings` | `embeddings` | Condition encoder |
| `import_ace_step_from_tokens` | `tokens` | Text encoder |
| `import_seeded_ace_step` | `seeded` | Philox draw and waveform crop |

Select a program by name with `TensorEntry::Program` in
`ApplicationModel::from_product` or `ApplicationModel::open_tensors`.
Use a default of eight steps for Turbo. The `conditions` program accepts
the following inputs.

| Name | Type and shape | Meaning |
| --- | --- | --- |
| `noise` | FP32 [1, frames, latent channels] | Initial noise |
| `context_latents` | FP32 [1, frames, context channels] | Source latents followed by the chunk mask |
| `encoder_hidden_states` | FP32 [1, tokens, encoder width] | Projected text, lyric and timbre conditions |
| `steps` | Optional scalar INT64 | Override the number of Euler steps |

The supplied frame axis determines the duration. Supply equal frame counts
for noise and context. For the 48 kHz Turbo checkpoint, 750 frames
produce 30 seconds. The program constructs a normalized Euler
grid with shift 3, feeds the same time to both transformer inputs, carries
FP32 state, transposes the final latents for Oobleck and normalizes the
waveform to a peak of −1 dBFS. Read `audio` from `model.run(inputs)` or
use `model.render_audio(entry, inputs)` with the same entry name for a
buffered PCM16 WAV. Text and condition encoding remain external. Only the distilled
Turbo profile is accepted.

Use `import_ace_step_from_embeddings` to run the condition encoder once
before sampling in the `embeddings` program. Keep `noise` and optional `steps`.
Replace both context and encoder inputs with `text_hidden_states` (caption
encoder output) and `lyric_hidden_states` (lyric token embeddings). Each
is FP32 [1, tokens, text width] with independent unpadded token counts.
For text-to-music generation the first 30 seconds of the learned silence
bank supply the timbre reference. The source repeats as needed to match
the noise length. Tokenization and the text encoder remain external.

Use `import_ace_step_from_tokens` to include the checkpoint's Qwen3 text
encoder in the `tokens` program. Supply `caption_ids` and `lyric_ids` as INT64
[1, tokens] arrays instead of the two embeddings. Format and tokenize each
sequence separately with the original tokenizer and ACE-Step templates.
Include the duration in the caption metadata and match it to the noise
length. The caption runs through causal attention. The lyrics use only
the shared embedding table before entering the lyric tower. The package
accepts unpadded sequences for one clip and has no KV cache or vocabulary
projection. All three entry points use the same sampler and audio output.

For seed-based generation use
`import_seeded_ace_step(root, steps, max_samples, config, weights, limits, admission)`.
Load the package once and supply the same two ID arrays, a scalar UINT64
`seed` and a scalar INT64 `audio_samples` per channel. Each request accepts
1 through `max_samples` samples and can override `steps`. The `seeded` program draws
Philox noise for complete model patches, decodes the result, crops to the
requested length and measures the peak on the retained audio. Budget for
up to one extra patch of internal work. At 48 kHz with 1,920 samples per
frame and two frames per patch, five seconds requires 126 latent frames
and returns exactly 240,000 samples per channel. The supplied-noise entry
point preserves the provided frame count, including partial patches.

### ACE-Step latent velocity

Use `import_ace_step` on the ACE-Step transformer directory and call
`into_transformer()` to package one velocity prediction. FP32 `sample` and
`context_latents` use [batch, frames, channels] order. Supply source latents
and chunk masks together as context. The graph concatenates context first,
right-pads partial patches and crops `velocity` to the original length.
Supply `encoder_hidden_states` [batch, tokens, encoder width] and vectors
`timestep` and `timestep_r`. The latter may equal the current timestep.
The graph uses the configured per-layer attention schedule. Condition
encoding, guidance, sampling and waveform decoding remain external.

### LongCat Audio DiT

Call `import_longcat_audio` on a transformer directory and use
`into_transformer()` for a Native velocity prediction. This profile supports
biased self and cross attention with global or local adaptive normalization.
Pass FP32 `sample` [batch, frames, latent_dim], `encoder_hidden_states`
[batch, tokens, dit_text_dim] and `timestep` [batch]. Supply binary FP32
`attention_mask` [batch, frames] and `encoder_attention_mask` [batch, tokens]
with one for valid positions. For `use_latent_condition`, also provide
`latent_cond` with the sample shape. Output `velocity` has the sample shape
and zeros at padded frames. Text encoding, integration and audio decoding
remain external.

### V3 video sampling programs

The CogVideoX, Wan 2.1 and distilled HunyuanVideo importers publish
`seeded` and `supplied` programs sharing the same components. Select the
first for a UINT64 scalar seed or the second for explicit FP32 latent noise.
Each program returns `video`. Its same-name projection exposes that output
as `rgb_tchw_01` for ordered RGB frames. The CLI writes a PNG directory or,
with an explicit playback rate, an MP4 file.

Text packages also expose `seeded_prompts` and `supplied_prompts`. For
example, use `app.prompts("seeded_prompts")?.encode("a kite", None)?`
to prepare the token inputs for the seeded projection, then add `seed`.
Single-row programs accept only positive text. Paired programs tokenize
the negative prompt first, using the empty string when omitted. The
tensor program remains usable without the prompt adapter.

### Wan 2.1 sampling from text or precomputed UMT5 states

The CLI accepts the latent frame count alongside the latent height and width.
For a temporal compression ratio of four, three latent frames decode to
nine RGB frames. The package fixes the clip dimensions at import. The
playback rate affects only the MP4 container.

```sh
nxrt import ./wan-1.3b --package-dir ./wan-clip --latent-frames 3 --latent-height 12 --latent-width 16 --steps 20 --guidance-scale 5
nxrt generate ./wan-clip "A red kite above the ocean." --seed 42 --output kite.mp4 --fps 8
```

Omit the guidance option at import for a single positive row. Use
`--frames` for motion pipelines that take a decoded frame count.

For prompts, call `import_text_video(root, latent_frames, admission, options)`
with the local UMT5 encoder and fast tokenizer in the snapshot. Set
`options.config_limits.max_config_bytes = 32 << 20` for the 16 MiB Wan
tokenizer JSON. Supply clean prompt text and, for guidance, a negative
prompt. The workflow tokenizes and encodes both rows once, masks padding
during attention and clears hidden states at padding positions before sampling.
The encoder skips trailing columns masked in every row. It rounds the
retained length up to a multiple of 32 within the requested capacity, then
restores the fixed context with zeros before cross-attention. Internal
padding keeps its original positions. CogVideoX attends to padding and
continues to encode every position.
The caller owns any HTML cleanup or text repair before tokenization.

Use `import_conditioned_video(root, latent_frames, admission, options)` on
a single-transformer WanPipeline snapshot. Set batch to one, latent height
and width explicitly and noise to `NoiseInput::Supplied`. Provide FP32
`encoder_hidden_states` with shape [rows, tokens, text_dim] and either
`seed` or FP32 `noise` in NCTHW order. Tokens default to 512 and can be
fixed at import with `t5_tokens`. Use one row without guidance or negative
then positive rows with guidance. This second entry point skips text encoding.

One metadata request runs the shifted flow UniPC BH2 loop, reverses the
per-channel latent normalization and decodes RGB `video` in TCHW order in
[0, 1]. Override `steps` per request. Each request starts with fresh solver
history. For Wan2.1-T2V-1.3B, three latent frames at 12 by 16 yield nine
frames at 96 by 128. The pixel budget covers all nine frames.

### Wan 2.1 video decoder

Use `import_wan_decoder(dir, [frames, height, width], config_limits,
weight_limits, graph_limits, admission)?.into_video_decoder()?` to package
the causal decoder with inference metadata. Supply `latent` in FP32
[1, z_dim, frames, height, width], after applying the original per-channel
`latent * latents_std + latents_mean`. Read `video` in FP32 NCTHW RGB
order, clipped to [-1, 1]. With Wan2.1-T2V-1.3B, [1, 16, 3, 12, 16] produces
[1, 3, 9, 96, 128].

The fixed clip uses zero initial history. Each temporal upsampler passes
through the first frame and interleaves two learned phases on later frames.
The package decodes the complete clip. Text conditioning, sampling and video
file encoding are external to this component.

### Volumetric video prediction

Select `VideoDenoiser::Wan { extent }` or `VideoDenoiser::SkyReelsV2 { extent }`.
Use `import` with a transformer directory and batch size, then call
`into_transformer()`. Set `extent` to the three latent dimensions
[frames, height, width] before patching. Each dimension must contain whole
patches. SkyReels V2 groups larger than one require whole groups of patched
frames and attend through the end of the current group.

Supply FP32 `sample` [batch, in_channels, frames, height, width],
`encoder_hidden_states` [batch, tokens, text_dim] and `timestep` [batch].
The output `noise_pred` uses the same grid and the configured output channels.
The graph covers a single prediction. FPS injection, per-token timesteps,
diffusion forcing, image encoding and latent decoding remain outside it.

For image editing select `VideoDenoiser::ChronoEdit { extent }`. Two-frame
edits require a temporal patch size of one and use the endpoints of the
configured rotary prefix. Longer clips use consecutive temporal positions.

Image-conditioned ChronoEdit, Wan and SkyReels V2 checkpoints require 512
caption tokens and a separate FP32 `encoder_hidden_states_image` input of
shape [batch, image_tokens, image_dim]. When `pos_embed_seq_len` is present,
supply pairs in consecutive rows of shape [2 × batch, pos_embed_seq_len / 2,
image_dim]. The graph combines the two rows per sample before adding the
original learned positions. Image and caption attention share the query
projection and normalize scores independently.

For Wan Animate use `VideoDenoiser::WanAnimate { extent, face_frames }`.
The leading reference frame counts toward the latent extent. Provide FP32
`pose_hidden_states` [batch, latent_channels, frames - 1, height, width] and
`face_pixel_values` [batch, 3, face_frames, size, size] at the configured
motion encoder resolution. Use single-frame patches and choose face_frames
so ceil(face_frames / 4) equals frames - 1. The graph includes batched RGB
motion encoding, reduced QR synthesis from the original checkpoint, causal
face encoding and frame-local adapters. Supply already encoded pose latents
and the configured caption and image embeddings.

For Wan VACE use `VideoDenoiser::WanVace { extent, control_frames }` with the
same video and caption inputs. Add FP32 `control_hidden_states`
[batch, vace_in_channels, control_frames, height, width] and a rank-one
FP32 `control_hidden_states_scale` with one value per entry in `vace_layers`.
The layers must increase from zero. Supply ones for the upstream default.
Control frames may cover a shorter clip in whole temporal patches. The graph
pads the projected sequence to the sample length. Changing scales between
requests reuses the same package.

### Text to image with SD3 and SD3.5

```sh
nxrt import ./sd3 --package-dir sd3-export --steps 28 --guidance-scale 5
nxrt generate ./sd3-export "A red sailboat" --width 1024 --height 768 --negative-prompt "fog" --steps 20 --seed 42 --batch 2 --output boats
```

For supported `StableDiffusion3Pipeline` snapshots the package tokenizes
one prompt with both projected CLIP towers and optional T5. It combines
the penultimate CLIP states, pooled projections and T5 states once per
request, then repeats conditioning across images. Set `--t5-tokens` at
import or generation to choose 2 to 512 tokens within the source limit
(default 256, capped by the source). Both CLIP lengths stay fixed. When both `text_encoder_3`
and `tokenizer_3` explicitly declare `[null, null]`, omit this option.
The package appends one CLIP sequence of zeros in place of the T5 states.

Override `--height` and `--width` in pixels per request. With a seed, each
omitted axis uses its import default or the transformer's `sample_size`
in latent units. Supplied noise determines the latent grid and any explicit
dimensions must agree. Both axes must fit the learned position bank and
divide into whole patches after VAE downsampling. The workflow crops
positions once per request, before denoising.

Each request can enable guidance with `--guidance-scale` above 1, even if
the flag was omitted at import. Values at or below 1 encode and denoise
only the positive prompt. Use `--edit-strength` when exporting a
`StableDiffusion3Pipeline` snapshot to include RGB editing, `latent2image` and
`text2image`. All three accept a seed or explicit noise and runtime
`steps`. Editing uses the VAE posterior mean and the shifted training
endpoints of the original scheduler. See [editing](#editing-rgb-or-an-existing-latent).

```sh
nxrt import ./sd3 --package-dir sd3-edit --edit-strength 0.6 --steps 28
nxrt generate ./sd3-edit "A forest in winter" --source-image forest.png --strength 0.5 --steps 20 --seed 42 --output snow.png
```

### Conditioned image generation with SD3, SD3.5 and AuraFlow

Use `import_conditioned_image_flow(root, text_tokens, admission, options)`
on a local pipeline containing the transformer, scheduler and AutoencoderKL.
Set `NoiseInput::Supplied` and leave `t5_tokens` unset. Latent height and
width are optional defaults for pixel controls. Batch, caption length and guidance layout
are fixed at export. This entry point takes precomputed text states.
It does not load tokenizers or text encoders.

Supply `encoder_hidden_states` and, for SD3 and SD3.5, `pooled_projections`
as described below. When exporting with a guidance scale, pass all negative
rows followed by all positive rows. Both groups are always evaluated in this
paired profile. The request scale linearly combines them, with 1 selecting
the positive prediction. Noise has only the original batch size.

Supply one UINT64 `seed` or FP32 NCHW `noise`. The workflow computes a
fixed-shift FlowMatch Euler schedule for the requested `steps`, applies
the model's time units, reverses VAE latent normalization, then returns
`image` in [0,1] as FP32 NCHW. Dynamic shifts, custom sigmas and stochastic
Euler updates are unsupported.

### Stable Diffusion 3 and 3.5

Call `import_sd3` on an SD3 transformer directory, then `into_transformer()`.
Set `FlowGeometry.rows` and `columns` to the patch counts after dividing
latent height and width by the configured patch size. The grid must fit the
stored square position table. Rectangular crops are centered independently
on each axis.

Supply FP32 NCHW `sample`, `encoder_hidden_states` [batch, text_tokens,
joint_attention_dim], `pooled_projections` [batch, pooled_projection_dim]
and raw scheduler `timestep` [batch]. The NCHW `noise_pred` uses the original
spatial extent and configured output channels. The graph supports ordinary
and RMS-normalized queries and keys, plus the optional second image attention
on selected layers. This workflow makes one prediction. Prompt encoding,
scheduler updates, ControlNet inputs and VAE decoding remain external.

### AuraFlow

Import an `AuraFlowPipeline` snapshot with a `UMT5EncoderModel`, T5
Unigram tokenizer JSON, FlowMatch Euler scheduler and AutoencoderKL
to generate RGB directly from prompts.

```sh
nxrt import ./aura --package-dir aura-export --guidance-scale 3.5 --steps 30
nxrt generate ./aura-export "A sunlit harbor" --negative-prompt "fog" --steps 20 --seed 42 --output harbor.png
```

The workflow masks zero padding in the encoder and clears padded caption
states before projecting them. It encodes the requested prompt rows once
and shares the result across images and steps. As with SD3, each request
can set pixel dimensions within the position bank. UMT5 accepts the same
length control and bounds as SD3. Each request accepts `--guidance-scale`.
At or below 1 only the positive prompt is encoded and denoised.
The workflow expects an unshifted VAE and accepts a seed or latent noise.

For a standalone denoiser call `import_auraflow` on the transformer
directory, then `into_transformer()`.
Set `FlowGeometry.rows` and `columns` to the latent patch counts. Both axes
must fit the square positional grid. The graph prepends eight learned register
tokens to the projected caption and broadcasts them across the batch.

Supply FP32 NCHW `sample`, `encoder_hidden_states` of shape
[batch, text_tokens, joint_attention_dim] and normalized FP32 `timestep`
of shape [batch]. One prediction returns NCHW `noise_pred`. Prompt encoding,
scheduler updates and VAE decoding remain external.

### FLUX.2

Call `import_flux2` on a transformer directory, then `into_transformer()`.
Set `FlowGeometry.rows` and `columns` to the packed latent grid dimensions.
Supply FP32 `sample` [batch, rows * columns, in_channels], unpadded
`encoder_hidden_states` [batch, text_tokens, joint_attention_dim] and
normalized `timestep` [batch]. Supply `guidance` [batch] when
`guidance_embeds` is true. The graph multiplies both scalars by 1000.

The graph derives four-axis positions from the text sequence and raster grid
and returns one packed `noise_pred`. This profile covers patch size 1,
epsilon 1e-6 and both dual and single blocks. Reference images and KV cache
modes are outside this profile. Encoding, latent packing, sampling and
decoding remain external.

### Chroma

Call `import_chroma` on a transformer directory, then `into_transformer()`.
For patch size 1, supply FP32 packed `sample` [batch, rows * columns,
in_channels], `encoder_hidden_states` [batch, text_tokens, joint_attention_dim],
`encoder_attention_mask` [batch, text_tokens] and normalized `timestep`
[batch]. Use 1 for valid text positions and 0 for padding. Image tokens
are always visible. The graph broadcasts a key mask across queries and
heads and computes all layer modulations from time and slot indices.

The output is one packed `noise_pred`. Prompt encoding, scheduler updates,
latent unpacking and decoding remain external. ControlNet residuals and
IP-Adapter inputs are outside this profile.

### Bria FIBO 2.0

Use `import_fibo2` on a transformer directory with `FlowGeometry` in patch
units and an ordered slice of [rows, columns] context patch grids. Use an
empty slice for generation. Call `into_transformer()` to package one
velocity prediction. Supply these FP32 inputs.

- `sample` is the target NCHW latent. Optional `context_latents_0`,
  `context_latents_1`, etc. are clean NCHW latents of the configured sizes.
- `encoder_hidden_states` has shape [batch, bundles, text_tokens, cap_feat_dim].
  Supply the Perceiver bundle first, then one per injection layer in
  `injection_layer_ids` order.
- `encoder_attention_mask` has shape [batch, text_tokens]. Use 1 for real
  tokens and 0 for padding. Each prompt needs at least one real token.
- `timestep` contains one normalized noise level per batch row.

The graph uses the configured text capacity to size the learned query bank
and masks unused queries according to each prompt's valid length. Only the
target plane is returned as NCHW `noise_pred`. Text and latent encoding,
scheduler steps and decoding remain external.

### Z-Image

Use `import_z_image` on a standard single-frame transformer directory with
one spatial patch scale, then call `into_transformer()`. Set the grid in
patch units. Supply FP32 NCHW `sample`, `encoder_hidden_states` of shape
[batch, text_tokens, cap_feat_dim] and normalized `timestep` [batch].
Group captions by unpadded token count. The graph adds the learned image
and caption tokens up to the next multiple of 32. These tokens participate
in attention. Only the real image patches reach the final projection.

The result is one NCHW `noise_pred`. Text encoding, sampling and decoding
remain external. This profile excludes Omni inputs, SigLIP, ControlNet
residuals and multiple patch scales.

### Lumina 2

Call `import_lumina2` with the transformer directory and latent grid in
patch units, then `into_transformer()`. Supply FP32 NCHW `sample`,
`encoder_hidden_states` [batch, text_tokens, cap_feat_dim],
`encoder_attention_mask` [batch, text_tokens] and the transformer's
`timestep` [batch] without additional scaling. Use a nonempty prefix of
ones followed by zeros for each mask row. The graph handles different
caption lengths in one batch and retains the configured KV head count.

The output is a single NCHW `noise_pred` with the configured output
channel count. Prompt encoding, scheduling and decoding remain external.

### Lumina NextDiT

Call `import_lumina_next` with the transformer directory, latent patch grid
and `LuminaNextOptions`, then `into_transformer()`. Supply FP32 NCHW
`sample`, `encoder_hidden_states` [batch, text_tokens, cross_attention_dim],
`encoder_attention_mask` [batch, text_tokens] and `timestep` [batch].
Use a binary mask with at least one valid token per row. The mask controls
both pooling and cross-attention. Transformer time runs from noise at 0
towards the clean image at 1.

The default options enable proportional self-attention. The graph uses the
first timestep in the batch to select linear rotary interpolation below
`scaling_watershed` (default 1) and NTK scaling at or above it. The ratio
comes from the configured sample size and requested latent grid. One NCHW
`noise_pred` includes the extra channels when `learn_sigma` is enabled.
Encoding, scheduler updates, sigma selection and decoding remain external.

### Sana image predictions

Use `SanaImage { batch, text_tokens }.import(...)` on a standalone
`SanaTransformer2DModel` directory. Package with `into_transformer()`.
Supply NCHW `sample` at the configured square size, `encoder_hidden_states`,
a binary `encoder_attention_mask` (one keeps a token), and one `timestep`
per sample. Guidance-embedded models also take one `guidance` value per
sample. Apply pipeline scaling before the call. The output is one NCHW
`noise_pred`. This profile accepts optional sinusoidal patch positions,
non-affine layer norms and optional across-head RMS normalization of queries and keys. Both attention
projections span the model width and may use different head counts.

### Sana video predictions

Use `SanaVideo { batch, text_tokens, extent, patch_timesteps }.import(...)`
for `SanaVideoTransformer3DModel`. Set `extent` to the latent frame count,
height and width. The sample and prediction use NCTHW. All three axes must
align to the patch strides, with equal spatial strides. Supply captions and
a keep mask as for Sana images. Set `patch_timesteps` to false for one
timestep per clip, or true for a matrix of shape `[batch, patch_count]` in
time, row, column order. For image conditioning, set the reference patch
times to zero and provide the conditioned latents in the sample. Optional
guidance uses the same shape as time. This component predicts a single
step with external conditioning and does not encode or decode video.

### Packed LTX video and Sana WM refinement

Use `LtxVideo { model, batch, video_tokens, text_tokens }.import(...)`
with `LtxModel::Video` for `LTXVideoTransformer3DModel` or
`LtxModel::SanaWmRefiner` for `SanaWMLTX2RefinerTransformer3DModel`.
Package the prediction with `into_transformer()`. Supply packed `sample`
rows [batch, video tokens, channels], one already scaled `timestep` per
token, `encoder_hidden_states` and a binary `encoder_attention_mask`.
The output `noise_pred` retains the packed token order.

Pass `video_coords` [batch, 3, video tokens] in time, height, width order.
LTX takes its explicit coordinates. For the refiner use absolute patch
centers in seconds and pixels, after VAE scaling and causal offset. The
graph computes interleaved rotary phases once per invocation. This profile
uses ungated attention and a single window without cached history. The
refiner's unused audio modules stay in the source checkpoint. The joint
LTX2 audio-video transformer has a separate forward contract.

### Joint LTX2 prediction

Select `LtxModel::AudioVideo { audio_tokens, audio_text_tokens }` for
`LTX2VideoTransformer3DModel`. Supply the video inputs above with absolute
patch centers. Also supply `audio_sample` [batch, audio tokens, channels],
`audio_coords` [batch, 1, audio tokens] in seconds, `audio_timestep`
[batch, audio tokens], `audio_encoder_hidden_states` and the binary keep
mask `audio_encoder_attention_mask`. The video and audio streams can have
different sequence lengths, widths and attention head counts.

Read both `noise_pred` and `audio_noise_pred` from one invocation.
Both directions of cross-attention use the same pair of pre-update states.
This profile covers the default coupled forward with each stream's own
timesteps, projected captions, interleaved rotary embeddings, ungated
attention and no prompt modulation. It excludes keyframe markers, modality
isolation, perturbation and self-attention masks. The caller handles latent
packing, scheduling and codecs.

### Sana WM video prediction

Use `SanaWorld { batch, extent, text_tokens }.import(...)` for
`SanaWMTransformer3DModel`. Set `extent` to latent frames, height and
width. Supply `sample` and `chunk_plucker` in NCTHW on the same grid,
`timestep` [batch, frames], `encoder_hidden_states` [batch, text tokens,
caption channels] and a binary `encoder_attention_mask`. The graph truncates
timesteps to integers before embedding them. Package with `into_transformer()`
to read one NCTHW `noise_pred`.

This profile combines bidirectional gated delta layers and periodic softmax
layers with Wan rotary phases, key-only temporal filters and post-attention
Plücker projections. All frames must be valid. It uses precomputed Plücker
features without the separate raw-camera ray transform branch. The two
scans are unrolled at import time, so graph size grows with clip length.

### CogVideoX prompt to video

`import_diffusers(root, admission, options)` recognizes CogVideoXPipeline
with spatial patches and a causal RGB decoder. The default clip uses
`sample_frames` and the checkpoint compression ratio. To set the duration,
call `import_text_video(root, latent_frames, admission, options)` with an odd
latent frame count. Specify both latent dimensions or leave both unset to
use the training grid. Set the output pixel budget for the whole clip.

For example, use `--latent-frames 3 --latent-height 12 --latent-width 16` with
CogVideoX-2B. Pass a text prompt and a scalar UINT64 `seed` in one request.
Read `video` as FP32 [9, 3, 96, 128] in [0, 1]. For CFG set
`guidance_scale` at import and optionally provide a negative prompt.
The package tokenizes and encodes both rows together once before sampling.
T5 attends to the entire padded sequence, including pad tokens. The caption
length is fixed by the transformer, so leave `t5_tokens` unset. The same
noise and step controls as the precomputed caption workflow apply.

### CogVideoX sampling with precomputed captions

`import_conditioned_video(root, latent_frames, admission, options)` builds
the two sampling programs for CogVideoX-2B. Set batch to one,
supply both latent dimensions and an odd latent frame count, and use
`NoiseInput::Supplied`. For example, three latent frames at 12 by 16
produce nine 96 by 128 RGB frames. The output budget covers all nine frames.

Pass FP32 `encoder_hidden_states` of shape [1, 226, 4096] and either a
UINT64 scalar `seed` or FP32 `noise` of shape [1, 3, 16, 12, 16].
For a guided package supply [2, 226, 4096] with the negative row first.
One request runs the DDIM schedule, the transformer loop and causal decoder.
Override `steps` with an INT64 scalar and, for guided packages,
`guidance_scale` with a FLOAT scalar. Read `video` as FP32 [frames, 3,
height, width] in [0, 1]. Caption encoding and container encoding are external.

### CogVideoX video decoder

Call `import_cogvideo_decoder(vae_dir, [frames, height, width], config_limits,
weight_limits, graph_limits, admission)` on a local AutoencoderKLCogVideoX
directory. Export `decoder.component.into_video_decoder()?` to run the
`vae` component through inference metadata. Supply `latent` in
[1, channels, frames, height, width] order after dividing the denoiser
latents by `decoder.scaling_factor`. The raw `video` tensor has RGB channels
on axis 1. For CogVideoX-2B, a [1, 16, 5, 4, 6] input yields [1, 3, 17, 32, 48].

This fixed-size graph preserves temporal convolution history across
two-latent-frame normalization windows. An odd clip keeps its first frame
at each temporal upsampling stage. The graph materializes the whole clip.
It supports the first-frame padding convention and direct latents without
quantization projections, channel statistics, shifts or inverted scaling.
Text encoding, sampling and video file encoding are outside this component.

### CogVideoX and EasyAnimate predictions

Import with `JointClip { model, batch, frames, text_tokens, latent_size }.import(...)`.
Use the latent frame count. Set `latent_size` to `None` for checkpoint geometry
or `Some([height, width])` for a patch-aligned latent grid at import time.
This keeps the training grid intact for rotary coordinates. Supply
`encoder_hidden_states` [batch, text tokens, text width], one `timestep` per clip and `sample`. Read `noise_pred` in the
same axis order after packaging with `into_transformer()`.

* `JointVideoModel::CogVideoX` uses [batch, frames, channels, height,
  width]. Fixed sinusoidal positions require the configured maximum caption
  length. Spatial rotary patches use a centered crop of the training grid.
  Temporal rotary patches use a prefix and cannot exceed the training
  extent. Temporal patch strides must divide the clip length. Supply one `ofs` value per clip if
  the checkpoint has an offset embedding. Learned positions are excluded.
* `JointVideoModel::EasyAnimate` uses [batch, channels, frames, height,
  width] with a single projected text encoder. The graph computes the
  aspect-preserving rotary crop and supports a prefix of separate text
  projections followed by shared blocks, with optional post-MLP norms.

These profiles predict one denoising step from external latents and captions.

### ConsisID

Use `JointVideoModel::ConsisId { vision_tokens }` with `JointClip` and
the CogVideoX spatial layout. For face-enabled checkpoints supply
`id_cond` [batch, LFE_id_dim] and one `id_vit_hidden_0`, `id_vit_hidden_1`,
… [batch, vision_tokens, LFE_vit_dim] per scale. The graph maps these
features to learned queries once and applies the checkpoint's cross-attention
at its configured interval. Face detection, vision encoding and any keypoint
preprocessing remain external. The scale count must divide extractor depth
and the injection interval must divide video depth.

### CogView3 Plus and CogView4

Use `CogView` with the desired batch, text token count and latent
`extent` [height, width]. Select `CogViewModel::Plus3` for the fixed
sinusoidal grid or `CogViewModel::V4 { attention_mask }` for two-axis
rotary positions. Both spatial dimensions must divide into whole patches.
The Plus3 patch grid must fit within `pos_embed_max_size` on each axis.

Package the imported component with `into_transformer()`. Supply FP32
`sample` [batch, channels, height, width], `encoder_hidden_states`
[batch, text tokens, text width], `timestep` [batch] and three [batch, 2]
inputs named `original_size`, `crop_coords` and `target_size` in pipeline
pixel coordinates. For masked V4 supply `attention_mask` [batch, text
tokens] with 1 for real tokens and 0 for padding. The graph generates
the position and conditioning embeddings and returns one NCHW prediction
as `noise_pred`. Text encoding and scheduler steps are external.

### GLM-Image

Select `CogViewModel::GlmImage { attention_mask }` in `CogView`. The
standalone transformer shares the CogView4 raster and mask conventions.
Supply glyph features as `encoder_hidden_states`, plus `sample`, `timestep`,
`crop_coords` and `target_size`. Omit `original_size`. Two additional
inputs have shape [batch, patch rows × patch columns] in raster order.

* `prior_token_id` contains Int64 indices into the checkpoint codebook.
* `prior_token_drop` contains Boolean flags. True clears the selected row
  before projection. Pass all true for the unconditional guidance branch.

The graph looks up selected rows at source precision and computes the
glyph and prior projections. Token generation, upsampling to the patch
grid and glyph encoding are external. This profile does not consume
reference-image KV caches.

### JoyImage Edit and Edit Plus

Import a fixed layout with `JoyImage::import` and package the component
with `into_transformer()`. Both profiles take FP32 `sample`, `timestep`
[batch] and `encoder_hidden_states` [batch, text tokens, text width].
The single-step `noise_pred` retains the input layout with the configured
output channel count. Text encoding, latent preparation and scheduling
remain external.

* `JoyImage::Edit` takes a latent `extent` [frames, height, width] and
  NCTHW inputs for `items: None`. With an item count, insert the item
  axis after batch and place the target last, after equal-sized references.
  Multiple items require temporal patch size one. The graph assigns the
  target the first rotary coordinates without moving the latent buffers.
* `JoyImage::Plus` takes [batch, capacity, channels, pt, ph, pw].
  Supply one list of [frames, rows, columns] **in patches** per batch
  entry in `grids`. Pack the target first, then each reference in raster
  order, and pad the tail to capacity. For example, grids [1, 2, 2] and
  [1, 1, 2] occupy six slots. Use `masked: true` with Boolean
  `encoder_hidden_states_mask` [batch, text tokens] to exclude padding
  and false text positions from attention. Without a mask every slot
  participates, as in the upstream transformer.

### Kandinsky 5

Use `Kandinsky5 { batch, extent, text_tokens, scale_factor }` with
`import` and `into_transformer()` for one regular-attention video
prediction. Set extent to the unpatched latent duration, height and
width. Positions start at zero on each axis. The three positive scale
factors divide temporal, row and column positions.

Supply FP32 `sample` [batch, frames, height, width, channels],
`encoder_hidden_states` [batch, text_tokens, in_text_dim],
`pooled_projections` [batch, in_text_dim2] and `timestep` [batch].
For visual conditioning, supply the already concatenated sample,
condition and mask with 2 × in_visual_dim + 1 channels. Read
channel-last `noise_pred`. Sparse attention, text encoding, scheduling
and latent codecs are outside this profile.

### Kandinsky 6

`Kandinsky6` imports one channel-last prediction. Set `extent` to the
latent frame count, height and width. Use `into_transformer()` with
FP32 `sample` [batch, frames, height, width, channels], `timestep`
[batch], `encoder_hidden_states` [batch, text tokens, in_text_dim]
and `pooled_projections` [batch, in_text_dim2]. A visual conditioning
checkpoint expects the noisy latent, conditioning latent and mask
concatenated along channels. Read `noise_pred` in the same axis order.

* Set `audio_tokens` to the audio sequence length for joint prediction.
  Supply `audio_hidden_states` [batch, audio tokens, in_audio_dim] and
  read `audio_noise_pred` alongside video. With `None` the graph omits
  the audio projections, encoder and cross-modal updates.
* Enable `masked` for a Boolean `encoder_attention_mask` [batch, text
  tokens] with true for visible keys. Enable `token_types` for Int64
  `visual_token_type_ids` [batch, patch frames] on checkpoints with
  a type table. Set `tail_reference` to give the final patch frame
  temporal coordinate zero, as used for an appended reference.
* Each video grid axis supports up to 128 patches. Audio and text
  each support up to 2048 tokens. Cross-modal rotary attention needs
  equal head widths. Legacy swapped modulation needs equal time widths.

The caller supplies encoded inputs and runs the scheduler and codecs.

### Kandinsky 6 SR

`Kandinsky6Sr { batch, extent }` imports one super-resolution tile.
Use `into_transformer()` with FP32 `sample` [batch, frames, height,
width, channels] containing the noisy latent, anchor latent and mask
in channel order, plus `timestep` [batch]. Read `noise_pred` in the same
layout. The caller handles tile overlap, scheduling and decoding.

Each patch grid axis is limited to 128 positions. Spatial grid dimensions
must be divisible by eight. The graph computes NABLA visibility per head
and layer, combining cumulative attention mass with an odd-sized sliding
window. Each 8×8 query tile shares a visibility row through grouped-query
Attention. A window covering the whole grid or threshold 1 skips the
selector. This represents the mask with standard ONNX operators. Skipping
masked dot products depends on the execution provider.

### AnyFlow and AnyFlow FAR

Use `VideoDenoiser::AnyFlow { extent }` or
`VideoDenoiser::AnyFlowFar { extent, last_only }` with
`extent = [frames, height, width]` and `into_transformer()`.
Supply FP32 `sample` in [batch, frames, channels, height, width] order,
`timestep` and `r_timestep` in [batch, frames] order, and
`encoder_hidden_states` plus optional `encoder_hidden_states_image` as
[batch, sequence, features]. The config selects r or t-r for the second
embedding. Spatial patches share each frame's modulation.

FAR requires a fixed positive `chunk_partition` covering all frames.
History before the last `full_chunk_limit` chunks uses double-sized
spatial patches. Each chunk attends through its own end. Read
`noise_pred` in sample order for the full-resolution suffix or, with
`last_only`, just the final chunk. The latter combines prefix prefill
and one prediction, including the upstream attention padding. It
recomputes history on each call and has no persistent KV cache.
These profiles cover inference without a separate clean training clip.

### HunyuanVideo sampling with precomputed dual text inputs

For the original guidance-distilled HunyuanVideoPipeline use
`import_conditioned_video(root, frames, admission, options)`. Set the
latent height and width, batch one, `NoiseInput::Supplied` and the exact
unpadded caption length in `t5_tokens`. For this model the caption tensor
is produced by Llama. Provide FP32 `encoder_hidden_states` shaped
[1, tokens, text_embed_dim] and FP32 CLIP `pooled_projections` shaped
[1, pooled_projection_dim]. Supply either `seed` or NCTHW `noise`.

One inference metadata request returns RGB `video` in TCHW order in
[0, 1]. It accepts runtime `steps` and `guidance_scale` (default 6).
The workflow scales guidance once per request and applies the fixed flow
shift to explicit unit sigmas. Only one positive row is evaluated per
step. External text encoding, true classifier-free guidance, image
conditioning and HunyuanVideo 1.5 are outside this profile.

### HunyuanVideo causal video decoder

Use `import_hunyuan_video_decoder(dir, [frames, height, width],
config_limits, weight_limits, graph_limits, admission)` for the original
AutoencoderKLHunyuanVideo profile. Divide the denoised latents by the
returned scaling factor before calling the decoder. Package the component
with `component.into_video_decoder()`. Both the FP32 `latent` input and the
unclipped RGB `video` output use NCTHW layout with a single clip.

For the original four-stage VAE, [1, 16, 5, 24, 32] yields [1, 3, 17, 192,
256]. Frame queries see all spatial positions through the current frame.
The default temporal windows advance three latent intervals at a time and
blend four decoded frames. Windows share the original parameters. Increase
the graph node budget for long clips.

### HunyuanVideo and HunyuanVideo 1.5

Call `import_hunyuan_video` with `VideoGeometry` and convert the result with
`into_transformer()`. Supply FP32 `sample` in [batch, channels, frames,
height, width] order, `timestep` in model units per batch row, and
`encoder_hidden_states` in [batch, tokens, features] order. Use unpadded
embeddings of the specified lengths. Read `noise_pred` in sample order.

* `HunyuanVideo::Base` takes `pooled_projections` and, for distilled
  checkpoints, `guidance`. For latent concatenation supply the combined
  sample. First-frame token replacement is unsupported.
* `HunyuanVideo::V15` takes `encoder_hidden_states_2` (ByT5) and
  `image_embeds`. As in Diffusers, an all-zero image tensor across the
  batch disables image attention. MeanFlow checkpoints take `timestep_r`.

These profiles use RMS query/key normalization and 4× feed-forward
expansion. For these standalone transformer calls, prompt encoding, sampling and video decoding remain external.

For `HunyuanVideo::Framepack`, supply four fixed lists of frame indices
in current, clean, 2× history and 4× history order. Each list must be
nonempty. All batch rows share these positions. The checkpoint needs
both the vision projection and the history embedder with 1×2×2 base
patches. Add `image_embeds` and three sample-layout inputs
`latents_clean`, `latents_history_2x` and `latents_history_4x` to the
base inputs. Each history input uses the sample's spatial extent and
the frame count of its own list. The graph replicates partial patch
edges, averages rotary phases at import time, and returns predictions
for current frames only.

### HunyuanImage

Use `import_hunyuan_image` with `VideoGeometry` and `into_transformer()`.
A two-axis patch configuration requires one frame in the geometry and
uses NCHW for `sample` and `noise_pred`. A three-axis configuration
uses NCFHW. Patch and rotary ranks must agree. All extents are latent
sizes before patching.

Supply FP32 `encoder_hidden_states` without padding and one `timestep`
per batch row. Set the optional ByT5 token count and supply unpadded
`encoder_hidden_states_2` when the checkpoint has a second text
projection. MeanFlow uses `timestep_r` and averages the two time
embeddings before adding optional `guidance`. The same RMS QK and 4×
feed-forward constraints apply as for HunyuanVideo.

### Helios

Use `VideoDenoiser::Helios { extent, indices }` and `into_transformer()`
with a multi-term memory checkpoint and 1×2×2 patches. The four fixed
frame index lists correspond to the current clip and the short, medium
and long histories. All lists must be nonempty and shared across batch
rows. The first list must span `extent[0]` frames.

Supply FP32 `sample`, `latents_history_short`, `latents_history_mid`
and `latents_history_long` in [batch, channels, frames, height, width]
order, using each list's frame count and the same spatial extent.
Also supply `timestep` per batch row and `encoder_hidden_states` in
[batch, tokens, features] order. Read `noise_pred` for the current clip.

The graph honors zero or shared history time, current-only or full
cross-attention and optional scalar or per-head history key gains. It
replicates partial patch edges and pools rotary phases as in Framepack.
The last block projects queries only for current frames while retaining
all history keys and values. The caller manages history between calls.

### MotifVideo

Use `import_motif_video` with `VideoGeometry` and `into_transformer()`.
Set the optional image token count when the model includes a vision
projection. Supply FP32 `sample` in [batch, channels, frames, height,
width] order, `timestep` per batch row and unpadded
`encoder_hidden_states` in [batch, tokens, features] order. Supply
`image_embeds` in the same token layout for vision conditioning.
Read `noise_pred` in sample order.

The profile supports LayerNorm, RMS query/key normalization and 4×
feed-forward expansion. The dual and single encoder stages can each
enable extra text attention. These paths exclude vision tokens from
their keys and values. Decoder blocks restart from the original
projected patches with the encoded video as context. The caller handles
latent preparation, scheduling and decoding.

### HunyuanDiT

Call `import_hunyuan_dit` on the transformer directory with
`[batch, latent_height, latent_width]`. Use `into_transformer()` for a
single prediction. Supply FP32 NCHW `sample`, one FP32 `timestep` per
row, FP32 `encoder_hidden_states` and `encoder_hidden_states_t5` at the
configured text lengths, and int64 `text_embedding_mask` and
`text_embedding_mask_t5` with 1 for valid tokens. The pooler reads
all T5 rows before learned padding replaces masked caption rows.

For style conditioning also supply FP32 `image_meta_size` with six
values per row and int64 `style` with one zero per row. With
`learn_sigma`, the second half of the `noise_pred` channels carries
the variance prediction. The profile uses the centered 512px rotary
grid, even block depth, LayerNorm and approximate GELU. Text encoding,
ControlNet residuals, scheduling and image decoding are outside this
profile.

### PriorTransformer

Call `import_prior` with the prior directory and `PriorOptions`, then
`into_transformer()`. This profile uses a linear text projection, four
additional tokens including a learned prediction token, SiLU time
conditioning and optional input and projection LayerNorm.

Supply FP32 `encoder_hidden_states` in [batch, tokens, features] order,
`proj_embedding` and noisy `hidden_states` as matrices, and `timestep`
as a batch vector. With `masked: true`, supply an int64 `attention_mask`
in [batch, tokens] order with 1 for valid text. This also activates
causal attention. With `masked: false`, all tokens attend bidirectionally.

Use `predicted_image_embedding` for the scheduler. The additional
`post_processed_prediction` applies the checkpoint's CLIP scale and
mean to that prediction. When sampling, apply the CLIP transform to
the final latent after the scheduler loop. Scheduling and downstream
image decoding remain caller responsibilities.

### Ideogram 4 and 4.6

Use `import_ideogram` with `IdeogramOptions` and `into_transformer()`
for one packed prediction. Choose `Ideogram::V4` or
`Ideogram::V46 { reference_tokens }` with zero reference tokens for
generation and a positive count for editing.

Supply compact FP32 `encoder_hidden_states`, optional
`reference_hidden_states` and `hidden_states` in that order. Each
tensor is [batch, modality tokens, features]. The graph projects only
the rows for that modality. Use the same concatenation order for
int64 `position_ids` in [batch, total tokens, 3] with time, height
and width coordinates. With `segmented`, supply int64 `segment_ids`
as [batch, total tokens] to isolate samples. Otherwise each batch row
is one sequence. FP32 `timestep` is a vector per batch or a matrix
[batch, total tokens] with `token_time`.

Read the final `image_tokens` rows of `noise_pred` for the target
velocity. The graph returns all packed rows. The caller handles text
encoding, patchification, scheduling and decoding.

### Ernie Image

Use `import_ernie_image` with `FlowGeometry` and `into_transformer()`
for one prediction. Rows and columns count patches. Supply NCHW
FP32 `hidden_states`, one FP32 `timestep` per row, FP32 `text_bth`
of shape [batch, text_tokens, text_in_dim] and int64 `text_lens`
of shape [batch]. Allocate at least one text slot. Each length is the
number of valid leading tokens, from zero through `text_tokens`.
It also sets the first rotary coordinate of every image patch in
that row. Read the NCHW output from `noise_pred`.

This profile uses QK RMSNorm, optional text projection and three
positive even rotary axis widths. Text encoding, scheduling and
latent decoding stay with the caller.

### PRX

Use `import_prx` with `FlowGeometry` and `into_transformer()` for a
single prediction. Rows and columns count patches. Supply FP32 NCHW
`hidden_states`, FP32 `encoder_hidden_states` in [batch, text tokens,
features] order, one FP32 `timestep` per row and an FP32
`attention_mask` of shape [batch, text tokens]. Use 1 for visible
tokens and 0 for padding. An all-ones mask selects the unmasked path.
Read the NCHW result from `noise_pred`.

Both direct and bottleneck patch projections support optional resolution
conditioning. The graph derives height and width from the input grid
before patching. Text encoding, scheduling and any latent decoding
remain external.

### Krea 2

Use `import_krea2` with `FlowGeometry` and `into_transformer()` for one
packed prediction. Supply FP32 `hidden_states` in [batch, image tokens,
channels] order, `encoder_hidden_states` in [batch, text tokens, encoder
layers, text width] order, `encoder_attention_mask` as [batch, text
tokens] with 1 for visible keys, and one `timestep` per batch row.
Use the same text layer ordering as the checkpoint. Read `noise_pred`
in image token order.

The graph fuses encoder layers at each token, refines the caption and
runs joint attention with the pipeline's rectangular grid coordinates.
Text positions are at the origin. Text encoding, image packing, sampling
and decoding remain external.

### OmniGen

Call `import_omnigen` with target `FlowGeometry` and an ordered slice of
`OmniReference` entries. Rows and columns count patches. Each
`after_tokens` counts only the original text IDs before that reference.
For example, offsets 1 and 3 with four IDs produce one text token, the
first reference, two text tokens, the second reference and the last
text token. Pass an empty slice for text-only conditioning.

Use `into_transformer()` with int64 `input_ids` shaped [batch, text
tokens] without padding or placeholders, FP32 `timestep` per row and
FP32 NCHW `hidden_states`. Supply each reference as an NCHW FP32
latent named `reference_0`, `reference_1`, and so on. All batch rows
use the same layout. The graph adds the time token and derives rotary
positions and attention boundaries. Read NCHW `noise_pred`.

The profile supports equal query and KV head counts, SiLU timestep
embeddings and short and long Su rotary factors. Tokenization, image
encoding, scheduling and decoding are external.

### NucleusMoE Image

Use `import_nucleus_image` with a single packed image grid per row and
`into_transformer()`. Supply FP32 `hidden_states` [batch, rows × columns,
in_channels], `encoder_hidden_states` [batch, text_tokens, joint_attention_dim],
`encoder_hidden_states_mask` [batch, text_tokens] with ones for visible
keys and zeros for padding, and normalized `timestep` [batch]. The graph
returns packed `noise_pred` with patch_size² × out_channels features.

Dense and expert-choice blocks can coexist. Each expert selects tokens
within each image according to the configured capacity. Expert matrices
stay in their source layout. The graph supports grouped KV heads and
both sigmoid and softmax routing. Caption encoding, scheduling and
latent packing and decoding are external.

### HiDream Image

Use `import_hidream` with `HiDreamGeometry` and `into_transformer()`.
The grid specifies patch rows, patch columns and T5 sequence length.
Supply FP32 NCHW `hidden_states`, `timesteps` in scheduler units [batch],
`pooled_embeds` [batch, text_emb_dim], `encoder_hidden_states_t5`
[batch, T5 tokens, caption_channels[0]] and `encoder_hidden_states_llama3`
[available states, batch, Llama tokens, caption_channels[1]].
Read FP32 NCHW `noise_pred`.

Provide the Llama hidden states in encoder order. The graph selects a
state for every double and single block using `llama_layers`, including
negative indices. This profile uses full-head three-axis rotary embeddings,
dense or shared plus routed SwiGLU experts and the upstream padding
capacity for rectangular images. Text encoders, scheduling and the
image codec remain external.

### Mochi

Use `import_mochi` with `VideoGeometry` and `into_transformer()`.
Set extent to latent frames, height and width before patching. Supply
FP32 NCTHW `hidden_states`, FP32 `encoder_hidden_states` [batch, tokens,
text_embed_dim], boolean `encoder_attention_mask` [batch, tokens] with
true for visible caption tokens and FP32 `timestep` [batch]. Read
NCTHW `noise_pred`.

The graph pools masked captions, computes head-specific rotary phases
from the original learned frequencies and updates both streams until
the final video prediction. Text encoding, scheduling and latent video
decoding remain external. This profile uses RMS-normalized queries and
keys, SwiGLU and a fixed grid with whole spatial patches.

### Cosmos video

Use `Cosmos { video, fps, per_frame }` with `import` and `into_transformer()`.
The video extent is the latent frame count, height and width. Set `fps`
to the actual video frame rate or omit it for unscaled temporal positions.

Supply FP32 NCTHW `hidden_states` with the configured input channels,
including any condition channel, FP32 `encoder_hidden_states` [batch,
tokens, text width] before optional cross-attention projection and a
boolean `attention_mask` [batch, tokens] with true for visible text.
For models with `concat_padding_mask`, supply FP32 `padding_mask`
[batch, 1, height, width] already resized to the latent grid.
FP32 `timestep` has shape [batch] or [batch, 1, frames, 1, 1] in
per-frame mode, which requires temporal patch size one.

Read NCTHW `noise_pred`. This text-conditioned profile supports
optional learned axis positions. Image-context attention, ControlNet
residuals, scheduling and codecs are outside this profile.

### Cosmos 3 Omni

Use `Cosmos3::import` and `into_transformer()` with a flat Diffusers
checkpoint. Each prediction packs one causal text prefix, one latent
video and optional sound and action sequences, in that order. The
action domain is selected at import. Supply these tensors.

| Input | Type | Layout |
| --- | --- | --- |
| `input_ids` | INT64 | [text_tokens] |
| `position_ids` | INT64 | [3, total_tokens] in temporal, height and width order |
| `vision_tokens` | FP32 | [1, channels, frames, height, width] |
| `sound_tokens` | FP32 | [sound_dim, sound_tokens] when enabled |
| `action_tokens` | FP32 | [action_tokens, action_dim] when enabled |
| `timesteps` | FP32 | One value per noisy vision patch, then each sound and action token |

Set `condition_frames` to the zero-based clean frame indices or an empty
vector. Include all frames in the coordinates. The graph pads spatial
edges to whole patches, so each frame uses ceil(height / patch_size)
× ceil(width / patch_size) positions. The caller supplies the upstream
coordinates including modality offsets and frame-rate scaling. The
graph applies the configured timestep scale internally.

The outputs `noise_pred`, `audio_noise_pred` and `action_noise_pred`
match their respective latent input layouts. Clean video frames have
zero predictions. All sound and action rows are noisy. This profile
covers a single packed item. Tokenization, scheduling and codecs are
external.

## Auditing architecture coverage

[Tracking issue #5740](https://github.com/justinchuby/nxrt/issues/5740) records the
tested profiles. From the repository root, compare a local Diffusers checkout
with the revision pinned in `scripts/diffusers_inventory.json` and verify
the registered workflow tests against an importer test run.

```sh
bazelisk test //:onnx-diffusers-importer-test --test_env=RUST_MIN_STACK=16777216
python3 scripts/audit_diffusers_inventory.py \
  --source /path/to/diffusers/src/diffusers \
  --test-log bazel-testlogs/onnx-diffusers-importer-test/test.log
```

Either flag can be used alone. The source audit parses Python without importing
it. It compares class and pipeline pairs from constructor annotations on public,
non-deprecated DiffusionPipeline subclasses, including inherited constructors
and optional alternatives. It considers exported transformers and U-Nets and
excludes the auxiliary components listed in the script. Dynamic registrations,
custom code and unannotated parameters are outside this inventory.

The log audit checks exact Rust workflow names. One parameterized test may
cover several classes. A null entry marks an explicit gap and is reported on
each run. Drift or a missing passing test fails the audit. Review numerical
assertions and input profiles before updating a registration. Passing the audit
alone cannot establish coverage of every pipeline, variant or checkpoint.

### Run the inventory with native plugins

Use the same fixture tests and numerical assertions on a machine with a
trusted Host plugin. Build the Bazel test above first. For example, on Apple
Silicon, from the repository root:

```sh
cargo build --release -p nxrt-ep-drift
python3 - <<'PYTHON'
import json
from pathlib import Path

route = {
    "library": "libnxrt_ep_drift.dylib",
    "provider": "ml_drift",
    "registration": "ml_drift:metal",
}
names = ["unet", "transformer", "clip", "clip2", "t5", "encoder", "vae"]
Path("target/release/inventory.json").write_text(
    json.dumps({"components": dict.fromkeys(names, route)})
)
PYTHON
python3 scripts/audit_diffusers_inventory.py \
  --test-binary bazel-bin/_onnx-diffusers-importer-test \
  --routes target/release/inventory.json
```

The audit uses the CLI's trusted component plugin format. Supply only
named routes. The runner selects the intersection with each fixture's
workflow, requires a routed denoiser and checks every selected assignment
against the engine's placement report. Each plugin must accept its entire
component. Unlisted components run on CPU. The audit fails on an unused
route, an unexpected provider, a missing placement or a failed test.

This checks small local fixtures without downloading model weights. It
does not measure throughput or establish full pipeline coverage. Precision
options apply only to plugin compilation. They do not relax test tolerances.

On a numerical mismatch, shared workflow comparisons print an
`inventory precision:` JSON record for each failing vector. Each record
includes a case label (`case`) and a one-based comparison index within
the workflow (`vector`). These comparisons defer numerical failure until
the workflow finishes so later variants can run. Execution errors and
structural assertions still stop the workflow immediately. The
audit counts finite failures where the nearest finite FP16 value would
pass the original assertion separately from those where even that value
would fail. Nonfinite pairs are counted separately. This is a diagnostic
for an FP16 output boundary. Intermediate operations can accumulate
error and subsequent FP32 operations can produce values between FP16
numbers. These counts describe only the reported failing vectors. They neither
identify a faulty operator nor change the pass criteria or exit status.
