# Bare GGUF in-memory construction

Native GGUF import opens an immutable GGUF source and builds an executable
typed graph with canonical inference metadata in memory. Shared
Rust builders live in `nxrt-mobius`; `onnx-gguf-importer` translates admitted
source roles into those builders. This path
uses neither a generated ONNX file nor a writable conversion-cache directory.
Ordinary ONNX/package resolution retains its existing confinement rules.

The [architecture coverage inventory](MOBIUS_ARCHITECTURE_COVERAGE.md) lists
the accepted structural profiles and their numerical evidence. Additional
architectures, experts, sliding-window/rotary modes and companion components
require complete typed implementations. Unsupported source semantics
fail with their actual field. The former bounded graph recipes remain regression
oracles, rather than the production architecture expansion mechanism.

On Apple Silicon, `--drift-metal` automatically selects fixed KV for
single-sequence token decoders with compatible indexed causal attention.
Set `--ctx-size` to bound the reservation. Without a limit the graph uses
the source context. Explicit `--fixed-attention` requires a context limit
and rejects incompatible topologies. Automatic selection leaves other
topologies on their existing import paths. A configured draft sidecar can
request ordered block inputs on either cache layout.

The loader resolves the native device from session options and explicit
overrides before admitting the source, then retains that choice for worker
reuse. Direct import supports CPU, built-in CUDA in `native-cuda` builds,
hybrid expert placement, and compatible native plugin placement. The selected
route must be available and admit the model's graph and weight bindings. An
unsupported or unavailable device does not silently select CPU. ONNX Runtime
reference execution uses a compatible model package or exported graph rather
than the admitted bare GGUF source.

For named, buffered text only, an Engine caller can explicitly select a
trusted AMD aggregate plugin with symbolic geometry and its standard factory.
`Engine::prepare_gguf_source` requires the canonical plugin path, a positive
explicit device byte ceiling, and a single Dense causal token decoder with
indexed logits, a generated mask, and FP16 append K/V. Loading inherits the
prepared factory and source mappings or requires an exact matching selection;
it never falls back to ordinary execution. The EP owns replay and physical
K/V; cancellation leaves the prior named turn committed. This opt-in does
not admit companion inputs, speculation, or automatic AMD selection.

For legacy GGUF companions declaring `clip.has_llava_projector`, the
`clip.vision.projection_dim` field describes CLIP's own head. The separate
media projector gets its output width from its tensors; that width must match
the decoder's input embedding width.

`nxrt_preprocess::image::ImageGridPlan` resolves rectangular pixel-area resize
and spatial merging together so preprocessing, graph construction, and token
accounting can use the same dimensions. Mobius can specialize a patch-only
windowed MLP projector to one resolved rectangle. Rotary coordinates, clipped
window visibility, and merger groups use the same grid. The graph exposes its
pixel dimensions and projected feature count. The dense lowering requires a
matching batch-one Float32 NCHW input and rejects grids whose score and mask
intermediates exceed its 512 MiB feasibility limit. Windowed GGUF admission still
refuses this profile: the serving path does not yet bind a request's resolved
grid to the corresponding graph or use its feature count for admission.

### Muse Glimmer 1.5 DFlash-2

Start with the original trunk GGUF and one matching DFlash-2 companion:

```sh
nxrt serve UD-Q4_K_XL.gguf --device cpu --model-id muse --ctx-size 1024 \
  --parallel 1 --no-mmproj \
  --dflash-model dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --spec-type dflash2 --spec-draft-max 8 --speculative-aliases
```

For hybrid KV, add `--cache-type-k q4_1 --cache-type-v q4_1
--cache-type-k-swa f16 --cache-type-v-swa f16`. The drafter uses its own
sliding K/V ring: it does not read or quantize the target's global K/V.
Compare `muse@dflash2` and `muse@plain` with the same deterministic request
(`temperature: 0`) and cache flags; `GET /v1/speculative?model=muse` reports
proposals, accepted tokens, and verification steps. Use separate fresh
prompts for the comparisons. A trunk without the required taps must be
reloaded with `--dflash-model` before using that drafter.

Select the exact published companion path rather than relying on a filename
glob in a repository with multiple variants:

| Published source (pinned revision) | Companion files |
|---|---|
| [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`; `dflash/dflash-Muse-Glimmer-1.5-30B-{BF16,NVFP4,Q8_0}.gguf` (choose one suffix) |
| [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

For example, `hf download unsloth/Muse-Glimmer-1.5-30B-GGUF
dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --revision
3fd47b689ebdc2e160b537717cae869a85e1811a` resolves the nested NVFP4 file.
Use the returned local path for `--dflash-model`. The pair must agree on
token IDs, required target block inputs, and shared embedding and head
geometry. Per-file generation, partial rollback, and greedy parity are
tracked in the [compatibility ledger](../server/LLAMA_CPP_COMPATIBILITY.md#muse-glimmer-15-dflash-2).

### NemoChonk Nano

For NemoChonk Nano, point `nxrt generate` at the first decoder shard and keep
the other shard in the same directory. The importer keeps the original packed
expert banks and uses the selected KV precision. Recurrent state stays Float32. Choose a context budget
appropriate for the available memory; at or below the checkpoint's indexer
TopK, the graph omits indexer scoring and state because no causal key is
excluded. Above TopK, sparse selection is supported by the graph, but the
append-cache fallback can copy growing KV and indexer state; short-context
performance does not characterize this path.

For text speculation, load the matching standalone draft with `--mtp-model`
(not as the decoder). The draft consumes the target's normalized hidden rows,
has its own sparse-MQA cache, and proposes tokens that the target verifies.
Use `--speculative-aliases` to compare `nemo@mtp` and `nemo@plain` without
reloading the target. `GET /v1/speculative?model=nemo` reports draft activity.
Partial acceptance on this target can require recurrent-state replay; enabling
MTP does not guarantee a throughput improvement.

```sh
nxrt serve NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --device cpu --model-id nemo --ctx-size 512 \
  --host-ram-limit 96GiB --parallel 1 --no-mmproj \
  --mtp-model mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type mtp --spec-draft-max 2 --speculative-aliases
```

In a Native CPU smoke using the published Q4_K_XL target and Q8_0 draft,
both aliases returned the same greedy completion text for "What is the
capital of France?"; MTP accepted 6 of 14 proposals across 10 verification
steps. This checks verification and rollback, not throughput.

For image requests, replace `--no-mmproj` and the speculative options with
`--mmproj mmproj-F16.gguf`. Send one `image_url` content part (a `data:image/png;base64,...`
URL also works) and a text part to `POST /v1/chat/completions`. The Pixtral
companion uses OpenCV-style float bicubic resize, caps the longest edge, and
aligns both edges to whole patch-merge groups without square padding. One
symbolic vision graph uses the actual patch rows and columns for rotary
coordinates and the channel-major merger. A 279×139 image resizes to 280×140
and has a 10×5 merged grid: 50 patch features and four learned row separators,
followed by the lexical `[IMG_END]` token. Context admission uses this actual
feature count. The published chat template moves a single trailing image ahead
of the user text. Using the F16 projector on a red-left, blue-right test image
of that size, NemoChonk answered: "The left side is red, and the right side is
blue."
`/apply-template` does not retrieve the image: it returns the span boundary and
text token count, with `null` for the two counts that depend on image size.

The legacy shared `clip.projector_type=qwen2.5o` names a combination:
`qwen2.5vl_merger` for vision and `qwen2a` for audio. It is not a valid
per-modality selector. Explicit modality selectors take precedence.
Automatic Qwen2A audio admission remains disabled. The Mobius fixed-mel
projector task accepts caller-preprocessed Float32 mel features for a fixed
frame count: its numbered stem uses strides 1 and 2, and non-overlapping
stride-2 average pooling before the final normalization drops an incomplete
pair. The task reports the exact projected frame count without admitting
encoded audio. It rejects nonreference block topology and bounds batch-one
Float32 dense score intermediates to 512 MiB before graph construction.
This per-shape runtime feasibility check is independent of learned position
capacity and the importer node, tensor, and inline byte limits; it does not
guarantee the whole model fits in memory. The vision selection does not bypass
windowed-projector admission checks. Combined companions must bind
audio projector weights through `mm.a.*`; unscoped `mm.*` belongs to vision.
Audio-only companions may use scoped and legacy unscoped names for distinct
projector slots, but duplicate aliases for the same slot are rejected.

To reproduce the opt-in CPU frontend fixture, run
`python crates/onnx-gguf-importer/tests/fixtures/run_qwen2a_encoded_contract.py`.
It verifies two pinned upstream JSON files and a 512 KiB projector header
range, then tests an encoded WAV through mel preprocessing and checks the
original projector's graph geometry. It does not run projector weights,
splice embeddings, or enable encoded-audio serving. Normal tests stay offline.

For standalone decoder verification, `onnx_gguf_importer::build_mrope` lowers
declared `qwen2vl.rope.dimension_sections` into an explicit INT64
`[3, batch, tokens]` position input ordered as temporal, height, width. The
caller supplies the rotary continuation coordinate independently of the
physical KV length. Ordinary GGUF builds retain the linear position contract;
this opt-in graph does not enable multimodal serving.

The decoder's embedded chat template must supply a distinct opener,
placeholder and closer at the image boundary. A companion configuration
cannot override them. For pretokenized input, remove the placeholder and
pass its insertion point between the opener and closer. Text requests
must omit all three tokens. Physical KV rows and rotary coordinates advance
independently. The worker checks the combined committed, replacement and
rollback KV payload before decoding pixels.

For an explicit Native CPU Engine worker, prepare the original GGUF and its
windowed `mmproj` with `GgufImportPolicy::windowed_image_max_peak_kv_bytes`.
Call `Engine::generate_windowed_cpu` with an optional `WindowedImageInput`
for a stateless image or text request. The Engine binds the prefill tape and
rotary continuation together after checking the exact splice, context, and
peak Host KV including retained rollback state. It acquires a scheduler slot
and the existing Native rollback reservation before decoding pixels or running
the projector. If projection fails or the caller cancels before projection,
the prior decoder is not reset.
The supplied byte slice is bounded before preprocessing;
this cap is not process RSS accounting. Raw workflow inputs cannot enter this
route.

### Muse Glimmer 1.5 image and video projectors

The published Muse Glimmer 1.5 `mmproj` files declare
`clip.projector_type=muse-glimmer-1.5`. This is a separate selector from the
legacy `muse-glimmer` projector; neither name aliases the other. The ordinary
paired-image path (`clip::build`/`clip::resolve`) refuses it, because its
images and videos need per-rectangle graphs. Use
`onnx_gguf_importer::clip::resolve_media_projector` instead; it returns `None`
for fixed-square selectors. It follows llama.cpp
b13581 (`models/muse-glimmer.cpp`, `mtmd-image.cpp`, `mtmd-helper.cpp`):

- **Temporal patch convolution:** two slices, `v.patch_embd.weight` and
  `v.patch_embd.weight.1`. A still image applies both slices to itself. A
  video pair applies slice 0 to the earlier frame and slice 1 to the later
  one.
- **Positions:** a learned square position table, resized with half-pixel
  bilinear interpolation to the actual patch grid. This is followed by 2D
  adjacent-pair RoPE, width first, without the legacy height/width swap.
- **Attention:** windowed attention over 32×32-patch tiles anchored at the
  top-left. Every fourth layer and the final layer attend globally.
  Activations are erf-GELU, even though `clip.use_gelu` is set.
- **Projector:** a channel-major 2×2 pixel shuffle, then a three-layer
  erf-GELU MLP (`mm.0`, `mm.1`, `mm.2`). Videos apply 2×2 average pooling
  before the shuffle.
- **Image grid:** the aspect-preserving grid of transformers
  `get_aspect_ratio_preserving_size`, in 28-pixel units, at most 1024 tokens
  by default (limit 4096). The image is stretched to the grid without padding,
  using Pillow-compatible Lanczos (`pillow_lanczos`) and mean/std 0.5. An
  image contributes `(width/28)·(height/28)` rows.
- **Video grid:** frames use 56-pixel units, at most 256 tokens per frame
  pair. Each pair contributes `(width/56)·(height/56)` rows.
- **Video sampling:** 2 fps, rounded down to an even count of 2 to 600
  frames, using float32 `linspace(...).long()` indices that always include
  the final frame. A one-frame video duplicates that frame.
- **Prompt layout:** each pair is preceded by `Time: %.1fs`; every pair after
  the first is also preceded by `<|vid_frame_separator|>`. The whole video is
  wrapped in `<|vid_start|>…<|vid_end|>`, and an image in
  `<|image_start|>…<|image_end|>`.

nxrt links no video codec. `nxrt_preprocess::video_input::FfmpegVideoDecoder`
runs `ffmpeg` and `ffprobe` (FFmpeg 5.1 or newer, for `-fps_mode`) from one
explicitly configured directory. It never searches `PATH`. Encoded bytes,
source frames, frame pixels, sampled frames and wall-clock time are bounded,
and every failure names the limit or missing executable. Frames are decoded at
the stored size; they are scaled only for a non-square pixel aspect ratio,
with the same filter as llama.cpp.

Loading a decoder with a `muse-glimmer-1.5` `mmproj` prepares an explicit
Native CPU projected-media worker. The projector declares its capability as a
`ProjectedMediaProfile` (limits, prompt tokens, video pooling and frame-pair
label); the Engine, CLI and HTTP APIs read that profile and name no model.
Each image or video is compiled for its exact rectangle and projected on the
CPU. The interior delimiters and timestamps are
embedded with the decoder's own token table, and the whole run is spliced as one
contiguous feature block with sequential positions. Media turns are buffered
and stateless. They reject sessions, streaming, tools, speculation (including
DFlash) and retained prefixes. A model loaded this way accepts only these
entry points, including for text-only turns; ordinary generation is refused
with an error that names them.

- **Library:** `PreparedModel::projected_media_capabilities()` reports the
  declared image/video support. Render with
  `PreparedModel::prepare_media_chat_prompt` using typed
  `TemplateContentPart::Image` and `TemplateContentPart::Video {}` parts. Then
  call `Engine::generate_projected_media_cpu` with
  `EncodedMedia::{Image, Video}` bytes in `media_kinds()` order.
- **CLI:**
  `nxrt generate model.gguf "describe" --mmproj mmproj.gguf --image a.png --video clip.mp4 --video-codec-dir <ffmpeg-bin>`.
  The prompt lists all `--image` files, then all `--video` files, then the
  text, in one user message.
- **HTTP:** `nxrt-server … --mmproj mmproj.gguf --video-codec-dir <ffmpeg-bin>`
  accepts, in any order, within one user message:
  - `{"type":"image_url","image_url":{"url":…}}`
  - `{"type":"input_video","input_video":{"data":…}}` (llama.cpp)
  - `{"type":"video_url","video_url":{"url":…}}`

  Each value is an HTTP(S) URL, a `data:image/…;base64,` or
  `data:video/…;base64,` URI, or raw base64. All attachments share the
  20 MB encoded budget. Requests must use `stream=false` and no session.
  Video parts are rejected unless the loaded mmproj declares video
  projection.

Without `--video-codec-dir`, images and text still work, and video requests
fail with an error naming the flag.

**Status:** the projector graph is exercised by a synthetic scalar oracle
(`crates/onnx-gguf-importer/tests/gguf_muse_glimmer_vision.rs`). Preprocessing is
covered by Pillow 13 Lanczos reference values and the sampling, grid and
FFmpeg frame-accounting unit tests. The Engine, CLI and HTTP binding builds
under Bazel (`//:nxrt`, `//:nxrt-server-bin`), and the wired
`//:nxrt-cli-prompt` and `//:nxrt-engine-speculative` tests pass. It has not
yet run against real weights. Real-weight image and video acceptance on the four published
projectors (Unsloth BF16/Q4_K_M/Q8_0 and Meta INT4) against `llama-mtmd-cli`
b13581 is still pending.

For one encoded audio span, prepare a separate explicit Native CPU Engine with
`GgufImportPolicy::single_window_audio_max_peak_kv_bytes`, the original Qwen2A
`mmproj`, the matching thinker JSON as `hf_config`, and the matching preprocessor
JSON under the `audio_processor` auxiliary role. The decoder must support
MRoPE and FP32 append KV. Pass encoded audio and a pretokenized prompt to
`Engine::generate_single_window_audio_cpu`, with the insertion index immediately
after the original audio opener and before the original closer. Omit the audio
placeholder ID; the Engine inserts the exact number of completed projector
rows and derives the rotary tape for those rows.

The worker rejects recordings outside one encoder window and checks physical
context and peak Host KV before running the projector. A failed or cancelled
turn does not commit decoder state; a successful turn does not retain audio
KV. Automatic companion detection is unchanged.

A server configured programmatically with this same explicit Engine policy
also accepts one buffered `/v1/chat/completions` request with one `input_audio`
part (`format: "wav"`, base64 `data`). Its original template must render a
structural audio slot and preserve the surrounding token IDs when compared
with the empty slot. If adjoining text retokenizes across the empty join,
adjust the text boundary; no whitespace is inserted automatically. Usage
counts the physical rows actually evaluated, including the projected audio.
This opt-in does not expose a CLI switch, streaming, token counting, other
endpoints, persistent sessions, slots, tools, multiple choices, mixed media,
multiple encoder windows, or CUDA.

To reproduce the original Omni acceptance, put the following verified local
files in `OMNI_AUDIO_ACCEPTANCE_ROOT`. Use `sha256sum` or `Get-FileHash` to
check each file before running the probe. The probe never downloads assets.

| Local file | Source | SHA-256 |
|---|---|---|
| `Qwen2.5-Omni-3B-Q4_K_M.gguf` | [Pinned GGUF release](https://huggingface.co/ggml-org/Qwen2.5-Omni-3B-GGUF/tree/75f1b73b657a50f5092502799457ccb4a4a1f9df) | `4b0bd358c1e9ec55dd3055ef6d71c958c821533d85916a10cfa89c4552a86e29` |
| `mmproj-Qwen2.5-Omni-3B-f16.gguf` | Same GGUF release | `f6d9276e9fa4f060c7abdbe886786cf31a8911b62770f8a54b7581b7b99fa27e` |
| `config.json` | [Pinned thinker config](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/config.json) | `20790f362c37a1718a3e764f597ae33dfc20177399762018dffaabf8321d4dd1` |
| `preprocessor.json` | [Pinned `preprocessor_config.json`](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/preprocessor_config.json) | `b47055ce61463ce143e9aab741d55c0aa520801a0a5d63be73c5b17cecb6bc69` |

```sh
cargo test --locked -p nxrt-engine --test gguf_single_window_audio_native \
  -- --ignored --exact original_omni_cpu_audio_prepare_project_splice_continue_and_retire --nocapture
```

The ignored probe runs the actual `prepare_model_source` → `from_prepared` →
`generate_single_window_audio_cpu` path with a 641-sample WAV and the original
tokenizer. It checks one projected row, decoder continuation, and audio KV
retirement. The pinned run observed 15 lexical and 16 physical positions.
The synthetic regression checks exact rotary coordinates; the original probe
neither captures the tape nor compares to an upstream numerical reference.

For the buffered HTTP probe, set `OMNI_ORIGINAL_HTTP_ROOT` to the same
verified local asset directory:

```sh
cargo test --locked -p nxrt-server --test gguf_single_window_audio_http \
  -- --ignored --exact original_omni_buffered_chat_http_projects_once_and_reports_physical_usage --nocapture
```

The probe posts one accepted Chat JSON request to the actual in-process Axum
router, with the original template and newline-separated audio boundary. It
checks physical usage and assistant content against the model's typed plan
and returned token records, with no retained media KV or named session. The
pinned run observed 25 lexical IDs, 26 physical prompt positions, and two
generated tokens. It also checks streaming and malformed WAV refusal. The
probe neither downloads weights nor uses a TCP connection.

To opt into one still image per stateless `/v1/chat/completions` request:

```sh
nxrt serve /read-only/models/model.gguf --device cpu \
  --mmproj /read-only/models/mmproj.gguf \
  --gguf-windowed-image-max-peak-kv-bytes 1073741824
```

Send one `image_url` part with text in the user message and request only one
completion (`n` or `n_cmpl` set to 1, or omitted). The decoder's original template
must render its image markers, which the server checks before fetching the image.
Prompt usage counts the exact image features. After a successful turn the
stateless image KV is retired before response content is published.
Use a separate ordinary decoder for text-only serving. Responses and Messages
endpoints do not admit this opt-in image path, nor does it admit audio, mixed
media, persistent sessions, slots, or CUDA.

The separate Engine-only `GgufImportPolicy::windowed_cuda_image_max_peak_kv_bytes`
opt-in requires an explicit single-sequence Native CUDA device with governed,
on-demand Device allocation. Bind the original decoder template and image with
`PreparedModel::prepare_windowed_chat_prompt` and call
`Engine::generate_prepared_windowed_cuda` on a dedicated empty Engine. The
projector and embedding/position producer run on Host; only the decoder runs
on CUDA, through eager routed inputs without CPU decoder fallback. A request
retires its logical KV owner on success or failure instead of publishing a
reusable cache. The worker also enforces the loaded decoder's hard physical
context before projection and shortens the output budget to the remaining
context. The byte ceiling bounds the logical KV payload; the Device
governor separately accounts for actual allocations, including reusable
physical capacity. This opt-in does not enable CUDA image HTTP, capture,
speculation, audio, mixed media, or named continuation.

## Resources

```sh
nxrt serve /read-only/models/model.gguf --device cpu \
  --host-ram-limit 1GiB
```

Choose Host capacity for original weight mappings, tensors, graph construction
and request state; this example does not imply an arbitrary model fits1GiB.
Bare GGUF loading succeeds with the default absent Disk-spill allowance. Disk
capacity remains available for actual runtime offload features, independently of
this in-memory graph path. No conversion-cache flag, environment variable or policy alias remains.

`nxrt_model_io::gguf_source::GgufSourceSelection` identifies either a discoverable
entry or an exact, complete member role. Header split numbering, not caller
order, determines metadata authority. Engine import and server cache inspection
share Model I/O's default bounds: 256 members per role and 64 MiB per header.
`GgufImportPolicy` lets Engine callers configure these bounds and limits metadata
construction, major inline numeric graph constants and logical expansion
inventory. These are coarse safeguards, not per-node or ordinary-header quota
accounting. `ImportedKvStorage` declares
execution KV storage separately from the paged mirror codec. Input embedding capacity, output logits width and tokenizer inventory
remain independent; input-only IDs are legal when their real embedding row exists.

For LFM3, the selected execution KV storage applies to attention keys and values,
not short-convolution history. Keys are rounded after normalization/RoPE and
values after projection, before attention; attention accumulation remains
Float32. Short-convolution history and audio-component state remain Float32.

### Independent attention cache precision

Mobius emits one logical Float32 graph with key and value roles. A token-only
decoder prepared once with `Engine::prepare_model_source` can run through
`Engine::from_prepared` with different K/V settings. Native specializes a
private graph and its state contracts before placement. Each pair has its own
execution identity. EPs decide whether to fuse the conversion boundaries.
A supported graph alone does not guarantee a fused kernel.

Hosted companion workflows seal their execution contracts during preparation.
Prepare them again to change precision. Windowed image execution requires
Float32 for both components. Explicitly typed ONNX packages retain their ABI.

Bare GGUF attention defaults to Float16 for both components. Set the common
default with `--gguf-kv-storage` or `NXRT_GGUF_KV_STORAGE`. Each explicit
component overrides only its own default, regardless of argument order.

```sh
nxrt generate model.gguf --cache-type-k f16 --cache-type-v fp8 --prompt "Hello"
```

Each flag accepts `f32`, `f16`, `bf16` or `fp8`. For equal head dimensions
the example retains three bytes per K/V element pair, compared with four
for two Float16 components. This counts payload only. FP8 uses E4M3FN with
constant scale 1, round-to-nearest ties-to-even and saturation at ±448.
Current rows round before attention so chunking keeps the same storage
boundary. Quantization can change tokens. Validate quality on your workload.

Rust callers set `GgufImportPolicy.cache_type_k` and `.cache_type_v`.
`cache_types()` resolves defaults. `page_storage(layers)` builds the
corresponding `KvQuantConfig` for `PagedKvCache::new_with_quant_config`.
The unit-scale FP8 page encoding preserves graph rounding. The separate
paged quantization policy can use per-token, per-head scales for other
workloads. The optional host mirror codec (`--kv-cache-dtype`) accepts f16
and f32 for GGUF. Native contiguous execution needs no duplicate mirror.

The CPU EP lowers eligible Attention graphs to `StorageAttention`. It reads
each retained component in tiles with FP32 accumulation. Paged GQA borrows
FP32 rows and decodes narrower rows into reusable head-sized scratch.
EPs check their own graph and dtype capabilities. Graphs without a matching
lowering can execute explicit ONNX casts or fail provider admission.
The CUDA storage fusion requires matching supported types. Compact verify
also requires an explicit plugin declaration for each compiled port pair.

Connector chunks carry native-endian bytes and distinct K and V tags.
They require uniform geometry and encoding across layers, dynamic attention
and no additional recurrent state. Restores check every chunk before writing.
Existing ONNX packages declare their own port types. The component flags
apply to GGUF import. Speculative GGUF sidecars currently require matching
K/V types and the windowed image worker requires Float32 for both.

Native packed projections default to integer activation dots, like llama.cpp:
Q8_K for supported K-quant weights (including Q2_K on CPU, but not on CUDA),
then Q8_0 for supported Q4_0/Q5_0/Q8_0 weights. Each projection selects the
first choice its execution provider implements; other weight formats retain
Float32 arithmetic. See the
[provider capability table](../quantization/PACKED_ACTIVATION_ARITHMETIC.md).
The import records the choice in the graph's
`pkg.nxrt.packed_activation_arithmetic` model metadata, where execution
providers read it. Select it with `GgufImportPolicy::packed_activation_arithmetic`
or `--gguf-activation-arithmetic` (`float32`, `q8_k`, `q8_0`, or an ordered
list such as `q8_k,q8_0`). Invalid or duplicate choices fail admission. This
policy is independent of `--gguf-kv-storage f16`; both choices can change
generated output and must be included in correctness and performance
comparisons.

## Tiered RAM+SSD prefix KV caching

Native decoders (including hybrid GDN+QSA models such as Qwen4 on Drift Metal)
support content-addressed two-tier RAM+SSD prefix block caching via
`--kv-cache-dir` (`NXRT_KV_CACHE_DIR`), `--kv-cache-ram-bytes`
(`NXRT_KV_CACHE_RAM_BYTES`, default `2GiB`), `--kv-cache-disk-bytes`
(`NXRT_KV_CACHE_DISK_BYTES`, default `16GiB`), and
`--kv-cache-block-tokens` (`NXRT_KV_CACHE_BLOCK_TOKENS`, default `256`).
Prompts are chained with SHA-256 across 256-token blocks; fixed-capacity KV
tensors are active-row trimmed on disk and paired with exact-boundary recurrent
sidecar files (`_recurrent_sidecars/<sig>/<hash>.nxrec`) written atomically in
the background so warm prefixes survive requests and server restarts.

## Realtime audio companion

For a supported realtime audio GGUF and its matching original `mmproj`, supply
the semantic JSON files explicitly. For example, with the LFM3-Omni sources:

```sh
nxrt serve model.gguf --device cpu \
  --mmproj mmproj.gguf --hf-config config.json \
  --gguf-source-config processor=processor_config.json \
  --gguf-source-config audio_codec=audio_tokenizer/config.json \
  --gguf-source-config audio_codec_math=codec-math.json
```

`codec-math.json` supplies the two scalar facts not serialized by the original
codec config: `{"rope_base":1000000,"epsilon":0.00001}` for the released
LFM3-Omni codec recipe. The server exposes the profile at `/v1/realtime` with
explicit audio commits; this profile does not advertise Duplex or live
Transcription mode, and it rejects external tool results. Request
`output_modalities: ["audio"]` for speech or
`["text", "audio"]` for interleaved text and speech. Select exactly one file per
role; the loader never discovers nearby JSON files or downloads them. These
options apply to this serve invocation, not to per-model INI preset entries.

The current profile admits text and audio, not image/video, voice/language
selection, external tool results, live transcription or full duplex. Incoming
audio is prefilled incrementally; generation starts after commit. Original
packed weights remain shared across the encoder, decoder, depthformer and
codec graphs. Sliding attention and DSP tails are bounded; the vocabulary head
runs only for text slots. Cancellation discards unfinished PCM and analysis
tails, and the next turn closes any interrupted conversation wrappers.

For local push-to-talk, open `nxrt_engine::application::voice::VoiceSession`
on the engine owner thread. Read `format()` before starting capture. Submit
normalized mono samples at `input_hz` in chunks up to `max_input_samples`.
Call `commit()` once, then `poll()` whenever the player has capacity. Each
operation needs a fresh generation control. Queue each packet at `output_hz`,
including audio on the terminal packet. Empty packets can precede more audio.

After the first `push()`, give the player a `playback()` handle. On interruption,
call `discard()` immediately, flush the device queue and call `interrupt()` on
the owner between steps. Check `packet.samples()` just before submission.
Discarded packets return `None` permanently. Starting a new turn or dropping
the session also invalidates queued packets. Reopen after a native step fails.

Original Q4_K_M backbone plus Q8_0 projector acceptance exercises a spoken
arithmetic question yielding `Four.` and PCM, repeated mixed text/audio quotas,
and text recovery after cancellation. Run the opt-in
`gguf_realtime_native` and `lfm3_omni_realtime` tests with the original sources;
the voice application interruption test and the server test require
`LFM3_OMNI_PCM16`, a 16 kHz mono PCM16 spoken question
containing "What is two plus two?".

This is incremental streaming support, not a CPU realtime-speed or llama.cpp
performance-parity claim. Earlier Float32-activation CPU profiles identified
packed projections as the dominant graph-execution cost. Complete packed blocks
decode directly into
bounded row scratch; only partial tails need an intermediate block. Original
source tests log greedy token IDs, PCM bit hashes and dense-expansion counts
to check that optimizations preserve output and packed weight execution.
Q4_K and Q6_K decoding select AVX2 at runtime on capable x86-64 CPUs and retain
portable decoding elsewhere. These paths preserve float32 dequantization
arithmetic unless integer activation arithmetic is explicitly selected; neither
path implies inference parity.

CPU Q8_K projection repacks share immutable node-scoped storage across concrete
activation shapes, including fused projection banks. Retiring a compiled shape
does not rebuild its constant weight repacks; admission, original weight identity
and allocation authority still govern reuse. This does not share mutable
conversation state or change the selected arithmetic.

Measure first visible text, first completed word, first PCM, full-buffer-ready
and response completion separately. Report actual shared slots and audio
amount, worker/affinity settings, KV precision and background load alongside
timings; a budget-limited reply is not natural completion. The browser demo
buffers complete responses before playback, which is separate from the model's
first-PCM latency. Short audio-only prompts can have substantial leading
silence; general perceptual speech-quality parity has not been established.
GPU support and uncontended performance remain unverified for this profile.

## Source and execution ownership

Preparation opens the confined regular source once and retains its original
admitted read-only mapping. Header scanning, tokenizer construction, typed
weight bindings and complete source digest consume that source. Keyed graph
binding resolves original GGUF tensor names/ranges against that same admitted
source into the canonical WeightStore. It does not reopen a path to find weights
and does not serialize an intermediate graph to disk.

Prepared capabilities hold the graph, contracts, tokenizer and original source
owner. Worker factories reuse the capability, retaining actual backing rather
than repeating conversion. Physical filenames need not be UTF-8; portable
identity uses the logical label `source.gguf`. Identity binds original source
bytes, compiler-source inputs and selected semantic policy, with framed labels
and lengths; weights are not hashed a second time for compiler identity.

Pathname replacement does not replace an already-open source. The fd does not
protect against hostile in-place writes: ordinary extent/mtime/file-identity
witnesses are rechecked during preparation and publication, and loaded model
sources must remain immutable. No filesystem snapshot guarantee is claimed.
Prepared capabilities remain bound to their original Host/process authority;
loading through another authority refuses before execution and permits a
corrected retry through the original owner.

## Cancellation and accounting limits

`ModelLoadControl` is separate from generation cancellation. Hashing checks its
capability per bounded block; typed model resolution, graph construction,
metadata, session loading and publication expose actual checkpoints. Registry
load tickets prevent stale constructors or disconnected waiters from publishing
models; blocking owners finish teardown before their completion witness. Existing
active handles retain their own normal lifetime through unload/shutdown.

Original mappings, numeric buffers and imported payloads retain their real early
allocator/process owners. Ordinary graph/header envelopes do not receive tiny
per-object grants. Lazy decode/verify siblings follow the actual selected storage
policy and matching allocator authority; managed Engine loading cannot silently
replace missing funding with an ungoverned system allocation.

Standard index/tokenizer/metadata/IR constructor allocations retain explicit
coarse input/expansion bounds. These logical limits and owned source lifetimes
are not complete allocator accounting, hard physical residency or aggregate RSS
ceilings. A compiled in-memory graph is not a persistent package/cache artifact.

## Multi-model serving memory budget, pinning, and live reload

When serving multiple models (`--models-config` or `--models-dir`), you can cap
combined resident memory across loaded models via `--max-loaded-memory`
(`NXRT_MAX_LOADED_MEMORY`, accepting explicit bytes such as `32GiB`, a
host-RAM fraction such as `0.85`, or `auto`) alongside `--max-loaded-models`
(`NXRT_MAX_LOADED_MODELS`). Both `--host-ram-limit` (which defaults to
`auto`) and `--max-loaded-memory auto` share one unified OS-headroom formula:
detected host (or Linux cgroup v2/v1) RAM minus `--os-memory-reserve`
(`NXRT_OS_MEMORY_RESERVE`; programmatic YAML configs may also set
`serving.memory.limits.os_memory_reserve` via `EngineConfig::from_yaml`).
When `--os-memory-reserve` is omitted, OS headroom adapts monotonically to the
running environment without wasting high-RAM machines:
`clamp(5%, 512MiB..4GiB)` on headless Linux (e.g. `508 GiB` usable on `512 GiB`),
`clamp(12%, 2GiB..8GiB)` on Linux desktop, `clamp(15%, 4GiB..16GiB)` on macOS
unified memory (e.g. `12 GiB` on `16 GiB`, `54.4 GiB` on `64 GiB`, and
`496 GiB` / `96.9%` on a `512 GiB` Mac Studio), and `clamp(15%, 3GiB..12GiB)` on
Windows desktop. Pass `--os-memory-reserve <BYTES>` (for example `8GiB` or `0`)
to override the default reserve explicitly. CPU compute worker pools also apply
interactive-friendly scheduling QoS on desktop OSes (macOS
`QOS_CLASS_USER_INITIATED`, Windows `THREAD_PRIORITY_BELOW_NORMAL`, Linux
desktop nice `+2`, no-op on headless Linux; opt out with
`NXRT_CPU_WORKER_QOS=0`). Idle unpinned models are evicted in LRU order
before admitting a new model; models marked `pinned = true` in config (or pinned
via `POST /v1/admin/models/{id}/pin` and unpinned via
`DELETE /v1/admin/models/{id}/pin`) and models currently serving in-flight
requests are never evicted. Call `POST /v1/admin/reload` to re-read
`--models-config` or `--models-dir` live, keeping unchanged models hot while
draining removed or updated entries.

## Metal desktop responsiveness & GPU scheduling

On macOS / Apple Silicon, Drift Metal protects desktop compositor
(`WindowServer`) responsiveness across arbitrary model sizes and architectures
via three controls:
- `NXRT_DRIFT_METAL_INTER_RUN_YIELD_MS` (default `1.5`; `0` disables): yields a
  brief uncontended GPU breathing window after heavy forward passes
  (`>= 20 ms` GPU time, such as prefill chunks or multi-token speculative
  verify) without adding latency to fast `S=1` decode steps or triggering
  mid-graph `NoCopy` weight slab eviction in Apple Paravirtual Metal.
- `NXRT_DRIFT_METAL_TARGET_CB_MS` (default `4.0`; `0` disables adaptive
  resizing): closed-loop target GPU duration per split command buffer so heavy
  prefill, MoE verify, Vision, or Diffusion graphs automatically adapt their
  dispatch slice size across arbitrary model architectures.
- `NXRT_DRIFT_METAL_MAX_INFLIGHT` (default `0`; `1..=64` enables optional
  mid-graph sliding-window CB backpressure on bare-metal GPUs; macOS 15+
  bare-metal hosts also pin imported `NoCopy` weight slabs via
  `MTLResidencySet`).
- `NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR` (default
  `$XDG_CACHE_HOME/onnx-genai/metal-pipelines` or
  `~/.cache/onnx-genai/metal-pipelines`, or `NSCachesDirectory` on iOS; set to
  `0`, `off`, `none`, or empty to disable): persistent on-disk
  `MTLBinaryArchive` compute-pipeline cache keyed by Metal device, OS build,
  and Metal language version. Stored in a private user-owned `0700` directory
  with `0600` atomic `fsync`-backed writes (capped at `256 MiB` on disk and
  `4096` newly compiled pipelines per process). Drift writes the first
  compilation batch immediately. The automatic cache then sets the next
  save threshold to one quarter of the pipelines already saved in the
  active archive, rounded down and bounded between 32 and 256. Reaching
  the 4096-pipeline limit also triggers a save. An explicit cache directory
  keeps the fixed threshold of 32 for packaging.
  Normal process teardown saves the remainder. Between completed graph
  compilations with successful writes, an abrupt exit can leave up to 255
  pipelines to recompile in automatic mode or 31 with an explicit directory.
  The v2 filename selects indexed archives. Preserve the entire file
  when staging a package. The index filters out unrelated snapshots
  before driver lookup. Existing v1 files will be rebuilt on demand.
  Loaded archives are read-only. Each process collects misses in a fresh
  in-memory archive. With automatic cache placement and a free regular slot, Drift
  keeps a successful checkpoint available for lookup and starts a new
  writer once the process has added at least 128 pipelines including
  a compile miss. Each subsequent split requires at least twice the
  cumulative count at the previous split. This limits repeated writes
  when later graphs compile. An explicit directory keeps the original
  single-writer behavior for staging a packaged archive.
  The per-device cache has 32 regular snapshot slots per OS and
  language version. Four extra slots hold small copies of frequently
  needed pipelines from archives larger than 8 MiB. A writer can copy
  up to 64 pipelines before its first miss. These copies rotate separately,
  so a full regular cache can still avoid reopening large archives on
  subsequent runs.
  When a set fills, a writer can atomically replace the oldest numbered
  snapshot it loaded in that set if the file still matches its original identity,
  size and modification time. Rotation skips the unnumbered archive,
  which can contain a prepared package, and files replaced by other
  writers. If no candidate qualifies, compilation continues in memory.
  The directory-wide byte cap still applies independently.
  Each writer serializes and syncs its own temporary file before taking
  the cache lock. Under the lock it revalidates the file, selects a slot,
  publishes the archive and prunes old snapshots. To check lock availability
  during serialization, run `python3 scripts/check_metal_archive_lock.py --`
  followed by a command that compiles Metal pipelines. The probe provides
  a fresh private cache and removes it on exit.

## Validation scope

The maintained Native source tests cover independent scalar logits and
full/incremental KV, mixed runtime head widths, F32/F16/BF16 storage, packed Q4,
embedded/raw tokenizer products, input-only IDs, no-Disk/read-only loading,
resource refusal and retry, source replacement/mutation, foreign authority,
construction cancellation and actual worker/HTTP behavior. Their definitions need
fresh revision-bound execution for the combined typed-builder path; older
recipe-only receipts do not establish that runtime result or all architecture,
mmproj, device and format combinations.
