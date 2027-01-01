# nxrt-server

The `nxrt` command-line tool and OpenAI-compatible server use Native
execution. Install the CPU wheel with `pip install nxrt-server` on CPython
3.10+. On Apple Silicon, `pip install 'nxrt-server[mlx]'` also installs the
MLX plugin. The launcher locates the plugin without importing it.

## Commands

```bash
nxrt serve ./model                # OpenAI-compatible HTTP server
nxrt serve --models-dir ./models   # ... or serve every model under a directory
nxrt generate ./model "Hello"      # one-shot generation
nxrt import model.pt2 -o model.onnx.json
nxrt import model.gguf -o decoder.onnx
nxrt import ./pipeline --package-dir image-pipeline --latent-height 64 --latent-width 64 --steps 20 --guidance-scale 7.5
nxrt import ./checkpoint -o ./checkpoint/model.onnx
nxrt import ./checkpoint --package-dir exported --model-format textproto
nxrt show ./model                  # resolved files + metadata
nxrt list ./models                 # list models
nxrt version                       # version + execution providers
```

`import` writes a graph in binary (`.onnx`), TextFormat (`.onnx.textproto`)
or ProtoJSON (`.onnx.json`). Use a new directory with `--package-dir` for
a manifest and matching workflow. Package formats are `binary` (default),
`textproto` and `json`. A loose Transformers graph references its
immutable SafeTensors by relative path. The package copies each shard into an
independent file unless you request `--exclude-weights`.

Causal decoder packages expose a v3 `step` program and an optional
`generate` interface over the same graph. For Transformers, include
`tokenizer.json` and declare `eos_token_id` in `generation_config.json`
or `config.json`. The generation settings file takes precedence for
sampling. The importer handles greedy selection, repetition penalty,
temperature, top-k and top-p. Beam search needs a separate driver.
For GGUF, pass one file or any member of a complete numbered split set.
The package includes its embedded tokenizer and stop IDs and declares
greedy selection. In Rust, open the package with `ApplicationModel::open`
and borrow `model.generator("generate")?` to apply a request policy
and seed. Use `model.call` on the same handle for raw decoder outputs. A loose decoder with `--metadata-out` exposes only the tensor
program. A bare graph needs no tokenizer.

A Diffusers directory with `model_index.json` exports multiple graphs and
tokenizer assets. For SD and SDXL still images,
`nxrt import ./pipeline --package-dir exported` reads default latent dimensions
from UNet `sample_size`. Override either axis in latent cells at import or
use `--height` and `--width` in pixels at generation. Fixed grids require
both latent dimensions at import. For dynamic SD, SDXL and FLUX text
packages, `--batch` sets the default number of images (1 if omitted).
FLUX defaults to 128 latent cells per axis. Its pixel dimensions must
be multiples of twice the VAE expansion. All images in a FLUX request
share one prompt. When FLUX uses guidance embeddings, `--guidance-scale`
defaults to 3.5 for text generation and 7 for editing. An import override
sets both defaults. Generation overrides apply to one request.
For FLUX text packages, `--t5-tokens` sets the default padded length at
import and overrides it for one generation. Omit it for the source limit
capped at 512 tokens. This setting leaves the CLIP length unchanged.
`--steps` sets the default for the request's scalar `steps` input (20 if omitted).
For dynamic SD, SDXL, SD3, SD3.5, AuraFlow, PixArt and Latte text packages,
`--guidance-scale` defaults to 1.
Each request can enable CFG with a value above 1 or disable it with a
finite value at or below 1. See the [pipeline contract](../onnx-diffusers-importer/README.md).
Use `--exclude-weights` with Transformers, Diffusers or GGUF to keep only external
initializer names, types and shapes alongside inline graph constants. Supply
the original containers via Native `keyed_weight_file` when loading the graph.
On macOS the default copy can use an APFS clone. Use `nxrt import --help` for PT2-specific options.

`generate` and `show` accept a model directory, a config file inside it or
a standalone `.nxrtpackage` archive. For example, a package can
declare two generation programs sharing one component registry.

```sh
nxrt show ./model.nxrtpackage
nxrt show ./model.nxrtpackage --workflow quick.reply
nxrt generate ./model.nxrtpackage --workflow quick.reply "Hello"
```

Omit `--workflow` to use `pipeline.workflow`. Supply an exact, case-sensitive
key from `pipeline.additional_workflows` to select a named program. Even
`--workflow root` looks for a key named `root`. An unknown name fails before
execution. This selection is independent of model-package variants.

`show` lists declared keys and describes the selected program's files, typed
inputs, outputs, opaque slots and component contracts without opening sessions.
The list includes helper programs. Use `--workflow` to check the selected
declarations separately for explicit `ManagedWorkflow` calls and text generation.
For example, a caller can supply required initial KV through `ManagedWorkflow::start`.
Text generation needs empty initial slots, one token stream, a tokenizer and a
context limit. An eligible declaration still needs compatible graph contents,
providers, resources and request values at execution time. The server continues
to use the default root. Selecting a key locally creates no HTTP endpoint.

### Generate a PNG from an exported workflow

Export a local SDXL text pipeline once and reuse it for both requests.

```sh
nxrt import ./pipeline --package-dir exported
nxrt generate ./exported "A mountain at sunset" --seed 42 --output sunset.png
nxrt generate ./exported "A mountain at sunset" --width 1024 --height 768 --steps 30 --guidance-scale 7.5 --negative-prompt "fog" --seed 42 --batch 2 --output sunsets
```

For still images, an RGB editing package also includes `latent2image` and a source-free
workflow named `text2image` for prompts or `class2image` for DiT.
All three workflows share the text encoders, denoiser and VAE decoder.
RGB editing remains the default. To skip VAE encoding, select `latent2image`
and supply `--source-latent` with an FP32 NCHW SafeTensors tensor named
`source_latent` after applying the model's latent shift and scale.
Select the source-free workflow to generate without a source or strength.

```sh
nxrt import ./pipeline --edit-strength 0.6 --steps 20 --package-dir edit
nxrt generate ./edit "A mountain at sunset" --workflow text2image --steps 30 --seed 42 --output mountain.png
nxrt generate ./edit "A snowy mountain" --source-image mountain.png --steps 24 --strength 0.5 --seed 42 --output snow.png
nxrt generate ./edit "A snowy mountain" --workflow latent2image --source-latent clean.safetensors --strength 0.5 --seed 42 --output snow-latent.png
```

For Latte and AnimateDiff (SD or SDXL), import with `--edit-strength` to
include three video workflows. The default edits a clip. Pass one
`--source-image` per frame in playback order. The `latent2video` workflow
accepts the same scaled `source_latent` format with frames on axis zero.
The `text2video` workflow generates a clip from scratch. Use
`--output-frames` to decode a subset after temporal denoising.

```sh
nxrt import ./sd --motion-dir ./adapter --frames 4 --edit-strength 0.6 --package-dir video
nxrt generate ./video "A snowy mountain" --source-image first.png --source-image second.png --strength 0.5 --steps 20 --seed 42 --output snow.mp4 --fps 8
nxrt generate ./video "A forest" --workflow text2video --frames 4 --seed 42 --output forest.mp4 --fps 8
```

Repeat `--source-image` to edit a batch of equal-sized images (128 MiB total
encoded input limit). The workflow derives batch and pixel dimensions from the
sources. Explicit dimensions must agree. Strength is in (0, 1] and must retain
at least one sampling step. Omit `--strength` or `--steps` to use the
corresponding import default. Each override applies only to that request.

`--steps` specifies the full schedule before editing. For example, the SDXL
edit above retains 12 of 24 steps. Discrete schedulers round down the number
of retained steps. FLUX, SD3, SD3.5 and AuraFlow round down the number of skipped steps. Skipped-PRK
PNDM adds one startup evaluation. The full schedule must fit the training
table even when an edit skips the first timestep. With 1000 training entries
and a leading schedule offset of 1, request at most 999 steps.

`--output` selects the chosen workflow's single image, video or audio output by
metadata role. The file extension does not select a codec. An image is written
as a PNG to a new file.
For multiple images, the path must be a new directory. Each image is
written in batch order as `0000.png`, `0001.png` and so on.
The package supplies the tokenizer bindings, sampling defaults and pixel
range. Supply a UINT64 seed or use `--noise` with a SafeTensors file
containing a finite FP32 tensor named `noise`. The flags are mutually
exclusive. The CLI reads only the selected tensor (256 MiB limit, 1 MiB
header limit). Use the package's noise shape before scheduler scaling.
For SDXL, a single 1024×1024 image with 8× VAE expansion uses
`[1, 4, 128, 128]`, including when guidance is enabled.

```sh
nxrt generate ./exported "A mountain at sunset" --noise latents.safetensors --steps 20 --output replay.png
```

Width and height use pixels. Fixed profiles require their exported dimensions. An unsupported override fails. Text prompts use the package's preprocessing without a chat template.
Omit the prompt for unconditional generation.

### Video frames and audio

```sh
# A saved AnimateDiff pipeline already includes a complete motion UNet.
nxrt import ./saved-animatediff --frames 8 --steps 12 --package-dir saved-motion
# Alternatively, combine a base snapshot with a separate motion adapter.
nxrt import ./sd-base --motion-dir ./motion-adapter --frames 8 --latent-height 32 --latent-width 48 --steps 12 --package-dir motion
nxrt generate ./motion "A paper boat drifting downstream" --seed 42 --output frames
nxrt generate ./motion "A paper boat drifting downstream" --seed 42 --frames 4 --width 256 --height 384 --guidance-scale 2 --output portrait
nxrt import ./dance-diffusion --steps 50 --package-dir waveform
nxrt generate ./waveform --seed 42 --output clip.wav
nxrt generate ./waveform --seed 42 --steps 25 --output preview.wav
nxrt import ./ddim --steps 20 --package-dir pixels
nxrt generate ./pixels --seed 42 --output sample.png
nxrt generate ./pixels --seed 42 --batch 2 --height 32 --width 64 --steps 15 --output rectangles
```

Pass a Diffusers `MotionAdapter` directory to use the original SD or SDXL UNet
and adapter weights together. Use matching checkpoint precision, block
widths, layer counts and normalization groups. You can also pass a complete
`UNetMotionModel`, which requires only the UNet config from the base.
Both paths use the base tokenizers, CLIP towers, scheduler and VAE.
For SDXL use a matching SDXL motion checkpoint. The workflow supplies
pooled text and size conditioning for the requested frame dimensions.
The export sets defaults. Each request
can set `--frames` from 2 through the smaller of 4096 and the motion
position capacity, subject to the token and pixel budgets. Use `--frames`
instead of `--batch` for video. Declared safety checks run on every frame.
By default the output is a new directory of ordered PNGs starting at
`0000.png`. Use `--output clip.mp4 --fps 8` for a playable H.264 video.
Playback rate is independent of generation. For example, 16 frames at
8 fps play for two seconds. The built-in encoder uses uncompressed I_PCM
macroblocks and requires even dimensions. Files can be large.

Some motion adapters work best at their training clip length. For a shorter
preview, keep that temporal context and decode fewer frames. For example,
`--frames 16 --output-frames 8 --fps 8 --output preview.mp4` denoises 16
frames together and plays eight evenly spaced frames in one second.
The VAE and any declared safety checker process only the eight output frames.
Omit `--output-frames` to decode the entire sequence.
Dynamic AnimateDiff packages exposing `decode_batch_size` accept
`--decode-batch-size` at generation time. Use `--decode-batch-size 1`
to minimize decoder memory, or `--decode-batch-size 2` to process pairs.
This sets the maximum frames per decoder call and preserves frame order.

Dance Diffusion publishes V3 audio interfaces. Use `--seed` for `seeded`
or `--noise` for `supplied` with FP32 [1,channels,samples] noise. Each
produces one buffered PCM16 WAV at the checkpoint sample rate. Use `--audio-seconds` (rounded down to whole samples) or
`--audio-samples` (per channel) to change the clip length. The default and
upper bound are the checkpoint sample size. Use `--max-audio-samples` at
import to raise the bound. See [waveform alignment](../onnx-diffusers-importer/README.md#dance-diffusion-music-and-sound)
for the minimum and alignment constraints. Earlier fixed-length packages
require re-export to accept these controls.

For V3 image packages, `--seed` selects the `seeded` projection and
`--noise` selects `supplied`. Use `--workflow` to select another projection
with the same inputs and an FP32 `rgb_nchw_01` output in [0,1].
DDIM defaults to the checkpoint image dimensions and exported batch.
Override `--width`, `--height` and `--batch` at generation, or supply
`--noise` to infer them from the NCHW tensor. Each side must be divisible
by the UNet downsampling factor. The pixel limit applies across the batch.
Previously exported fixed-size packages need re-export for these controls.

Both unconditional profiles accept
`--steps` at generation. The export count is the default. Changing it
recomputes the full sampling grid independently of output dimensions.

### Text prompts

For `generate`, `MODEL PROMPT` is the canonical invocation. `--prompt PROMPT`
is also supported; supply exactly one prompt, not both forms.

### Interactive chat

Run `nxrt serve ./model` and open **http://127.0.0.1:8080/**.
The server embeds the official Llama Chat frontend; the terminal `run` command
and its REPL have been removed. No frontend build or Node.js is needed at runtime.
See [protocol compatibility](../../docs/server/LLAMA_CPP_COMPATIBILITY.md).
One-shot `generate` still supports Ctrl-C cancellation, `--stream`, compact
terminal stats, and profiling.

### Generation budget and sampling

When `--max-new-tokens` is omitted, `generate` follows the model's
effective context window: the CLI uses the remaining context after the prompt, so
generation stops on EOS, a stop sequence, or the full context. Pass
`--max-new-tokens` to override exactly. If neither metadata nor the decode path
reveals a context limit, the CLI warns and uses a finite fallback instead of
risking an out-of-bounds decode; fix that with `--max-context TOKENS` or by
declaring `model.max_sequence_length` in inference metadata.

Sampling flags (`--temperature` above 0, `--top-p`, or `--top-k`) switch from
greedy argmax to stochastic sampling. `--temperature 0` remains greedy. Use
`--greedy` or `--no-greedy` to make the mode explicit.

Use `--presence-penalty 1.5` to subtract 1.5 from the logit of each distinct
token already in the prompt or generated history. The default is zero.
Negative values encourage reuse. This flag leaves the greedy or sampling
choice unchanged.

### Polite CPU decode

Use `--cpu-cores N` with `generate` to cap native CPU decode to N
persistent workers:

```bash
nxrt generate ./model --prompt "Hello" --cpu-cores 8
```

Where thread affinity is supported, decode workers are pinned to at most N CPUs
from the process's allowed CPU set, leaving the rest of a shared machine
available to other programs. The equivalent environment setting is
`NXRT_CPU_DECODE_THREADS=N`. Precedence is explicit `--cpu-cores` >
environment variable > automatic sizing. With neither setting, the
peak-throughput automatic default is unchanged. This controls native decode
workers; use an OS cpuset/taskset as well when the entire process, including
prefill or ONNX Runtime work, must be hard-confined.

### Decode-plan memo

On the native CPU decode path, a steady-state decode-plan memo caches the
per-step shape/buffer plan and replays it token-to-token, which is token-exact
by construction (shape-only bookkeeping, an in-flight verify net, and a
graceful fall back to rebuilding every step on any model where invariance can't
be proven). It is always enabled.

## Device selection

Explicit `--device cuda` or `--device cuda:1` requires a `native-cuda` build
and a separately built CUDA plugin. It never falls back. Buffered Engine
generation and named committed-batch streaming support compatible authored
decoders. Bare GGUF, capture, weight lending, and legacy per-token streaming
callbacks with this plugin are not supported yet. Leave
device selection automatic for the existing built-in CUDA route, or use
`--device cpu` for CPU execution.

Native CUDA in Windows PowerShell:

```powershell
cargo run --release -p nxrt-cli --features native-cuda --bin nxrt -- `
  generate .\path\to\model --prompt "Hello" --max-new-tokens 64 --profile
```

See the [build guide](../../docs/architecture/build-features.md) for provider builds and separate reference tests.

## Running from source

The binary is `nxrt` in the `nxrt-cli` package, so everything above
works under `cargo run` with a `--` separating cargo's flags from the tool's:

```bash
cargo run -p nxrt-cli --bin nxrt -- version
```

Add `--release` for anything where speed matters — a debug build decodes orders
of magnitude slower, which makes `--profile` numbers meaningless:

```bash
cargo run --release -p nxrt-cli --bin nxrt -- \
  generate ./model --prompt "Hello" --max-new-tokens 64
```

### Trying it without downloading a model

The repository's test fixtures are tiny hand-built ONNX models. They generate
nonsense, but they exercise every code path end to end and need no network, so
they are the fastest way to check that a change works. Run these from the
repository root:

```bash
# Text generation and browser chat
cargo run -p nxrt-cli --bin nxrt -- \
  generate tests/fixtures/tiny-llm --prompt "hello" --max-new-tokens 5 --raw
cargo run -p nxrt-cli --bin nxrt -- serve tests/fixtures/tiny-llm

# Inspect tensor workflows. The caller supplies prepared inputs.
nxrt show tests/fixtures/onnx_genai_workflows/vlm
nxrt show tests/fixtures/onnx_genai_workflows/diffusion
nxrt show tests/fixtures/onnx_genai_workflows/speech_wav

# Exercise native transcription with a deterministic test head
nxrt transcribe tests/fixtures/onnx_genai_workflows/transcription_ctc mobile/catalog/brother.wav

# The OpenAI-compatible server
cargo run -p nxrt-cli --bin nxrt -- \
  serve --model tests/fixtures/tiny-llm --addr 127.0.0.1:8123
curl localhost:8123/v1/models
```

Model loading logs and default text-generation stats go to stderr. Append
`2>/dev/null` when you only want the generated text. Use `--profile` for
timing and throughput diagnostics.

The synthetic graph builders under `scripts/build_tiny_*.py` can expose
individual tensor stages through `--workflow`. For example, run
`nxrt show ./fixture --workflow vocoder` on a nested TTS fixture. The
application supplies tensors and controls iteration. Use the authored
[workflow fixtures](../../tests/fixtures/onnx_genai_workflows) for tests
that need a complete scheduler or generation loop.

### Tests

Always name packages explicitly. A bare `--workspace` pulls in `mlas-sys`, whose
build script is x86-64-Linux-only:

```bash
cargo test -p nxrt-cli
cargo test -p nxrt-cli --test prompt_e2e
```
