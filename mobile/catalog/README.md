# Playground catalog

The JSON files pin public Hugging Face artifacts by commit, size and SHA-256.
The apps download weights only on request. Model cards and preprocessing
instructions are available for [MNIST](https://huggingface.co/onnxmodelzoo/mnist-12)
and [MobileNetV2](https://huggingface.co/onnxmodelzoo/mobilenetv2-12).

## What controls execution

See the [contract inventory](CONTRACTS.md) for the nine scenarios, including
which model assumptions still live in the apps.

The pins in this directory select bytes. The [inference metadata](workflows)
selects graph ports, tensor contracts, emitted values and decoder vocabulary
and stop IDs. The standalone MNIST, MobileNet, RGB normalization, Kolam,
NeMo acoustic model, three speech feature stages, Cohere encoder and decoder, Starling
encoder, predictor and joiner, and TinyStories use v3.
For standalone Starling encoding and Cohere decoding, the optional
`pkg.nxrt.tensor_feedback@1` driver owns one sequence per preparation.
Use the tensor program directly for explicit cache inputs and outputs.
The NeMo CTC, Starling transducer, paired speech, RGB classification,
foreground segmentation, entailment and synthesis packages also use v3.
Both apps consume the same declarations. Changes to a physical
port name belong in the corresponding Invoke step.

```text
verified local ONNX + bundled inference_metadata.json
    → Model.inspect → prepareTensors → nxrt_workflow.h → Rust program execution
    → named application tensors
```

The Workflow distribution includes the optional workflow ABI. Each Playground
stage assembles a private directory with the signed document and a verified
graph under `model.onnx` or `model.onnx.textproto`. External data keeps the
filename referenced by the graph. Hard links avoid copying weights where
available. Closing the stage releases the worker and removes the directory.

Rust interprets Invoke and Emit, binds ports and runs the selected workflow.
Swift and Kotlin supply logical names and request the outputs they consume.
They do not parse workflow JSON. Change a graph port in one document and
rebuild the app to ship the resource.

Each finite stage inspects and prepares once. Repeated calls reuse the model
with fresh request state. Both simulator suites check this with black and white
RGB inputs through the same normalizer and compare channels after transposition.

The mobile `pkg.nxrt.text.generate@1` driver requires a declared
[sampling policy](../../specs/contracts/GENERATION.md) and explicit tensor
feedback. TinyStories defaults to greedy selection. For one request, pass a
complete sampling object as `samplingJSON` in Swift or `samplingJson` in Kotlin.
For example, `{"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}`
applies top-k before temperature. Omitting the override restores package
defaults. A matching application input and logical output identifies a carry.
Fixed dimensions start with zeros, symbolic history starts empty. Only the
requested results cross the ABI. Reset starts a fresh utterance. Ordinary
workflows default to no implicit feedback. The apps still own interaction,
media capture, prompt construction and rendering.
The generic Lab intentionally offers direct ONNX tensor inspection.

| Demo | Declared stages |
| --- | --- |
| Handwriting, classification, segmentation, patterns | mnist, normalize → mobilenet, u2netp, kolam |
| Tickets, speech synthesis, story completion | mnli, mms, tiny |
| Speech recognition | nemoFeatures → nemo, nanoFeatures → nanoEncoder → nanoDecoder, starlingFeatures → starlingEncoder + starlingDecoder → starlingJoiner |

Validate the documents from the repository root after editing a declaration.

```sh
cargo run --locked -p nxrt-metadata --bin validate_metadata -- --metadata-only mobile/catalog/workflows/*
```

For offline host qualification, populate a directory per stage with the pinned
graph directly inside it, including any sibling external data. Put bundled
preprocessing graphs in their stage directories too. Stage each pinned companion
beside its graph under the filename declared by the workflow.

| Pin | Path under the catalog root |
| --- | --- |
| `tiny_tokenizer.json` | `tiny/text.json` |
| `mnli_tokenizer.json` | `mnli/pair.json` |
| `mms_vocab.json` | `mms/vocab.json` |

Run
`NXRT_CATALOG_ROOT=/absolute/path swift test --filter CatalogTests` from
`mobile/apple` with the Workflow SDK staged. This exercises real graphs on synthetic
inputs and checks second-call feedback. It does not measure output quality.

Both apps bundle the following unmodified files for the MobileNetV2 example.

- [synset.txt](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt)
  from ONNX Models, distributed with [Apache 2.0](ONNX-Models-LICENSE.txt).
  Each line corresponds to one output index. Keep the ordering intact.
- [chelsea.png](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png)
  by Stefan van der Walt, [CC0](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).

### Two-stage image inference

Both apps orient the image and composite onto black in sRGB using platform
APIs. The [RGB workflow](workflows/mobilenet/rgb.json) binds the
[input graph](mobilenet_input.onnx.textproto) and pinned classifier.
Call `prepareClassifier` and then `classifyImage` with packed UInt8
`[1,height,width,3]`. Rust uses bilinear sampling with rounded extents and
floor-centered offsets. The result includes the exact crop, ranking and
display names. The normalized tensor entry remains available for the lab.

The optional classification `labels` declaration gives a UTF-8 artifact path
and format. Use `lines` for one display name per class or `wordnet` for noun
IDs followed by comma-separated aliases. The first alias is displayed.
Preparation checks the label count. Dynamic callers can request `canvas`
and `labels` when declared. Labels are a UInt8 vector of newline-separated
UTF-8 names in rank order without a trailing newline.

```text
rgb    UINT8 [1,224,224,3]   interleaved RGB, no alpha or row padding
  → Cast → divide by 255 → subtract RGB means → divide by RGB std → Transpose
input  FLOAT [1,3,224,224]   intermediate workflow value
  → MobileNetV2
output FLOAT                 1,000 class scores in synset order
```

For an independent app, start with the [Swift](../apple/consumer/Sources/Check/main.swift)
or [Kotlin](../android/consumer/src/sdkChecks/kotlin/Check.kt) standalone
consumer. Both use a synthetic stripe and the tiny [pooling graph](../native/image_mean.onnx.textproto)
offline to check channel order, row boundaries and normalized channel means.
The first session closes before the second opens. Its output map owns the
bytes and goes directly into the second call because the port names match.
This handoff copies through host memory. The pixel readback in the tests is
only for validation.

To classify a photo, substitute the verified MobileNetV2 file for the pooling
graph and request `output` instead of `means`. See the [SwiftUI](../apple/Playground/Vision.swift)
and [Compose](../android/playground/src/main/kotlin/ai/nxrt/playground/Vision.kt)
examples for orientation, bounds, cancellation between stages and label lookup.
Reuse sessions on their owner threads for repeated frames if memory permits.

## Workflow file bindings

Some loose graphs need additional files shipped with Playground. A sibling
`<document>.assets.json` maps the workflow's local filenames to app resources.
For example, [NeMo](workflows/nemo/ctc.assets.json) uses the bundled feature
graph and token list alongside the downloaded acoustic graph. [MobileNet](workflows/mobilenet/rgb.assets.json)
and [Starling](workflows/starlingEncoder/transducer.assets.json) use the same
staging path. Only built-in examples can request these resources. The SDK
reads the assembled inference metadata and executes the program.


[TinyStories](workflows/tiny/hub.json), [MobileBERT](workflows/mnli/hub.json)
and [MMS](workflows/mms/hub.json) declare their repository and file bindings in
`hub.json`. TinyStories and MobileBERT use identical Hub paths for their graphs
and tokenizers. Checking the repository prevents an accidental swap. The SDK
pins the revision and content digest. Both apps use the same mapping to stage
the files named by `inference_metadata.json` regardless of download order.


The [Cohere](workflows/nanoFeatures/hub.json) and [Starling](workflows/starlingEncoder/hub.json)
catalog manifests map each workflow filename to its full path in a pinned Hub
snapshot. For example, Cohere uses both `tokenizer.json` and
`alignment_tokenizer/tokenizer.json`. The second file becomes
`alignment_tokenizer.json` in the staging directory. Each manifest also lists
sample inputs in playback order. Every pinned path must occur exactly once.

Swift and Kotlin resolve these bindings against the SDK selection, then open
each required pin through the SDK for integrity checks. Installation identity
still includes the ordered selection. The catalog mapping only applies when
assembling loose files. A self-contained `.nxrtpackage` needs no Hub mapping.

## Continuous multilingual captions

### Cohere Transcribe 2 Nano

Open **Models → Add model**, choose **1024 MiB** or higher under **Model limit**
and tap **Download Nano**. The [pinned Q4 export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX/tree/772ddbc4c50b683b944afd58dc48e1bbc9040797)
uses about 548 MB of storage. Allow extra RAM for inference. If Android denies hard links,
the app stages temporary copies of the two graphs and their weights (up to 546 MB).
[The model](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
automatically detects Arabic, Chinese, Dutch, English, French, German, Greek,
Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.

* **Stream three languages** downloads only the [three public WAVs](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10/tree/c6726c1147387ad2a11148b33973135d92a55e6c/test_wavs)
  on first use (0.84 MB, license unspecified, review before use). The app caches
  them separately and feeds Chinese, English and Japanese with pauses.
* **Start continuous captions** uses the microphone locally with no sample download.
  Pause between languages. **Finish captions** flushes the last phrase.
  Only the latest 1,600 characters stay on screen.
* Once finished, expand **Word & token timestamps** to see the last 128
  aligned units in minutes, seconds and hundredths from the start of capture.
  Chinese and Japanese use tokenizer pieces, with byte fallback joined.
  Other languages use whitespace-separated words. Drafts have no fixed times.

On final predictions, request both alignment heads from the same encoder run.
Follow the [processor's alignment approach](https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py).
A separate alignment tokenizer produces CTC labels. Find the highest-scoring
path through the 80 ms frames, splitting frames in two if necessary for fast
speech. Use boundary scores on a 10 ms grid to refine ordered spans within
480 ms of each anchor, allowing at least 60 ms per unit. Keep CTC times when
refinement is infeasible. A failed requested alignment currently fails that prediction.
The displayed precision is a grid resolution, not an accuracy guarantee.
Add the original PCM offset including skipped silence, independent of inference latency.

[Swift](../apple/Playground/Cohere.swift) and [Kotlin](../android/playground/src/main/kotlin/ai/nxrt/playground/Cohere.kt)
prepare the same [paired speech package](workflows/nanoFeatures/paired.json).
`pkg.nxrt.speech.encoder_decoder@1` selects two public entries by role.
Each call to `prepareSpeech` loads both entries and their tokenizers together.
The direct `encode` and `decode` programs remain available with explicit inputs
when the optional speech driver is disabled.
Rust runs the 128-bin log-mel frontend without random dither, the audio
encoder and a greedy decoder. Nano has no streaming encoder
cache in this export. Each draft re-encodes the current utterance at 2, 5 and
10 seconds of input and reuses decoder KV only within that prediction.
A simple energy gate commits after 800 ms of quiet or at 15 seconds. Very short
phrases can be missed, noise can defeat the gate and the hard cutoff can split
words. Compute RTF divides cumulative prediction time (including draft revisions)
by audio consumed through the latest prediction, excluding capture wait and setup.
An RTF above 1 means inference is behind the input. A full microphone queue
ends the run with an error.

To reproduce the paired speech test, set `NXRT_COHERE` to the local
[snapshot](cohere.json) with original paths and `NXRT_TRANSDUCER` to the
staged package below. Start with a new temporary directory.

```sh
export NXRT_PAIRED="$(mktemp -d)"
cp "$NXRT_COHERE"/onnx/encoder_model_q4.onnx{,_data} "$NXRT_PAIRED/"
cp "$NXRT_COHERE"/onnx/decoder_model_merged_q4.onnx{,_data} "$NXRT_PAIRED/"
cp "$NXRT_COHERE/tokenizer.json" "$NXRT_PAIRED/"
cp "$NXRT_COHERE/alignment_tokenizer/tokenizer.json" "$NXRT_PAIRED/alignment_tokenizer.json"
cp "$NXRT_TRANSDUCER"/{en,zh}.f32 "$NXRT_PAIRED/"
cp mobile/catalog/workflows/nanoFeatures/paired.json "$NXRT_PAIRED/inference_metadata.json"
cargo test --release -p nxrt-engine --test state_kv_pages paired_audio_epochs -- --ignored --nocapture
```

The test interleaves two decoder histories, requests timing for both,
replays the first clip and rejects cursors and recordings from a different
preparation. The [program tests](../../crates/nxrt-python/tests/test_program_catalogue.py)
verify the six pins and compare explicit tensor results.

### Starling with streaming encoder cache

1. Open **Models** and choose **Add model** if the library is open. Set
   **Model limit** to **1024 MiB** or higher. This is an admission setting,
   not a guarantee of sufficient free RAM.
2. Review the [pinned Starling export and samples](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10/tree/c6726c1147387ad2a11148b33973135d92a55e6c).
   The snapshot does not specify a license. Check usage rights before use.
   **Download Starling** fetches about 340 MB on demand. The app ships
   neither the weights nor the three recordings.
3. Tap **Stream three languages**. The app feeds Chinese, English and Japanese
   clips at recording speed into one recognizer, with two seconds of silence
   between clips. Watch the text change without granting microphone permission.
4. On hardware, try **Start continuous captions** and allow microphone access.
   Speak for over a minute, pause and change languages without restarting.
   The model also targets Arabic, Indonesian, Russian, Thai and Vietnamese.
   Tap **Finish captions** to drain pending audio. Restart and verify the old
   text is gone. Check permission denial, background cancellation, slow devices
   and audio interruptions separately. Speech stays local. The view shows
   the latest 200 characters while listening and retains up to 1,600 in memory.

For offline verification, put the pinned graphs in one directory as
`encoder.onnx`, `decoder.onnx` and `joiner.onnx` alongside `tokens.txt`,
`zh.wav`, `en.wav` and `ja.wav`. Run these commands from the repository
root with the Native Python extension installed. The staging script checks
all seven pins, converts the waveforms and adds the bundled frontend.

```sh
export NXRT_TRANSDUCER="$(mktemp -d)/package"
python3 mobile/native/stage_transducer.py /path/to/files "$NXRT_TRANSDUCER"
cargo test --release -p nxrt-engine --test state_kv_pages transducer_packet_parity -- --ignored --nocapture
pytest crates/nxrt-python/tests/test_program_catalogue.py -k transducer
```

[Starling.swift](../apple/Playground/Starling.swift) and
[Starling.kt](../android/playground/src/main/kotlin/ai/nxrt/playground/Starling.kt)
prepare a single [transducer](workflows/starlingEncoder/transducer.json)
from the four graphs and indexed token list. Rust retains the encoder state,
prediction and lookahead. Swift reads `withSteps` and Kotlin collects `steps`
to append UTF-8 deltas, retaining recent text for display. At 16 kHz the
[feature graph](starling_features.py)
reads 7,440 samples and advances 5,120 per step. The 320 ms hop is not an
end-to-end latency claim. The encoder carries 116 cache tensors between calls.
The greedy transducer reuses the decoder prediction until a token is emitted.
Thirty blank or unknown frames trigger a line break at the next text token.
Finishing pads the tail with one second of silence. Quiet PCM keeps a stream
alive. Three seconds without microphone data ends capture with an error on
both platforms. If inference falls behind, a full queue (20 blocks of 100 ms on
Android, 64 microphone callbacks on iOS) stops capture with an overrun error.
Retry after reducing device load. Memory usage is bounded
independently of recording duration. There is no diarization or translation.

### Reading the live caption timings

**Compute RTF** is the total time spent processing complete streaming steps
divided by the audio they advance. Each step advances 5,120 samples at 16 kHz
(320 ms). Counting all 7,440 input samples would count the overlap twice.
An RTF of 0.5 means the recognizer averaged 160 ms of work per step. Check
the number of steps over 320 ms and the slowest step to spot stalls that the
average can hide. A slow step can be absorbed by the queue.

Rust measures each step using a monotonic clock from the feature input tensor through greedy
decoding, including the first inference. The measurement excludes model
loading, capture, resampling, waiting for audio, UI updates and the synthetic
end-of-stream drain. It does not measure microphone-to-screen latency. The
three-language example feeds 515,179 samples including recorded pauses and
inserted silence, yielding 100 measured steps. Counters stay in memory and
reset on restart, cancellation or backgrounding. They contain no audio or text.

## English speech

The [quantized NeMo Conformer CTC Small export](https://huggingface.co/branchkit/nemo-ctc-en-conformer-small-onnx/tree/4b77ce39fd7da7f1c6ea3418f97c20a4306b2145)
and bundled token list come from the same revision. Both apps check the
download against the bundled descriptor before transcribing. The 1,025
tokens are in ID order with the blank at 1,024. Collapse adjacent repeats
before dropping blanks, then turn SentencePiece word boundaries into spaces.

Both apps read PCM with platform audio APIs and call `prepareCTC()` on
the [v3 program](workflows/nemo/ctc.json). Rust callers can use
`InspectedModel::prepare_acoustic` and `transcribe`. The same version 1
`pkg.nxrt.speech.ctc` contract accepts `pcm` (Float32 [1, samples]) and
`sample_rate` (Int64 [1]) and returns `text` (UInt8 UTF-8 vector) on the
dynamic endpoint. Each call decodes a complete clip with unpadded logits.
The token file contains one token per line followed by a space and its
zero-based decimal ID in ascending order. Consecutive word markers become
one space and leading and trailing markers are discarded.

To exercise the real clip offline, place the pinned NeMo graph at
`$NXRT_PCM_CTC/model.onnx`. Export that directory as `NXRT_PCM_CTC` when
running the iOS Simulator or Android emulator consumer checks. The
[staging script](../native/stage_ctc.py) verifies its digest and pairs
it with the bundled feature graph, token table and normalized `brother.wav`.
For the Rust test, stage the same inputs in a new directory from the repository root.

```sh
python3 mobile/native/stage_ctc.py "$NXRT_PCM_CTC" /tmp/nxrt-ctc
NXRT_PCM_CTC=/tmp/nxrt-ctc cargo test -p nxrt-engine --test state_kv_pages pcm_ctc_sample -- --ignored
```

The workflow starts with the shared ONNX preprocessing graph.
Its input is a single Float32 waveform normalized by 32,768 from signed PCM16.
The graph produces normalized log-mel features in [1, 80, frames] and an Int64
frame count. Its two outputs feed the recognizer directly. To regenerate the
text fixture with the ONNX checker, run from the repository root.

```sh
uv run mobile/catalog/nemo_features.py
git diff --exit-code -- mobile/catalog/nemo_features.onnx.textproto
```

The bundled [LibriSpeech sample](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a)
is clip 1272-135031-0012, converted losslessly to WAV. The UI tests require
the five reference words in order. See [credits and licenses](Speech-Credits.txt).

## Story completion

The [pinned TinyStories revision](https://huggingface.co/onnx-community/TinyStories-1M-ONNX/tree/b873615e9ceb8f2cdb6c14a90641c99052fa4a7f)
has no license specified in its card metadata. Review the terms before use.
The apps bundle two download descriptors and a workflow document. An explicit download stages the
quantized ONNX graph and tokenizer together. Both files must pass size and
SHA-256 checks before publication and are rechecked before each generation.

The [v3 program](workflows/tiny/inference_metadata.json) binds the tokenizer,
mask, positions, logits and row limit. Both apps list raw completion
interfaces from `Model.generationChoices` in SDK order. This document offers
greedy `generate` first and seeded categorical `sample` over the same graph.
Changing the selection clears the previous text and timings. Each request
rechecks the selection and prepares its declared program. Swift uses
`withTokens` and Kotlin collects `tokens` with prompt-inclusive snapshots.
Rust initializes empty tensor feedback, runs the full prompt once and
then passes only the newest token with its mask and position. Greedy decoding stops at EOS (50256) or
32 new tokens. Prompts are limited to 1024 UTF-8 bytes and 64 tokens.
The session and cache live for one request. The UI tests expect “Once upon a
time” to continue with “, there was a little girl”. Rust keeps the feedback tensors between calls.
Only decoded text snapshots and scalar diagnostics return to the app. Internal copies
still depend on the execution provider.

To test with the pinned assets, set `NXRT_TINY_STORIES` to an absolute
directory containing `model.onnx` and `text.json` when running the iOS
simulator or Android emulator consumer checks. The staging script verifies
both pins before the consumer opens the package. No model is bundled by default.

## Foreground segmentation

[U²-Net small](https://huggingface.co/nfa04/u2netp-onnx/tree/8e72726f035efc3d1918c96b020d536f2b69ba0c)
is a [pinned](u2netp.json) Apache-2.0 ONNX mirror. The publisher attributes the
weights to [U-2-Net](https://github.com/xuebinqin/U-2-Net) and the export to
[rembg](https://github.com/danielgatis/rembg). The download is optional.

Pass packed sRGB8 to `prepareForeground` and `segmentAligned` to obtain the
canvas and mask together. Rust fits the full oriented image on a 320 × 320
black canvas using the declared letterbox policy. The input graph divides
RGB by the largest channel value in the frame (at least one), then applies
the RGB means and standard deviations from the table in the mobile guide.
Feed Float32 NCHW to `input.1`. Request the fused foreground output `1959`
with shape [1,1,320,320]. Display its continuous scores as grayscale. Tint
pixels at or above 0.5 in the overlay and count them across the padded frame.
Coverage is an area fraction, not a probability of a correct prediction.
The sample reuses Chelsea, credited above. Expect roughly 40% coverage.
Platform image decoders can differ. The live tests accept 30–50%.

## Image generation

[Kolam Kala DCGAN](https://huggingface.co/ai-journey-india/kolam-kala-dcgan/tree/dad01789a1556f33089fe2f6ef81536c067b75e6)
is an optional [pinned](kolam.json) MIT-licensed generator. It draws
dot-grid patterns from noise. Generated images may break traditional
drawing rules. No prompt, tokenizer or weights are bundled.

Both apps pass a positive seed to the [seeded sampling interface](workflows/kolam/inference_metadata.json).
The Rust SDK reads the noise shape from the program. For each of 100 samples it draws
two uniforms by advancing the Park–Miller state with multiplier 48271 and
modulus 2147483647, then takes the cosine branch of Box–Muller. Feed Float32
`z` [1,100]. This ONNX export already rescales the final tanh to [0,1].
Clamp small floating point excursions before rendering `picture` [1,64,64].
An independent ONNX Runtime CPU run counted 1738 and 1736 pixels above 0.5
for seeds 1 and 2. The live tests return to seed 1 to check replay.

Run the network tests on clean simulators with an empty Playground library.
Use `testKolam` and `testSegmentation` in PlaygroundUITests, or
`PlaygroundTest#kolam` and `PlaygroundTest#segment` with
`-e liveHub true` on Android. Each test downloads and then removes its own
example. Check for explicit passes since tests may skip to preserve installs.

## English decisions

Choose **Download MobileBERT** in Models. Review the
[model card](https://huggingface.co/Xenova/mobilebert-uncased-mnli/tree/8b0ea66ab7b190bba77418ba03b67d69cfc9a1ee)
before using the example. This export has no declared license on its card.
The app downloads the [quantized graph](mnli.json) and
[tokenizer](mnli_tokenizer.json) on request. Both must be present at their
pinned hashes. If you installed the graph alone, remove that installation
and use the catalog button to include its tokenizer.

Tap **Analyze ticket**. Expect Billing for the duplicate charge. Tap
**Switch example** and run again. Expect Technical for the application
crash. Change the claim to test a different statement about the text.
The app makes no routing decisions outside the local example.

One prepared [entailment workflow](workflows/mnli/inference_metadata.json)
runs four premise/hypothesis pairs, each at most 128 tokens. Swift and Kotlin
call `prepareEntailment()`, then `rank` for the team choices and `compare` for the independent claim. The Rust driver calls the pinned
tokenizer with its pair template enabled. The template emits CLS (101),
ticket, SEP (102), hypothesis, SEP (102). Segment IDs
switch from zero to one after the first SEP. All attention-mask entries
are one. No request is silently truncated.

- Routing uses the named entailment logit for each of three fixed
  hypotheses. Softmax across them gives relative team weights. Even an
  unrelated ticket gets a top team.
- The editable claim uses a separate softmax over the three
  [model labels](https://huggingface.co/Xenova/mobilebert-uncased-mnli/blob/8b0ea66ab7b190bba77418ba03b67d69cfc9a1ee/config.json).
  Support is the weight of entailment minus the weight of contradiction.
  Inspect all three weights to distinguish neutrality from conflicting
  evidence. These scores are uncalibrated.

Use the opt-in iOS `testDecision` or Android `PlaygroundTest#decision`
with `-e liveHub true` on an empty simulator installation. The tests
exercise both tickets in sequence and check stale results are cleared.

## English text to speech

1. Review the [Meta MMS English base voice](https://huggingface.co/facebook/mms-tts-eng)
   and [Xenova ONNX export](https://huggingface.co/Xenova/mms-tts-eng/tree/3f8955a2adbd6487ce57420620d4916de22b9dac).
   The base model is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
   Use this example for noncommercial purposes only. The SDK includes no
   voice weights. Choose an appropriately licensed model for your deployment.
2. Choose **256 MiB** or higher under **Model limit** before downloading
   or reopening this voice. The [FP32 model](mms.json) and [vocabulary](mms_vocab.json)
   together need about 115 MB of storage. The file limit does not cap RAM.
3. Tap **Download MMS voice**, then **Synthesize speech**. Try
   “Welcome to the playground.” The editor shows the current UTF-8 byte
   count, the 100-byte limit and the sample rate from the workflow.
   Expand **Supported characters** to review the alphabet and separators.
   Spell out numbers and use simple punctuation. The app generates one full
   sentence before enabling **Play speech**. Stop or replay the in-memory
   recording without another model run. Editing the text clears the clip.
   Leaving the foreground stops playback. Backgrounding discards both the
   recording and edited text.

The [Rust character driver](../../crates/nxrt-engine/src/application/synthesis.rs)
uses the [declared vocabulary and port bindings](workflows/mms/inference_metadata.json).
It normalizes ASCII letters to lower
case, treats sentence punctuation and whitespace as boundaries and keeps
apostrophes and hyphens. It interleaves zero between characters and at both ends.
The character k itself has ID zero, so every position, even a zero, gets
attention mask one. Feed two Int64 tensors of shape [1, sequence] named
`input_ids` and `attention_mask`. Request only the Float32 `waveform` output.
Validate [1, samples], duration up to 30 seconds, finite samples and a
non-silent peak. Clamp to [−1, 1] before scaling to mono signed PCM16 at
16 kHz. The duration predictor is stochastic. Replay uses the same PCM
while a new synthesis can sound different.

The opt-in online tests are `testSynthesis` on iOS and
`PlaygroundTest#synthesis` with `-e liveHub true` on Android. With a
dedicated Android emulator, pass `-e playSpeech true` to exercise playback,
cancellation and replay. Run these tests with an empty Playground library.
On iOS the offline playback test uses a muted player. Physical route
changes, actual audible quality and memory on constrained devices still
need verification. Use a native build including [#6724](https://github.com/justinchuby/nxrt/pull/6724)
for the dynamic index operations in this graph.
