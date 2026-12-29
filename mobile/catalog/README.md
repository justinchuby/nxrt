# Playground catalog

The JSON files pin public Hugging Face artifacts by commit, size and SHA-256.
The apps download weights only on request. Model cards and preprocessing
instructions are available for [MNIST](https://huggingface.co/onnxmodelzoo/mnist-12)
and [MobileNetV2](https://huggingface.co/onnxmodelzoo/mobilenetv2-12).

Both apps bundle the following unmodified files for the MobileNetV2 example.

- [synset.txt](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt)
  from ONNX Models, distributed with [Apache 2.0](ONNX-Models-LICENSE.txt).
  Each line corresponds to one output index. Keep the ordering intact.
- [chelsea.png](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/chelsea.png)
  by Stefan van der Walt, [CC0](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea).

### Two-stage image inference

Both apps crop and composite onto black in sRGB using platform APIs, then
run the [same input graph](mobilenet_input.onnx.textproto) and pinned classifier
with the public CPU SDK. This recipe is specific to the catalog entry.

```text
rgb    UINT8 [1,224,224,3]   interleaved RGB, no alpha or row padding
  → Cast → divide by 255 → subtract RGB means → divide by RGB std → Transpose
input  FLOAT [1,3,224,224]   owned output of the first session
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

## English speech

The [quantized NeMo Conformer CTC Small export](https://huggingface.co/branchkit/nemo-ctc-en-conformer-small-onnx/tree/4b77ce39fd7da7f1c6ea3418f97c20a4306b2145)
and bundled token list come from the same revision. Both apps check the
download against the bundled descriptor before transcribing. The 1,025
tokens are in ID order with the blank at 1,024. Collapse adjacent repeats
before dropping blanks, then turn SentencePiece word boundaries into spaces.

The apps use platform audio APIs for PCM and a shared ONNX preprocessing graph.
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
The apps bundle only the two descriptors. An explicit download stages the
quantized ONNX graph and tokenizer together. Both files must pass size and
SHA-256 checks before publication and are rechecked before each generation.

This recipe uses the model's explicit past/present tensor ports. Start with
empty key and value tensors, feed the full prompt once, then pass the previous
outputs and only the newest token. Greedy decoding stops at EOS (50256) or
32 new tokens. Prompts are limited to 1024 UTF-8 bytes and 64 tokens.
The session and cache live for one request. The UI tests expect “Once upon a
time” to continue with “, there was a little girl”. This small CPU example
copies tensor state through the SDK on each step and makes no zero-copy claim.
