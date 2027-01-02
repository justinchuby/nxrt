# Check photo chat with trained weights

Use the [pinned SmolVLM-256M-Instruct export](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3).
Check the model card and license before distributing weights. Keep downloaded
files and the generated package outside the repository.

```sh
work=$(mktemp -d)
hf download HuggingFaceTB/SmolVLM-256M-Instruct \
  --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 \
  config.json generation_config.json processor_config.json preprocessor_config.json \
  tokenizer.json chat_template.json onnx/vision_encoder_fp16.onnx \
  onnx/embed_tokens_fp16.onnx onnx/decoder_model_merged_fp16.onnx \
  --local-dir "$work/source"
uv run --no-project --python 3.12 --with onnx==1.24.0 python \
  mobile/native/tests/smolvlm/package.py "$work/source" "$work/grounded.nxrtpackage"
```

Open the package in Playground, select **Models → Inspect model → Photo chat**,
attach a photo and ask a question. Ask again without reattaching. Replacing
the photo clears the conversation.

## What the package does

The test packager verifies the source files before rewriting this specific
export. It takes one unpadded square view of the whole frame with cubic resize.
This omits the reference processor's high-resolution tiles and can distort
non-square images. The chat template expands the image slot into the trained
global-image prefix. The ONNX graph projects the image once on the first
step of each request. Subsequent steps read the visual prefix from KV history.
A follow-up starts a fresh request with the photo and full message history.

The graph uses standard ONNX RotaryEmbedding, Attention and RMSNormalization.
Batch size one and contiguous unpadded tokens allow causal attention to use
the actual cache length. The archive stores aligned external FP16 weights.
All three SDKs use the ordinary V3 generation interface. No server or
model-specific application code is needed.

## Reproduce

Stage the package after installing the debug apps on the test simulators.
Use the simulator UDID and Android emulator serial for your test instances.

```sh
app=$(xcrun simctl get_app_container "$sim" ai.nxrt.playground data)
cp "$work/grounded.nxrtpackage" "$app/Library/Caches/"
adb -s "$serial" shell -T 'run-as ai.nxrt.playground sh -c "cat >cache/grounded.nxrtpackage"' \
  < "$work/grounded.nxrtpackage"
adb -s "$serial" shell am instrument -w -e grounded true \
  -e class ai.nxrt.playground.PlaygroundTest#groundedPhotoChat \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Run `DriftTests/RunMetricsTests/testGroundedPhotoChat` in Xcode. A skipped
test means the archive is missing. For the Rust check, run

```sh
bazelisk build //:nxrt-engine-test
NXRT_PHOTO_CHAT="$work/grounded.nxrtpackage" \
  bazel-bin/_nxrt-engine-test grounded_photo_chat --ignored --nocapture
```

The Rust test sets a 1450 MiB host budget. Both prompts stay fixed as the
pixels change from red to blue. Check that the model names the correct color
on both turns for each image. The mobile tests then replace the image with
the bundled Chelsea photo and check for the answer “cat”.

This isolates image dependence and exercises history replay. It does not
measure general visual question answering quality or prove that the model
needs prior text to answer the follow-up. Delete the staged copies after testing.
