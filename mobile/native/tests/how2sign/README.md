# Verify the How2Sign visual frontend on mobile

This opt-in test answers whether the Native workflow path preserves the
spatiotemporal features of a trained sign translation checkpoint. It ends at
the projected visual embeddings. No vocabulary, subtitle or language claim
follows from matching those numbers.

The [pinned checkpoint](https://huggingface.co/leakybucket/SLT-ASL/tree/d828680ce16d684d43e1a66ba97e91b331ddfc9d/out/ASL-Gloss-Free)
uses a [ResNet-18, temporal convolutions and a learned projection](https://huggingface.co/leakybucket/SLT-ASL/blob/d828680ce16d684d43e1a66ba97e91b331ddfc9d/models.py).
The local fixture starts with eight synthetic RGB crops of size 128 × 128.
It applies the [training normalization and endpoint padding](https://huggingface.co/leakybucket/SLT-ASL/blob/d828680ce16d684d43e1a66ba97e91b331ddfc9d/datasets.py).
Repeating the endpoint features after the frame-independent encoder saves
sixteen redundant frame evaluations. Reversing the input must change the
reference. The SDK checks all 3,072 output values against PyTorch with
maximum absolute error below 0.001. This tests the conversion and execution
of the same reconstructed branch. It does not validate camera cropping,
signer generalization or the original training pipeline.

## Reproduce

From the repository root, generate artifacts outside the checkout. The script
checks the full archive digest and parameter ordering, then reads only raw
tensor storage. It never imports downloaded code or unpickles the archive.
The checkpoint and generated weights stay local.

```sh
revision=d828680ce16d684d43e1a66ba97e91b331ddfc9d
work="$(mktemp -d)"
hf download leakybucket/SLT-ASL --revision "$revision" --local-dir "$work" \
  out/ASL-Gloss-Free/best_checkpoint.pth
PYTHONPATH=scripts uv run --no-project --python 3.12 --with torch==2.8.0 \
  --with torchvision==0.23.0 --with onnx==1.24.0 --with onnx-ir==1.2.0 --with numpy \
  python mobile/native/tests/how2sign/frontend.py \
  "$work/out/ASL-Gloss-Free/best_checkpoint.pth" "$work" \
  --allow-fp32 "Preserve original FP32 How2Sign checkpoint precision for mobile parity"
```

Install the debug Playground and its test bundle on dedicated simulators.
Set `sim` to the iOS simulator UUID and `serial` to the Android emulator
serial. Stage only the V3 workflow and its input and reference tensors.

```sh
cache="$(xcrun simctl get_app_container "$sim" ai.nxrt.playground data)/Library/Caches/how2sign-fixtures"
mkdir -p "$cache/workflow"
adb -s "$serial" shell run-as ai.nxrt.playground mkdir -p cache/how2sign-fixtures/workflow
for f in frames.rgb expected.f32 workflow/inference_metadata.json workflow/frontend.onnx; do
  cp "$work/$f" "$cache/$f"
  adb -s "$serial" shell -T "run-as ai.nxrt.playground sh -c 'cat > cache/how2sign-fixtures/$f'" < "$work/$f"
done
adb -s "$serial" shell am instrument -w -e how2sign true \
  -e class ai.nxrt.playground.PlaygroundTest#how2SignFrontend \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Run `DriftTests/DownloadTests/testHow2SignFrontend` in the PlaygroundDeviceTests
scheme on the same iOS simulator. Verify one test executed on each platform.
The fixture uses a local tensor program and is intentionally absent from
the user-facing live translation catalogue.

## Remaining translation work

The [training configuration](https://huggingface.co/leakybucket/SLT-ASL/blob/d828680ce16d684d43e1a66ba97e91b331ddfc9d/configs/config_gloss_free.yaml)
references local MBart_trimmed files. The published decoder has 3,859
vocabulary rows. Require a verified ID-to-token mapping and decoder config
before interpreting output IDs. A different mBART vocabulary can silently
produce unrelated text. An end-to-end test also needs a continuous stream
policy, matched preprocessing, signer-disjoint recordings, no-sign intervals,
reference English sentences and capture-to-commit lag measurements.
