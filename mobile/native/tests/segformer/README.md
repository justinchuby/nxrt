# Check a trained semantic segmentation workflow

Use a local copy of [SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)
and its [ONNX export](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512).
Review the [model terms](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)
and [image source](https://huggingface.co/datasets/hf-internal-testing/fixtures_ade20k)
before use. Keep the weights, photo and generated package outside the repository.

From the repository root, with HF CLI and uv installed, run

```sh
work=$(mktemp -d)
fixture=mobile/native/tests/segformer
hf download Xenova/segformer-b0-finetuned-ade-512-512 \
  --revision d3e5499fa8701ff0453ca940a8dfeae39b2f1504 \
  config.json onnx/model.onnx --local-dir "$work/onnx-export"
uv run --no-project --python 3.12 --with onnx python "$fixture/package.py" "$work"
```

Open `segformer.nxrtpackage` in Playground, inspect it, select the photo workflow
and choose a small photo. The workflow resizes RGB to 512 × 512, normalizes
channels and runs the encoder and decode head. The export incorrectly shares
spatial symbols between input and output. The packager fixes those declarations
to 512 × 512 and 128 × 128 respectively for the pinned graph. The last component
bilinearly resizes all 150 score maps to the oriented source grid before ArgMax.
Allow 600 bytes per source pixel for those float32 scores alone. A large photo
can exceed the available memory. This fixture targets numerical validation.

## Compare both SDKs with PyTorch

```sh
hf download nvidia/segformer-b0-finetuned-ade-512-512 \
  --revision 489d5cd81a0b59fab9b7ea758d3548ebe99677da \
  config.json model.safetensors --local-dir "$work/reference"
hf download hf-internal-testing/fixtures_ade20k --repo-type dataset \
  --revision 850d349e5038f291284e7999fcacbedc0922534b \
  ADE_val_00000001.jpg --local-dir "$work/reference"
uv run --no-project --python 3.12 --with torch==2.8.0 --with transformers==4.57.3 \
  --with Pillow --with numpy python "$fixture/reference.py" "$work"
```

Install the workflow-enabled Playground and its test bundle on simulators.
Set `sim` to the booted iOS simulator UDID and `serial` to the Android emulator
serial. Stage only the four test inputs in each app's cache.

```sh
cache="$(xcrun simctl get_app_container "$sim" ai.nxrt.playground data)/Library/Caches/semantic-fixtures"
mkdir -p "$cache"
adb -s "$serial" shell run-as ai.nxrt.playground mkdir -p cache/semantic-fixtures
for f in rotated.png source.rgb reference.u8 segformer.nxrtpackage; do
  cp "$work/$f" "$cache/"
  adb -s "$serial" shell -T "run-as ai.nxrt.playground sh -c 'cat > cache/semantic-fixtures/$f'" < "$work/$f"
done
adb -s "$serial" shell am instrument -w -e semantic true \
  -e class ai.nxrt.playground.PlaygroundTest#semanticPackage \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Run `DriftTests/DownloadTests/testSemanticPackage` in the PlaygroundDeviceTests
scheme on the same iOS simulator. Require one passing test on each platform.
Both check lossless EXIF rotation against the 192 × 128 RGB reference, class
agreement ≥99%, IoU ≥0.95 for every reference class and pixel alignment of
the blended overlay. These compare two implementations on one scene.
Dataset accuracy requires annotated images and a separate evaluation.
