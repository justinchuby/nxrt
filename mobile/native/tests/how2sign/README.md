# Verify the How2Sign visual frontend on mobile

The first opt-in test answers whether the Native workflow path preserves the
spatiotemporal features of a trained sign translation checkpoint. It ends at
the projected visual embeddings. The optional decoder test below continues from pixels to generated token IDs. Neither test measures translation quality.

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

## Verify greedy clip decoding

The published configuration names a local tokenizer. The
[training recipe](https://huggingface.co/leakybucket/SLT-ASL/blob/d828680ce16d684d43e1a66ba97e91b331ddfc9d/tools/trim_model.py)
and [hf-trim ordering](https://github.com/IamAdiSri/hf-trim/blob/3e2392ed5dd42f4bc7d4f19f6b4904d28da29b3a/hftrim/TokenizerTrimmer.py)
allow an independent reconstruction. The 1,602 training sentences retain
3,829 pieces. Four special tokens, the 25 mBART languages and the mask
bring the total to 3,859. The test requires every trained shared input
embedding to match its expected original row more closely than any other
retained row by cosine similarity. The observed minimum cosine was 0.860295.
The learned output projection has separate weights. Never tie it to the
input embeddings.

The reconstruction uses the upstream
[LD configuration](https://github.com/zhoubenjia/GFSLT-VLP/blob/91ba953cf26492cd085fc12d20dc952f2a727ee1/pretrain_models/mytran/config.json)
with vocabulary size taken from the checkpoint. The checkpoint supplies
the parameters, but does not independently prove every configuration
choice such as attention head count. This is parity with the reconstructed
Transformers model, not a reproduction of the authors' evaluation.

Run the frontend instructions first. The additional base weights take
about 2.4 GB and are used only for verifying the token mapping. The
following commands build a separate local V3 program named `translate`.

```sh
hf download leakybucket/SLT-ASL --revision "$revision" --local-dir "$work" \
  data/How2Sign/labels.train
hf download facebook/mbart-large-cc25 --revision f417e5563320b2cc8aabe4329d986b238809067f \
  --local-dir "$work/base" sentencepiece.bpe.model pytorch_model.bin
PYTHONPATH=scripts uv run --no-project --python 3.12 --with torch==2.8.0 \
  --with torchvision==0.23.0 --with onnx==1.24.0 --with onnx-ir==1.2.0 --with numpy \
  --with sentencepiece==0.2.3 --with transformers==4.57.3 \
  python mobile/native/tests/how2sign/decoder.py \
  "$work/out/ASL-Gloss-Free/best_checkpoint.pth" "$work/data/How2Sign/labels.train" \
  "$work/base" "$work" --allow-fp32 "Preserve How2Sign FP32 weights"
cache="$(xcrun simctl get_app_container "$sim" ai.nxrt.playground data)/Library/Caches/how2sign-decode"
mkdir -p "$cache/workflow"
adb -s "$serial" shell run-as ai.nxrt.playground mkdir -p cache/how2sign-decode/workflow
for f in frames.rgb tokens.i64 translation/inference_metadata.json translation/frontend.onnx translation/encoder.onnx translation/step.onnx; do
  dest="$f"
  case "$f" in translation/*) dest="workflow/${f#translation/}" ;; esac
  cp "$work/$f" "$cache/$dest"
  adb -s "$serial" shell -T "run-as ai.nxrt.playground sh -c 'cat > cache/how2sign-decode/$dest'" < "$work/$f"
done
adb -s "$serial" shell am instrument -w -e how2sign true \
  -e class ai.nxrt.playground.PlaygroundTest#how2SignDecode \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Run `DriftTests/DownloadTests/testHow2SignDecode` on iOS Simulator. Both
tests require the full output buffer to equal the reference, including
the English start token, generated IDs, EOS and unused tail. The V3 loop
keeps the encoder output across decoder calls and stops on EOS or after
16 predictions. The fixed prefix buffer makes this a small correctness
test. The graph recomputes the prefix on each step.

**No-sign failure.** The reference generated a sentence for the synthetic
motion pattern. There is no signer in these frames. Keep this diagnostic
fixture out of the Playground model list. Continuous translation requires
matched video preprocessing, signing activity and boundary detection,
signer-disjoint English references, no-sign false-positive measurements
and capture-to-commit latency.

## Sentence clips and motion controls

We tested whether reproducing the trained model's tokens also produced
useful English. We pinned twelve sentence clips before decoding. The
[front clips](https://huggingface.co/datasets/WayenVan/how2sign-front-clips)
are already segmented. Review the dataset terms (CC BY-NC 4.0) before
use. The repo includes hashes and paths only. Keep clips, references,
outputs and model weights local.

We sorted [test annotations](https://huggingface.co/datasets/aipieces/How2Sign)
by SHA-256 of the UTF-8 sentence name. We took the first available
`-10-rgb_front` clips lasting 2–5 seconds with 4–12 English words, one
per source video. The script checks for overlap with training video IDs,
verbatim references and the filename suffix group. A single suffix group
cannot establish generalization across signers.

Use the vocabulary and checkpoint from the previous step. Install FFmpeg
and run from the repo root. The probe decodes RGB at the original frame
rate, resizes to 256 × 256 and takes the central 128 × 128 crop.

```sh
hf download --repo-type dataset aipieces/How2Sign \
  --revision 1231830fc1e8d77555a245ca22353b144e168111 --local-dir "$work/annotations" \
  how2sign_train.csv how2sign_test.csv
awk '{print $2}' mobile/native/tests/how2sign/clips.sha256 | xargs hf download \
  --repo-type dataset WayenVan/how2sign-front-clips \
  --revision b73b4956bc8d42b3e6a399833c3923baac3130a1 --local-dir "$work/clips"
PYTHONPATH=scripts uv run --no-project --python 3.12 --with torch==2.8.0 \
  --with torchvision==0.23.0 --with onnx==1.24.0 --with onnx-ir==1.2.0 --with numpy \
  --with sentencepiece==0.2.3 --with transformers==4.57.3 --with sacrebleu==2.5.1 \
  python mobile/native/tests/how2sign/evaluate.py \
  "$work/out/ASL-Gloss-Free/best_checkpoint.pth" "$work/vocabulary.json" \
  "$work/annotations" "$work/clips" "$work/sentences" \
  --allow-fp32 "Preserve How2Sign precision for clip parity"
```

The mobile input uses 32 evenly spaced frames including both endpoints.
The host also evaluates all frames with last-frame padding to a multiple
of four, and three controls derived from the 32 frames. Counts are out of
12. Matches compare complete token sequences with the mobile input on
the host. Scores use the default case-sensitive SacreBLEU corpus metrics
on a 0–100 scale. Each clip has one English reference.

| Input | Distinct texts | Reached EOS | Matches | BLEU | chrF |
| --- | ---: | ---: | ---: | ---: | ---: |
| All frames | 5 | 9 | 10 | 2.019 | 10.799 |
| Mobile | 6 | 8 | 12 | 1.968 | 11.618 |
| Reversed time | 7 | 6 | 9 | 1.931 | 11.960 |
| Horizontal flip | 4 | 9 | 1 | 2.019 | 10.507 |
| First frame repeated | 8 | 6 | 1 | 1.983 | 12.097 |

All 60 runs produced text. Reversing time preserved nine translations.
Using every frame barely changed the scores. A frozen pose can still
contain signing cues, so this control cannot measure false positives
during everyday camera use. These results flag problems with this
reconstruction and decoding setup. They cannot establish the quality of
the original training pipeline. Keep live translation disabled.

### Native parity

Stage only the mobile variant in each simulator's app cache. Use the
debug apps and test runners described above.

```sh
cache="$(xcrun simctl get_app_container "$sim" ai.nxrt.playground data)/Library/Caches/how2sign-sentences"
mkdir -p "$cache/workflow"
adb -s "$serial" shell run-as ai.nxrt.playground mkdir -p cache/how2sign-sentences/workflow
(
  cd "$work/sentences" || exit 1
  for f in *.rgb *.i64 workflow/*.onnx workflow/inference_metadata.json; do
    cp "$f" "$cache/$f"
    adb -s "$serial" shell -T "run-as ai.nxrt.playground sh -c 'cat > cache/how2sign-sentences/$f'" < "$f"
  done
)
adb -s "$serial" shell am instrument -w -e how2sign true \
  -e class ai.nxrt.playground.PlaygroundTest#how2SignSentences \
  ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner
```

Run `DriftTests/DownloadTests/testHow2SignSentences` on iOS Simulator.
Both tests prepare one model and compare all 12 output buffers with the
host reference. Timings cover inference and reading the output. They
exclude model preparation, camera capture and sentence segmentation.
Remove the staged `how2sign-sentences` directories after testing.
