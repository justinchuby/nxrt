#!/usr/bin/env bash
# Build minified standalone apps using local Maven artifacts only for ai.nxrt.
set -euo pipefail
cd "$(dirname "$0")"
repo="$PWD/build/maven"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("../../Cargo.toml", "rb"))["workspace"]["package"]["version"])')
python3 ../sdk_inventory.py android "$repo" "$version"
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-consumer.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp -R consumer/src consumer/*.kts gradle.properties "$work/"
mkdir -p "$work/src/sdkChecks/assets" "$work/src/hub/assets" build/consumer
cp ../native/{relu,history,accumulator,integers,image_mean}.onnx.textproto "$work/src/sdkChecks/assets/"
cp ../catalog/mobilenet_input.onnx.textproto "$work/src/sdkChecks/assets/"
cp ../native/{external,history}.nxrtpackage "$work/src/sdkChecks/assets/"
cp ../native/external.onnx.textproto ../catalog/mnist.json "$work/src/hub/assets/"
mkdir -p "$work/src/genai/assets/tiny-llm"
cp ../native/{generation,chat}.nxrtpackage "$work/src/genai/assets/"
cp ../../tests/fixtures/tiny-llm/{model.onnx.textproto,tokenizer.json,inference_metadata.yaml} "$work/src/genai/assets/tiny-llm/"
cp src/check/kotlin/ai/nxrt/Smoke.kt "$work/src/sdkChecks/kotlin/"
gradle -p "$work" "-PsdkRepo=$repo" "-PsdkVersion=$version" assembleRelease "$@"
baseline=build/consumer/empty.apk
cp "$work/build/outputs/apk/empty/release/consumer-empty-release.apk" "$baseline"
missing=build/consumer/missingJni.apk
cp "$work/build/outputs/apk/missingJni/release/consumer-missingJni-release.apk" "$missing"
python3 - "$missing" <<'PYTHON'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as apk:
    if any(name.endswith(".so") for name in apk.namelist()):
        sys.exit("The missingJni negative test must exclude native libraries.")
PYTHON
if [[ -n "${ANDROID_SERIAL:-}" ]]; then
    adb -s "$ANDROID_SERIAL" install -r "$missing"
    result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w ai.nxrt.consumer/.Check)
    echo "$result"
    grep -q 'nxrt=missing-library-handled' <<<"$result"
fi
for variant in core hub text hubText genai; do
    artifact=${variant/hubText/hub-text}
    apk="build/consumer/$variant.apk"
    cp "$work/build/outputs/apk/$variant/release/consumer-$variant-release.apk" "$apk"
    python3 check-artifact.py "$variant" "$repo/ai/nxrt/nxrt-$artifact/$version/nxrt-$artifact-$version.aar" "$apk" "$baseline"
    "${ANDROID_HOME:?}/build-tools/35.0.0/zipalign" -c -P 16 4 "$apk"
    if [[ -n "${ANDROID_SERIAL:-}" ]]; then
        adb -s "$ANDROID_SERIAL" install -r "$apk"
        result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w ai.nxrt.consumer/.Check)
        echo "$result"
        grep -q 'nxrt=passed' <<<"$result"
        python3 ../check-startup.py "android/$variant" <<<"$result"
    fi
done
