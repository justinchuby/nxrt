#!/usr/bin/env bash
# Build minified standalone apps using local Maven artifacts only for ai.nxrt.
set -euo pipefail
cd "$(dirname "$0")"
repo="${NXRT_MAVEN_REPOSITORY:-$PWD/build/maven}"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("../../Cargo.toml", "rb"))["workspace"]["package"]["version"])')
python3 ../sdk_inventory.py android "$repo" "$version"
window=$(python3 ../replay.py --window)
if [[ ( "$window" != 0 || -n "${NXRT_REPLAY_REPORT:-}" ) && -z "${ANDROID_SERIAL:-}" ]]; then
    echo "Select a target for Lab replay." >&2
    exit 2
fi
if [[ "${NXRT_CHECK_SPEECH:-}" == 1 || "${NXRT_CHECK_PLAYGROUND:-}" == 1 ]]; then
    if [[ "${ANDROID_SERIAL:-}" != emulator-* || "$(adb -s "$ANDROID_SERIAL" shell getprop ro.kernel.qemu)" != 1 ]]; then
        echo "Select a running Android emulator for optional speech or Playground checks." >&2
        exit 2
    fi
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-consumer.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cp -R consumer/src consumer/*.kts gradle.properties "$work/"
mkdir -p "$work/src/sdkChecks/assets" "$work/src/hub/assets" build/consumer
replay=$(python3 ../replay.py "$work")
mkdir -p "$work/src/core/assets"
if [[ ! -f "$work/replay.onnx" ]]; then
    cp "$work/replay-case.json" "$work/src/core/assets/"
fi
cp ../native/{relu,history,accumulator,integers,image_mean}.onnx.textproto "$work/src/sdkChecks/assets/"
cp ../catalog/mobilenet_input.onnx.textproto "$work/src/sdkChecks/assets/"
cp ../native/{external,history}.nxrtpackage "$work/src/sdkChecks/assets/"
cp ../native/{external,chat,generation,completion,dual}.pin.json ../native/external.onnx.textproto ../catalog/mnist.json "$work/src/hub/assets/"
mkdir -p "$work/src/workflowChecks/assets/tiny-llm" "$work/src/workflowChecks/assets/workflow"
cp ../native/tests/workflow/inference_metadata.json "$work/src/workflowChecks/assets/workflow/"
cp ../native/relu.onnx.textproto "$work/src/workflowChecks/assets/workflow/model.onnx.textproto"
cp ../native/{chat,completion,dual}.nxrtpackage "$work/src/workflowChecks/assets/"
cp ../../tests/fixtures/tiny-llm/{model.onnx.textproto,tokenizer.json,inference_metadata.yaml} "$work/src/workflowChecks/assets/tiny-llm/"
mkdir -p "$work/src/workflowChecks/assets"
cp ../native/generation.nxrtpackage "$work/src/workflowChecks/assets/"
if [[ -n "${NXRT_PCM_CTC:-}" ]]; then
    python3 ../native/stage_ctc.py "$NXRT_PCM_CTC" "$work/src/workflowChecks/assets/pcm-ctc"
fi
if [[ -n "${NXRT_TINY_STORIES:-}" ]]; then
    python3 ../native/stage_stories.py "$NXRT_TINY_STORIES" "$work/src/workflowChecks/assets/tiny-stories"
fi
cp -R ../native/tests/generation "$work/src/workflowChecks/assets/"
cp ../native/tests/{classifier.json,publications.json,revisions.json,projection.yaml} "$work/src/workflowChecks/assets/"
cp ../catalog/workflows/normalize/inference_metadata.json "$work/src/workflowChecks/assets/"
cp src/check/kotlin/ai/nxrt/Smoke.kt "$work/src/sdkChecks/kotlin/"
gradle -p "$work" "-PsdkRepo=$repo" "-PsdkVersion=$version" verifySdkDependencies assembleRelease "$@"
cp "$work/build/sdk-dependencies.txt" build/consumer/
# This app must compile outside the development project using just the Hub + Text + Workflow AAR.
demo="$work/demo"
mkdir -p "$demo/ai/nxrt"
cp -R "$repo/ai/nxrt/nxrt-hub-text-workflow" "$demo/ai/nxrt/"
python3 -m zipfile -e "$repo/nxrt-playground-$version.zip" "$demo"
gradle -p "$demo/sample/android/playground" --stacktrace assembleDebug assembleDebugAndroidTest \
    testDebugUnitTest --tests ai.nxrt.playground.RunMetricsTest --tests ai.nxrt.playground.SpeechStreamTest "$@"
app="$demo/sample/android/playground/build/outputs/apk/debug/Playground-debug.apk"
"${ANDROID_HOME:?}/build-tools/35.0.0/zipalign" -c -P 16 4 "$app"
python3 - "$app" "$repo/nxrt-android-$version.json" "$version" <<'PYTHON'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from android_elf import check_elf

apk, manifest, version = sys.argv[1:]
inventory = json.loads(Path(manifest).read_bytes())
expected = inventory["packages"][f"ai.nxrt:nxrt-hub-text-workflow:{version}"]["jniSha256"]
with zipfile.ZipFile(apk) as archive:
    for fixture in ("external", "chat"):
        name = f"{fixture}.nxrtpackage"
        if archive.read(f"assets/{name}") != (Path("../native") / name).read_bytes():
            sys.exit(f"Playground asset {name} differs from the standalone consumer fixture")
    libs = [name for name in archive.namelist() if name.endswith(".so")]
    bridge = "lib/arm64-v8a/libnxrt_jni.so"
    if libs.count(bridge) != 1 or len(libs) != len(set(libs)):
        sys.exit(f"{apk}: expected one {bridge} and no duplicate native libraries")
    for name in libs:
        data = archive.read(name)
        check_elf(name, data)
        if name == bridge and hashlib.sha256(data).hexdigest() != expected:
            sys.exit(f"{apk}: Playground JNI differs from the selected Hub + Text + Workflow AAR. Refresh Gradle dependencies.")
    print(f"Standalone Playground verified {len(libs)} ARM64 libraries including the Hub + Text + Workflow JNI bridge")
PYTHON
if [[ "${NXRT_CHECK_PLAYGROUND:-}" == 1 ]]; then
    adb -s "$ANDROID_SERIAL" install -r "$app"
    adb -s "$ANDROID_SERIAL" install -r "$demo/sample/android/playground/build/outputs/apk/androidTest/debug/Playground-debug-androidTest.apk"
    for test in packagedGraph packagedGeneration tensorWorkflow; do
        result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w -r \
            -e class "ai.nxrt.playground.PlaygroundTest#$test" ai.nxrt.playground.test/androidx.test.runner.AndroidJUnitRunner)
        echo "$result"
        grep -q '^INSTRUMENTATION_STATUS_CODE: 0' <<<"$result" || {
            echo "Playground $test did not pass. Use an emulator with an empty Playground library." >&2
            exit 1
        }
    done
fi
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
for variant in core hub text hubText workflow hubTextWorkflow; do
    artifact=${variant/hubText/hub-text}
    artifact=${artifact/Workflow/-workflow}
    apk="build/consumer/$variant.apk"
    cp "$work/build/outputs/apk/$variant/release/consumer-$variant-release.apk" "$apk"
    python3 check-artifact.py "$variant" "$repo/ai/nxrt/nxrt-$artifact/$version/nxrt-$artifact-$version.aar" "$apk" "$baseline"
    "${ANDROID_HOME:?}/build-tools/35.0.0/zipalign" -c -P 16 4 "$apk"
    # CI also verifies runner registration when no emulator is attached.
    manifest=$("$ANDROID_HOME/build-tools/35.0.0/aapt2" dump xmltree "$apk" --file AndroidManifest.xml)
    if grep -Fq 'android.permission.INTERNET' <<<"$manifest"; then
        echo "Unexpected INTERNET permission in $variant. Network access must be requested by the host app." >&2
        exit 1
    fi
    grep -Fq '.Check"' <<<"$manifest" || { echo "Missing Check runner in $variant" >&2; exit 1; }
    if [[ "$variant" == workflow ]]; then
        grep -Fq '.SpeechCheck"' <<<"$manifest" || { echo "Missing SpeechCheck runner" >&2; exit 1; }
    fi
    if [[ "$variant" == hub || "$variant" == hubTextWorkflow ]]; then
        grep -Fq '.PackageCheck"' <<<"$manifest" || { echo "Missing PackageCheck runner" >&2; exit 1; }
    fi
    if [[ -n "${ANDROID_SERIAL:-}" ]]; then
        adb -s "$ANDROID_SERIAL" install -r "$apk"
        result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w ai.nxrt.consumer/.Check)
        echo "$result"
        grep -q 'nxrt=passed' <<<"$result"
        python3 ../check-startup.py "android/$variant" <<<"$result"
        if [[ "$variant" == workflow && "${NXRT_CHECK_SPEECH:-}" == 1 ]]; then
            result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w ai.nxrt.consumer/.SpeechCheck)
            echo "$result"
            grep -q 'speech=passed' <<<"$result"
        fi
        if [[ "$variant" == core ]]; then
            # Size and startup checks above must stay independent of optional model weights.
            if [[ -f "$work/replay.onnx" ]]; then
                mv "$work/replay.onnx" "$work/replay-case.json" "$work/src/core/assets/"
                gradle -p "$work" "-PsdkRepo=$repo" "-PsdkVersion=$version" assembleCoreRelease "$@"
                adb -s "$ANDROID_SERIAL" install -r "$work/build/outputs/apk/core/release/consumer-core-release.apk"
            fi
            result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w -e replay "$replay" -e window "$window" ai.nxrt.consumer/.Check)
            echo "$result"
            grep -q 'nxrtReplay=passed' <<<"$result"
            python3 ../check-sustained.py "$window" "$replay" <<<"$result"
        fi
        case "$variant" in
            hub) fixtures=(external) ;;
            hubTextWorkflow) fixtures=(chat generation completion dual) ;;
            *) continue ;;
        esac
        for fixture in "${fixtures[@]}"; do
            mode=$fixture
            if [[ "$fixture" == generation ]]; then mode=chat; fi
            adb -s "$ANDROID_SERIAL" shell am force-stop ai.nxrt.consumer
            result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w -e phase install -e fixture "$fixture" ai.nxrt.consumer/.PackageCheck)
            echo "$fixture $result"
            grep -q "nxrtPackage=install" <<<"$result"
            grep -q "nxrtMode=$mode" <<<"$result"
            adb -s "$ANDROID_SERIAL" shell am force-stop ai.nxrt.consumer
            result=$(adb -s "$ANDROID_SERIAL" shell am instrument -w -e phase reopen ai.nxrt.consumer/.PackageCheck)
            echo "$fixture $result"
            grep -q "nxrtPackage=reopen" <<<"$result"
            grep -q "nxrtMode=$mode" <<<"$result"
        done
    fi
done
