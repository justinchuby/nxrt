#!/bin/bash
# Exercise the same Swift consumer against each iOS slice. Pass a booted
# simulator UDID or --simulator to also run it. The device executable remains unsigned.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
simulator=${1:-}
if [[ $# -gt 2 || "$simulator" == --playground || ( $# -eq 2 && ( "${2:-}" != --playground || -z "$simulator" ) ) ]]; then
    echo "Usage: $0 [--simulator|UDID [--playground]]" >&2
    exit 2
fi
window=$(python3 mobile/replay.py --window)
if [[ ( "$window" != 0 || -n "${NXRT_REPLAY_REPORT:-}" ) && -z "${simulator:-}" ]]; then
    echo "Select a target for Lab replay." >&2
    exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-ios.XXXXXXXX")
started=""
cleanup() {
    if [[ -n "$started" ]]; then xcrun simctl shutdown "$started" || true; fi
    rm -rf "$work"
}
trap cleanup EXIT
replay=$(python3 mobile/replay.py "$work")
distribution="$PWD/mobile"
if [[ -n "${NXRT_SWIFT_DISTRIBUTION:-}" ]]; then
    flavor=workflow
    python3 mobile/sdk_inventory.py "apple-$flavor" "$NXRT_SWIFT_DISTRIBUTION" "$version"
    ditto -x -k "$NXRT_SWIFT_DISTRIBUTION/nxrt-swift-$flavor-$version.zip" "$work"
    distribution="$work/sdk"
    for fixture in external chat generation completion dual; do
        cmp "mobile/native/$fixture.nxrtpackage" "$distribution/native/$fixture.nxrtpackage"
        cmp "mobile/native/$fixture.pin.json" "$distribution/native/$fixture.pin.json"
    done
fi
model="$distribution/native/external.nxrtpackage"
if [[ -f "$work/replay.onnx" ]]; then model="$work/replay.onnx"; fi
if [[ "$simulator" == --simulator ]]; then
    xcrun simctl list devices available -j > "$work/devices.json"
    selection=$(python3 - "$work/devices.json" <<'PYTHON'
import json
import sys

phones = []
for runtime, devices in json.load(open(sys.argv[1]))["devices"].items():
    if ".iOS-" not in runtime:
        continue
    version = int(runtime.split(".iOS-")[1].split("-")[0])
    for device in devices:
        if (version >= 16 and ".iPhone-" in device.get("deviceTypeIdentifier", "")
                and device["state"] in ("Booted", "Shutdown")):
            phones.append((device["state"] == "Booted", version, device["udid"], device["state"]))
if not phones:
    sys.exit("No available iPhone simulator. Install iOS 16+ in Xcode and create a simulator.")
print(*max(phones)[2:])
PYTHON
)
    read -r simulator state <<<"$selection"
    if [[ "$state" == Shutdown ]]; then
        xcrun simctl boot "$simulator"
        started=$simulator
    fi
    xcrun simctl bootstatus "$simulator"
fi
printf 'import Foundation\nprint("Swift baseline")\n' > "$work/empty.swift"
for platform in iphoneos iphonesimulator; do
    arch=ios-arm64
    target=arm64-apple-ios16.0
    if [[ "$platform" == iphonesimulator ]]; then
        arch=ios-arm64-simulator
        target=arm64-apple-ios16.0-simulator
    fi
    native="$distribution/apple/Artifacts/CNXRT.xcframework/$arch"
    if [[ ! -f "$native/Headers/nxrt_workflow.h" ]]; then
        echo "Missing workflow headers for $arch. Run mobile/apple/build-xcframework.sh --release --workflow." >&2
        exit 1
    fi
    dir="$work/$platform"
    mkdir "$dir"
    sdk=$(xcrun --sdk "$platform" --show-sdk-path)
    swift=(xcrun --sdk "$platform" swiftc -swift-version 6 -O -target "$target" -sdk "$sdk"
           -Xlinker -dead_strip -Xlinker -S -Xlinker -x
           -I "$native/Headers" -I "$dir" -package-name nxrt)
    modules=(NXRT NXRTWorkflow NXRTText NXRTModelSource NXRTHub)
    variants=(core hub text workflow hubWorkflow)
    for module in "${modules[@]}"; do
        "${swift[@]}" -module-name "$module" -emit-module -emit-library -static \
            -o "$dir/lib$module.a" "$distribution/apple/Sources/$module"/*.swift
    done
    "${swift[@]}" "$work/empty.swift" -o "$dir/empty"
    baseline=$(stat -f %z "$dir/empty")
    for variant in "${variants[@]}"; do
        binary="$dir/$variant"
        flags=(-lNXRT)
        case "$variant" in
            hub) flags+=(-DCHECK_HUB -lNXRTHub -lNXRTModelSource) ;;
            text) flags+=(-DCHECK_TEXT -lNXRTText) ;;
            hubWorkflow) flags+=(-DCHECK_HUB -DCHECK_WORKFLOW -lNXRTHub -lNXRTModelSource -lNXRTWorkflow) ;;
            workflow) flags+=(-DCHECK_WORKFLOW -lNXRTWorkflow) ;;
        esac
        "${swift[@]}" mobile/apple/consumer/Sources/Check/main.swift \
            -L "$dir" "${flags[@]}" "$native/libnxrt_mobile_capi.a" -framework Accelerate -lc++ -o "$binary"
        size=$(stat -f %z "$binary")
        # Leave toolchain headroom over the measured release deltas in README.md.
        limit=36
        if [[ $variant == workflow || $variant == hubWorkflow ]]; then limit=80; fi
        delta=$((size - baseline))
        echo "$platform $variant executable=$size empty=$baseline delta=$delta bytes limit=$limit MiB"
        if ((delta > limit * 1024 * 1024)); then
            echo "$platform $variant exceeded $limit MiB. Inspect linked modules and dead stripping before revising the budget." >&2
            exit 1
        fi
        xcrun vtool -show-build "$binary"
        python3 scripts/verify_apple_mobile.py "$binary"
        otool -L "$binary" > "$dir/libraries"
        if grep -Ei 'PrivateFrameworks|libonnxruntime' "$dir/libraries"; then
            echo "Remove private frameworks or reference runtime dependencies from the $arch consumer." >&2
            exit 1
        fi
        if [[ "$platform" == iphonesimulator && -n "$simulator" ]]; then
            if [[ "$variant" == workflow && -n "${NXRT_SPEECH_FIXTURES:-}" ]]; then
                export SIMCTL_CHILD_NXRT_SPEECH_FIXTURES="$NXRT_SPEECH_FIXTURES"
            fi
            if [[ "$variant" == workflow && -n "${NXRT_PCM_CTC:-}" ]]; then
                python3 mobile/native/stage_ctc.py "$NXRT_PCM_CTC" "$dir/pcm-ctc"
                export SIMCTL_CHILD_NXRT_PCM_CTC="$dir/pcm-ctc"
            fi
            if [[ "$variant" == workflow && -n "${NXRT_TINY_STORIES:-}" ]]; then
                python3 mobile/native/stage_stories.py "$NXRT_TINY_STORIES" "$dir/tiny-stories"
                export SIMCTL_CHILD_NXRT_TINY_STORIES="$dir/tiny-stories"
            fi
            xcrun simctl spawn "$simulator" "$binary" "$version" \
                "$distribution/native/relu.onnx.textproto" "$distribution/catalog/mnist.json" | tee "$dir/result"
            if [[ "$variant" == workflow && -n "${NXRT_SPEECH_FIXTURES:-}" ]]; then
                grep -qx 'NXRT speech passed' "$dir/result"
                unset SIMCTL_CHILD_NXRT_SPEECH_FIXTURES
            fi
            if [[ "$variant" == workflow && -n "${NXRT_PCM_CTC:-}" ]]; then
                grep -qx 'NXRT PCM CTC passed' "$dir/result"
                unset SIMCTL_CHILD_NXRT_PCM_CTC
            fi
            if [[ "$variant" == workflow && -n "${NXRT_TINY_STORIES:-}" ]]; then
                grep -qx 'NXRT TinyStories passed' "$dir/result"
                unset SIMCTL_CHILD_NXRT_TINY_STORIES
            fi
            if [[ "$variant" == workflow ]]; then grep -qx "NXRT packaged generation passed" "$dir/result"; fi
            python3 mobile/check-startup.py "$platform/$variant" < "$dir/result"
            if [[ "$variant" == core ]]; then
                xcrun simctl spawn "$simulator" "$binary" --replay "$replay" "$model" "$window" "$work/replay-case.json" | tee "$dir/replay"
                grep -qx 'NXRT replay passed' "$dir/replay"
                python3 mobile/check-sustained.py "$window" "$replay" < "$dir/replay"
            fi
            if [[ "$variant" == hub || "$variant" == hubWorkflow ]]; then
                fixtures=(external)
                if [[ "$variant" == hubWorkflow ]]; then fixtures=(chat generation completion dual); fi
                for fixture in "${fixtures[@]}"; do
                    mode=$fixture
                    if [[ "$fixture" == generation ]]; then mode=chat; fi
                    store="$dir/store-$fixture"
                    xcrun simctl spawn "$simulator" "$binary" --package "$store" "$distribution/native" "$fixture" | tee "$dir/install"
                    grep -qx 'NXRT package installed' "$dir/install"
                    xcrun simctl spawn "$simulator" "$binary" --package "$store" | tee "$dir/reopen"
                    grep -qx 'NXRT package reopened' "$dir/reopen"
                    grep -qx "NXRT mode $mode" "$dir/install"
                    grep -qx "NXRT mode $mode" "$dir/reopen"
                done
            fi
        fi
    done
done

if [[ "${2:-}" == --playground ]]; then
    xcodebuild -project "$distribution/apple/Playground/Playground.xcodeproj" -scheme PlaygroundDeviceTests \
        -destination "platform=iOS Simulator,id=$simulator" -derivedDataPath "$work/playground" \
        -parallel-testing-enabled NO -only-testing:DriftTests/RunMetricsTests \
        -only-testing:DriftTests/DriftTests/testInFlightPressure \
        -only-testing:DriftTests/DownloadTests \
        -only-testing:DriftTests/TensorEditorTests \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testExploreScenarios \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testBundledGraph \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testLargeTensorControls \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testMemoryWarning \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testStateLab \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testMediaInputs \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testPackagedGeneration \
        -only-testing:PlaygroundUITests/PlaygroundUITests/testPackagedGraph test | tee "$work/tests.log"
    # An existing library makes the UI test skip to protect the caller's data.
    required=(
        testInFlightPressure testWideAudioConvolution testSpeechSynthesis testSpeechWindows testSpeechResampling testSpeechSlowConsumerKeepsFinalWindow
        testHostConditionsCoverBothSessions testUnavailablePlanIsDistinctFromZero testResumeOffline testFailedUpdatePreservesInstalledRevision
        testStorageCandidates testSharedDownload testDeletionDrainsWriter
        testPackageDirectoryHints testMixedFeeds testImageInput testContextGrowth
        testExploreScenarios testBundledGraph testLargeTensorControls testMemoryWarning testStateLab testMediaInputs testPackagedGraph testPackagedGeneration
    )
    for name in "${required[@]}"; do
        grep -Eq "Test Case .* $name\\]' passed" "$work/tests.log" || {
            echo "$name did not pass. Use an iPhone simulator with an empty Playground library." >&2
            exit 1
        }
    done
fi
