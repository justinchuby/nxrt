#!/bin/bash
# Exercise the same Swift consumer against each iOS slice. Pass a booted
# simulator UDID to also run it. The device executable remains unsigned.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-ios.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
for platform in iphoneos iphonesimulator; do
    arch=ios-arm64
    target=arm64-apple-ios16.0
    if [[ "$platform" == iphonesimulator ]]; then
        arch=ios-arm64-simulator
        target=arm64-apple-ios16.0-simulator
    fi
    native="$PWD/mobile/apple/Artifacts/CNXRT.xcframework/$arch"
    if [[ ! -f "$native/Headers/onnx_genai.h" ]]; then
        echo "Missing generation headers for $arch. Run mobile/apple/build-xcframework.sh --release --genai." >&2
        exit 1
    fi
    dir="$work/$platform"
    mkdir "$dir"
    sdk=$(xcrun --sdk "$platform" --show-sdk-path)
    swift=(xcrun --sdk "$platform" swiftc -swift-version 6 -O -target "$target" -sdk "$sdk"
           -I "$native/Headers" -I "$dir" -package-name nxrt)
    for module in NXRT NXRTGenAI NXRTText NXRTHub; do
        "${swift[@]}" -module-name "$module" -emit-module -emit-library -static \
            -o "$dir/lib$module.a" mobile/apple/Sources/"$module"/*.swift
    done
    "${swift[@]}" -DCHECK_GENAI mobile/apple/consumer/Sources/Check/main.swift \
        -L "$dir" -lNXRTGenAI -lNXRTText -lNXRTHub -lNXRT "$native/libnxrt_mobile_capi.a" \
        -framework Accelerate -lc++ -o "$dir/check"
    xcrun vtool -show-build "$dir/check"
    python3 scripts/verify_apple_mobile.py "$dir/check"
    otool -L "$dir/check" > "$dir/libraries"
    if grep -Ei 'PrivateFrameworks|libonnxruntime' "$dir/libraries"; then
        echo "Remove private frameworks or reference runtime dependencies from the $arch consumer." >&2
        exit 1
    fi
    if [[ "$platform" == iphonesimulator && -n "${1:-}" ]]; then
        xcrun simctl spawn "$1" "$dir/check" "$version" \
            "$PWD/mobile/native/relu.onnx.textproto" "$PWD/mobile/catalog/mnist.json"
    fi
done
