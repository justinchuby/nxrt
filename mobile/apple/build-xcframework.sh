#!/bin/bash
# Build one native archive per arm64 platform. SwiftPM selects the right slice.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
target_dir="${CARGO_TARGET_DIR:-$root/target}"
mkdir -p "$target_dir" mobile/apple/Artifacts
target_dir="$(cd "$target_dir" && pwd)"
work="$(mktemp -d "$root/mobile/apple/Artifacts/build.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir "$work/Headers"
cp crates/nxrt-capi/include/nxrt{,_hub,_text}.h "$work/Headers/"
profile=debug
features=sdk
cargo_args=(--locked)
while (( $# )); do
    case "$1" in
        --release) profile=release; cargo_args+=(--release) ;;
        --workflow) features=workflow ;;
        --genai) features=genai ;;
        *) echo "Usage: $0 [--release] [--workflow|--genai]" >&2; exit 2 ;;
    esac
    shift
done
if [[ $features != sdk ]]; then
    cp crates/nxrt-capi/include/nxrt_workflow.h "$work/Headers/"
fi
if [[ $features == genai ]]; then
    cp crates/nxrt-genai-capi/include/onnx_genai.h "$work/Headers/"
fi
{
    echo "module CNXRT {"
    for header in "$work/Headers/"*.h; do
        printf '    header "%s"\n' "${header##*/}"
    done
    echo "    export *"
    echo "}"
} > "$work/Headers/module.modulemap"

export IPHONEOS_DEPLOYMENT_TARGET=16.0
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
args=()
for target in aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim; do
    cargo rustc "${cargo_args[@]}" -p nxrt-mobile-capi --features "$features" --lib --crate-type staticlib --target "$target" --target-dir "$target_dir"
    library="$target_dir/$target/$profile/libnxrt_mobile_capi.a"
    python3 scripts/verify_mobile_archive.py "$library" "$work/Headers" --features "$features"
    python3 scripts/verify_apple_mobile.py "$library" --target "$target" --features "$features"
    args+=(-library "$library" -headers "$work/Headers")
done
xcodebuild -create-xcframework "${args[@]}" -output "$work/CNXRT.xcframework"
out="$root/mobile/apple/Artifacts/CNXRT.xcframework"
if [[ -d "$out" ]]; then mv "$out" "$work/previous"; fi
mv "$work/CNXRT.xcframework" "$out"
