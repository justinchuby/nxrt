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
cp crates/nxrt-capi/include/nxrt{,_hub}.h "$work/Headers/"
cat > "$work/Headers/module.modulemap" <<'MAP'
module CNXRT {
    header "nxrt.h"
    header "nxrt_hub.h"
    export *
}
MAP

export IPHONEOS_DEPLOYMENT_TARGET=16.0
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
args=()
for target in aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim; do
    cargo rustc --locked -p nxrt-capi --features hub --lib --crate-type staticlib --target "$target" --target-dir "$target_dir"
    args+=(-library "$target_dir/$target/debug/libnxrt_capi.a" -headers "$work/Headers")
done
xcodebuild -create-xcframework "${args[@]}" -output "$work/CNXRT.xcframework"
out="$root/mobile/apple/Artifacts/CNXRT.xcframework"
if [[ -d "$out" ]]; then mv "$out" "$work/previous"; fi
mv "$work/CNXRT.xcframework" "$out"
