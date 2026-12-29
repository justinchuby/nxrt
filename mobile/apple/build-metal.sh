#!/bin/bash
# Optional app-local plugins. No plugin paths are accepted from model files.
set -euo pipefail
checkout="$(cd "${1:?pass the pinned ml-drift checkout}" && pwd)"
cd "$(dirname "$0")/../.."
export IPHONEOS_DEPLOYMENT_TARGET=16.0
export BAZEL="${BAZEL:-bazelisk}"
cargo build --locked --release --target aarch64-apple-ios-sim --target aarch64-apple-ios -p nxrt-ep-drift --lib
for cpu in ios_sim_arm64 ios_arm64; do
    platform=iphoneos
    triple=aarch64-apple-ios
    if [[ $cpu == ios_sim_arm64 ]]; then
        platform=iphonesimulator
        triple+=-sim
    fi
    out="$PWD/mobile/apple/Artifacts/metal/$platform"
    mkdir -p "$out"
    crates/nxrt-ep-drift/native/build-backend.sh "$checkout" metal "$out/backend.dylib" -- \
        --platforms="@build_bazel_apple_support//platforms:$cpu" --cpu="$cpu" \
        --apple_platform_type=ios --ios_minimum_os=16.0 --jobs="${JOBS:-4}"
    python3 mobile/apple/package-metal.py "$out" \
        "${CARGO_TARGET_DIR:-target}/$triple/release/libnxrt_ep_drift.dylib" "$out/backend.dylib"
done
