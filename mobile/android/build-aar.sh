#!/usr/bin/env bash
# Compile the CPU runtime for Android before linking the AAR's only JNI library.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK root}"
case "$(uname -s)" in
    Darwin) host=darwin-x86_64 ;;
    Linux) host=linux-x86_64 ;;
    *) echo "Build the Android library on Linux or macOS" >&2; exit 2 ;;
esac
tools="$ANDROID_HOME/ndk/28.2.13676358/toolchains/llvm/prebuilt/$host/bin"
if [[ ! -x "$tools/aarch64-linux-android26-clang" ]]; then
    echo "Missing NDK compiler under $tools. Install side-by-side NDK 28.2.13676358." >&2
    exit 2
fi
export CC_aarch64_linux_android="$tools/aarch64-linux-android26-clang"
export CXX_aarch64_linux_android="$tools/aarch64-linux-android26-clang++"
export AR_aarch64_linux_android="$tools/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"
cargo rustc --locked --target aarch64-linux-android --target-dir target \
    --release -p nxrt-capi --features package,hub,text --lib --crate-type staticlib
cargo rustc --locked --target aarch64-linux-android --target-dir target \
    --release -p nxrt-mobile-capi --features genai --lib --crate-type staticlib
headers=$(mktemp -d)
trap 'rm -rf "$headers"' EXIT
cp crates/nxrt-capi/include/nxrt{,_text,_hub}.h "$headers/"
python3 scripts/verify_mobile_archive.py target/aarch64-linux-android/release/libnxrt_capi.a \
    "$headers" --features sdk --nm "$tools/llvm-nm"
cp crates/nxrt-capi/include/nxrt_workflow.h crates/nxrt-genai-capi/include/onnx_genai.h "$headers/"
python3 scripts/verify_mobile_archive.py target/aarch64-linux-android/release/libnxrt_mobile_capi.a \
    "$headers" --features genai --nm "$tools/llvm-nm"
gradle -p mobile/android :assembleRelease "$@"
