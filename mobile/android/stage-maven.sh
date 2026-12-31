#!/usr/bin/env bash
# Publish all release variants to a private directory for integration tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
mobile/android/build-aar.sh "-PnxrtVersion=$version" :publishAllPublicationsToStagingRepository "$@"
for variant in core hub text hubText workflow hubTextWorkflow; do
    dir="mobile/android/build/symbols/$version/$variant/arm64-v8a"
    mkdir -p "$dir"
    cp mobile/android/build/intermediates/merged_native_libs/"${variant}Release"/*/out/lib/arm64-v8a/libnxrt_jni.so "$dir/"
done
cp LICENSE mobile/android/build/maven/
python3 mobile/stage_playground.py android mobile/android/build/maven "$version"
host=$(uname -s | tr '[:upper:]' '[:lower:]')
tools="$ANDROID_HOME/ndk/28.2.13676358/toolchains/llvm/prebuilt/$host-x86_64/bin"
python3 mobile/sdk_inventory.py android mobile/android/build/maven "$version" --write \
    --symbols mobile/android/build/symbols --ndk-bin "$tools"
echo "Local Maven repository: $PWD/mobile/android/build/maven (version $version)"
