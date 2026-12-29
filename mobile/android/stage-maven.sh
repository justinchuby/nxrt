#!/usr/bin/env bash
# Publish all release variants to a private directory for integration tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
mobile/android/build-aar.sh "-PnxrtVersion=$version" :publishAllPublicationsToStagingRepository "$@"
for variant in core hub text hubText genai; do
    dir="mobile/android/build/symbols/$version/$variant/arm64-v8a"
    mkdir -p "$dir"
    cp mobile/android/build/intermediates/merged_native_libs/"${variant}Release"/*/out/lib/arm64-v8a/libnxrt_jni.so "$dir/"
done
cp LICENSE mobile/android/build/maven/
python3 mobile/sdk_inventory.py android mobile/android/build/maven "$version" --write
echo "Local Maven repository: $PWD/mobile/android/build/maven (version $version)"
