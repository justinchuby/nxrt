#!/bin/bash
# Create a local, versioned SwiftPM package and a separate XCFramework archive.
set -euo pipefail
cd "$(dirname "$0")"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("../../Cargo.toml", "rb"))["workspace"]["package"]["version"])')
./build-xcframework.sh --release
out="$PWD/Artifacts/release"
mkdir -p "$out"
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/sdk/apple/Artifacts" "$work/sdk/native" "$work/sdk/catalog"
cp ../../LICENSE "$work/sdk/"
cp ../native/{relu,history,accumulator,external}.onnx.textproto "$work/sdk/native/"
cp ../native/{external,history}.nxrtpackage "$work/sdk/native/"
cp ../catalog/mnist.json "$work/sdk/catalog/"
cp -R Package.swift Sources Tests "$work/sdk/apple/"
cp -R Artifacts/CNXRT.xcframework "$work/sdk/apple/Artifacts/"
(
    cd "$work"
    ditto -c -k --norsrc --keepParent sdk "nxrt-swift-$version.zip"
    ditto -c -k --norsrc --keepParent sdk/apple/Artifacts/CNXRT.xcframework "CNXRT-$version.zip"
    for archive in *.zip; do
        printf '%s  %s\n' "$(swift package compute-checksum "$archive")" "$archive"
    done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS
    mv ./*.zip SHA256SUMS "$out/"
)
echo "Local SwiftPM distribution: $out"
