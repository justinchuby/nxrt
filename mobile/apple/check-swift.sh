#!/bin/bash
# Exercise the extracted distribution in a standalone project with no Rust build.
set -euo pipefail
cd "$(dirname "$0")"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("../../Cargo.toml", "rb"))["workspace"]["package"]["version"])')
dir="$PWD/Artifacts/release"
( cd "$dir" && shasum -a 256 -c SHA256SUMS ) || {
    echo "Missing or inconsistent artifacts. Run mobile/apple/stage-swift.sh." >&2
    exit 1
}
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-swift.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
ditto -x -k "$dir/nxrt-swift-$version.zip" "$work"
swift test --package-path "$work/sdk/apple" -c release
mkdir "$work/client"
cp -R consumer/Package.swift consumer/Sources "$work/client/"
cd "$work/client"
swift run -c release Check "$version" ../sdk/native/relu.onnx.textproto ../sdk/catalog/mnist.json
