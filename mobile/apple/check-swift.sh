#!/bin/bash
# Exercise the extracted distribution in a standalone project with no Rust build.
set -euo pipefail
cd "$(dirname "$0")"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("../../Cargo.toml", "rb"))["workspace"]["package"]["version"])')
suffix=""
case "${1:-}" in
    --workflow) suffix=-workflow ;;
    --genai) suffix=-genai ;;
    "") ;;
    *) echo "Usage: $0 [--workflow|--genai]" >&2; exit 2 ;;
esac
dir="${NXRT_SWIFT_DISTRIBUTION:-$PWD/Artifacts/release$suffix}"
( cd "$dir" && shasum -a 256 -c SHA256SUMS ) || {
    echo "Missing or inconsistent artifacts. Run mobile/apple/stage-swift.sh." >&2
    exit 1
}
python3 ../sdk_inventory.py "apple$suffix" "$dir" "$version"
work=$(mktemp -d "${TMPDIR:-/tmp}/nxrt-swift.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
ditto -x -k "$dir/nxrt-swift$suffix-$version.zip" "$work"
swift test --package-path "$work/sdk/apple" -c release
mkdir "$work/client"
cp -R consumer/Package.swift consumer/Sources "$work/client/"
cd "$work/client"
if [[ -n $suffix ]]; then export NXRT_CHECK_WORKFLOW=1; else export NXRT_CHECK_WORKFLOW=0; fi
if [[ $suffix == -genai ]]; then export NXRT_CHECK_GENAI=1; else export NXRT_CHECK_GENAI=0; fi
swift run -c release Check "$version" ../sdk/native/relu.onnx.textproto ../sdk/catalog/mnist.json
