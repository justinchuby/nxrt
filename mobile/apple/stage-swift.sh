#!/bin/bash
# Create a local, versioned SwiftPM package and a separate XCFramework archive.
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
./build-xcframework.sh --release "$@"
inventory="$PWD/../sdk_inventory.py"
out="$PWD/Artifacts/release$suffix"
mkdir -p "$out"
work=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/sdk/apple/Artifacts" "$work/sdk/native" "$work/sdk/catalog"
cp ../../LICENSE "$work/sdk/"
mkdir "$work/sdk/native/tests"
cp ../native/tests/payload.onnx.textproto "$work/sdk/native/tests/"
cp ../native/{relu,history,accumulator,external,integers,image_mean}.onnx.textproto "$work/sdk/native/"
cp ../native/{external,history}.nxrtpackage ../native/external.pin.json "$work/sdk/native/"
if [[ $suffix == -workflow ]]; then
    cp ../native/generation.nxrtpackage "$work/sdk/native/"
    mkdir "$work/sdk/native/tests/completion"
    cp ../native/tests/completion/{head.onnx.textproto,inference_metadata.json,text.json} "$work/sdk/native/tests/completion/"
    cp ../native/tests/{classifier.json,publications.json,revisions.json,projection.yaml,generation.yaml,dialog.jinja} "$work/sdk/native/tests/"
    mkdir -p "$work/sdk/catalog/workflows/normalize"
    cp ../catalog/workflows/normalize/inference_metadata.json "$work/sdk/catalog/workflows/normalize/"
fi
if [[ $suffix == -genai ]]; then
    python3 ../stage_playground.py apple "$work/sdk" "$version"
    cp ../native/{generation,chat}.nxrtpackage "$work/sdk/native/"
    mkdir "$work/sdk/native/tiny-llm"
    cp ../../tests/fixtures/tiny-llm/{model.onnx.textproto,tokenizer.json,inference_metadata.yaml} "$work/sdk/native/tiny-llm/"
fi
cp ../catalog/{mnist.json,mobilenet_input.onnx.textproto} "$work/sdk/catalog/"
cp -R Package.swift Sources Tests "$work/sdk/apple/"
mkdir "$work/sdk/apple/HuggingFace"
cp -R HuggingFace/{Package.swift,Package.resolved,Sources,Tests} "$work/sdk/apple/HuggingFace/"
cp -R Artifacts/CNXRT.xcframework "$work/sdk/apple/Artifacts/"
(
    cd "$work"
    ditto -c -k --norsrc --keepParent sdk "nxrt-swift$suffix-$version.zip"
    ditto -c -k --norsrc --keepParent sdk/apple/Artifacts/CNXRT.xcframework "CNXRT$suffix-$version.zip"
    for archive in *.zip; do
        printf '%s  %s\n' "$(swift package compute-checksum "$archive")" "$archive"
    done > SHA256SUMS
    python3 "$inventory" "apple$suffix" . "$version" --write
    shasum -a 256 nxrt-apple*.json >> SHA256SUMS
    shasum -a 256 -c SHA256SUMS
    mv ./*.zip ./*.json SHA256SUMS "$out/"
)
echo "Local SwiftPM distribution: $out"
