#!/usr/bin/env python3
"""Check the single mobile archive against the headers of its SDK configuration."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess

from generate_capi import declarations


def check(archive, headers, features, nm):
    expected = set()
    for name in ["nxrt.h", "nxrt_hub.h", "nxrt_text.h"]:
        expected.update(declarations((headers / name).read_text()))
    generation = headers / "onnx_genai.h"
    genai = features == "genai"
    workflow = features in ("workflow", "genai")
    if genai != generation.exists() or workflow != (headers / "nxrt_workflow.h").exists():
        raise SystemExit(f"{archive}: workflow or generation header disagrees with selected SDK features")
    if workflow:
        expected.update(declarations((headers / "nxrt_workflow.h").read_text()))
    if genai:
        expected.update(declarations(generation.read_text(), "oge_"))
    # Inspect native symbols only. Apple nm can be older than rustc's embedded LLVM.
    # In an archive, -j also prints object member labels terminated by a colon.
    names = subprocess.check_output([nm, "--no-llvm-bc", "-gUj", str(archive)], text=True)
    actual = Counter(
        name.removeprefix("_")
        for name in names.splitlines()
        if not name.endswith(":") and name.removeprefix("_").startswith(("nxrt_", "oge_"))
    )
    duplicates = sorted(name for name, count in actual.items() if count > 1)
    if duplicates or expected != set(actual):
        raise SystemExit(
            f"{archive}: missing {sorted(expected - actual.keys())}, "
            f"unexpected {sorted(actual.keys() - expected)}, duplicates {duplicates}. "
            "Rebuild the mobile archive from the same revision and feature set as the headers."
        )
    print(f"{archive}: {archive.stat().st_size} bytes, {len(actual)} unique C exports, features={features}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("headers", type=Path)
    parser.add_argument("--features", choices=("sdk", "workflow", "genai"), required=True)
    parser.add_argument("--nm", default="nm")
    args = parser.parse_args()
    check(args.archive, args.headers, args.features, args.nm)
