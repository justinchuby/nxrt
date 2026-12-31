#!/usr/bin/env python3
"""Keep private Apple research providers out of the mobile distribution."""

import argparse
import mmap
import subprocess
from pathlib import Path

PRIVATE_CRATES = {"nxrt-ane-bindings", "nxrt-ep-ane"}
# Look at all archive members, including code the smoke consumer dead-strips.
# A Rust provider may reference a private class without linking the framework.
PRIVATE_MARKERS = (
    "PrivateFrameworks/",
    "AppleNeuralEngine.framework",
    "_ANEClient",
    "_ANEDeviceInfo",
    "_ANEIOSurfaceObject",
    "_ANEInMemoryModel",
    "_ANEModel",
    "_ANERequest",
    "_ANEShared",
    "nxrt_ane_bindings",
    "nxrt_ep_ane",
)


def check_dependencies(target, features):
    # The research binding can construct names dynamically. A byte scan alone
    # cannot enforce the dependency boundary. Ignore test and host build tools.
    lines = subprocess.check_output(
        [
            "cargo",
            "tree",
            "--locked",
            "--target",
            target,
            "-p",
            "nxrt-mobile-capi",
            "--features",
            features,
            "--edges",
            "normal",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ],
        text=True,
    )
    packages = {line.split()[0] for line in lines.splitlines() if line.strip()}
    if "nxrt-mobile-capi" not in packages or "nxrt-ep-cpu" not in packages:
        raise SystemExit(f"{target}: missing mobile CPU dependency inventory")
    private = sorted(packages & PRIVATE_CRATES)
    if private:
        raise SystemExit(
            f"{target}: remove private Apple dependencies {private} from {features}"
        )
    providers = sorted(name for name in packages if name.startswith("nxrt-ep-"))
    print(f"{target} {features} EP crates: {', '.join(providers)}")


def check_binary(path):
    # Include Objective-C class references, C strings and UTF-16 string literals.
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        for marker in PRIVATE_MARKERS:
            if any(
                data.find(marker.encode(encoding)) >= 0
                for encoding in ("ascii", "utf-16le")
            ):
                raise SystemExit(
                    f"{path}: private Apple API marker {marker!r} in mobile binary"
                )
    print(f"{path}: no known private Apple provider markers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--features", choices=("sdk", "workflow", "genai"))
    args = parser.parse_args()
    if bool(args.target) != bool(args.features):
        parser.error("pass --target and --features together for a static archive")
    if args.target:
        check_dependencies(args.target, args.features)
    check_binary(args.binary)
