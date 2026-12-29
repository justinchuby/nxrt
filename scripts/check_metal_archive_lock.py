#!/usr/bin/env python3
"""Check that a second process can lock the Drift cache during Metal serialization.

Pass a command that compiles fresh pipelines, such as a native Metal test
binary. The child uses a new private cache. Exit 2 means no usable samples.
"""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
import time


def staging(directory: Path) -> bool:
    return any(p.name != ".archive.lock" for p in directory.glob(".archive.*"))


def probe(directory: Path, command: list[str]) -> int:
    env = dict(os.environ, NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=str(directory))
    available = samples = 0
    with (directory / ".archive.lock").open("xb") as lock:
        os.fchmod(lock.fileno(), 0o600)
        with subprocess.Popen(command, env=env) as child:
            while child.poll() is None:
                time.sleep(0.001)
                if not staging(directory):
                    continue
                samples += 1
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    # Exclude a rename between discovery and lock acquisition.
                    if staging(directory):
                        available += 1
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            if child.returncode:
                return child.returncode
    print(f"Metal archive staging samples={samples} lock_available={available}")
    if staging(directory) or not any(directory.glob("v1-*.metallib")):
        print("Expected a published archive and no pending temporary files")
        return 1
    if not samples:
        return 2
    return int(not available)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path.home(), prefix=".nxrt-cache-test-") as directory:
        return probe(Path(directory).resolve(), args.command)


if __name__ == "__main__":
    raise SystemExit(main())
