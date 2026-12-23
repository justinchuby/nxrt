"""Exercise cold, extended and warm Metal archives in separate test processes."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def exercise(command, directory, *tests):
    env = dict(os.environ, NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=directory,
               NXRT_DRIFT_METAL_TIMING="1")
    result = subprocess.run(
        [*command, "--ignored", "--exact", "--nocapture", "--test-threads=1", *tests],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    log = result.stdout
    records = re.findall(r"drift-metal-binary-cache .* loaded=(\d+) hits=(\d+) misses=(\d+)", log)
    if result.returncode or f"{len(tests)} passed; 0 failed" not in log or not records:
        raise RuntimeError(f"Metal archive test failed for {tests} (exit {result.returncode}). "
                           f"Check the Metal backend and private cache directory.\n{log[-4000:]}")
    print(tests, records[-1])
    return tuple(map(int, records[-1]))


def main(command):
    first = "drift::graph::math29::tests::metal_math29"
    second = "drift::graph::append::metal_append_padding_keeps_logical_cache_and_resets"
    # Shared /tmp ancestors intentionally fail the backend's private path checks.
    with TemporaryDirectory(dir=Path.home()) as directory:
        cold = exercise(command, directory, first)
        files = list(Path(directory).glob("*.metallib"))
        if cold[0] or not cold[2] or len(files) != 1:
            raise RuntimeError(f"Expected one fresh Metal archive, got {files} and {cold}")
        original = hashlib.sha256(files[0].read_bytes()).digest()
        extended = exercise(command, directory, second)
        if not extended[0] or not extended[2] or hashlib.sha256(files[0].read_bytes()).digest() != original:
            raise RuntimeError(f"Metal must extend the cache without rewriting the loaded file: {extended}")
        warm = exercise(command, directory, first, second)
        if not warm[0] or not warm[1] or warm[2]:
            raise RuntimeError(f"Expected hits from both Metal snapshots with no misses, got {warm}")


if __name__ == "__main__":
    main(sys.argv[1:])
