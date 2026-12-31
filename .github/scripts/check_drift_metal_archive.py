"""Exercise cold, extended and warm Metal archives in separate test processes."""

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def exercise(command, directory, *tests):
    env = dict(os.environ, NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR=directory,
               NXRT_DRIFT_METAL_TIMING="1")
    result = subprocess.run(
        [*command, "--ignored", "--exact", "--nocapture", "--test-threads=1", *tests],
        env=env, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    log = result.stdout
    records = re.findall(r"drift-metal-binary-cache .* loaded=(\d+) hits=(\d+) misses=(\d+)", log)
    if result.returncode or f"{len(tests)} passed; 0 failed" not in log or not records:
        raise RuntimeError(f"Metal archive test failed for {tests} (exit {result.returncode}). "
                           f"Check the Metal backend and private cache directory.\n{log[-4000:]}")
    # The final drop can fail after the Rust harness prints its success
    # summary. Require a single process writer and an observed ARC drain.
    opened = re.findall(r"drift-metal-archive-open snapshots=(\d+)", log)
    closed = re.findall(r"drift-metal-archive-closed hits=(\d+) misses=(\d+)", log)
    if len(opened) != 1 or closed != [records[-1][1:]]:
        raise RuntimeError(f"Unbalanced archive lifetime for {tests}: "
                           f"opened={opened} closed={closed} last={records[-1]}")
    print(tests, records[-1])
    return tuple(map(int, records[-1]))


def local_archive_name():
    bridge = ctypes.CDLL(os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"])
    query = bridge.nxrt_drift_metal_pipeline_cache_name_v1
    query.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
    query.restype = ctypes.c_size_t
    size = query(None, 0)
    if not 2 <= size <= 256:
        raise RuntimeError(f"Expected a bounded Metal cache name, got size {size}")
    out = ctypes.create_string_buffer(b"!" * size, size)
    if query(out, size - 1) != size or out.raw != b"!" * size:
        raise RuntimeError("A short cache name buffer must stay untouched")
    if query(out, size) != size or out.raw != out.value + b"\0":
        raise RuntimeError("Expected one NUL-terminated cache name")
    return out.value.decode("ascii")


def main(command):
    first = "drift::graph::math29::tests::metal_math29"
    second = "drift::graph::append::metal_append_padding_keeps_logical_cache_and_resets"
    # Shared /tmp ancestors intentionally fail the backend's private path checks.
    with TemporaryDirectory(dir=Path.home()) as directory:
        os.environ["NXRT_DRIFT_METAL_PIPELINE_CACHE_DIR"] = directory
        predicted = local_archive_name()
        if any(Path(directory).iterdir()):
            raise RuntimeError("Metal preflight populated the cache before compilation")
        cold = exercise(command, directory, first)
        files = list(Path(directory).glob("*.metallib"))
        if cold[0] or not cold[2] or [p.name for p in files] != [predicted]:
            raise RuntimeError(f"Expected one fresh Metal archive {predicted}, got {files} and {cold}")
        # Index metadata must travel in the same file. Test byte copies,
        # absent keys and unbounded counts without modifying the producer.
        payload = files[0].read_bytes()
        count = int.from_bytes(payload[-16:-8], "little")
        if not 0 < count <= 4096 or payload[-8:] != b"NXRTIDX2":
            raise RuntimeError("Expected a bounded self-contained Metal pipeline index")
        prefix = payload[:-(16 + count * 8)]
        for tag, data in [
            ("copied", payload),
            ("absent", prefix),
            ("unrelated", prefix + bytes(8 * count) + payload[-16:]),
            ("oversized", payload[:-16] + (4097).to_bytes(8, "little") + payload[-8:]),
        ]:
            with TemporaryDirectory(dir=Path.home()) as receiver:
                staged = Path(receiver, predicted)
                staged.write_bytes(data)
                staged.chmod(0o600)
                loaded, hits, misses = exercise(command, receiver, first)
                if tag == "copied":
                    if not loaded or not hits or misses:
                        raise RuntimeError("Copied archive lost pipeline reuse")
                elif hits or not misses or loaded != int(tag == "unrelated"):
                    raise RuntimeError(f"Unexpected archive admission for {tag}: {loaded, hits, misses}")
        original = hashlib.sha256(payload).digest()
        extended = exercise(command, directory, second)
        if not extended[0] or not extended[2] or hashlib.sha256(files[0].read_bytes()).digest() != original:
            raise RuntimeError(f"Metal must extend the cache without rewriting the loaded file: {extended}")
        warm = exercise(command, directory, first, second)
        if not warm[0] or not warm[1] or warm[2]:
            raise RuntimeError(f"Expected hits from both Metal snapshots with no misses, got {warm}")

        # Make the last mirror the only source of the second graph's extra
        # pipelines. Fill every other slot with the first graph's archive.
        slots = [files[0]] + [Path(directory) / f"{predicted}.{i}.metallib" for i in range(1, 36)]
        slots[1].rename(slots[-1])
        for slot in slots[1:-1]:
            shutil.copyfile(files[0], slot)
            slot.chmod(0o600)
        full = exercise(command, directory, first, second)
        if full != warm:
            raise RuntimeError(f"Full cache did not reuse the last mirror: {full} vs {warm}")

        # Repeat warm process teardown with the full archive set. Include
        # the cache-update shader family seen in the original SIGBUS.
        scatter = "drift::graph::fixed::tensor_pair::tests::metal_reloaded_tensor_pair_checks_both_caches"
        with TemporaryDirectory(dir=Path.home()) as reuse:
            cold_scatter = exercise(command, reuse, scatter)
            if cold_scatter[0] or not cold_scatter[2]:
                raise RuntimeError(f"Expected cold scatter compilation, got {cold_scatter}")
            for _ in range(3):
                hot = exercise(command, reuse, scatter)
                if not hot[0] or not hot[1] or hot[2]:
                    raise RuntimeError(f"Expected warm scatter cache hits, got {hot}")
        if exercise(command, directory, first, second) != warm:
            raise RuntimeError("Full archive reuse changed across fresh processes")

        # A new compilation must rotate a regular secondary slot even when
        # a mirror is older. Never replace the package or any mirror.
        os.utime(slots[-1], (1, 1))
        before = [slot.stat().st_ino for slot in slots]
        third = exercise(command, directory, "drift::graph::math29::tests::metal_math29_half")
        changed = [i for i, slot in enumerate(slots) if slot.stat().st_ino != before[i]]
        if not third[2] or len(changed) != 1 or not 1 <= changed[0] < 32:
            raise RuntimeError(f"Unexpected rotation under cache pressure: {changed}, {third}")


if __name__ == "__main__":
    main(sys.argv[1:])
