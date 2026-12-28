"""Observe 32K Metal handoff, including a cancelled candidate and a late publish."""

import csv
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path

from fork_probe import LOCK
from typed_stream import digest, quiet_host

ROOT = "replica::dispatch::import::sessions::metal_"
CASES = {
    "private": "private_replicas",
    "shared": "one_replica",
    "retry": "narrow_retry_displaces_cancelled_wide_rows",
}
FLAGS = {
    "sample": {"NXRT_TEST_SAMPLE_METAL_BYTES": "1"},
    "wait": {"NXRT_DRIFT_METAL_TIMING": "1"},
    "transfer": {
        "NXRT_DRIFT_METAL_TIMING": "1",
        "NXRT_DRIFT_METAL_TRANSFER_TIMING": "1",
    },
    "plain": {},
}


def run(paths, folder, rep, case, mode):
    for path, expected in paths.items():
        if digest(path) != expected:
            raise RuntimeError(f"artifact changed during sweep: {path}")
    binary, plugin, backend = paths
    env = {k: v for k, v in os.environ.items() if not k.startswith("NXRT_")}
    env.update(
        NXRT_TEST_PLUGIN_PATH=str(plugin),
        NXRT_ML_DRIFT_BACKEND_LIBRARY=str(backend),
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        NXRT_DRIFT_COMPILE_PARTITION="1",
        RUST_MIN_STACK="16777216",
        **FLAGS[mode],
    )
    name = ROOT + CASES[case]
    cmd = [
        "/usr/bin/time",
        "-l",
        binary,
        "--exact",
        name,
        "--ignored",
        "--test-threads=1",
        "--nocapture",
    ]
    gpu = quiet_host()
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    log = folder / f"{mode}-{rep}-{case}.log"
    text = result.stdout + result.stderr
    log.write_text(text)

    def records(marker):
        return [
            dict(re.findall(r"(\w+)=([\d.]+)", line))
            for line in text.splitlines()
            if marker in line
        ]

    calls = records(" rows=")
    samples = records("metal-sample before=")
    graphs = records("drift-metal inputs=")
    released = records("released grant=")
    # An aborted call leaves the committed length unchanged. Select the
    # first single-row commit by position, even with a cancelled call.
    positions = [32768, 32769, 32777, 32778]
    if case == "retry":
        positions.insert(1, 32768)
    count = len(positions)
    footprint = re.search(r"(\d+)\s+peak memory footprint", text)
    if (
        result.returncode
        or f"test {name} ..." not in text
        or "test result: ok. 1 passed" not in text
        or not footprint
        or [int(row["rows"]) for row in calls] != positions
        or text.count("cancelled rows=") != (case == "retry")
        or len(released) != 1
        or len(samples) != (count if mode == "sample" else 0)
        or any(int(row["polls"]) == 0 for row in samples)
        or len(graphs) != (count if mode in ("wait", "transfer") else 0)
    ):
        raise RuntimeError(f"missing or inconsistent evidence, inspect {log}")
    single = positions.index(32769)
    return [
        mode,
        rep,
        case,
        gpu,
        released[0]["grant"],
        released[0]["metal"],
        calls[single]["kv"],
        calls[single]["indices"],
        calls[single]["ns"] if mode == "plain" else "",
        max((int(s["max"]) for s in samples), default=""),
        min((int(s["polls"]) for s in samples), default=""),
        graphs[single]["wait_ms"] if mode == "wait" else "",
        graphs[single]["host_input_bytes"] if mode == "transfer" else "",
        footprint[1],
    ]


def sweep(binary, folder):
    paths = {
        path: digest(path)
        for path in (
            binary,
            Path(os.environ["NXRT_TEST_PLUGIN_PATH"]).resolve(strict=True),
            Path(os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"]).resolve(strict=True),
        )
    }
    folder.mkdir()
    print("lock", LOCK, LOCK.stat().st_ino, "artifacts", paths, flush=True)
    with (folder / "sessions.csv").open("w", newline="") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            [
                "mode",
                "rep",
                "case",
                "gpu_before_pct",
                "grant",
                "metal_after_drop",
                "single_kv",
                "single_indices",
                "single_ns",
                "sampled_max",
                "min_polls",
                "single_wait_ms",
                "single_host_input",
                "process_peak_footprint",
            ]
        )
        for mode in FLAGS:
            for rep, order in enumerate((CASES, reversed(CASES)), 1):
                for case in order:
                    out.writerow(run(paths, folder, rep, case, mode))
                    file.flush()
            print(mode, "complete", flush=True)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 3:
        sys.exit("Run on macOS with TEST_BINARY NEW_OUTPUT_DIR")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sweep(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]))
