"""Compare private ANE feedback programs on one Apple Silicon machine."""

import csv
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path

from typed_stream import digest, quiet_host

TEST = "specialize::tests::handoff::alternate"
ROUTES = ("fresh", "shared", "bridge", "standby")
PHASES = ("submit", "wait", "finish", "save", "total")
LOCK = Path("/tmp/onnx-genai-hostlock-darwin.flock")


def run(binary, lock, route, width, path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("NXRT_")}
    env.update(
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        NXRT_HANDOFF_ROUTE=route,
        NXRT_HANDOFF_WIDTH=str(width),
    )
    gpu_before = quiet_host()
    load = os.getloadavg()[0]
    proc = subprocess.run(
        [
            "/usr/bin/time",
            "-l",
            binary,
            "--ignored",
            "--exact",
            TEST,
            "--test-threads=1",
            "--nocapture",
        ],
        check=False,
        env=env,
        pass_fds=(lock.fileno(),),
        text=True,
        capture_output=True,
    )
    after = os.getloadavg()[0]
    text = proc.stdout + proc.stderr
    path.write_text(text)
    state = width * 64 * 2 * 2
    copied = 0 if route in ("fresh", "shared") else state
    caches = {"fresh": 120, "shared": 2}.get(route, 0)
    markers = (
        f"test {TEST} ...",
        "test result: ok. 1 passed",
        f"verified route={route} bytes={state} steps=120 caches={caches} ",
        f"copies seed={copied} read={copied} input={state // 2} output={state // 2}",
    )
    if proc.returncode or any(text.count(m) != 1 for m in markers):
        raise RuntimeError(f"Missing verified {route} execution, inspect {path}")
    row = {
        "state_bytes": state,
        "route": route,
        "private_caches": caches,
        "state_copy_bytes": 2 * copied,
    }
    for key in (
        "pool_bytes",
        "grant_limit",
        "idle_bytes",
        "prepare_ns",
        "seed_ns",
        "first_ns",
    ):
        [row[key]] = re.findall(rf"\b{key}=(\d+)", text)
    for phase in PHASES:
        [values] = re.findall(
            rf"phase={phase} p50_ns=(\d+) p95_ns=(\d+) p99_ns=(\d+)", text
        )
        for q, value in zip((50, 95, 99), values, strict=True):
            row[f"{phase}_p{q}_ns"] = value
    [swaps] = re.findall(r"(\d+)\s+swaps\b", text)
    if int(swaps):
        raise RuntimeError(f"Paging during measurement, inspect {path}")
    [row["peak_rss_bytes"]] = re.findall(r"(\d+)\s+maximum resident set size", text)
    row.update(gpu_before_pct=gpu_before, load_before=load, load_after=after)
    return row


def sweep(binary, folder):
    folder.mkdir()
    sha = digest(binary)
    print(binary.name, sha, LOCK, flush=True)
    with LOCK.open("a") as lock, (folder / "handoff.csv").open("w") as output:
        fcntl.flock(lock, fcntl.LOCK_EX)
        writer = None
        for i in range(len(ROUTES)):
            for width in (16, 512) if i % 2 == 0 else (512, 16):
                for route in ROUTES[i:] + ROUTES[:i]:
                    if digest(binary) != sha:
                        raise RuntimeError(
                            f"Test binary changed during sweep: {binary}"
                        )
                    log = folder / f"{i + 1}-{width}-{route}.log"
                    row = {"round": i + 1, **run(binary, lock, route, width, log)}
                    if writer is None:
                        writer = csv.DictWriter(
                            output, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    output.flush()
            print("completed round", i + 1, flush=True)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 3:
        sys.exit(
            "Expected Apple Silicon, optimized test executable and a new output directory"
        )
    sweep(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]))
