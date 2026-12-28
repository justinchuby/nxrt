"""Measure Native plugin calls and uninstrumented two-step MLX recovery."""

import csv
import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path

from typed_stream import digest, quiet_host

TEST = "state::feedback::resident::tests::growth::recovery_probe::two_steps"
ROUTES = ("local", "bridge", "checkpoint", "standby")
WIDTHS = (8192, 1048576)
FLOOR = "NXRT_HOST_ALLOC_CACHE_FLOOR_BYTES"
PHASES = ("first", "save", "resume", "total")


def run(artifacts, route, width, log, observe):
    binary, plugin = artifacts
    for path, expected in artifacts.items():
        if digest(path) != expected:
            raise RuntimeError(f"Build changed during sweep: {path}")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NXRT_", "ONNXRUNTIME_EP_MLX_"))
    }
    env.update(
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        NXRT_MLX_PLUGIN_PATH=str(plugin),
        ONNXRUNTIME_EP_MLX_DEVICE_TENSORS="1",
        NXRT_RECOVERY_ROUTE=route,
        NXRT_RECOVERY_WIDTH=str(width),
        RUST_MIN_STACK="16777216",
    )
    # Allow an explicit fixed-floor control against normal first use.
    if FLOOR in os.environ:
        env[FLOOR] = str(int(os.environ[FLOOR]))
    if observe:
        env["NXRT_RECOVERY_OBSERVE"] = "1"
    idle = quiet_host()
    result = subprocess.run(
        [
            "/usr/bin/time",
            "-l",
            binary,
            "--exact",
            TEST,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    text = result.stdout + result.stderr
    log.write_text(text)
    size = 8 * width + 4
    marker = (
        f"verified route={route.title()} bytes={size} measured={0 if observe else 64}"
    )
    if (
        result.returncode
        or f"test {TEST} ..." not in text
        or "test result: ok. 1 passed" not in text
        or text.count("2 node(s) on mlx (mlx:0)") != 2
        or text.count(marker) != 1
        or text.count("io first=") != (2 if observe else 0)
    ):
        raise RuntimeError(f"Expected one verified {route} run, inspect {log}")
    if observe:
        # Verify the route independently of the runtime's cost model.
        save = route in ("checkpoint", "standby")
        shared = route in ("local", "standby")
        expected = (
            f"io first={size} save_read={size * save} save_write={size * (route == 'standby')} "
            f"resume_read={size * (route == 'bridge')} resume_write={size * (not shared)} "
            f"shared={size * shared} flushes=2 "
        )
        if text.count(expected) != 2:
            raise RuntimeError(f"Unexpected transfer or flush, inspect {log}")
        return
    durations = []
    for phase in PHASES:
        [(p50, p95)] = re.findall(rf"phase={phase} p50_ns=(\d+) p95_ns=(\d+)", text)
        durations.extend([p50, p95])
    peak = re.search(r"(\d+)\s+maximum resident set size", text)[1]
    cached = re.search(r"idle_host_bytes=(\d+)", text)[1]
    return [*durations, peak, cached, idle]


def sweep(binary, plugin, folder):
    if FLOOR in os.environ and not 0 <= int(os.environ[FLOOR]) < 2**64:
        raise ValueError(f"Expected an unsigned byte count in {FLOOR}")
    print(FLOOR, os.environ.get(FLOOR, "auto"), flush=True)
    folder.mkdir()
    artifacts = {p: digest(p) for p in (binary, plugin)}
    for path, sha in artifacts.items():
        print(path.name, sha, flush=True)
    for width in WIDTHS:
        for route in ROUTES:
            run(artifacts, route, width, folder / f"{width}-{route}.io", True)
    with (folder / "resident_recovery.csv").open("w") as out:
        rows = csv.writer(out, lineterminator="\n")
        metrics = [f"{p}_{q}_ns" for p in PHASES for q in ("p50", "p95")]
        rows.writerow(
            [
                "round",
                "bytes",
                "route",
                *metrics,
                "peak_rss_bytes",
                "idle_host_bytes",
                "gpu_before_pct",
            ]
        )
        # Each route occupies every position once for each width.
        for i in range(len(ROUTES)):
            for width in WIDTHS if i % 2 == 0 else reversed(WIDTHS):
                for route in ROUTES[i:] + ROUTES[:i]:
                    log = folder / f"{i + 1}-{width}-{route}.log"
                    metrics = run(artifacts, route, width, log, False)
                    rows.writerow([i + 1, width * 8 + 4, route, *metrics])
                    out.flush()
            print("completed round", i + 1, flush=True)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 4:
        sys.exit(
            "Expected Apple Silicon, optimized test executable, MLX plugin and new directory"
        )
    with open("/tmp/onnx-genai-hostlock-darwin.flock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sweep(
            Path(sys.argv[1]).resolve(strict=True),
            Path(sys.argv[2]).resolve(strict=True),
            Path(sys.argv[3]),
        )
