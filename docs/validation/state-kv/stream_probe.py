"""Compare fresh processes on macOS with the same release unit-test binary."""

from collections import Counter
import csv
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys

PREFIX = "state::tests::conformance::stream::"


def run(binary, case, *, trace=False):
    env = dict(os.environ, NXRT_ORT_LIB="/nonexistent/nxrt-no-ort")
    env.pop("NXRT_DRIFT_COMPILE_PARTITION", None)
    for key in ("NXRT_DRIFT_METAL_TIMING", "NXRT_DRIFT_METAL_TRANSFER_TIMING"):
        env.pop(key, None)
        if trace:
            env[key] = "1"
    cmd = [
        "/usr/bin/time", "-l", binary, "--ignored", "--exact", PREFIX + case,
        "--nocapture",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    if proc.returncode or "test result: ok. 1 passed" not in text:
        raise RuntimeError(f"{case} failed or did not run\n{text}")
    return text


def extract(text, pattern):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Missing counter {pattern} in {text[-1000:]}")
    return int(match[1])


def summarize(case, text, prefix, keys):
    rows = Counter()
    for line in text.splitlines():
        if line.startswith(prefix):
            fields = dict(field.split("=", 1) for field in line.split() if "=" in field)
            rows[tuple(fields[key] for key in keys)] += 1
    if not rows:
        raise RuntimeError(f"{case} has no {prefix} transfer evidence")
    for values, count in rows.items():
        print(case, count, dict(zip(keys, values)), file=sys.stderr)


def compare(binary):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    metrics = ["setup_ns", "first_ns", "warm_p50_ns", "warm_p95_ns"]
    writer.writerow(
        ["round", "case", *metrics, "peak_rss_bytes", "publication_relocated_bytes"]
    )
    modes = ("tensors", "feedback")
    for i in range(1, 7):
        for ep in ("cpu", "metal"):
            for mode in (modes if i % 2 else reversed(modes)):
                case = ep + "_" + mode
                text = run(binary, case)
                values = [extract(text, key + r"=(\d+)") for key in metrics]
                peak = extract(text, r"(\d+)\s+maximum resident set size")
                moved = ""
                if mode == "feedback":
                    moved = extract(text, r"publication_relocated_bytes=(\d+)")
                writer.writerow([i, case, *values, peak, moved])
    for case in ("metal_stream_handoff", "metal_tensors", "metal_feedback"):
        text = run(binary, case, trace=True)
        summarize(case, text, "drift-metal inputs=", [
            "host_input_bytes", "repacked_bytes", "in_copies", "out_copies",
            "shared_inputs", "graph_nodes",
        ])
        summarize(case, text, "drift-graph-run ", [
            "host_download_bytes", "reused_convolution_bytes", "staging_allocations",
        ])


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 2:
        sys.exit("Run on macOS with the release nxrt-mobius test executable as the argument")
    with open("/tmp/onnx-genai-hostlock-darwin.flock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compare(Path(sys.argv[1]).resolve(strict=True))
