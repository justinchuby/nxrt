"""Compare one-row tensor and paged forks on Native CPU and Drift Metal."""

import csv
import fcntl
import itertools
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from typed_stream import digest, quiet_host

LOCK = Path("/tmp/onnx-genai-hostlock-darwin.flock")
ROOT = "replica::dispatch::probe::"
CPU = ("cpu_dense", "cpu_paged")
GPU = ("metal_dense", "metal_paged", "metal_split")
COUNT = 137
COSTS = [
    "setup_ns",
    "seed_ns",
    "first_ns",
    "warm_p50_ns",
    "warm_p95_ns",
    "nodes",
    "captures",
    "present_bytes",
    "store_peak",
    "cow_pages",
    "cow_bytes",
    "snapshot_bytes",
    "replica_bytes",
    "first_kv",
    "warm_kv",
    "first_index",
    "warm_index",
    "first_clear",
    "warm_clear",
]


def parse_receipts(text):
    records = [
        dict(x.split("=", 1) for x in line.split() if "=" in x)
        for line in text.splitlines()
        if "drift-metal inputs=" in line
    ]
    groups, extra = divmod(len(records), COUNT)
    if not groups or extra:
        raise ValueError(f"unexpected number of Metal graphs: {len(records)}")
    totals = []
    for i in range(0, len(records), groups):
        batch = records[i : i + groups]
        totals.append(
            (
                groups,
                *(
                    sum(int(r[k]) for r in batch)
                    for k in ("submissions", "host_input_bytes", "repacked_bytes")
                ),
                sum(float(r["wait_ms"]) for r in batch),
            )
        )
    # Timing here includes tracing. Never substitute it for the untraced run.
    warm = totals[-128:]
    if len({row[:4] for row in warm}) != 1:
        raise ValueError("varying warm Metal graph or transfer counts")
    return (*warm[0][:4], round(statistics.median(row[4] for row in warm), 6))


def run(artifacts, folder, rep, case, n):
    binary, plugin, backend = artifacts
    for path, expected in artifacts.items():
        if digest(path) != expected:
            raise RuntimeError(f"artifact changed during sweep: {path}")
    trace = rep == 0
    selector = "metal_paged" if case in ("metal_split", "metal_serial") else case
    name = ROOT + selector + f"_{n}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("NXRT_")}
    env.update(
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        NXRT_TEST_PLUGIN_PATH=str(plugin),
        NXRT_ML_DRIFT_BACKEND_LIBRARY=str(backend),
        NXRT_DRIFT_COMPILE_PARTITION="0" if case == "metal_split" else "1",
    )
    if trace:
        env.update(NXRT_DRIFT_METAL_TIMING="1", NXRT_DRIFT_METAL_TRANSFER_TIMING="1")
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
    gpu_before = quiet_host()
    proc = subprocess.run(cmd, text=True, env=env, capture_output=True, check=False)
    text = proc.stdout + proc.stderr
    log = folder / f"{rep}-{case}-{n}.log"
    log.write_text(text)
    pages = case not in ("cpu_dense", "metal_dense")
    identity = (
        f"kvfork prefix={n} gpu={str(selector in GPU).lower()} "
        f"pages={str(pages).lower()} checked={COUNT} "
    )
    if (
        proc.returncode
        or f"test {name} ..." not in text
        or "test result: ok. 1 passed" not in text
        or text.count(identity) != 1
        or ("drift-metal inputs=" in text) != trace
    ):
        raise RuntimeError(
            f"{case} failed parity, placement or selector, inspect {log}"
        )
    if trace:
        result = parse_receipts(text)
        expected = {
            "metal_dense": 1,
            "metal_paged": 1,
            "metal_split": 5,
            "metal_serial": 2,
        }
        if result[0] != expected[case]:
            raise RuntimeError(f"{case} changed graph count, inspect {log}")
        return result
    stats = dict(re.findall(r"(\w+)=(\d+)", text.split(identity)[1].splitlines()[0]))
    rss = int(re.search(r"(\d+)\s+maximum resident set size", text)[1])
    return [*(int(stats[k]) for k in COSTS), rss, gpu_before]


def sweep(binary, folder, serial=None):
    folder.mkdir()
    artifacts = {
        path: digest(path)
        for path in (
            binary,
            Path(os.environ["NXRT_TEST_PLUGIN_PATH"]).resolve(strict=True),
            Path(os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"]).resolve(strict=True),
        )
    }
    variants = dict.fromkeys(CPU + GPU, artifacts)
    if serial is not None:
        _, plugin, backend = artifacts
        variants["metal_serial"] = {
            serial: digest(serial),
            plugin: artifacts[plugin],
            backend: artifacts[backend],
        }
        print("serial", serial, variants["metal_serial"][serial], flush=True)
    print("lock", LOCK, LOCK.stat().st_ino, "load", os.getloadavg(), flush=True)
    for path, sha in artifacts.items():
        print(path.name, sha, flush=True)
    with (folder / "fork_transfers.csv").open("w") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            [
                "case",
                "prefix",
                "graphs",
                "submissions",
                "host_input_bytes",
                "repacked_bytes",
                "traced_wait_median_ms",
            ]
        )
        traces = [case for case in variants if case not in CPU]
        for case, n in itertools.product(traces, (16, 19)):
            out.writerow([case, n, *run(variants[case], folder, 0, case, n)])
            file.flush()
    with (folder / "fork.csv").open("w") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(
            ["rep", "case", "prefix", *COSTS, "peak_rss_bytes", "gpu_before_pct"]
        )
        for rep, order in enumerate(itertools.permutations(GPU), 1):
            # Keep matching paged calls adjacent and alternate the pair order.
            if serial is not None:
                order = list(order)
                order.insert(order.index("metal_paged") + rep % 2, "metal_serial")
            for n in (16, 19) if rep % 2 else (19, 16):
                for case in (*(CPU if rep % 2 else reversed(CPU)), *order):
                    out.writerow(
                        [rep, case, n, *run(variants[case], folder, rep, case, n)]
                    )
                    file.flush()
            print("round", rep, "load", os.getloadavg(), flush=True)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) not in (3, 4):
        sys.exit("Run on macOS with TEST_BINARY NEW_OUTPUT_DIR [SERIAL_BASELINE]")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        baseline = (
            Path(sys.argv[3]).resolve(strict=True) if len(sys.argv) == 4 else None
        )
        sweep(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]), baseline)
