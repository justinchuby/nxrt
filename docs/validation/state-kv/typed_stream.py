"""Run matched ordinary and typed stream controls on Apple Silicon."""

import csv
import fcntl
import hashlib
import itertools
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PREFIX = "causal_conv::state::tests::probe::"
METAL = ("metal_tensors", "metal_split", "metal_typed")
SPLIT = {"metal_split": "metal_tensors", "metal_split_typed": "metal_typed"}
METRICS = (
    "setup_ns",
    "first_ns",
    "warm_p50_ns",
    "warm_p95_ns",
    "publication_relocated_bytes",
)
COUNTERS = (
    "host_input_bytes",
    "repacked_bytes",
    "direct_pack_bytes",
    "in_copies",
    "out_copies",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quiet_host():
    # Sample the accelerator, not a process name or the load average.
    deadline = time.monotonic() + 120
    while True:
        report = subprocess.check_output(
            ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"]
        )
        usage = max(map(int, re.findall(rb'"Device Utilization %"=(\d+)', report)))
        processes = subprocess.check_output(["ps", "-Ao", "comm="], text=True)
        compiling = any(
            Path(p.strip()).name in {"rustc", "clang", "clang++", "ld"}
            for p in processes.splitlines()
        )
        if usage <= 10 and not compiling:
            return usage
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"GPU usage {usage}%, compiling={compiling}, wait for an idle host"
            )
        time.sleep(0.5)


def run(artifacts, case, log, trace=False):
    binary, plugin, backend = artifacts
    for path, expected in artifacts.items():
        if digest(path) != expected:
            raise RuntimeError(f"Build changed during sweep: {path}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("NXRT_")}
    env.update(
        NXRT_ORT_LIB="/nonexistent/nxrt-no-ort",
        NXRT_TEST_PLUGIN_PATH=str(plugin),
        NXRT_ML_DRIFT_BACKEND_LIBRARY=str(backend),
        NXRT_DRIFT_COMPILE_PARTITION="0" if case in SPLIT else "1",
    )
    if trace:
        env.update(NXRT_DRIFT_METAL_TIMING="1", NXRT_DRIFT_METAL_TRANSFER_TIMING="1")
    name = PREFIX + SPLIT.get(case, case)
    cmd = [
        "/usr/bin/time",
        "-l",
        binary,
        "--exact",
        name,
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]
    idle = quiet_host()
    proc = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
    text = proc.stdout + proc.stderr
    log.write_text(text)
    gpu = str(case.startswith("metal")).lower()
    typed = str(case.endswith("typed")).lower()
    identity = f"stream gpu={gpu} typed={typed} checked=74 "
    if (
        proc.returncode
        or f"test {name} ..." not in text
        or "test result: ok. 1 passed" not in text
        or text.count(identity) != 1
        or ("drift-metal inputs=" in text) != trace
    ):
        raise RuntimeError(
            f"{case} failed identity, trace or parity checks, inspect {log}"
        )
    return idle, text


def counters(case, text):
    records = [
        dict(field.split("=", 1) for field in line.split() if "=" in field)
        for line in text.splitlines()
        if line.startswith("drift-metal inputs=")
    ]
    per_call = 2 if case in SPLIT else 1
    if len(records) != 74 * per_call:
        raise ValueError(
            f"{case} expected {74 * per_call} Metal records, got {len(records)}"
        )
    for start in range(0, len(records), per_call):
        batch = records[start : start + per_call]
        yield [
            case,
            start // per_call,
            per_call,
            *(
                sum(int(record[key].split("/")[0]) for record in batch)
                for key in COUNTERS
            ),
        ]


def sweep(binary, folder):
    folder.mkdir()
    artifacts = {
        path: digest(path)
        for path in (
            binary,
            Path(os.environ["NXRT_TEST_PLUGIN_PATH"]).resolve(strict=True),
            Path(os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"]).resolve(strict=True),
        )
    }
    for path, sha in artifacts.items():
        print(path.name, sha, flush=True)
    with (folder / "copies.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case", "step", "runs", *COUNTERS])
        for case in (*METAL, "metal_split_typed"):
            _, text = run(artifacts, case, folder / f"{case}.trace", trace=True)
            writer.writerows(counters(case, text))
    with (folder / "typed_stream.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["round", "case", *METRICS, "peak_rss_bytes", "gpu_before_pct"])
        for i, order in enumerate(itertools.permutations(METAL), 1):
            cpu = ("cpu_tensors", "cpu_typed")
            # Keep the two typed paths adjacent and alternate which goes first.
            cases = list(order)
            cases.insert(cases.index("metal_typed") + i % 2, "metal_split_typed")
            for case in (*(cpu if i % 2 else reversed(cpu)), *cases):
                log = folder / f"{i}-{case}.log"
                idle, text = run(artifacts, case, log)
                metrics = [
                    int(re.search(rf"\b{key}=(\d+)", text)[1]) for key in METRICS
                ]
                peak = int(re.search(r"(\d+)\s+maximum resident set size", text)[1])
                writer.writerow([i, case, *metrics, peak, idle])
                out.flush()
            print("completed round", i, flush=True)


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 3:
        sys.exit(
            "Run on Apple Silicon with the release test executable and a new output directory"
        )
    with open("/tmp/onnx-genai-hostlock-darwin.flock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sweep(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]))
