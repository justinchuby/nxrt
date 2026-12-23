"""Run the Native CPU sibling matrix three times under one Darwin lock."""

import csv
import fcntl
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

CASE = "siblings::probe::sibling_schedule"
LOCK = "/tmp/onnx-genai-hostlock-darwin.flock"
FIELDS = "round,shared,overlap,workspace_bytes,first_ns,p50_ns,p95_ns,b_start_p50_ns"
MODES = [("false", "false"), ("true", "false"), ("true", "true"), ("false", "true")]


def run(binary):
    proc = subprocess.run(
        [binary, "--ignored", "--exact", CASE, "--nocapture"],
        env=dict(os.environ, NXRT_ORT_LIB="/nonexistent/nxrt-no-ort"),
        capture_output=True,
        text=True,
    )
    text = proc.stdout + proc.stderr
    if proc.returncode or f"test {CASE} ... ok" not in text or "test result: ok. 1 passed" not in text:
        raise RuntimeError(f"expected exactly one passing schedule probe\n{text}")
    lines = [line.removeprefix("scratch,") for line in text.splitlines() if line.startswith("scratch,")]
    if len(lines) != 17 or lines[0] != FIELDS:
        raise ValueError(f"incomplete schedule matrix\n{text}")
    rows = list(csv.reader(lines[1:]))
    for index, row in enumerate(rows):
        number, shared, overlap, size, first, p50, p95, delay = row
        rotation, slot = divmod(index, 4)
        if int(number) != rotation + 1 or (shared, overlap) != MODES[(rotation + slot) % 4]:
            raise ValueError(f"unexpected order at row {index}: {row}")
        expected = 96 if shared == "true" and overlap == "false" else 144
        if int(size) != expected * 1024 or not (0 < int(delay) <= int(p50) <= int(p95) and int(first) > 0):
            raise ValueError(f"unexpected charge or timing at row {index}: {row}")
    return rows


def load_sample():
    stats = subprocess.check_output(["vm_stat"], text=True)
    pageouts = int(re.search(r"^Pageouts:\s+(\d+)", stats, re.MULTILINE)[1])
    return os.getloadavg()[0], pageouts


if __name__ == "__main__":
    if sys.platform != "darwin" or len(sys.argv) != 2:
        sys.exit("Run on macOS with the release softmax_workspace test executable")
    binary = Path(sys.argv[1]).resolve(strict=True)
    with open(LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        print(f"lock={LOCK} sha256={digest}", file=sys.stderr)
        samples = [load_sample()]
        rows = []
        for sweep in range(1, 4):
            rows.extend([sweep, *row] for row in run(binary))
            samples.append(load_sample())
        if hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
            sys.exit("The executable changed during the comparison. Rebuild and rerun.")
        print(f"(load1, pageouts)={samples}", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sweep", *FIELDS.split(",")])
    writer.writerows(rows)
