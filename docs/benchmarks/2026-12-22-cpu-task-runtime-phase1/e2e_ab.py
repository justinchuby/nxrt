#!/usr/bin/env python3
"""Interleaved end-to-end A/B/null over `profile_native --steady`.

Each arm is a `profile_native` binary run with `NXRT_CPU_DECODE_THREADS=t`.
Records first-token time (`profile_native` reports it as `prefill`), decode
ms/token and the generated token ids; fails if the arms generate different
tokens.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

LINE = re.compile(r"steady_median: backend=native prefill=([\d.]+) ms decode=([\d.]+) ms/token")
IDS = re.compile(r"generated_token_ids: (\[.*\])")

ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--threads", nargs="+", type=int, default=[8])
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--tokens", type=int, default=128)
ap.add_argument("--prompt-tokens", type=int, default=512)
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--csv", type=Path, required=True)
args = ap.parse_args()

arms = dict(spec.split("=", 1) for spec in args.arms)
baseline = next(iter(arms))
arms["null"] = arms[baseline]
rows = []
for threads in args.threads:
    for trial in range(args.trials):
        order = list(arms.items())
        if trial % 2:
            order.reverse()
        for name, exe in order:
            env = dict(os.environ, NXRT_CPU_DECODE_THREADS=str(threads))
            cmd = [exe, "--model", args.model, "--steady", "--tokens", str(args.tokens),
                   "--runs", str(args.runs), "--warmups", "1",
                   "--prompt-file", args.prompt_file,
                   "--prompt-tokens", str(args.prompt_tokens)]
            out = subprocess.run(cmd, capture_output=True, text=True, env=env)
            m, ids = LINE.search(out.stdout), IDS.search(out.stdout)
            if out.returncode or not m or not ids:
                sys.stderr.write(out.stdout[-2000:] + out.stderr[-2000:])
                raise SystemExit(
                    f"{name} t={threads}: profile_native exited {out.returncode} without a "
                    f"steady_median/generated_token_ids line (output tail above); command: {cmd}"
                )
            row = dict(arm=name, threads=threads, trial=trial, prefill=float(m[1]),
                       decode=float(m[2]), ids=ids[1])
            rows.append(row)
            print(f"t={threads:<3d} trial={trial} {name:5s} prefill={row['prefill']:9.3f} "
                  f"decode={row['decode']:7.3f}", flush=True)

args.csv.parent.mkdir(parents=True, exist_ok=True)
with args.csv.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\n=== medians; deltas vs", baseline, "(negative = faster) ===")
bad = 0
for threads in args.threads:
    cell = {n: [r for r in rows if r["threads"] == threads and r["arm"] == n] for n in arms}
    if len({r["ids"] for rs in cell.values() for r in rs}) > 1:
        bad += 1
    for metric in ("prefill", "decode"):
        base = median(r[metric] for r in cell[baseline])
        null = abs(median(r[metric] for r in cell["null"]) / base - 1) * 100
        parts = [f"t={threads:<3d} {metric:7s} {baseline}={base:9.3f} null=±{null:.2f}%"]
        for name, rs in cell.items():
            if name in (baseline, "null"):
                continue
            p = median(r[metric] for r in rs)
            d = (p / base - 1) * 100
            lo, hi = min(r[metric] for r in rs), max(r[metric] for r in rs)
            verdict = "WITHIN NOISE" if abs(d) <= null else "> noise"
            parts.append(f"{name}={p:9.3f} [{lo:.3f}-{hi:.3f}] {d:+6.2f}% {verdict}")
        print("  ".join(parts))
if bad:
    raise SystemExit(f"token ids differ across arms in {bad} thread cells; the arms are not comparable")
print("token ids identical across arms")
