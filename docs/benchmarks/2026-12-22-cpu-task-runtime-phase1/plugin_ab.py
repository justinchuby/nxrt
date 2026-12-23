#!/usr/bin/env python3
"""Interleaved A/B driver for the nxrt CPU plugin EP inside ONNX Runtime.

Each arm is a plugin DLL. Every timing runs in a fresh child process (plugin
statics and ORT's pool are process-wide), arm order alternates per trial, and
`--null-control` adds the first arm's DLL under a second name so the run
measures its own noise floor. `session.disable_cpu_ep_fallback=1` makes a node
the plugin declines fail the session rather than silently timing ORT's CPU EP.
Every timed run's outputs are hashed (outside the timed interval): a child
fails if its runs disagree, and the driver fails if the arms disagree.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median


def child(args: argparse.Namespace) -> None:
    import numpy as np
    import onnxruntime as ort

    ort.register_execution_provider_library("nxrt_ab", args.dll)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == "cpu_ep"]
    if not devices:
        raise SystemExit(f"plugin {args.dll} exposed no 'cpu_ep' device")
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    for entry in args.config or []:
        key, _, value = entry.partition("=")
        so.add_session_config_entry(key, value)
    so.add_provider_for_devices(devices, {})
    sess = ort.InferenceSession(args.model, so)

    rng = np.random.default_rng(1234)
    feeds = {}
    for meta in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
        kind = meta.type
        if "float16" in kind:
            feeds[meta.name] = rng.standard_normal(shape).astype(np.float16)
        elif "float" in kind:
            feeds[meta.name] = rng.standard_normal(shape).astype(np.float32)
        elif "int64" in kind:
            feeds[meta.name] = rng.integers(0, 4, size=shape, dtype=np.int64)
        elif "int32" in kind:
            feeds[meta.name] = rng.integers(0, 4, size=shape, dtype=np.int32)
        elif "uint8" in kind:
            feeds[meta.name] = rng.integers(0, 255, size=shape, dtype=np.uint8)
        elif "int8" in kind:
            feeds[meta.name] = rng.integers(-127, 127, size=shape, dtype=np.int8)
        else:
            raise SystemExit(f"unsupported input type {kind} for {meta.name}")

    def output_digest(outputs: list) -> str:
        digest = hashlib.sha256()
        for value in outputs:
            digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()[:16]

    for _ in range(args.warmups):
        sess.run(None, feeds)
    times = []
    digests = set()
    for _ in range(args.runs):
        start = time.perf_counter()
        outputs = sess.run(None, feeds)
        times.append((time.perf_counter() - start) * 1e3)
        digests.add(output_digest(outputs))
    if len(digests) != 1:
        raise SystemExit(
            f"{args.model}: {len(digests)} distinct outputs across {args.runs} runs of one "
            f"session (threads={args.threads}); the plugin is nondeterministic for this model"
        )
    times.sort()
    print(
        json.dumps(
            {
                "p50": median(times),
                "p90": times[min(len(times) - 1, int(len(times) * 0.9))],
                "min": times[0],
                "digest": digests.pop(),
            }
        ),
        flush=True,
    )


def run_one(
    dll: Path,
    model: Path,
    threads: int,
    runs: int,
    warmups: int,
    config: list[str],
    env: list[str],
) -> dict:
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--child",
        "--dll",
        str(dll.resolve()),
        "--model",
        str(model),
        "--threads",
        str(threads),
        "--runs",
        str(runs),
        "--warmups",
        str(warmups),
    ]
    for entry in config:
        cmd += ["--config", entry]
    child_env = dict(os.environ)
    for entry in env:
        key, _, value = entry.partition("=")
        child_env[key] = value.replace("{threads}", str(threads))
    out = subprocess.run(cmd, capture_output=True, text=True, env=child_env)
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    if out.returncode != 0 or not lines:
        sys.stderr.write(out.stdout[-2000:] + out.stderr[-2000:])
        raise RuntimeError(
            f"plugin child exited {out.returncode} without a result line for {model} "
            f"threads={threads} dll={dll} (output tail above)"
        )
    return json.loads(lines[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--dll")
    ap.add_argument("--model")
    ap.add_argument("--arms", nargs="+", help="name=dll pairs")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--threads", nargs="+", type=int, default=[8])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--null-control", action="store_true")
    ap.add_argument("--config", action="append", help="session config KEY=VALUE, repeatable")
    ap.add_argument(
        "--env", action="append", help="child env KEY=VALUE for every arm; {threads} expands"
    )
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()
    if args.child:
        args.threads = args.threads[0] if isinstance(args.threads, list) else args.threads
        child(args)
        return

    arms = {}
    for spec in args.arms:
        name, _, path = spec.partition("=")
        arms[name] = Path(path)
    baseline = next(iter(arms))
    if args.null_control:
        arms["null"] = arms[baseline]

    rows = []
    for model in args.models:
        model_path = Path(model)
        for threads in args.threads:
            for trial in range(args.trials):
                order = list(arms.items())
                if trial % 2 == 1:
                    order = order[::-1]
                for name, dll in order:
                    r = run_one(
                        dll,
                        model_path,
                        threads,
                        args.runs,
                        args.warmups,
                        args.config or [],
                        args.env or [],
                    )
                    r.update(model=model_path.stem, threads=threads, trial=trial, arm=name)
                    rows.append(r)
                    print(
                        f"{model_path.stem:28s} t={threads:<3d} trial={trial} {name:6s} "
                        f"p50={r['p50']:9.4f} digest={r['digest']}",
                        flush=True,
                    )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("\n=== medians (ms, lower is better); deltas vs", baseline, "===")
    mismatches = 0
    for model, threads in sorted({(r["model"], r["threads"]) for r in rows}):
        cell = {
            name: [r for r in rows if r["model"] == model and r["threads"] == threads and r["arm"] == name]
            for name in arms
        }
        digests = {r["digest"] for rs in cell.values() for r in rs}
        if len(digests) > 1:
            mismatches += 1
        base = median(r["p50"] for r in cell[baseline])
        null_delta = (
            abs(median(r["p50"] for r in cell["null"]) / base - 1) * 100 if "null" in cell else None
        )
        parts = [f"{model:28s} t={threads:<3d} {baseline}={base:9.4f}"]
        for name, rs in cell.items():
            if name == baseline:
                continue
            p50 = median(r["p50"] for r in rs)
            delta = (p50 / base - 1) * 100
            verdict = ""
            if name != "null" and null_delta is not None:
                verdict = " WITHIN NOISE" if abs(delta) <= null_delta else f" > noise({null_delta:.2f}%)"
            lo, hi = min(r["p50"] for r in rs), max(r["p50"] for r in rs)
            parts.append(f"{name}={p50:9.4f} [{lo:.4f}-{hi:.4f}] {delta:+7.2f}%{verdict}")
        if len(digests) > 1:
            parts.append("OUTPUT_MISMATCH")
        print("  ".join(parts))
    if mismatches:
        raise SystemExit(
            f"{mismatches} cells produced different outputs across arms (marked OUTPUT_MISMATCH "
            "above); the timings are not comparable until the arms agree"
        )


if __name__ == "__main__":
    main()
