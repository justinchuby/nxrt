"""Measure the verified 32K Native CPU tool-return trace from the repo root."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

CASE = "engine::runtime::tests::native_delta::a_hundred_tool_results_match_fresh_kv_after_a_32k_prompt"
ROUTES = ["Fresh", "Full", "Delta", "Stream"]
MARKER = "NXRT_AGENT_TRACE "


def read_run(log, order):
    lines = log.splitlines()
    if f"test {CASE} ... ok" not in lines:
        raise ValueError("Missing successful 32K test. Check the exact test filter.")
    records = [
        json.loads(line.removeprefix(MARKER))
        for line in lines
        if line.startswith(MARKER)
    ]
    expected = ROUTES if order == "forward" else ROUTES[::-1]
    if [r["route"] for r in records] != expected:
        raise ValueError(
            f"Expected one trace per route in order {expected}. Check test output capture."
        )
    for record in records:
        route = record["route"]
        turns = record["turns"]
        if [t["turn"] for t in turns] != list(range(100)):
            raise ValueError(
                f"Incomplete or reordered {route} trace. Rerun the entire pair."
            )
        for t in turns:
            after = t["after_tool_ns"]
            rows = 32768 + (t["turn"] + 1) * 9
            if (
                after != t["journal_ns"] + t["prepare_ns"] + t["ttft_ns"]
                or not 0 < t["ttft_ns"] <= after <= t["completed_ns"]
                or t["evaluated"] + t["reused"] != rows
                or t["evaluated"] != (rows if route == "Fresh" else 9)
            ):
                raise ValueError(
                    f"Inconsistent clock or cursor for {route} turn {t['turn']}. Check trace boundaries."
                )
    return records


def run(order):
    subprocess.run(
        [
            os.environ.get("BAZEL", "bazelisk"),
            "test",
            "//:nxrt-engine-test",
            "--nocache_test_results",
            "--test_output=errors",
            "--test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort",
            f"--test_env=NXRT_TEST_AGENT_TRACE={order}",
            "--test_arg=--exact",
            f"--test_arg={CASE}",
            "--test_arg=--nocapture",
            "--test_arg=--color=never",
        ],
        check=True,
        stdout=sys.stderr,
    )
    log = Path("bazel-testlogs/nxrt-engine-test/test.log")
    return read_run(log.read_text(), order)


def summarize(record):
    turns = record["turns"]
    warm = turns[1:]
    row = {k: v for k, v in record.items() if k != "turns"}
    row["first_after_tool_ns"] = turns[0]["after_tool_ns"]
    for metric in (
        "after_tool",
        "ttft",
        "journal",
        "prepare",
        "prompt",
        "generation",
        "completed",
    ):
        values = sorted(t[f"{metric}_ns"] for t in warm)
        for p in (50, 95, 99):
            row[f"{metric}_p{p}_ns"] = values[(len(values) * p - 1) // 100]
    elapsed = sum(t["completed_ns"] for t in turns)
    row["turns_ns"] = elapsed
    row["task_ns"] = record["load_ns"] + record["initial_ns"] + elapsed
    row["task_with_tools_ns"] = row["task_ns"] + sum(t["tool_ns"] for t in turns)
    row["responses_per_second"] = round(len(turns) * 1e9 / elapsed, 2)
    row["max_idle_host_bytes"] = max(t["host_bytes"] for t in turns)
    row["last_idle_host_bytes"] = turns[-1]["host_bytes"]
    for field in ("evaluated", "reused"):
        row[field] = sum(t[field] for t in turns)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument(
        "--samples", type=Path, help="Save the individual turns to a new JSONL file."
    )
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Run at least one forward/reverse pair.")
    if args.samples and args.samples.exists():
        parser.error("Choose a new samples path to preserve the previous run.")
    records = []
    for pair in range(args.pairs):
        for order in ("forward", "reverse"):
            for record in run(order):
                records.append({"pair": pair, "order": order, **record})
    if args.samples:
        with args.samples.open("x") as output:
            for record in records:
                print(json.dumps(record), file=output)
    rows = [summarize(record) for record in records]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
