"""Account for sequential Drift calls in a compare_decoder_dispatch trace."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys


def counts(value):
    """Parse ordered graph_nodes:repetitions pairs."""
    result = []
    for pair in value.split(","):
        nodes, count = map(int, pair.split(":"))
        if min(nodes, count) <= 0:
            raise ValueError("expected positive graph sizes and counts")
        result.extend([nodes] * count)
    return result


def samples(lines, mode, prefill, decode):
    rows = []
    calls = []
    pair = set()
    current = None
    complete = False
    expected = Counter(decode)
    for line in lines:
        if line.startswith("SEED,"):
            if calls or pair or complete:
                raise ValueError("incomplete or concatenated trace")
            _, number, _ = line.strip().split(",")
            current = int(number)
            if current != len(rows) // 2 + 1:
                raise ValueError("unexpected round")
            pair = {"Function", "Inline"}
        elif current is None:
            continue  # untimed warmup
        elif line.startswith("drift-metal inputs="):
            calls.append(dict(field.split("=", 1) for field in line.split() if "=" in field))
        elif line.startswith("SAMPLE,"):
            _, number, label, total, first, start, end, _ = line.strip().split(",")
            if int(number) != current or label not in pair:
                raise ValueError("unexpected sample")
            pair.remove(label)
            sizes = [int(call["graph_nodes"]) for call in calls]
            if sizes[:len(prefill)] != prefill or Counter(sizes[len(prefill):]) != expected:
                raise ValueError(f"unexpected graph sequence in round {number} {label}")
            wall = (int(end) - int(start)) / 1e6
            tokens = int(total) - int(first)
            gpu = metal = 0.0
            for call in calls[len(prefill):]:
                span, encode, wait, read = (
                    float(call[key]) for key in ("gpu_span_ms", "encode_ms", "wait_ms", "read_ms")
                )
                if not all(math.isfinite(v) and v >= 0 for v in (span, encode, wait, read)):
                    raise ValueError("invalid timing")
                if span <= 0 or span > encode + wait + read:
                    raise ValueError("invalid GPU span")
                gpu += span
                metal += encode + wait + read
            if tokens <= 0 or not 0 < gpu <= metal <= wall:
                raise ValueError("invalid sequential decode interval")
            metrics = (wall, gpu, metal - gpu, wall - metal, tokens * 1000 / gpu, tokens * 1000 / wall)
            rows.append([mode, current, label, len(decode), *(round(v, 6) for v in metrics)])
            calls.clear()
        elif line.startswith("test result: ok."):
            complete = True
    if not complete or not rows or calls or pair:
        raise ValueError("incomplete benchmark")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--prefill", type=counts, required=True, help="ordered prefix, e.g. 2454:2,91:16")
    parser.add_argument("--decode", type=counts, required=True, help="histogram, e.g. 136:66,161:43,1332:55")
    args = parser.parse_args()
    try:
        with args.trace.open() as lines:
            rows = samples(lines, args.mode, args.prefill, args.decode)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "mode,round,dispatch,calls,wall_ms,gpu_span_ms,other_metal_ms,outside_metal_ms,"
        "gpu_only_tok_s,measured_tok_s".split(",")
    )
    writer.writerows(rows)


if __name__ == "__main__":
    main()
