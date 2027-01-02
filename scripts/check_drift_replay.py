"""Validate a single serial Drift Metal replay against the provider CI suite."""

import argparse
import re
import statistics
from collections import Counter
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/drift-ep.yml"

# Pin the numerical cases independently of the registry. Each variant ends
# with one reload, even if it has several independent exact-disable controls.
CONTROLS = {
    "GroupSwish": (8, {"DriftGroupSwish"}),
    "ConvChannelParts": (2, {"DriftConvChannelParts"}),
    "Filter": (4, {"DriftChannelsLastFilter"}),
    "ResizeConv": (2, {"DriftResizeConv"}),
    "TokenMajorConv": (6, {"DriftTokenMajorConv"}),
    "PackedRhsScores": (8, {"DriftPackedRhsMatMul"}),
    # 30 direct index cases and three group widths at two row counts.
    "SparseAttention": (30 + 3 * 2, {"DriftSparseIndices", "IndexVisibility"}),
    # Five shapes and two limited replays per format plus four sliced
    # activation cases for each of four row counts.
    "StreamTail": (7 * 3 + 4 * 4, {"DriftStreamTail"}),
    "ConvInputPrefix": (1, {"DriftConvInputPrefix"}),
    "LinearAttention": (
        2,
        {"DriftConvLa", "DriftConvNorm", "DriftL2Square", "DriftLaGatedRms"},
    ),
    "SharedDown": (1, {"DriftGroupedSharedDown"}),
    "StreamProjectionSlices": (4, {"StreamProjectionSlices"}),
    "RoutedExpert": (7, {"DriftRouterGrouped"}),
    "PaddedTopK": (6, {"DriftPaddedTopK"}),
    "NormalizedRouter": (4, {"DriftRouter"}),
    "Writeback": (4, {"DriftWritebackRms"}),
}
SHAPES = {
    "embedding": ("-1",),
    "projection": ("1x5", "3x7", "5x7", "6x5", "7x5", "9x5", "33x37", "9x17"),
}
ARMS = ("enabled", "requested-off", "reload")


def suite():
    block = WORKFLOW.read_text().split("replay_tests=(", 1)[1].split(")", 1)[0]
    tests = block.split()
    if not tests or len(set(tests)) != len(tests):
        raise ValueError("expected unique test names in Drift replay_tests")
    return tests


def validate(text):
    tests = suite()
    observed = re.findall(r"^test ([\w:]+) \.\.\.", text, re.MULTILINE)
    summaries = re.findall(r"^test result: .*", text, re.MULTILINE)
    if (
        sorted(observed) != sorted(tests)
        or len(summaries) != 1
        or not summaries[0].startswith(
            f"test result: ok. {len(tests)} passed; 0 failed; 0 ignored;"
        )
    ):
        raise ValueError(
            "expected exactly one passing suite matching Drift replay_tests"
        )
    expected = {
        (op, dtype, bits, shape, arm)
        for op, shapes in SHAPES.items()
        for dtype in ("Float16", "BFloat16")
        for bits in ("2", "4", "8")
        for shape in shapes
        for arm in (*ARMS, "reload-small-slab")
        if op == "projection" or arm in ARMS
    }
    rows, pending, affine, counts = {}, {}, {}, set()
    calls = Counter()
    current = None
    for line in text.splitlines():
        if line.startswith("test "):
            if pending:
                raise ValueError("source and reload must belong to the same test")
            current = line.split()[1]
        if "drift-affine-ns " in line:
            op, dtype, bits, shape, arm, runs, median, p95 = line.split(
                "drift-affine-ns ", 1
            )[1].split()
            key = op, dtype, bits, shape, arm
            if (
                key in affine
                or key not in expected
                or not current
                or not current.endswith("::metal_affine_" + op)
                or not 0 < int(median) <= int(p95)
            ):
                raise ValueError(f"unexpected or duplicate affine sample {key}")
            counts.add(int(runs))
            affine[key] = int(median) / 1000
            continue
        if "drift-replay-ns " not in line:
            continue
        call, rule, arm, runs, compile_ns, first, median, p95 = line.split(
            "drift-replay-ns ", 1
        )[1].split()
        counts.add(int(runs))
        sample = tuple(int(v) / 1000 for v in (compile_ns, first, median, p95))
        if min(sample) <= 0 or sample[2] > sample[3] or call not in CONTROLS:
            raise ValueError(f"invalid timing or unknown call for {call}/{rule}")
        if arm != "reload":
            if arm not in ("enabled", "disabled") or arm in pending.get(
                (call, rule), {}
            ):
                raise ValueError(f"invalid or repeated arm for {call}/{rule}")
            pending.setdefault((call, rule), {})[arm] = sample
            continue
        if rule != "reload" or set(pending) != {
            (call, key) for key in CONTROLS[call][1]
        }:
            raise ValueError(f"incorrect source controls for {call}")
        for (source, key), pair in pending.items():
            if set(pair) != {"enabled", "disabled"}:
                raise ValueError(f"incomplete pair for {source}/{key}")
            rows.setdefault(key, []).append((pair["enabled"], pair["disabled"], sample))
        pending.clear()
        calls[call] += 1
    if pending or calls != {call: n for call, (n, _) in CONTROLS.items()}:
        raise ValueError(f"incomplete optional replay matrix: {calls}")
    if affine.keys() != expected:
        raise ValueError(
            f"missing affine samples: {sorted(expected - affine.keys())[:3]}"
        )
    if len(counts) != 1 or not 1 <= next(iter(counts)) <= 10000:
        raise ValueError(f"expected uniform replay runs in [1, 10000], got {counts}")
    return rows, affine


def replay_summary(path):
    rows, affine = validate(path.read_text())
    for rule, cases in sorted(rows.items()):

        def triple(col, cases=cases):
            return " / ".join(
                f"{statistics.median(c[i][col] for c in cases):.1f}" for i in range(3)
            )

        ratios = [active[2] / off[2] for active, off, _ in cases]
        print(
            f"| {rule} | {len(cases)} | {triple(0)} | {triple(1)} | {triple(2)} | "
            f"{min(ratios):.2f}–{max(ratios):.2f} |"
        )
    print("Required affine execution, median µs by arm (no disablement ratio)")
    for op in SHAPES:
        for arm in (*ARMS, "reload-small-slab"):
            values = [v for k, v in affine.items() if k[0] == op and k[-1] == arm]
            if values:
                print(op, arm, len(values), statistics.median(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    replay_summary(parser.parse_args().log)
