"""Train a small classifier and qualify exact CPU projection ablation on held-out images."""

import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
from ablation_outputs import paired_outputs, reference_args
from onnx import helper as h
from onnx.reference import ReferenceEvaluator

RULE = "shared/OpFusion.MatMul+Bias+Relu"
BIAS = "pkg.nxrt._private::FusedMatMulBias"
FUSED = "pkg.nxrt._private::FusedGemm"


def train(path):
    # Read the packaged load_digits data without importing sklearn or downloading weights.
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if data.shape != (1797, 65):
        raise ValueError("pass sklearn/datasets/data/digits.csv.gz from scikit-learn")
    if (
        not np.isfinite(data).all()
        or (data != np.floor(data)).any()
        or data.min() < 0
        or data[:, :-1].max() > 16
        or data[:, -1].max() > 9
    ):
        raise ValueError("expected integer pixels 0..16 and labels 0..9")
    rng = np.random.default_rng(6928)
    train_ids, test_ids = np.split(rng.permutation(len(data)), [-320])
    images = data[:, :-1] / 16
    labels = data[:, -1].astype(np.int64)
    targets = np.eye(10, dtype=np.float32)[labels]
    w = rng.normal(0, 0.12, (64, 256)).astype(np.float32)
    v = rng.normal(0, 0.06, (256, 10)).astype(np.float32)
    b, c = np.zeros(256, np.float32), np.zeros(10, np.float32)
    for _ in range(35):
        for ids in np.array_split(rng.permutation(train_ids), 24):
            x = images[ids]
            hidden = np.maximum(x @ w + b, 0)
            logits = hidden @ v + c
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            dy = (p / p.sum(axis=1, keepdims=True) - targets[ids]) * (0.15 / len(ids))
            dh = (dy @ v.T) * (hidden > 0)
            v -= hidden.T @ dy
            c -= dy.sum(axis=0)
            w -= x.T @ dh
            b -= dh.sum(axis=0)
    return (w, b, v, c), images[test_ids], labels[test_ids]


def model(weights, rows):
    def port(name, width):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [rows, width])

    nodes = [
        h.make_node("MatMul", ["image", "w"], ["mm"]),
        h.make_node("Add", ["mm", "b"], ["biased"]),
        h.make_node("Relu", ["biased"], ["hidden"]),
        h.make_node("MatMul", ["hidden", "v"], ["projection"]),
        h.make_node("Add", ["projection", "c"], ["scores"]),
        h.make_node("ArgMax", ["scores"], ["digit"], axis=1, keepdims=0),
    ]
    graph = h.make_graph(
        nodes,
        "digits",
        [port("image", 64)],
        [
            port("scores", 10),
            h.make_tensor_value_info("digit", onnx.TensorProto.INT64, [rows]),
        ],
        [
            onnx.numpy_helper.from_array(a, name)
            for name, a in zip("wbvc", weights, strict=True)
        ],
        value_info=[port(name, 256) for name in ("mm", "biased", "hidden")]
        + [port("projection", 10)],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=10)


def check(args, root, weights, images, labels):
    rows = len(images)
    graph = model(weights, rows)
    arrays = {"image": images}
    _, predictions = ReferenceEvaluator(graph).run(None, arrays)
    correct = int((predictions == labels).sum())
    if rows == 320 and correct < 288:
        raise ValueError(f"only {correct}/320 correct on held-out data, check training")
    path = root / "digits.onnx"
    # export-precision: compare the same FP32 graph and locally trained weights as ReferenceEvaluator.
    onnx.save(graph, path)
    images.tofile(root / "images")
    cmd = [
        args.bench,
        "ablate",
        "--ep",
        "cpu",
        "--model",
        str(path),
        "--exact",
        "--fusion",
        RULE,
        "--verify-reload",
        "--input",
        f"image={root / 'images'}",
        "--atol",
        "0.0001",
        "--rtol",
        "0",
        *reference_args(graph, arrays, root),
    ]
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "20", "--output-digest"])
    else:
        cmd.append("--verify-only")
    trials = []
    for _ in range(args.trials):
        active, control, replay = map(
            json.loads, subprocess.check_output(cmd, text=True).splitlines()
        )
        if (
            active["plan"] != [FUSED, BIAS, "::ArgMax"]
            or control["plan"] != [BIAS, "::Relu", BIAS, "::ArgMax"]
            or control["status"] != ("ok" if args.runs else "verified")
            or active["stats"][RULE]["changed"] != 1
            or control["stats"][RULE]["skipped"] != 1
            or replay["plan"] != active["plan"]
            or replay["outputs"] != 2
            or replay["status"] != "reloaded"
            or not replay["bytes"]
        ):
            raise ValueError(
                f"unqualified classifier plans: {active['plan']} {control} {replay}"
            )
        if args.runs and active["profile"] != "release":
            raise ValueError("use a release nxrt-bench for timing")
        if control["observed_rules"] != [RULE] or set(control["reference_max_abs"]) != {
            "default",
            "disabled",
        }:
            raise ValueError("missing rule or reference evidence")
        control["stats"] = control["stats"][RULE]
        control["default_activation_peak_bytes"] = active["activation_peak_bytes"]
        trials.append(control)
    if args.workspace_loan:
        log = subprocess.check_output(
            [args.workspace_loan, f"--classifier={root}"], text=True
        )
        memory = [
            line for line in log.splitlines() if line.startswith("classifier enabled=")
        ]
        if [line.split()[1] for line in memory] != ["enabled=true", "enabled=false"]:
            raise ValueError("build workspace_loan with --features fusion-ablation")
    else:
        memory = None
    summary = {}
    if args.runs:
        paired_outputs(trials, 2)
        for trial in trials:
            if trial["default_output_sha256"] != trial["disabled_output_sha256"]:
                raise ValueError("classifier outputs differ across arms")
            for arm in ("default", "disabled"):
                cache = trial["kernel_cache"][arm]
                if cache["entries_before"] != cache["entries_after"] or any(
                    cache[k] for k in ("misses", "evictions", "rebinds")
                ):
                    raise ValueError(f"unstable warm kernel cache {cache}")
        for arm in ("default", "disabled"):
            warm = [t[f"{arm}_ms"] * 1000 for t in trials]
            cold = [sum(t[f"{arm}_startup"].values()) * 1000 for t in trials]
            summary[arm] = {
                "warm_us": statistics.median(warm),
                "warm_range_us": [min(warm), max(warm)],
                "startup_us": statistics.median(cold),
                "startup_range_us": [min(cold), max(cold)],
            }
        saving = summary["disabled"]["warm_us"] - summary["default"]["warm_us"]
        extra = summary["default"]["startup_us"] - summary["disabled"]["startup_us"]
        summary["additional_calls_to_break_even"] = (
            max(0, extra) / saving if saving > 0 else None
        )
    print(
        json.dumps(
            {
                "rows": rows,
                "correct": correct,
                "profile": active["profile"],
                "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "active": active["plan"],
                "memory": memory,
                "summary": summary,
                "trials": trials,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--digits", required=True, type=Path)
    parser.add_argument(
        "--workspace-loan", help="separate provider memory diagnostic binary"
    )
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    options = parser.parse_args()
    if options.runs < 0 or options.trials < 1:
        parser.error("use nonnegative --runs and positive --trials")
    if options.workspace_loan and options.runs:
        parser.error("run --workspace-loan separately from release timing")
    weights, images, labels = train(options.digits)
    with tempfile.TemporaryDirectory() as directory:
        for size in (320, 1, 16):
            check(options, Path(directory), weights, images[:size], labels[:size])
