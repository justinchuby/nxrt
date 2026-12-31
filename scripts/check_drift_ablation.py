"""Exercise Drift source rewrites and Metal compiler controls independently."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h, save

# Wire name, source rewrite, physical selector. ProjectedGLU shares SplitGLU's controls.
RULES = {
    "RoundedProjection": ("DriftRoundedProjectionFusion", "DriftHalfBias"),
    "SplitGLU": ("DriftSplitGluFusion", "DriftSplitGate"),
    "ProjectedGLU": ("DriftSplitGluFusion", "DriftSplitGate"),
    "DenseSwiGLU": ("DriftDenseSwiGluFusion", "DriftFlatPair"),
    "ScatterElementsPair": ("DriftScatterElementsFusion", "DriftScatterPair"),
    "TensorScatterPair": ("DriftTensorScatterFusion", "DriftTensorScatterPair"),
}


class Case:
    def __init__(self, op, variant):
        self.op = op
        self.name = f"{op}-{variant}"
        self.inputs, self.outputs, self.info, self.constants, self.nodes = [], [], [], [], []
        self.data = {}

    def feed(self, name, shape, dtype, values=None):
        self.inputs.append(h.make_tensor_value_info(name, dtype, shape))
        if values is None:
            values = ((np.arange(math.prod(shape)) * 37 % 151).astype("<f4") - 75) / 83
        if dtype == T.BFLOAT16:
            # Round each FP32 value to nearest even before writing its high word.
            bits = values.astype("<f4").view("<u4")
            data = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")
        else:
            data = np.asarray(values, dtype={T.FLOAT: "<f4", T.FLOAT16: "<f2", T.INT64: "<i8"}[dtype])
        self.data[name] = data.reshape(shape)
        return name

    def constant(self, values):
        name = f"const{len(self.constants)}"
        self.constants.append(h.make_tensor(name, T.INT64, [len(values)], values))
        return name

    def emit(self, op, args, name, shape, dtype, *, result=False, **attrs):
        self.nodes.append(h.make_node(op, args, [name], **attrs))
        (self.outputs if result else self.info).append(h.make_tensor_value_info(name, dtype, shape))
        return name

    def write(self, path):
        graph = h.make_graph(self.nodes, self.name, self.inputs, self.outputs,
                             initializer=self.constants, value_info=self.info)
        # export-precision: FP16 and BF16 synthetic probes compare exact projection kernels
        save(h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=12), path)


def projections():
    for dtype, tag in [(T.FLOAT16, "fp16"), (T.BFLOAT16, "bf16")]:
        for residual in (False, True):
            c = Case("RoundedProjection", f"{tag}-{'residual' if residual else 'bias'}")
            out = [1, 129, 136]
            x = c.feed("x", [1, 129, 128], dtype)
            w = c.feed("w", [136, 128], dtype)
            z = c.emit("Gemm", [x, w], "z", out, dtype, transB=1)
            y = c.emit("Add", [z, c.feed("b", [136], dtype)], "biased", out, dtype,
                       result=not residual)
            if residual:
                c.emit("Add", [c.feed("s", out, dtype), y], "y", out, dtype, result=True)
            yield c
        for projected in (False, True):
            for gate in ("GeGLU", "SwiGLU"):
                c = Case("ProjectedGLU" if projected else "SplitGLU", f"{tag}-{gate}")
                full, part = [1, 128, 128], [1, 128, 64]
                x = c.feed("x", full, dtype)
                if projected:
                    w = c.feed("w", [128, 128], dtype)
                    x = c.emit("Gemm", [x, w], "z", full, dtype, transB=1)
                if gate == "GeGLU":
                    x = c.emit("Add", [x, c.feed("b", [128], dtype)], "biased", full, dtype)
                halves = []
                for start in (0, 64):
                    args = [x] + [c.constant([i]) for i in (start, start + 64, -1)]
                    halves.append(c.emit("Slice", args, f"part{start}", part, dtype))
                c.emit(gate, halves[::-1] if gate == "GeGLU" else halves, "y", part, dtype, result=True)
                yield c
    for k, n, native in [(320, 384, True), (2112, 128, False)]:
        c = Case("DenseSwiGLU", "native" if native else "reverse")
        for name, shape, mod in [("x", [1, k], 11), ("gw", [k, n], 17), ("uw", [k, n], 13)]:
            c.feed(name, shape, T.FLOAT, (np.arange(math.prod(shape)) % mod - mod // 2) / 16)
        for branch in ("g", "u"):
            c.emit("MatMul", ["x", branch + "w"], branch, [1, n], T.FLOAT)
        if native:
            c.emit("SwiGLU", ["g", "u"], "y", [1, n], T.FLOAT, result=True)
        else:
            c.emit("Swish", ["g"], "sw", [1, n], T.FLOAT)
            c.emit("Mul", ["u", "sw"], "y", [1, n], T.FLOAT, result=True)
        yield c


def scatters():
    for op, variants in [("ScatterElements", ("shared", "separate", "half")),
                         ("TensorScatter", ("zero", "linear", "circular", "half"))]:
        elements = op == "ScatterElements"
        cache = [2, 2, 128, 64]
        update = [2, 2, 1 if elements else 3, 64]
        for variant in variants:
            c = Case(op + "Pair", variant)
            dtype = T.FLOAT16 if variant == "half" else T.FLOAT
            for i in range(2):
                past = c.feed(f"p{i}", cache, dtype, np.full(cache, -1 - i))
                u = c.feed(f"u{i}", update, T.FLOAT, np.arange(math.prod(update)) % 79 / 16 + 100 * i)
                if dtype == T.FLOAT16:
                    u = c.emit("Cast", [u], f"half{i}", update, dtype, to=dtype)
                if elements:
                    if not i or variant == "separate":
                        idx = c.emit("Expand", ["idx", c.constant(update)], f"index{i}", update, T.INT64)
                    c.emit(op, [past, idx, u], f"y{i}", cache, dtype, result=True, axis=-2)
                else:
                    args = [past, u] + ([] if variant == "zero" else ["idx"])
                    c.emit(op, args, f"y{i}", cache, dtype, result=True, axis=-2,
                           mode="circular" if variant == "circular" else "linear")
            if elements:
                c.feed("idx", [1, 1, 1, 1], T.INT64, [-1])
            elif variant != "zero":
                c.feed("idx", [2], T.INT64, [126, 2**35 + 1] if variant == "circular" else [2, 125])
            yield c


def check(args, case, path, route):
    source, physical = RULES[case.op]
    key = "drift/" + (source if route == "rewrite" else physical)
    cmd = [args.bench, "ablate", "--model", path, "--fusion", key, "--exact",
           "--atol", "1e-6" if case.op == "DenseSwiGLU" else "0", "--rtol", "0"]
    if route == "rewrite":
        cmd.append("--verify-reload")
    if route == "plugin":
        cmd.extend(["--plugin", "--ep", "ml_drift", "--library", args.library])
    else:
        cmd.extend(["--ep", "drift", "--library", os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"]])
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "5"])
    else:
        cmd.append("--verify-only")
    for name, values in case.data.items():
        data = path.parent / name
        values.tofile(data)
        cmd.extend(["--input", f"{name}={data}"])
    env = os.environ.copy()
    env.pop("NXRT_DRIFT_COMPILE_PARTITION", None)
    run = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError(f"{run.stderr} {run.stdout}")
    active, control, *reloads = map(json.loads, run.stdout.splitlines())
    if route == "rewrite":
        if (len(reloads) != 1 or reloads[0]["status"] != "reloaded"
                or reloads[0]["plan"] != active["plan"] or reloads[0]["outputs"] < 1):
            raise RuntimeError(f"unexpected replay: {run.stdout}")
    elif reloads:
        raise RuntimeError(f"unexpected extra evidence: {run.stdout}")
    rows = active, control
    wire = "pkg.nxrt._private.drift::" + case.op
    graphs = [[p for p in r["plan"] if not p.startswith("partition ")] for r in rows]
    partitions = [[p for p in r["plan"] if p.startswith("partition ")] for r in rows]
    counts = [r["stats"][key] for r in rows]
    # The plugin sees the source. After declining Gemm + bias + residual it
    # also proposes the shorter Gemm + bias. The in-process compiler receives
    # one already lowered call, so only one proposal is possible there.
    skips = 2 if route == "plugin" and case.name.endswith("-residual") else 1
    if (control["status"] != ("ok" if args.runs else "verified")
            or control["rules"] != [key] or control["observed_rules"] != [key]
            or not math.isfinite(control["max_abs"])
            or [(s["changed"], s["skipped"]) for s in counts] != [(1, 0), (0, skips)]
            or not partitions[0]):
        raise RuntimeError(f"missing evidence: {run.stdout}")
    if route == "rewrite":
        # A disabled source pass can legitimately fall back to individual operators.
        valid = graphs[0] == [wire] and wire not in graphs[1] and bool(graphs[1])
    else:
        valid = (graphs[0] == graphs[1] and bool(partitions[1]) and partitions[0] != partitions[1]
                 and [s["proposals"] for s in counts] == [1, skips]
                 and (wire in graphs[0]) == (route == "compiler"))
    if not valid:
        raise RuntimeError(f"unexpected plan: {run.stdout}")
    print(json.dumps({"model": case.name, "route": route, "rule": key,
                      **({"reloaded_outputs": reloads[0]["outputs"]} if reloads else {}),
                      **{k: control[k] for k in ("max_abs", "default_ms", "disabled_ms",
                                                 "default_startup", "disabled_startup")
                         if k in control}}), flush=True)


def run_suite(args, root):
    cases = [*projections(), *scatters()]
    if len({c.name for c in cases}) != 21 or len(cases) != 21:
        raise RuntimeError("Expected 21 distinct Drift fixtures")
    failures = []
    for case in cases:
        path = root / (case.name + ".onnx")
        case.write(path)
        if args.fixtures:
            continue
        for route in ("rewrite", "compiler", "plugin"):
            try:
                check(args, case, path, route)
            except (RuntimeError, KeyError, ValueError) as error:
                failures.append(f"{case.name} {route}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, help="only write the CI host test models")
    parser.add_argument("--bench", help="nxrt-bench built with ablate-drift")
    parser.add_argument("--library", help="Drift plugin built with fusion-ablation")
    parser.add_argument("--runs", type=int, default=0)
    options = parser.parse_args()
    if options.fixtures:
        options.fixtures.mkdir(parents=True, exist_ok=True)
        run_suite(options, options.fixtures)
    elif not options.bench or not options.library or options.runs < 0:
        parser.error("supply --bench and --library with a nonnegative run count")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run_suite(options, Path(tmp))
