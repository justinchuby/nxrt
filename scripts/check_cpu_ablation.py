"""Check CPU private and shared projection rewrites through nxrt-bench ablate."""

import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ablation_outputs import (
    paired_outputs,
    paired_timings,
    reference_args,
    repeated_timings,
)
from onnx import TensorProto, load, numpy_helper, save
from onnx import helper as h

DOMAIN = "pkg.nxrt._private"
MATMUL = "BlockQuantizedMatMul"
PACKED = {
    "Bias": MATMUL,
    "Epilogue": MATMUL,
    "Sibling": "BlockQuantizedMultiMatMul",
    "SwiGlu": "BlockQuantizedSwiGLU",
    "ShortConv": "BlockQuantizedShortConv",
}


OTHER = {
    "ChannelGeluAndGuardedSwish": ["ChannelGelu"],
    "ResidualNormalization": ["ResidualRmsNormalization"],
    "PairwiseDistance": ["PairwiseDistance"],
    "AttentionLogNormalizer": ["AttentionWithLogNormalizer"],
    "StorageAttention": ["StorageAttention"],
    "SegmentedAttention": ["PackedVarlenAttention"],
    "Embedding": ["BlockwiseEmbedding"],
    "ConvBatchNormActivation": ["::Conv", "pkg.nxrt._private.cpu::ConvRelu"],
    "MatMulNBitsBias": ["pkg.nxrt._private.cpu::MatMulNBitsBias"],
    "Projection": ["MatMulNBits", "::Split", "::SwiGLU"],
    "SiblingProjectionMerge": ["::MatMul", "::Split", "::Relu"] * 2 + ["::Relu"] * 2,
}


PORTABLE = {
    "MatMul+Bias": ("FusedMatMulBias", ["::MatMul", "::Add"]),
    "MatMul+Bias+Relu": ("FusedGemm", [f"{DOMAIN}::FusedMatMulBias", "::Relu"]),
}


# Multiple emitted calls and arithmetic modes can share one registered pass.
VARIANTS = {
    "PairwiseSquaredDistance": ("PairwiseDistance", "PairwiseSquaredDistance"),
    "ResidualRmsBias": ("ResidualNormalization", "ResidualRmsNormalization"),
    **{f"ResidualLayer{count}": ("ResidualNormalization", "ResidualLayerNormalization")
       for count in range(1, 5)},
    "ChannelTanhGelu": ("ChannelGeluAndGuardedSwish", "ChannelTanhGelu"),
    "GuardedSwish": ("ChannelGeluAndGuardedSwish", "GuardedSwish"),
    "EpilogueTanh": ("Epilogue", MATMUL),
    "EpilogueSwish": ("Epilogue", MATMUL),
    "SwiGluNoDown": ("SwiGlu", "BlockQuantizedSwiGLU"),
}


def reference_model(model):
    """Expand only the two packed formats authored below, without CPU EP code."""
    if all(not node.domain for node in model.graph.node):
        return model
    # Preserve the original model on disk for the provider. Replace each
    # projection in an independent copy and evaluate its consumers in ONNX.
    reference = type(model)()
    reference.CopyFrom(model)
    graph = reference.graph
    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if not node.domain:
            continue
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        k, n = attrs["K"], attrs["N"]
        x, packed, *extra = node.input
        data = weights[packed]
        if node.domain != DOMAIN or data.dtype != np.uint8 or k % 32:
            raise ValueError(f"unexpected projection layout for {packed}")
        if (node.op_type == "BlockQuantizedMatMul" and not extra
                and attrs == {"K": k, "N": n, "format": b"gguf:q8_0", "block_layout_version": 1,
                                  "activation_arithmetic": b"float32"}
                and data.shape == (n, k // 32, 34)):
            # Each Q8_0 block has one little-endian binary16 multiplier
            # and 32 signed int8 coefficients, including negative values.
            scales = data[..., :2].view("<f2").astype("<f4")
            values = data[..., 2:].view("i1")
        elif (node.op_type == "MatMulNBits" and len(extra) == 1
              and attrs == {"K": k, "N": n, "block_size": 32, "bits": 4}
              and data.shape == (n, k // 32, 16)):
            scales = weights[extra[0]].reshape(n, k // 32, 1)
            # Adjacent K values use low then high nibble, centered at 8.
            pairs = np.stack((data & 15, data >> 4), axis=-1)
            values = pairs.reshape(n, k // 32, 32).astype("i1") - 8
        else:
            raise ValueError(f"no independent decoder for {node.op_type} {packed}")
        matrix = (values * scales).reshape(n, k).T
        name = packed + "_dense"
        graph.initializer.append(numpy_helper.from_array(matrix, name))
        node.CopyFrom(h.make_node("MatMul", [x, name], list(node.output)))
    return reference


def case(kind, root, projection_pairs=2, *, width=256, rows=1):
    types = {}
    rng = np.random.default_rng(73)
    nodes, weights, facts = [], [], {}
    width = 32 if kind == "ShortConv" else width
    shape = [1, 5, width] if kind == "ShortConv" else [rows, width]
    feeds = {"x": shape}

    def init(name, data):
        weights.append(numpy_helper.from_array(np.asarray(data), name))
        return name

    def emit(op, inputs, name, dims, **attrs):
        nodes.append(h.make_node(op, inputs, [name], **attrs))
        facts[name] = dims
        return name

    def block_scales(rows):
        # Different row and block multipliers expose incorrect scale strides.
        row, block = np.indices((rows, width // 32))
        return ((1 + (3 * row + block) % 4) / 256).astype("<f4")

    def project(x, name, n=width):
        # Q8_0 blocks store an fp16 scale followed by 32 signed bytes.
        packed = rng.integers(-8, 9, size=(n, width // 32, 34), dtype=np.int8).view(
            np.uint8
        )
        packed[:, :, :2] = block_scales(n).astype("<f2").view(np.uint8).reshape(n, -1, 2)
        weight = init(name + "_weight", packed)
        return emit(
            "BlockQuantizedMatMul",
            [x, weight],
            name,
            shape[:-1] + [n],
            domain=DOMAIN,
            K=width,
            N=n,
            format="gguf:q8_0",
            activation_arithmetic="float32",
            block_layout_version=1,
        )

    if kind in PORTABLE:
        feeds = {"x": [16, 64]}
        shape = [16, width]
        w = init("w", rng.uniform(-0.125, 0.125, (64, width)).astype("<f4"))
        bias = init("bias", rng.uniform(-1, 1, width).astype("<f4"))
        mm = emit("MatMul", ["x", w], "mm", shape)
        y = emit("Add", [mm, bias], "biased", shape)
        outputs = [emit("Relu", [y], "y", shape) if kind.endswith("+Relu") else y]
    elif kind in ("ChannelGeluAndGuardedSwish", "ChannelTanhGelu"):
        emit("Add", ["x", init("b", np.ones(width, "<f4"))], "a", shape)
        attrs = {"approximate": "tanh"} if kind == "ChannelTanhGelu" else {}
        outputs = [emit("Gelu", ["a"], "y", shape, **attrs)]
    elif kind == "GuardedSwish":
        types["mask"] = TensorProto.BOOL
        emit("Equal", ["x", init("neg_inf", np.float32(-np.inf))], "mask", shape)
        emit("Swish", ["x"], "sw", shape, alpha=0.75)
        outputs = [emit("Where", ["mask", init("zero", np.float32(0)), "sw"], "y", shape)]
    elif kind.startswith("Residual"):
        feeds["r"] = shape
        layer = kind.startswith("ResidualLayer")
        count = int(kind[-1]) if layer else (1 if kind == "ResidualRmsBias" else 2)
        biased = kind == "ResidualRmsBias" or (layer and count in (2, 4))
        emit("Add", ["x", "r"], "partial" if biased else "sum", shape)
        if biased:
            emit("Add", ["partial", init("bias", rng.normal(size=width).astype("<f4"))], "sum", shape)
        inputs = ["sum", init("scale", np.ones(width, "<f4"))]
        if layer and count > 1:
            inputs.append(init("beta", np.full(width, 0.25, "<f4")))
        outputs = ["y"]
        facts["y"] = shape
        if count >= 3:
            outputs.extend(["mean", "inv"])
            facts.update(mean=[1, 1], inv=[1, 1])
        op = "LayerNormalization" if layer else "RMSNormalization"
        nodes.append(h.make_node(op, inputs, outputs))
        if count in (2, 4):
            outputs.append("sum")
    elif kind in ("PairwiseDistance", "PairwiseSquaredDistance"):
        feeds = {"x": [2, 8], "b": [3, 8]}
        emit("Unsqueeze", ["x", init("i", [1])], "u", [2, 1, 8])
        emit("Unsqueeze", ["b", init("j", [0])], "v", [1, 3, 8])
        emit("Sub", ["u", "v"], "delta", [2, 3, 8])
        op = "ReduceL2" if kind == "PairwiseDistance" else "ReduceSumSquare"
        outputs = [emit(op, ["delta", init("d", [2])], "y", [2, 3], keepdims=0)]
        types.update(dict.fromkeys([*feeds, *facts], 11))
    elif kind == "AttentionLogNormalizer":
        dims = [1, 1, 4, 4]
        feeds = dict.fromkeys(("q", "k", "v"), dims)
        nodes.append(
            h.make_node(
                "Attention",
                list(feeds),
                ["y", "pk", "pv", "scores"],
                qk_matmul_output_mode=2,
            )
        )
        facts.update(dict.fromkeys(("y", "pk", "pv", "scores"), dims))
        emit("ReduceLogSumExp", ["scores", init("axes", [3])], "z", [1, 1, 4, 1])
        outputs = ["z", "y"]
    elif kind == "StorageAttention":
        dims = [1, 1, 4, 8]
        feeds = dict.fromkeys(("q", "k", "v"), dims)
        types.update(k=10, v=10)
        for name in ("k", "v"):
            emit("Cast", [name], name + "32", dims, to=1)
        outputs = [emit("Attention", ["q", "k32", "v32"], "y", dims)]
    elif kind == "Embedding":
        feeds = {"idx": [3]}
        types.update(idx=7, rows=2, data=2, zero=2)
        init("table", rng.integers(0, 256, (8, 16), dtype=np.uint8))
        init("scales", np.full((8, 2), 0.125, "<f4"))
        emit("Gather", ["table", "idx"], "rows", [3, 16])
        emit("Unpack", ["rows", init("length", np.int64(32))], "data", [3, 32], bits=4)
        emit("Gather", ["scales", "idx"], "s", [3, 2])
        emit("Expand", [init("mid", np.uint8(8)), init("dims", [3, 2])], "zero", [3, 2])
        outputs = [
            emit(
                "DequantizeLinear",
                ["data", "s", "zero"],
                "y",
                [3, 32],
                axis=-1,
                block_size=16,
            )
        ]
    elif kind == "SegmentedAttention":
        feeds = {"q": [4, 8], "k": [4, 8], "v": [4, 8], "cu": [3]}
        types.update(cu=6, count=6, seq=6, col=6, flags=9, ints=6, seg=6, s=6, mask=9)
        init("a", [1])
        init("z", [0])
        emit("Gather", ["cu", init("last", np.int64(-1))], "count", [])
        emit(
            "Range",
            [init("start", np.int32(0)), "count", init("step", np.int32(1))],
            "seq",
            [4],
        )
        emit("Unsqueeze", ["seq", "a"], "col", [4, 1])
        emit("Less", ["col", "cu"], "flags", [4, 3])
        emit("Cast", ["flags"], "ints", [4, 3], to=6)
        emit("ReduceSum", ["ints", "a"], "seg", [4], keepdims=0)
        emit("Unsqueeze", ["seg", "a"], "s", [4, 1])
        emit("Equal", ["s", "seg"], "mask", [4, 4])
        for name in ("q", "k", "v"):
            emit("Unsqueeze", [name, "z"], name + "3", [1, 4, 8])
        emit(
            "Attention",
            ["q3", "k3", "v3", "mask"],
            "out",
            [1, 4, 8],
            q_num_heads=1,
            kv_num_heads=1,
        )
        outputs = [emit("Squeeze", ["out", "z"], "y", [4, 8])]
    elif kind == "ConvBatchNormActivation":
        feeds = {"x": [1, 4, 8, 8]}
        emit(
            "Conv",
            ["x", init("w", rng.normal(size=(4, 4, 1, 1)).astype("<f4"))],
            "c",
            feeds["x"],
        )
        params = [
            init(f"p{i}", np.full(4, v, "<f4"))
            for i, v in enumerate((1.0, 0.1, 0.25, 1.0))
        ]
        # Share parameters across the dependency edge and expose both results.
        y = emit("BatchNormalization", ["c", *params], "y", feeds["x"])
        emit("Conv", [y, "w"], "c2", feeds["x"])
        emit("BatchNormalization", ["c2", *params], "bn2", feeds["x"])
        outputs = [y, emit("Relu", ["bn2"], "y2", feeds["x"])]
    elif kind == "SiblingProjectionMerge":
        outputs = []
        for name in ("a", "b"):
            weight = init(name + "_w", rng.normal(size=(width, 32)).astype("<f4"))
            emit("MatMul", ["x", weight], name, [1, 32])
            outputs.append(emit("Relu", [name], name + "_out", [1, 32]))
        for name in ("c", "d"):
            weight = init(name + "_w", rng.normal(scale=0.125, size=(32, 16)).astype("<f4"))
            emit("MatMul", [outputs[0], weight], name, [1, 16])
            outputs.append(emit("Relu", [name], name + "_out", [1, 16]))
    elif kind in ("Projection", "MatMulNBitsBias"):

        def nbits(name):
            packed = init(
                name + "_w", rng.integers(0, 256, (32, 8, 16), dtype=np.uint8)
            )
            scale = init(name + "_s", block_scales(32))
            return emit(
                "MatMulNBits",
                ["x", packed, scale],
                name,
                [1, 32],
                domain=DOMAIN,
                K=width,
                N=32,
                bits=4,
                block_size=32,
            )

        if kind == "Projection":
            outputs = [
                emit("SwiGLU", [nbits(f"a{i}"), nbits(f"b{i}")], f"y{i}", [1, 32])
                for i in range(projection_pairs)
            ]
        else:
            outputs = [
                emit(
                    "Add", [nbits("a"), init("bias", np.ones(32, "<f4"))], "y", [1, 32]
                )
            ]
    elif kind == "ShortConv":
        feeds["past"] = [1, width, 2]
        project("x", "bcx", 3 * width)
        for i, name in enumerate(("b", "c", "v")):
            emit(
                "Slice",
                [
                    "bcx",
                    init(name + "_start", [i * width]),
                    init(name + "_end", [(i + 1) * width]),
                    init(name + "_axis", [-1]),
                ],
                name,
                shape,
            )
        emit("Mul", ["b", "v"], "bv", shape)
        emit("Transpose", ["bv"], "t", [1, width, 5], perm=[0, 2, 1])
        init("filter", rng.uniform(-0.25, 0.25, (width, 1, 3)).astype("<f4"))
        nodes.append(
            h.make_node(
                "CausalConvWithState",
                ["t", "filter", "", "past"],
                ["raw", "present"],
                dilation=1,
                activation="none",
            )
        )
        facts.update(raw=[1, width, 5], present=feeds["past"])
        emit("Transpose", ["raw"], "back", shape, perm=[0, 2, 1])
        emit("Mul", ["c", "back"], "gated", shape)
        outputs = [project("gated", "y"), "present"]
    elif kind == "Sibling":
        outputs = [project("x", "b"), project("x", "a")][::-1]
    elif kind in ("SwiGlu", "SwiGluNoDown"):
        emit("SwiGLU", [project("x", "a"), project("x", "b")], "hidden", shape)
        outputs = [project("hidden", "y") if kind == "SwiGlu" else "hidden"]
    elif kind == "Bias":
        bias = init("bias", rng.normal(size=width).astype("<f4"))
        outputs = [emit("Add", [project("x", "a"), bias], "y", shape)]
    else:
        op = "Swish" if kind == "EpilogueSwish" else "Gelu"
        attrs = {"approximate": "tanh"} if kind == "EpilogueTanh" else {}
        outputs = [emit(op, [project("x", "a")], "y", shape, **attrs)]

    def tensor(name, dims):
        return h.make_tensor_value_info(name, types.get(name, 1), dims)

    graph = h.make_graph(
        nodes,
        kind,
        [tensor(k, v) for k, v in feeds.items()],
        [tensor(k, facts[k]) for k in outputs],
        weights,
        value_info=[tensor(k, v) for k, v in facts.items() if k not in outputs],
    )
    model = root / f"{kind}.onnx"
    # export-precision: synthetic operator probes require the original operand dtypes
    proto = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 29), h.make_opsetid(DOMAIN, 1)],
        ir_version=10,
    )
    # export-precision: Synthetic operator checks preserve the explicitly selected test dtype.
    save(proto, model)
    args = ["--model", str(model)]
    arrays = {}
    for name, dims in feeds.items():
        path = root / name
        if name == "idx":
            arrays[name] = np.array([2, 1, 5], dtype="<i8")
        elif name == "cu":
            arrays[name] = np.array([0, 2, 4], dtype="<i4")
        else:
            dtype = {10: "<f2", 11: "<f8"}.get(types.get(name), "<f4")
            arrays[name] = rng.uniform(-1, 1, dims).astype(dtype)
        if kind == "GuardedSwish":
            # The Where branch must repair the otherwise undefined -inf * 0.
            arrays[name][0, :3] = [-np.inf, -2.0, 2.0]
        arrays[name].tofile(path)
        args.extend(["--input", f"{name}={path}"])
    # Only the masked intermediate is undefined. reference_args rejects
    # any non-finite final value, including an incorrectly routed guard.
    with np.errstate(invalid="ignore" if kind == "GuardedSwish" else "warn"):
        args.extend(reference_args(reference_model(proto), arrays, root))
    return args


def rule_key(kind):
    if kind in VARIANTS:
        kind = VARIANTS[kind][0]
    if kind in PORTABLE:
        return f"shared/OpFusion.{kind}"
    if kind in PACKED:
        return f"cpu/CpuBlockQuantized{kind}Fusion"
    return f"cpu/Cpu{kind}" + ("" if kind == "SiblingProjectionMerge" else "Fusion")


def disabled_plan(kind, inputs):
    # Exact ablation leaves smaller fusions eligible. Otherwise every
    # source operator must survive, including repeated nodes and domains.
    if kind in PORTABLE:
        return PORTABLE[kind][1]
    source = load(inputs[inputs.index("--model") + 1]).graph
    ops = [f"{node.domain}::{node.op_type}" for node in source.node]
    if kind in ("SwiGlu", "SwiGluNoDown"):
        return [f"{DOMAIN}::BlockQuantizedMultiMatMul", *ops[2:]]
    return ops


def measure(args, inputs, kind, bench, *, siblings=False, workers=None):
    key = rule_key(kind)
    if kind in VARIANTS:
        ops = [VARIANTS[kind][1]]
    elif kind in PORTABLE:
        ops = [PORTABLE[kind][0]]
    else:
        ops = [PACKED[kind]] if kind in PACKED else OTHER[kind]
    plan = [op if "::" in op else f"{DOMAIN}::{op}" for op in ops]
    if kind == "Projection":
        plan *= args.projection_pairs
    expected_control = disabled_plan(kind, inputs)
    if siblings:
        # At a short-row Q8 boundary the original disabled arm becomes
        # the active program. Disable its own rule to check the next tier.
        key = rule_key("Sibling")
        plan = expected_control
        expected_control = [f"{DOMAIN}::{MATMUL}"] * 2 + plan[1:]
    env = os.environ.copy()
    if workers is not None:
        env["NXRT_CPU_TASK_THREADS"] = str(workers)
    env["NXRT_PROJECTION_FUSION"] = str(int(kind == "Projection"))
    env["ONNX_RT_SIBLING_MERGE"] = str(int(kind == "SiblingProjectionMerge"))
    # The Q8 SwiGLU fixture differs by 3.08e-5 on the original 2193f8391
    # kernels. Keep the CLI absolute default for it and zero relative slack.
    atol = "1e-4" if kind == "SwiGlu" else "1e-5"
    cmd = [
        bench,
        "ablate",
        "--ep",
        "cpu",
        "--exact",
        "--verify-reload",
        "--fusion",
        key,
        "--atol",
        atol,
        "--rtol",
        "0",
        *inputs,
    ]
    if args.baseline_bench or args.repeat > 1:
        cmd.append("--output-digest")
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "15"])
    else:
        cmd.append("--verify-only")
    result = subprocess.run(
        cmd, env=env, text=True, stdout=subprocess.PIPE, check=False
    )
    if result.returncode:
        raise SystemExit(f"{key} exited {result.returncode}\n{result.stdout}")
    active, control, replay = map(json.loads, result.stdout.splitlines())
    if args.runs and active["profile"] != "release":
        raise ValueError("timed CPU evidence requires a release nxrt-bench")
    counts = [
        (row["stats"][key]["changed"], row["stats"][key]["skipped"])
        for row in (active, control)
    ]
    if (
        control["status"] != ("ok" if args.runs else "verified")
        or replay["status"] != "reloaded"
        or replay["plan"] != plan
        or replay["outputs"] != inputs.count("--reference-output")
        or replay["bytes"] < 1
        or active["plan"] != plan
        or active["plan"] == control["plan"]
        or control["plan"] != expected_control
        or control["observed_rules"] != [key]
        or set(control["reference_max_abs"]) != {"default", "disabled"}
        or counts != [(1, 0), (0, 1)]
    ):
        raise SystemExit(
            f"{key} failed verification {counts} {active['plan']} {control['plan']} {control['status']}"
            f" expected {plan} vs {expected_control}"
        )
    evidence = (active["plan"], control["plan"], replay["outputs"],
                active["stats"][key], control["stats"][key], control["max_abs"], active["profile"])
    return control, evidence


def check(args, root, kind):
    order = "ABBA" if args.baseline_bench else "B" * args.repeat
    inputs = case(kind, root, args.projection_pairs)
    # Exercise the long rule even on small ARM runners. The separate
    # selection sweep covers the worker-dependent choice of program.
    workers = None
    if kind in ("SwiGlu", "SwiGluNoDown") and platform.machine().lower() in ("arm64", "aarch64"):
        workers = 8
    trials = [measure(args, inputs, kind, args.baseline_bench if arm == "A" else args.bench,
                      workers=workers)
              for arm in order]
    control, evidence = trials[0]
    plan, disabled, outputs, _, _, error, profile = evidence
    row = {"case": kind, "rule": rule_key(kind), "profile": profile, "plan": plan, "control": disabled,
               "reloaded_outputs": outputs, "max_abs": error}
    if workers is not None:
        row["workers"] = workers
    row["reference_max_abs"] = control["reference_max_abs"]
    if args.baseline_bench or args.repeat > 1:
        if any(trace != evidence for _, trace in trials[1:]):
            raise RuntimeError("build profile, plan, rule counts, output count or maximum error changed")
        rows = [result for result, _ in trials]
        if args.baseline_bench:
            row.update(paired_timings(rows, order, outputs))
            for key in ("default_startup", "disabled_startup"):
                row[key] = [result[key] for result in rows]
        else:
            row.update(repeated_timings(rows, args.runs, outputs))
    elif args.runs:
        if "kernel_cache" in control:
            row["kernel_cache"] = control["kernel_cache"]
        for key in ("default_startup", "disabled_startup", "default_ms", "disabled_ms"):
            row[key] = control[key]
    print(json.dumps(row), flush=True)


def check_q8_selection(args, root):
    # Never send a plan change through the same-plan speedup calculator.
    # Compare each arm to its own repeat, then bridge the shared program.
    for kind in ("SwiGlu", "SwiGluNoDown"):
        for width, rows, workers in [
            (96, 1, 1), (128, 1, 1), (256, 1, 1), (512, 1, 1),
            (256, 2, 1), (256, 1, 2), (256, 7, 2), (256, 8, 2),
            (256, 2, 4), (128, 4, 4), (256, 1, 8),
        ]:
            inputs = case(kind, root, width=width, rows=rows)
            prefer = width >= 128 and ((workers <= 2 and rows < 8) or (workers <= 4 and rows <= 2))
            order = "ABBABAAB" if args.baseline_bench else "B"
            trials = {"A": [], "B": []}
            evidence = {}
            for arm in order:
                result, trace = measure(
                    args, inputs, kind, args.baseline_bench if arm == "A" else args.bench,
                    siblings=prefer and arm == "B", workers=workers,
                )
                if trace != evidence.setdefault(arm, trace):
                    raise RuntimeError(f"{kind} changed plans or counters within arm {arm}")
                trials[arm].append(result)
            report = {
                "case": kind, "width": width, "rows": rows, "workers": workers,
                "order": order, "plans": {k: v[:2] for k, v in evidence.items()},
                "reference_max_abs": {k: v[0]["reference_max_abs"] for k, v in trials.items() if v},
            }
            if args.baseline_bench:
                before, after = (paired_outputs(trials[k], 1) for k in "AB")
                if prefer:
                    if before["disabled_output_sha256"] != after["default_output_sha256"]:
                        raise RuntimeError("selected output differs from prior sibling control")
                elif before != after or evidence["A"] != evidence["B"]:
                    raise RuntimeError("a non-selected plan or output changed")
            if args.runs:
                report["warm_us"] = {
                    k: [[t["default_ms"] * 1000, t["disabled_ms"] * 1000] for t in v]
                    for k, v in trials.items() if v
                }
            print(json.dumps(report), flush=True)


def check_feedback(bench, root):
    # Exact arithmetic, with different input values on each call. Reusing
    # the original state or repeating frame zero must fail at frame one.
    def port(name):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

    graph = h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["mm"]), h.make_node("Add", ["mm", "bias"], ["y"])],
        "feedback", [port("x"), port("bias")], [port("y")],
        [numpy_helper.from_array(np.eye(4, dtype="<f4"), "w")], value_info=[port("mm")],
    )
    model = root / "feedback.onnx"
    # export-precision: Synthetic operator checks preserve the explicitly selected test dtype.
    save(h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=12), model)
    manifest = root / "feedback.json"
    frames = []
    for i, value in enumerate([1, 3, 6]):
        np.full(4, i + 1, "<f4").tofile(root / f"bias{i}")
        np.full(4, value, "<f4").tofile(root / f"y{i}")
        frames.append({"inputs": {"bias": f"bias{i}"} if i else {}, "outputs": {"y": f"y{i}"}})
    np.zeros(4, "<f4").tofile(root / "seed")
    spec = {"state": {"x": "y"}, "frames": frames}
    manifest.write_text(json.dumps(spec))
    cmd = [bench, "ablate", "--ep", "cpu", "--fusion", rule_key("MatMul+Bias"),
           "--model", model, "--exact", "--verify-only", "--verify-reload",
           "--input", f"x={root / 'seed'}", "--input", f"bias={root / 'bias0'}", "--feedback", manifest]
    _, control, replay = map(json.loads, subprocess.check_output(cmd, text=True).splitlines())
    if control["status"] != "verified" or replay["status"] != "reloaded" or any(
        row["feedback_steps"] != 3 for row in (control, replay)
    ):
        raise ValueError("incomplete feedback qualification")
    for key, change, error in [
        ("outputs", {"y": "y0"}, "feedback frame 2 output 0"),
        ("inputs", {"x": "seed"}, "cannot replace feedback input x"),
        ("outputs", {}, "missing output y"),
    ]:
        saved = frames[-1][key]
        frames[-1][key] = change
        manifest.write_text(json.dumps(spec))
        frames[-1][key] = saved
        run = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if not run.returncode or error not in run.stderr:
            raise ValueError(f"missing feedback rejection {error}: {run.stderr}")


def reject_bad_references(bench, root):
    # Both outputs have the same shape. Names must catch swaps even before
    # arithmetic, and a bad second output must prevent timing either arm.
    kind = "ResidualNormalization"
    args = case(kind, root)
    cmd = [bench, "ablate", "--ep", "cpu", "--fusion", rule_key(kind),
           "--exact", "--runs", "1", *args[:-4]]
    first, second = args[-3], args[-1]

    def reject(paths, expected):
        flags = [arg for path in paths for arg in ("--reference-output", path)]
        run = subprocess.run(cmd + flags, capture_output=True, text=True, check=False)
        if run.returncode == 0 or expected not in run.stderr or '"default_ms"' in run.stdout:
            raise SystemExit(f"invalid reference was not rejected as expected: {run.stderr} {run.stdout}")

    reject([first], "one --reference-output")
    reject([second, first], "inline raw_data")
    wrong = TensorProto.FromString(Path(second).read_bytes())
    wrong.float_data.append(0.)
    Path(second).write_bytes(wrong.SerializeToString())
    reject([first, second], "inline raw_data")
    wrong.ClearField("float_data")
    wrong.raw_data = bytes(len(wrong.raw_data))
    Path(second).write_bytes(wrong.SerializeToString())
    reject([first, second], "enabled path differs from --reference-output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--repeat", type=int, default=1, help="fresh bench processes per case")
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--baseline-bench", help="compare baseline A to --bench B in ABBA order")
    parser.add_argument("--projection-pairs", type=int, default=2,
                        help="independent packed gate/up pairs in the Projection fixture")
    parser.add_argument("--q8-selection", action="store_true",
                        help="check AArch64 FP16+dotprod worker selection against a pre-policy baseline")
    options = parser.parse_args()
    if options.repeat < 1 or (options.repeat > 1 and (
            options.runs <= 0 or options.baseline_bench or options.q8_selection)):
        parser.error("use positive --repeat with a single timed build and standard cases")
    if options.runs < 0:
        parser.error("--runs must be nonnegative")
    if options.projection_pairs < 1:
        parser.error("--projection-pairs must be positive")
    if options.baseline_bench and options.runs <= 0:
        parser.error("paired timings require positive --runs")
    if options.q8_selection:
        with tempfile.TemporaryDirectory() as directory:
            check_q8_selection(options, Path(directory))
        raise SystemExit(0)
    listing = subprocess.check_output(
        [options.bench, "ablate", "--ep", "cpu", "--list"], text=True
    )
    registered = {
        "cpu/" + row["rule"]
        for row in map(json.loads, listing.splitlines())
        if row["owner"] == "cpu" and row["group"] == "private"
    }
    cases = {rule_key(k) for k in (*PACKED, *OTHER)}
    if registered != cases:
        raise SystemExit(f"CPU private fixture mismatch {sorted(registered ^ cases)}")
    with tempfile.TemporaryDirectory() as directory:
        if not options.runs:
            reject_bad_references(options.bench, Path(directory))
            check_feedback(options.bench, Path(directory))
        failures = []
        for rule in (*PACKED, *OTHER, *PORTABLE, *VARIANTS):
            try:
                check(options, Path(directory), rule)
            except (SystemExit, RuntimeError, KeyError, ValueError) as exc:
                failures.append(f"{rule}: {exc}")
        if failures:
            raise SystemExit("\n".join(failures))
