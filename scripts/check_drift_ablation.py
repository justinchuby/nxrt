"""Exercise Drift source rewrites and Metal compiler controls independently."""

import argparse
import json
import math
import os
import random
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ablation_outputs import paired_timings, reference_args, repeated_timings
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save

# Wire name, source rewrite, physical selector. ProjectedGLU shares SplitGLU's controls.
RULES = {
    "GroupNormSwish": ("DriftGroupNormSwish", None),
    "FusedMatMul": ("TransposeMatMulFusion", None),
    "CastInt64View": ("MLDriftFuseCastViews", None),
    "CompareSelect": ("MLDriftFuseCompareSelect", None),
    "Region": ("MLDriftFuseRegions", None),
    "SigmoidMul": ("MLDriftFuseSigmoidMul", None),
    "HalfConv": ("HalfConvFusion", None),
    "PairwiseDistance": ("DriftPairwiseDistance", None),
    "PackedRows": ("DriftPackedRows", None),
    "SumSquares": (None, "DriftL2Square"),
    "PermutedGate": (None, "DriftPermutedGate"),
    "Snake": (None, "DriftSnake"),
    "PackedSwiGLU": ("DriftPackedSwiGluFusion", "DriftPackedSwiGlu"),
    "Q8SwiGLURouter": ("DriftSwiGluRouterFusion", "DriftSwiGluRouter"),
    "Q8GatedProjection": ("DriftQ8GateFusion", "DriftQ8ScalarGate"),
    "Q8ProjectionPair": ("DriftQ8PairFusion", "DriftParallelPacked"),
    "Q8HalfPair": ("DriftQ8HalfFusion", "DriftQ8HalfPair"),
    "Q8SplitGate": ("DriftQ8SplitFusion", "DriftQ8SplitGate"),
    "Q8QKVGatedProjection": ("DriftQ8QkvFusion", "DriftQkv"),
    "ProjectionPair": ("DriftProjectionPair", "DriftOrderedMatMuls"),
    "GatedRMS": ("DriftGatedRmsFusion", "DriftGatedRms"),
    "RotaryLayout": ("DriftRotaryFusion", "DriftRotaryLayout"),
    "RotaryRmsPair": ("DriftRotaryFusion", "DriftRotaryRms"),
    "FlatStreamRMS": ("DriftStreamRmsFusion", "DriftFlatStreamRms"),
    "ResidualAddRMS": ("DriftStreamRmsFusion", "DriftResidualAddRms"),
    "ConditionedNgramGate": ("DriftNgramGateFusion", "DriftConditionedNgramGate"),
    "NgramIndex": ("DriftNgramIndexFusion", "DriftNgramHash"),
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
        self.rng = random.Random(6859)
        self.source, self.physical = RULES[op]
        self.plugin_only = None
        self.tail = []
        self.wire_ops = {}

    def feed(self, name, shape, dtype, values=None):
        self.inputs.append(h.make_tensor_value_info(name, dtype, shape))
        if values is None:
            values = ((np.arange(math.prod(shape)) * 37 % 151).astype("<f4") - 75) / 83
        if dtype == T.BFLOAT16:
            # Round each FP32 value to nearest even before writing its high word.
            bits = values.astype("<f4").view("<u4")
            data = ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")
        else:
            data = np.asarray(values, dtype={T.FLOAT: "<f4", T.FLOAT16: "<f2", T.INT64: "<i8", T.UINT8: "u1"}[dtype])
        self.data[name] = data.reshape(shape)
        return name

    def constant(self, values):
        name = f"const{len(self.constants)}"
        scalar = isinstance(values, int)
        self.constants.append(h.make_tensor(name, T.INT64, [] if scalar else [len(values)],
                                            [values] if scalar else values))
        return name

    def emit(self, op, args, name, dims, dtype, *, result=False, **attrs):
        self.nodes.append(h.make_node(op, args, [name], **attrs))
        (self.outputs if result else self.info).append(h.make_tensor_value_info(name, dtype, dims))
        return name

    def fp(self, name, shape, bound=0.125):
        return self.feed(name, shape, T.FLOAT, [self.rng.uniform(-bound, bound)
                                               for _ in range(math.prod(shape))])

    def linear(self, key, k, n, *, bits=8, prefix=(1, 1), result=False, bank=None):
        # GGUF Q4_0 / Q8_0. Retain the scale word and signed payload bytes.
        w = bank
        if w is None:
            blocks = b"".join(struct.pack("<e", 1 / 256) + self.rng.randbytes(bits * 4)
                              for _ in range(n * (k // 32)))
            w = self.feed("w" + key, [len(blocks)], T.UINT8, np.frombuffer(blocks, dtype="u1"))
        d = self.emit("DequantizePacked", [w], "d" + key, [n, k], T.FLOAT,
                      format=f"gguf:q{bits}_0", shape=[n, k])
        t = self.emit("Transpose", [d], "t" + key, [k, n], T.FLOAT)
        self.emit("MatMul", ["x", t], key, [*prefix, n], T.FLOAT, result=result)

    def bias(self, key, shape, first=False):
        bias = self.fp("b" + key, [shape[-1]])
        self.emit("Add", [bias, key] if first else [key, bias], "y" + key, shape, T.FLOAT, result=True)

    def reshape(self, arg, name, shape, result=False):
        return self.emit("Reshape", [arg, self.constant(shape)], name, shape, T.FLOAT, result=result)

    def slice(self, arg, name, start, end, shape, result=False):
        args = [arg, self.constant([start]), self.constant([end]), self.constant([-1])]
        return self.emit("Slice", args, name, shape, T.FLOAT, result=result)

    def write(self, path):
        graph = h.make_graph(self.nodes, self.name, self.inputs, self.outputs,
                             initializer=self.constants, value_info=self.info)
        imports = [h.make_opsetid("", 29)]
        if self.source is None:
            imports.append(h.make_opsetid("pkg.nxrt._private.drift", 1))
        # export-precision: Synthetic ablations require the exact typed ports of each kernel.
        model = h.make_model(graph, opset_imports=imports, ir_version=12)
        save(model, path)
        return model


def region_calls():
    c = Case("CastInt64View", "insert")
    x = c.feed("x", [2, 3], T.INT64, [-4, 20, 0, 5, 1, -9])
    view = c.emit("Unsqueeze", [x, c.constant([1])], "v", [2, 1, 3], T.INT64)
    c.emit("Cast", [view], "out", [2, 1, 3], T.FLOAT, to=T.FLOAT, result=True)
    yield c
    for op in ("Region", "CompareSelect"):
        c = Case(op, "repeated-port")
        # Both expanded results exceed the compact host predicate budget.
        a = c.feed("a", [33, 1], T.FLOAT, np.arange(33))
        b = c.feed("b", [1, 33], T.FLOAT, np.arange(33))
        test = c.emit("Equal", [a, b], "test", [33, 33], T.BOOL)
        c.emit("Where", [test, a, c.fp("fallback", [33, 33])], "out", [33, 33], T.FLOAT, result=True)
        yield c
    for slot in (0, 1):
        c = Case("SigmoidMul", str(slot))
        # A non-unit batch at rank five exceeds Region BHWC. The
        # specialized broadcast shader can fold the leading dimensions.
        shape = [2, 1, 1, 2, 3]
        x = c.fp("x", shape)
        inputs = [c.fp("other", [3])]
        inputs.insert(slot, c.emit("Sigmoid", [x], "gate", shape, T.FLOAT))
        c.emit("Mul", inputs, "out", shape, T.FLOAT, result=True)
        yield c
    for dtype, tag in [(T.FLOAT16, "fp16"), (T.BFLOAT16, "bf16")]:
        c = Case("HalfConv", tag)
        shape = [1, 4, 2, 3, 4]
        x = c.feed("x", shape, T.FLOAT, np.arange(96) % 8 / 8)
        dims = [4, 4, 1, 1, 1]
        w = c.feed("w", dims, dtype, (np.arange(16) % 7 - 3) / 8)
        weight = c.emit("Cast", [w], "weight", dims, T.FLOAT, to=T.FLOAT)
        c.emit("Conv", [x, weight], "out", shape, T.FLOAT, result=True)
        yield c


def source_calls():
    for op in ("ReduceL2", "ReduceSumSquare"):
        c = Case("PairwiseDistance", op)
        x = c.fp("x", [3, 5])
        y = c.fp("y", [4, 5])
        a = c.emit("Unsqueeze", [x, c.constant([1])], "a", [3, 1, 5], T.FLOAT)
        b = c.emit("Unsqueeze", [y, c.constant([0])], "b", [1, 4, 5], T.FLOAT)
        diff = c.emit("Sub", [a, b], "diff", [3, 4, 5], T.FLOAT)
        c.emit(op, [diff, c.constant([2])], "out", [3, 4], T.FLOAT, keepdims=0, result=True)
        yield c
    for bits in (2, 4, 8):
        for explicit in (True, False):
            c = Case("PackedRows", f"{bits}-{'explicit' if explicit else 'midpoint'}")
            idx = c.feed("indices", [3], T.INT64, [2, 0, 2])

            def rows(name, count, *, bits=bits, c=c, idx=idx):
                size = (count * bits + 7) // 8
                c.constants.append(h.make_tensor(name, T.UINT8, [3, size], c.rng.randbytes(3 * size), raw=True))
                data = c.emit("Gather", [name, idx], name + "_rows", [3, size], T.UINT8)
                return c.emit("Unpack", [data, c.constant(count)], name + "_unpacked", [3, count], T.UINT8, bits=bits)

            values = rows("packed", 36)
            c.constants.append(h.make_tensor("scales", T.FLOAT, [3, 3], [0.125, 0.25, 0.5, 0.25, 0.5, 1., 0.5, 1., 2.]))
            scale = c.emit("Gather", ["scales", idx], "scale", [3, 3], T.FLOAT)
            if explicit:
                zero = rows("zeros", 3)
            else:
                c.constants.append(h.make_tensor("mid", T.UINT8, [], [1 << (bits - 1)]))
                shape = c.emit("Shape", [scale], "size", [2], T.INT64)
                zero = c.emit("Expand", ["mid", shape], "zeros", [3, 3], T.UINT8)
            c.emit("DequantizeLinear", [values, scale, zero], "out", [3, 36], T.FLOAT, axis=-1, block_size=16, result=True)
            yield c


def immutable_calls():
    domain = "pkg.nxrt._private.drift"
    for axis in (-1, 3):
        c = Case("SumSquares", f"axis{axis}")
        # Dyadic values make the ablation exact even with different reduction trees.
        x = c.feed("x", [1, 1, 3, 128], T.FLOAT, (np.arange(384) % 13 - 6) / 8)
        c.emit(c.op, [x, c.constant([axis])], "sum", [1, 1, 3, 1], T.FLOAT,
               result=True, domain=domain)
        yield c
    for variant in ("direct", "empty", "flat"):
        c = Case("PermutedGate", variant)
        shape = [1, 1, 6, 8]
        gate = c.fp("gate", [1, 1, 2, 3, 8])
        data = c.fp("data", shape)
        ports = [gate, data, c.constant(shape)]
        if variant == "flat":
            ports.append(c.constant([1, 1, -1]))
        elif variant == "empty":
            ports.append("")
        c.emit(c.op, ports, "out", shape, T.FLOAT, result=True, domain=domain)
        yield c


def terminal_math(chained=False):
    # A serialized private input has no source rewrite to disable.
    # Keep each standard result public so none can be removed as dead.
    c = Case("Snake", "chain" if chained else "terminal")
    shape = [1, 2, 3, 5]
    x = c.feed("x", shape, T.FLOAT, np.arange(1, 31, dtype="<f4") % 7 / 4 + 0.25)
    zero = c.feed("phase", [1, 1, 1, 5], T.FLOAT, np.zeros(5))
    gain = c.feed("gain", [1, 1, 1, 5], T.FLOAT, np.ones(5))
    y = c.emit("Snake", [x, zero, gain], "y", shape, T.FLOAT, domain="pkg.nxrt._private.drift")
    scale = c.feed("scale", [5], T.FLOAT, np.full(5, 1.5))
    bias = c.feed("bias", [5], T.FLOAT, np.full(5, 0.25))
    axes, axis = c.constant([-1]), c.constant(-1)
    if chained:
        probabilities = c.emit("Softmax", [y], "probabilities", shape, T.FLOAT)
        y = c.emit("CumSum", [probabilities, axis], "prefix", shape, T.FLOAT)
    for op in ("ReduceSum", "ReduceProd", "ReduceMean", "ReduceMin", "ReduceMax",
               "ReduceSumSquare", "ReduceL2", "GlobalAveragePool", "CumSum", "CumProd",
               "Softmax", "LayerNormalization", "RMSNormalization"):
        inputs, dims = [y], shape
        if op.startswith("Reduce"):
            inputs, dims = [y, axes], [1, 2, 3, 1]
        elif op.startswith("Cum"):
            inputs.append(axis)
        elif op == "GlobalAveragePool":
            dims = [1, 2, 1, 1]
        elif op.endswith("Normalization"):
            inputs = [y, scale, bias] if op == "LayerNormalization" else [y, scale]
        c.emit(op, inputs, "out_" + op, dims, T.FLOAT, result=True)
    # Native wraps this singleton product in a serialized region before partitioning.
    c.wire_ops["::MatMul"] = "pkg.nxrt._private.drift::Region"
    weight = np.stack((np.arange(5), np.ones(5)), axis=1)
    c.emit("MatMul", [y, c.feed("w", [5, 2], T.FLOAT, weight)],
           "product", [1, 2, 3, 2], T.FLOAT, result=True)
    bank = c.feed("bank", [2, 5], T.FLOAT, weight.T)
    offset = c.feed("offset", [2], T.FLOAT, [0.25, -0.5])
    c.emit("Gemm", [y, bank, offset], "affine", [1, 2, 3, 2], T.FLOAT,
           transB=1, alpha=0.5, beta=2., result=True)
    return c


def group_swish():
    for dtype, tag in [(T.FLOAT16, "fp16"), (T.BFLOAT16, "bf16")]:
        for mode in ("plain", "dense", "channel", "reverse", "long"):
            c = Case("GroupNormSwish", f"{tag}-{mode}")
            shape = [2, 4, 1, 16385] if mode == "long" else [2, 4, 9, 17]
            x = c.feed("x", shape, dtype, (np.arange(math.prod(shape)) % 17 - 8) / 8)
            if mode != "plain":
                rhs = shape if mode == "dense" else [2, 4, 1, 1]
                r = c.feed("r", rhs, dtype, (np.arange(math.prod(rhs)) % 7 - 3) / 16)
                x = c.emit("Add", [r, x] if mode == "reverse" else [x, r], "sum", shape, dtype)
            w = c.feed("scale", [4], dtype, np.array([1., .5, -.75, 1.25]))
            b = c.feed("bias", [4], dtype, np.array([.25, -.375, .125, .5]))
            y = c.emit("GroupNormalization", [x, w, b], "norm", shape, dtype, num_groups=2, epsilon=1e-4)
            c.emit("Swish", [y], "out", shape, dtype, result=True, alpha=0.75)
            yield c


def transposed_products():
    for name, batch, rows, inner, cols, shared in [
        ("decode", [], 1, 64, 32, False),
        ("tail", [], 1, 67, 31, False),
        ("prefill", [], 4, 64, 32, False),
        ("batch", [3], 1, 67, 31, False),
        ("broadcast", [3], 1, 67, 31, True),
        ("batch-prefill", [2], 4, 67, 31, False),
        ("shared-prefill", [3], 4, 67, 31, True),
        ("tile", [], 32, 256, 128, False),
        ("wide", [], 128, 512, 256, False),
    ]:
        c = Case("FusedMatMul", name)
        rhs = [] if shared else batch
        # Small dyadic products and sums are exact regardless of reduction order.
        for key, shape in [("x", [*batch, rows, inner]), ("w", [*rhs, cols, inner])]:
            c.feed(key, shape, T.FLOAT, [c.rng.randint(-32, 32) / 64 for _ in range(math.prod(shape))])
        attrs = {"perm": [0, 2, 1]} if rhs else {}
        c.emit("Transpose", ["w"], "wt", [*rhs, inner, cols], T.FLOAT, **attrs)
        c.emit("MatMul", ["x", "wt"], "out", [*batch, rows, cols], T.FLOAT, result=True)
        # Only the plugin sees this raw decode pattern. The linked provider
        # has already replaced it with a standalone GraphOp before compilation.
        if not batch and rows == 1:
            c.plugin_only = "DriftDirectMatMul"
        yield c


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


def scatter_feedback(case, root, steps):
    """Carry actual K and V separately. Derive every full reference with NumPy."""
    state = {f"p{i}": f"y{i}" for i in range(2)}
    caches = [case.data[name].copy() for name in state]
    batch, _, capacity, _ = caches[0].shape
    rows = case.data["u0"].shape[2]
    frames = []
    for step in range(steps):
        inputs, outputs = {}, {}
        # The first invocation uses the same inputs as the single-call matrix.
        # Later invocations alternate interior, final and overwritten rows.
        positions = case.data.get("idx")
        if step and positions is not None:
            if case.op == "ScatterElementsPair":
                positions = np.full_like(positions, [-capacity, 1, -1, 1][(step - 1) % 4])
            elif case.name.endswith("-circular"):
                positions = np.array([capacity - 1 + step, 2**35 + capacity - step], dtype="<i8")
            else:
                ends = [0, capacity - rows]
                positions = np.array(ends if step % 2 else ends[::-1], dtype="<i8")
            inputs["idx"] = f"index-{step}.bin"
            positions.tofile(root / inputs["idx"])
        for side, cache in enumerate(caches):
            name = f"u{side}"
            update = case.data[name]
            if step:
                update = update + np.float32(step * (1 if side == 0 else -1))
                inputs[name] = f"{name}-{step}.bin"
                update.tofile(root / inputs[name])
            for b in range(batch):
                start = 0 if positions is None else int(positions.reshape(-1)[b % positions.size])
                for row in range(rows):
                    cache[b, :, (start + row) % capacity] = update[b, :, row]
            out = f"y{side}"
            outputs[out] = f"{out}-{step}.bin"
            cache.tofile(root / outputs[out])
        frames.append({"inputs": inputs, "outputs": outputs})
    manifest = root / "feedback.json"
    manifest.write_text(json.dumps({"state": state, "frames": frames}))


def packed_projections():
    for bits, router in [(4, False), (8, False), (8, True)]:
        c = Case("Q8SwiGLURouter" if router else "PackedSwiGLU", f"q{bits}")
        c.fp("x", [1, 1, 1024])
        for key in ("g", "u"):
            c.linear(key, 1024, 512, bits=bits)
        c.emit("SwiGLU", ["g", "u"], "y", [1, 1, 512], T.FLOAT, result=True)
        if router:
            c.fp("wr", [64, 1024])
            c.fp("ws", [1024, 1])
            c.emit("Transpose", ["wr"], "rt", [1024, 64], T.FLOAT)
            c.emit("MatMul", ["x", "rt"], "scores", [1, 1, 64], T.FLOAT, result=True)
            c.emit("MatMul", ["x", "ws"], "s", [1, 1, 1], T.FLOAT)
            c.emit("Sigmoid", ["s"], "gate", [1, 1, 1], T.FLOAT, result=True)
        yield c

    for style, rows in [("single", 1), ("multi", 8), ("heads", 1)]:
        c = Case("Q8GatedProjection", style)
        flat = [1, rows, 1024]
        if style == "heads":
            c.physical = "DriftQ8VectorGate"
            c.fp("tokens", [1, 8, 1, 128])
            c.fp("g", flat)
            c.emit("Transpose", ["tokens"], "tr", [1, 1, 8, 128], T.FLOAT, perm=[0, 2, 1, 3])
            c.reshape("tr", "flat", flat)
            c.emit("Mul", ["flat", "g"], "x", flat, T.FLOAT)
            c.linear("y", 1024, 512, result=True)
        else:
            c.fp("x", flat)
            c.fp("g", [1, rows, 1])
            c.linear("mm", 1024, 512, prefix=flat[:-1])
            c.emit("Mul", ["mm", "g"], "y", [1, rows, 512], T.FLOAT, result=True)
        yield c

    for style in ("plain", "biased", "visible", "shared-bias", "shared-bank"):
        c = Case("Q8ProjectionPair", style)
        if style == "visible":
            # The raw K is also public. Only the V bias can move inside the pair.
            c.tail = ["::Add"]
        c.fp("x", [1, 1024])
        for key in ("k", "v"):
            visible = key == "k" and style == "visible"
            bank = "wk" if style == "shared-bank" and key == "v" else None
            c.linear(key, 1024, 512, prefix=[1], result=visible or style == "plain", bank=bank)
            if style == "shared-bias" and key == "v":
                c.emit("Add", ["bk", "v"], "yv", [1, 512], T.FLOAT, result=True)
            elif style != "plain":
                c.bias(key, [1, 512], first=key == "v")
        c.outputs.reverse()
        yield c

    for style, dtype in [("fp16", T.FLOAT16), ("bf16-bias", T.BFLOAT16), ("both", T.FLOAT16)]:
        c = Case("Q8HalfPair", style)
        c.fp("x", [1, 1, 512])
        c.linear("q", 512, 2048, result=style != "both")
        c.feed("wh", [16, 512], dtype, np.array([c.rng.randint(-9, 9) / 16 for _ in range(8192)]))
        c.emit("Cast", ["wh"], "dh", [16, 512], T.FLOAT, to=T.FLOAT)
        c.emit("Transpose", ["dh"], "th", [512, 16], T.FLOAT)
        c.emit("MatMul", ["x", "th"], "h", [1, 1, 16], T.FLOAT, result=style == "fp16")
        if style == "both":
            c.bias("q", [1, 1, 2048], first=True)
        if style != "fp16":
            c.bias("h", [1, 1, 16], first=True)
        c.outputs.reverse()
        yield c

    c = Case("Q8HalfPair", "shared-input")
    c.fp("x", [512])
    c.linear("q", 512, 2048, prefix=[], result=True)
    c.feed("wh", [512, 512], T.FLOAT16, [c.rng.randint(-9, 9) / 16 for _ in range(512 * 512)])
    c.emit("Cast", ["wh"], "dh", [512, 512], T.FLOAT, to=T.FLOAT)
    c.emit("Transpose", ["dh"], "th", [512, 512], T.FLOAT)
    c.emit("MatMul", ["x", "th"], "h", [512], T.FLOAT)
    c.emit("Add", ["x", "h"], "yh", [512], T.FLOAT, result=True)
    c.outputs.reverse()
    yield c

    for style in ("split", "four", "biased", "shared-bias", "shared-bank"):
        split = style == "split"
        c = Case("Q8SplitGate" if split else "Q8QKVGatedProjection", style)
        c.fp("x", [1, 1, 1024])
        c.linear("proj", 1024, 2048)
        c.reshape("proj", "groups", [1, 1, 8, 256])
        for key, start in [("q", 0), ("gate", 128)]:
            c.slice("groups", key, start, start + 128, [1, 1, 8, 128], result=split or key == "q")
        if not split:
            c.reshape("gate", "g", [1, 1, 1024])
            c.emit("Sigmoid", ["g"], "sig", [1, 1, 1024], T.FLOAT, result=True)
            for key in ("k", "v"):
                bank = "wk" if style == "shared-bank" and key == "v" else None
                c.linear(key, 1024, 256, result=style == "four", bank=bank)
                if style == "shared-bias" and key == "v":
                    c.emit("Add", ["bk", "v"], "yv", [1, 1, 256], T.FLOAT, result=True)
                elif style != "four":
                    c.bias(key, [1, 1, 256])
        c.outputs.reverse()
        yield c


def gates():
    for rows in (1, 8):
        c = Case("ProjectionPair", str(rows))
        c.fp("x", [rows, 2048])
        for name, width in [("scores", 128), ("gate", 1)]:
            w = c.fp("w" + name, [width, 2048])
            t = c.emit("Transpose", [w], "t" + name, [2048, width], T.FLOAT)
            c.emit("MatMul", ["x", t], name, [rows, width], T.FLOAT, result=width != 1)
        c.emit("Sigmoid", ["gate"], "sig", [rows, 1], T.FLOAT, result=True)
        c.outputs.reverse()
        yield c

    for style in ("direct", "grouped", "sliced"):
        c = Case("GatedRMS", style)
        dims = [1, 1, 32, 128]
        grouped = [1, 1, 4, 8, 128]
        c.fp("x", dims, 3)
        c.fp("scale", [128], 3)
        if style == "sliced":
            c.fp("g", [1, 1, 8192], 3)
            c.slice("g", "part", 4096, 8192, [1, 1, 4096])
            g = c.reshape("part", "group", grouped)
        else:
            g = c.fp("g", dims if style == "direct" else grouped, 3)
        if style != "direct":
            c.emit("Transpose", [g], "t", [1, 1, 8, 4, 128], T.FLOAT, perm=[0, 1, 3, 2, 4])
            g = c.reshape("t", "heads", dims)
        c.emit("Sigmoid", [g], "sig", dims, T.FLOAT)
        c.emit("RMSNormalization", ["x", "scale"], "rms", dims, T.FLOAT, axis=-1, epsilon=1e-5)
        c.emit("Mul", ["rms", "sig"], "y", dims, T.FLOAT, result=True)
        yield c


def rotations():
    for style in ("partial", "full", "pair"):
        pair = style == "pair"
        c = Case("RotaryRmsPair" if pair else "RotaryLayout", style)
        width = 128
        r = width if style == "full" else 64
        for coeff in ("cos", "sin"):
            c.fp(coeff, [1, 1, r], 1)
        for tag, heads in ([("q", 4), ("k", 2)] if pair else [("q", 4)]):
            shape = [1, 1, heads, width]
            front = [1, 1, heads, r]
            half = [1, 1, heads, r // 2]
            x = c.fp(tag, shape, 1)
            if pair:
                scale = c.fp(tag + "scale", [1, width], 1)
                x = c.emit("RMSNormalization", [x, scale], tag + "rms", shape, T.FLOAT,
                           axis=-1, epsilon=1e-5)
            f = c.slice(x, tag + "prefix", 0, r, front)
            a = c.slice(f, tag + "a", 0, r // 2, half)
            b = c.slice(f, tag + "b", r // 2, r, half)
            neg = c.emit("Neg", [b], tag + "neg", half, T.FLOAT)
            swap = c.emit("Concat", [neg, a], tag + "swap", front, T.FLOAT, axis=-1)
            products = []
            for operand, coeff in [(f, "cos"), (swap, "sin")]:
                u = c.emit("Unsqueeze", [coeff, c.constant([2])], tag + coeff, [1, 1, 1, r], T.FLOAT)
                products.append(c.emit("Mul", [operand, u], tag + coeff + "mul", front, T.FLOAT))
            rot = c.emit("Add", products, tag + "rot", front, T.FLOAT, result=r == width)
            if r != width:
                tail = c.slice(x, tag + "tail", r, width, [1, 1, heads, width - r])
                c.emit("Concat", [rot, tail], tag + "out", shape, T.FLOAT, axis=-1, result=True)
        yield c


def stream_norm(c, x, scale, out, rows=1, result=False):
    shape = [1, rows, 4, 512]
    view = c.reshape(x, x + "view", shape)
    rms = c.emit("RMSNormalization", [view, scale], x + "rms", shape, T.FLOAT,
                 axis=-1, epsilon=1e-6)
    c.reshape(rms, out, [1, rows, 2048], result=result)


def streams():
    for style in ("flat", "dual", "hidden"):
        flat = style == "flat"
        c = Case("FlatStreamRMS" if flat else "ResidualAddRMS", style)
        rows = 16 if flat else 1
        shape = [1, rows, 2048]
        x = c.fp("x", shape, 1)
        if not flat:
            c.emit("Add", [x, c.fp("b", shape, 1)], "ab", shape, T.FLOAT)
            x = c.emit("Add", [c.fp("c", shape, 1), "ab"], "sum", shape, T.FLOAT,
                       result=style == "dual")
        stream_norm(c, x, c.fp("scale", [4, 512], 1), "out", rows, result=True)
        yield c
    for style in ("pre", "local", "hidden"):
        c = Case("ConditionedNgramGate", style)
        flat, group, scalar = [1, 1, 2048], [1, 1, 4, 512], [1, 1, 4, 1]
        for key in ("k", "q", "v", "sk", "sc"):
            c.fp(key, [4, 512] if key.startswith("s") else [1, 1, 512] if key == "v" else flat, 1)
        for key, value in [("div", math.sqrt(512)), ("floor", 1e-6)]:
            c.constants.append(h.make_tensor(key, T.FLOAT, [1], [value]))
        stream_norm(c, "k", "sk", "nk")
        if style == "local":
            stream_norm(c, "q", c.fp("sq", [4, 512], 1), "nq")
        c.reshape("nk", "kg", group)
        c.reshape("nq" if style == "local" else "q", "qg", group)
        c.emit("Mul", ["kg", "qg"], "p", group, T.FLOAT)
        c.emit("ReduceSum", ["p", c.constant([-1])], "sum", scalar, T.FLOAT, keepdims=1)
        for op, inputs, name in [
            ("Div", ["sum", "div"], "a"), ("Sign", ["a"], "sign"), ("Abs", ["a"], "abs"),
            ("Max", ["abs", "floor"], "limit"), ("Sqrt", ["limit"], "mag"),
            ("Mul", ["mag", "sign"], "z"), ("Sigmoid", ["z"], "gate"),
        ]:
            c.emit(op, inputs, name, scalar, T.FLOAT)
        c.emit("Unsqueeze", ["v", c.constant([-2])], "vv", [1, 1, 1, 512], T.FLOAT)
        c.emit("Mul", ["gate", "vv"], "g", group, T.FLOAT)
        c.reshape("g", "raw", flat, result=style != "hidden")
        stream_norm(c, "raw", "sc", "out", result=True)
        yield c


def indices():
    c = Case("NgramIndex", "eos")
    one = [1, 1]
    c.feed("past", [1, 2], T.INT64, [7, 151645])
    c.feed("tok", one, T.INT64, [-5])
    c.emit("Concat", ["past", "tok"], "hist", [1, 3], T.INT64, axis=1)
    c.emit("Shape", ["tok"], "q", [2], T.INT64)
    c.emit("Shape", ["past"], "p", [2], T.INT64)
    axis = c.constant([1])
    c.emit("Slice", ["hist", c.constant([-2]), c.constant([2**63 - 1]), axis],
           "last", [1, 2], T.INT64)
    c.emit("Reshape", ["last", "p"], "present", [1, 2], T.INT64, result=True)
    eos = c.constant(151645)
    mix = c.emit("Mul", ["tok", c.constant(1000003)], "mix0", one, T.INT64)
    valid, blocks = None, []
    for i, multiplier in enumerate([2000003, 3000017], start=1):
        j = str(i)
        c.emit("Slice", ["hist", c.constant([2 - i]), c.constant([-i]), axis], "s" + j, one, T.INT64)
        a = c.emit("Reshape", ["s" + j, "q"], "r" + j, one, T.INT64)
        eq = c.emit("Equal", [a, eos], "eq" + j, one, T.BOOL)
        ok = c.emit("Not", [eq], "ok" + j, one, T.BOOL)
        valid = ok if valid is None else c.emit("And", [valid, ok], "and" + j, one, T.BOOL)
        prev = c.emit("Where", [valid, a, eos], "prev" + j, one, T.INT64)
        prod = c.emit("Mul", [prev, c.constant(multiplier)], "prod" + j, one, T.INT64)
        mix = c.emit("BitwiseXor", [mix, prod], "mix" + j, one, T.INT64)
        u = c.emit("Unsqueeze", [mix, c.constant([-1])], "u" + j, [1, 1, 1], T.INT64)
        sizes = [97, 101, 103, 107] if i == 1 else [109, 113, 127, 131]
        offsets = [0, 97, 198, 301] if i == 1 else [408, 517, 630, 757]
        mod = c.emit("Mod", [u, c.constant(sizes)], "mod" + j, [1, 1, 4], T.INT64, fmod=0)
        blocks.append(c.emit("Add", [mod, c.constant(offsets)], "block" + j, [1, 1, 4], T.INT64))
    c.emit("Concat", blocks, "idx", [1, 1, 8], T.INT64, axis=-1, result=True)
    yield c


def expand_private(node):
    """Express fixture-only private calls as public ONNX for the oracle."""
    inputs = list(node.input)
    if node.op_type == "SumSquares":
        yield h.make_node("ReduceSumSquare", inputs, node.output, keepdims=1)
    elif node.op_type == "PermutedGate":
        source, data, target, *flat = inputs
        yield h.make_node("Transpose", [source], ["swapped"], perm=[0, 1, 3, 2, 4])
        view = "swapped"
        if flat and flat[0]:
            yield h.make_node("Reshape", [view, flat[0]], ["flat"])
            view = "flat"
        yield h.make_node("Reshape", [view, target], ["shaped"])
        yield h.make_node("Sigmoid", ["shaped"], ["sigmoid"])
        yield h.make_node("Mul", ["sigmoid", data], node.output)
    elif node.op_type == "Snake":
        x, alpha, gain = inputs
        yield h.make_node("Mul", [x, alpha], ["angle"])
        yield h.make_node("Sin", ["angle"], ["sine"])
        yield h.make_node("Mul", ["sine", "sine"], ["square"])
        yield h.make_node("Mul", ["square", gain], ["scaled"])
        yield h.make_node("Add", [x, "scaled"], node.output)
    else:
        raise ValueError(f"missing independent reference for {node.op_type}")


def reference_model(case, model):
    # ReferenceEvaluator otherwise computes exp in FP16, overflowing for
    # finite negative gates. Widen only arithmetic internal to one operator.
    # Keep each ONNX result at its declared precision before its consumers.
    if case.source is not None and case.op not in {"GroupNormSwish", "SplitGLU", "ProjectedGLU", "RoundedProjection", "ProjectionPair"}:
        return model
    reference = type(model)()
    reference.CopyFrom(model)
    graph = reference.graph
    del graph.node[:]
    dtype = case.inputs[0].type.tensor_type.elem_type
    for node in model.graph.node:
        if node.domain == "pkg.nxrt._private.drift":
            graph.node.extend(expand_private(node))
            continue
        if case.op == "GroupNormSwish" and node.op_type == "Swish":
            # Follow the ONNX function body, evaluating only the interior of
            # Sigmoid in FP32. Both multiplies still round to the source type.
            x, = node.input
            alpha = next(a.f for a in node.attribute if a.name == "alpha")
            graph.initializer.append(h.make_tensor("alpha", dtype, [], [alpha]))
            graph.node.extend([
                h.make_node("Mul", [x, "alpha"], ["scaled"]),
                h.make_node("Cast", ["scaled"], ["wide"], to=T.FLOAT),
                h.make_node("Sigmoid", ["wide"], ["sigmoid"]),
                h.make_node("Cast", ["sigmoid"], ["gate"], to=dtype),
                h.make_node("Mul", [x, "gate"], node.output),
            ])
            continue
        if node.op_type not in {"GeGLU", "SwiGLU", "MatMul", "Gemm"}:
            graph.node.append(node)
            continue
        wide = T.DOUBLE if dtype == T.FLOAT else T.FLOAT
        result, = node.output
        args = [f"{result}_wide_{i}" for i in range(len(node.input))]
        for source, target in zip(node.input, args):
            graph.node.append(h.make_node("Cast", [source], [target], to=wide))
        product = graph.node.add()
        product.CopyFrom(node)
        product.input[:] = args
        product.output[0] = result + "_wide"
        graph.node.append(h.make_node("Cast", product.output, [result], to=dtype))
    return reference


def context_memory(log, verify):
    """Attribute ML Drift contexts at the bench's flushed JSON boundaries."""
    live, retired, snapshots, rows = {}, set(), [], []
    for line in log.splitlines():
        if line.startswith("{"):
            rows.append(json.loads(line))
            snapshots.append(live.copy())
        elif line.startswith("drift-metal-context "):
            match line.split():
                case [_, "live", token, intermediate, constant]:
                    if token in retired or not all(v.isdecimal() for v in (token, intermediate, constant)):
                        raise ValueError(f"invalid Metal context event {line}")
                    if len(rows) == 2 and verify and live.keys() & snapshots[1].keys():
                        raise ValueError("Metal replay started before both original arms retired")
                    live[token] = (int(intermediate), int(constant))
                case [_, "drop", token] if token in live:
                    del live[token]
                    retired.add(token)
                case _:
                    raise ValueError(f"invalid Metal context event {line}")
    if live or len(rows) != 2 + int(verify):
        raise ValueError(f"unbalanced Metal context trace: {len(rows)} rows, live={live}")
    active, both, *replay = snapshots
    if not active or not active.items() < both.items():
        raise ValueError(f"missing control or changed active Metal contexts: {snapshots}")
    arms = {"default": active, "disabled": {k: v for k, v in both.items() if k not in active}}
    if verify:
        if not replay[0] or replay[0].keys() & both.keys():
            raise ValueError(f"expected independent Metal reload contexts: {snapshots}")
        arms["reload"] = replay[0]
    totals = {arm: {"contexts": len(values),
                    "intermediate_bytes": sum(v[0] for v in values.values()),
                    "constant_bytes": sum(v[1] for v in values.values())}
              for arm, values in arms.items()}
    if verify and totals["reload"] != totals["default"]:
        raise ValueError(f"Metal context footprint changed on reload: {totals}")
    return rows, totals


def measure(args, case, path, route):
    source, physical = case.source, case.physical
    if route == "plugin" and case.plugin_only:
        physical = case.plugin_only
    key = "drift/" + (source if route == "rewrite" else physical)
    cmd = [args.bench, "ablate", "--model", path, "--fusion", key, "--exact",
           "--atol", "0" if case.op in {"GroupNormSwish", "FusedMatMul", "PackedRows", "RoundedProjection", "SplitGLU", "ProjectedGLU", "ScatterElementsPair", "TensorScatterPair", "NgramIndex"} else "1e-6", "--rtol", "0"]
    verify = route == "rewrite" or case.source is None
    cmd.extend(case.references)
    if args.feedback_steps:
        cmd.extend(["--feedback", path.parent / "feedback.json"])
    if case.op in {"RoundedProjection", "SplitGLU", "ProjectedGLU"}:
        cmd.append("--reference-adjacent")
        # The polynomial erf approximation has a small absolute tail
        # near zero, where relative error is not a useful bound.
        if case.op == "ProjectedGLU" and case.name.endswith("-GeGLU"):
            cmd.extend(["--reference-atol", "4e-6"])
    if verify:
        cmd.append("--verify-reload")
    if route == "plugin":
        cmd.extend(["--plugin", "--ep", "ml_drift", "--library", args.library])
    else:
        cmd.extend(["--ep", "drift", "--library", os.environ["NXRT_ML_DRIFT_BACKEND_LIBRARY"]])
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "5"])
    else:
        cmd.append("--verify-only")
    if getattr(args, "baseline_bench", None) or args.repeat > 1:
        cmd.append("--output-digest")
    for name, values in case.data.items():
        data = path.parent / name
        values.tofile(data)
        cmd.extend(["--input", f"{name}={data}"])
    env = os.environ.copy()
    env.pop("NXRT_DRIFT_COMPILE_PARTITION", None)
    env.pop("NXRT_DRIFT_METAL_CONTEXT_MEMORY", None)
    if args.context_memory:
        env["NXRT_DRIFT_METAL_CONTEXT_MEMORY"] = "1"
    # A single pipe preserves the order of backend events and bench records.
    run = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT if args.context_memory else subprocess.PIPE,
                         check=False)
    if run.returncode:
        raise RuntimeError(f"bench exit {run.returncode}: {run.stderr} {run.stdout}")
    if args.context_memory:
        records, memory = context_memory(run.stdout, verify)
        active, control, *reloads = records
    else:
        active, control, *reloads = map(json.loads, run.stdout.splitlines())
    if args.feedback_steps and (
        control.get("feedback_steps") != args.feedback_steps
        or control.get("timing_scope") != "sum_session_run_ms_per_sequence"
        or (verify and (not reloads or reloads[0].get("feedback_steps") != args.feedback_steps))
    ):
        raise RuntimeError(f"missing complete state feedback evidence: {run.stdout}")
    if args.feedback_steps and args.runs:
        for arm in ("default", "disabled"):
            stats = control["kernel_cache"][arm]
            if (stats["entries_before"] != stats["entries_after"]
                    or any(stats[k] for k in ("evictions", "rebinds", "misses"))):
                raise RuntimeError(f"unstable warm feedback cache for {arm}: {stats}")
    if args.runs and active["profile"] != "release":
        raise RuntimeError("timed Drift evidence requires a release bench")
    if verify:
        if (len(reloads) != 1 or reloads[0]["status"] != "reloaded"
                or reloads[0]["plan"] != active["plan"] or reloads[0]["outputs"] != len(case.outputs)):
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
            or (physical is not None and not partitions[0])):
        raise RuntimeError(f"missing evidence: {run.stdout}")
    if case.op == "GroupNormSwish":
        valid = (active["plan"] == [wire] and control["plan"] == ["::" + n.op_type for n in case.nodes]
                 and [s["attempts"] for s in counts] == [1, 0])
    elif case.op == "FusedMatMul" and route == "rewrite":
        valid = (active["plan"] == [wire] and control["plan"] == ["pkg.nxrt._private.drift::Region"]
                 and [s["attempts"] for s in counts] == [1, 0])
    elif case.op in {"Region", "CompareSelect"}:
        # Both controls converge on one Region. Disabling the outer pass
        # must keep the private semantic kernel independently executable.
        disabled = (["pkg.nxrt._private.drift::CompareSelect"] if case.op == "Region"
                    else ["::Equal", "::Where"])
        valid = (route == "rewrite" and active["plan"] == ["pkg.nxrt._private.drift::Region"]
                 and graphs[1] == disabled)
    elif physical is None:
        # Standalone GraphOp dispatch has no compiled partition. Require the
        # entire executable plan to be this one call, even after reload.
        valid = (route == "rewrite" and active["plan"] == [wire]
                 and bool(graphs[1]) and wire not in graphs[1])
    elif route == "rewrite":
        # A disabled source pass can legitimately fall back to individual operators.
        valid = graphs[0] == [wire, *case.tail] and wire not in graphs[1] and bool(graphs[1])
    else:
        valid = (graphs[0] == graphs[1] and bool(partitions[1]) and partitions[0] != partitions[1]
                 and [s["proposals"] for s in counts] == [1, skips]
                 and (wire in graphs[0]) == (route == "compiler"))
    if case.source is None:
        # No source rewrite is possible. Every independently authored call
        # must survive along with all public results in both physical plans.
        expected = [f"{n.domain}::{n.op_type}" for n in case.nodes]
        expected = [case.wire_ops.get(op, op) for op in expected]
        valid = valid and sorted(graphs[0]) == sorted(expected) and control["max_abs"] == 0
    if case.op == "FusedMatMul":
        valid = valid and control["max_abs"] == 0 and all(v == 0 for v in control["reference_max_abs"].values())
        if route == "plugin":
            valid = valid and graphs[0] == ["::Transpose", "::MatMul"]
    if not valid:
        raise RuntimeError(f"unexpected plan: {run.stdout}")
    result = {"model": case.name, "route": route, "rule": key,
              **({"reloaded_outputs": reloads[0]["outputs"]} if reloads else {}),
              **{k: control[k] for k in ("max_abs", "default_ms", "disabled_ms",
                                         "default_startup", "disabled_startup", "kernel_cache",
                                         "default_output_sha256", "disabled_output_sha256") if k in control}}
    if args.context_memory:
        result["metal_context_memory"] = memory
    result["reference_max_abs"] = control["reference_max_abs"]
    result["reference_tolerance"] = control["reference_tolerance"]
    if args.runs and not all(math.isfinite(result[k]) and result[k] > 0
                             for k in ("default_ms", "disabled_ms")):
        raise RuntimeError(f"invalid measured durations: {result}")
    return result, ([r["plan"] for r in rows], counts, active["profile"])


def check(args, case, path, route):
    if not getattr(args, "baseline_bench", None) and args.repeat == 1:
        result, _ = measure(args, case, path, route)
    else:
        # Pair within a case to balance order without waiting for a full
        # sweep between builds. Keep enabled and disabled times separate.
        baseline = argparse.Namespace(**vars(args))
        baseline.bench, baseline.library = args.baseline_bench, args.baseline_library
        sequence = "ABBABAAB" if args.baseline_bench else "B" * args.repeat
        trials = [measure(baseline if arm == "A" else args, case, path, route)
                  for arm in sequence]
        reference, evidence = trials[0]
        for index, (row, trace) in enumerate(trials[1:], 1):
            if trace != evidence or row["max_abs"] != reference["max_abs"]:
                raise RuntimeError(f"trial {index} ({sequence[index]}) changed the build profile, plan, "
                                   "rule counts or maximum absolute error")
        result = {k: v for k, v in reference.items() if k in
                  ("model", "route", "rule", "max_abs", "reloaded_outputs", "reference_max_abs", "reference_tolerance")}
        rows = [row for row, _ in trials]
        result.update(paired_timings(rows, sequence, len(case.outputs)) if args.baseline_bench
                      else repeated_timings(rows, args.runs, len(case.outputs)))
    if args.feedback_steps:
        result["feedback_steps"] = args.feedback_steps
        result["timing_scope"] = "sum_session_run_ms_per_sequence"
    print(json.dumps(result), flush=True)


def run_suite(args, root):
    if args.group_swish:
        cases = list(group_swish())
    elif args.transposed_products:
        cases = list(transposed_products())
    elif args.scatter_only:
        cases = list(scatters())
    elif args.region_calls:
        cases = list(region_calls())
    elif args.terminal_math:
        cases = [terminal_math(), terminal_math(chained=True)]
    elif args.immutable_calls:
        cases = list(immutable_calls())
    else:
        cases = [*source_calls(), *projections(), *scatters(), *packed_projections(),
                 *gates(), *rotations(), *streams(), *indices()]
        if len({c.name for c in cases}) != 64 or len(cases) != 64:
            raise RuntimeError("Expected 64 distinct Drift fixtures")
        if args.partitioned_only:
            # Keep the historical paired benchmark compatible with its saved baseline.
            cases = [c for c in cases if c.physical is not None and "-shared-" not in c.name]
            if len(cases) != 51:
                raise RuntimeError("Expected 51 partitioned fixtures")
    failures = []
    for case in cases:
        path = root / (case.name + ".onnx")
        model = case.write(path)
        # The wire fixture stores bfloat16 as unsigned words. Reinterpret
        # those exact bytes before evaluating the public ONNX graph.
        arrays = {v.name: case.data[v.name].view(h.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type))
                  for v in case.inputs}
        case.references = reference_args(reference_model(case, model), arrays,
                                         None if args.fixtures else root)
        if args.feedback_steps:
            scatter_feedback(case, root, args.feedback_steps)
        if args.fixtures:
            continue
        routes = ("compiler",) if case.source is None else ("rewrite", "compiler", "plugin")
        if case.physical is None:
            routes = ("rewrite", "plugin") if case.plugin_only else ("rewrite",)
        for route in routes:
            try:
                check(args, case, path, route)
            except (RuntimeError, KeyError, ValueError) as error:
                failures.append(f"{case.name} {route}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


def replay_summary(path):
    """Summarize a serial Rust replay run. Reuse each reload only within its fixture."""
    text = path.read_text()
    if "test result: ok. 29 passed; 0 failed" not in text:
        raise ValueError("expected the complete 29-test replay list")
    rows, pending, calls, counts = {}, {}, set(), set()
    fixtures = 0
    for line in text.splitlines():
        if "drift-replay-ns " not in line:
            continue
        call, rule, arm, runs, compile_ns, first, median, p95 = line.split("drift-replay-ns ")[1].split()
        counts.add(int(runs))
        sample = tuple(int(v) / 1000 for v in (compile_ns, first, median, p95))
        if min(sample) <= 0 or sample[2] > sample[3] or int(runs) < 1:
            raise ValueError(f"invalid timing for {call}/{rule}")
        if arm != "reload":
            if arm not in ("enabled", "disabled") or arm in pending.get((call, rule), {}):
                raise ValueError(f"invalid or repeated arm for {call}/{rule}")
            pending.setdefault((call, rule), {})[arm] = sample
            continue
        if rule != "reload" or not pending:
            raise ValueError(f"unpaired reload for {call}")
        for (source, key), pair in pending.items():
            if source != call or set(pair) != {"enabled", "disabled"}:
                raise ValueError(f"incomplete pair for {source}/{key}")
            rows.setdefault(key, []).append((pair["enabled"], pair["disabled"], sample))
        pending.clear()
        calls.add(call)
        fixtures += 1
    if pending or len(counts) != 1 or (len(calls), fixtures, len(rows), sum(map(len, rows.values()))) != (15, 32, 19, 40):
        raise ValueError("expected one complete serial replay matrix with a uniform run count")
    for rule, cases in sorted(rows.items()):
        def triple(col, cases=cases):
            return " / ".join(f"{statistics.median(c[i][col] for c in cases):.1f}" for i in range(3))

        ratios = [active[2] / off[2] for active, off, _ in cases]
        print(f"| {rule} | {len(cases)} | {triple(0)} | {triple(1)} | {triple(2)} | "
              f"{min(ratios):.2f}–{max(ratios):.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--replay-log", type=Path, help="summarize a complete serial Metal replay timing log")
    family.add_argument("--scatter-only", action="store_true",
                        help="run both paired cache writer families including packed controls")
    family.add_argument("--partitioned-only", action="store_true",
                        help="compare the 51 common cases with builds predating standalone calls")
    family.add_argument("--group-swish", action="store_true", help="check narrow group normalization and Swish")
    family.add_argument("--transposed-products", action="store_true", help="check Transpose + MatMul controls")
    family.add_argument("--immutable-calls", action="store_true",
                        help="check private reductions and gates with fixed parameter inputs")
    family.add_argument("--region-calls", action="store_true", help="verify standalone Drift region controls")
    family.add_argument("--terminal-math", action="store_true",
                        help="check a pre-lowered Snake and 15 terminal math results")
    parser.add_argument("--fixtures", type=Path, help="only write the CI host test models")
    parser.add_argument("--bench", help="nxrt-bench built with ablate-drift")
    parser.add_argument("--library", help="Drift plugin built with fusion-ablation")
    parser.add_argument("--repeat", type=int, default=1, help="fresh bench processes per case")
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--baseline-bench", help="paired comparison baseline nxrt-bench (A)")
    parser.add_argument("--baseline-library", help="paired comparison baseline Drift plugin (A)")
    parser.add_argument("--context-memory", action="store_true",
                        help="report ML Drift Metal context bytes in a separate verification run")
    parser.add_argument("--feedback-steps", type=int, default=0,
                        help="feed actual cache outputs back for N calls with --scatter-only")
    options = parser.parse_args()
    if options.feedback_steps and (options.feedback_steps < 2 or not options.scatter_only or options.fixtures):
        parser.error("--feedback-steps requires --scatter-only and at least two calls without --fixtures")
    if options.context_memory and (options.runs or options.fixtures or options.replay_log):
        parser.error("--context-memory requires a verification run without timing")
    if options.repeat < 1 or (options.repeat > 1 and (
            options.runs <= 0 or options.baseline_bench or options.fixtures or options.replay_log)):
        parser.error("use positive --repeat with a single timed build and standard cases")
    if options.replay_log:
        if any((options.fixtures, options.bench, options.library, options.runs,
                options.baseline_bench, options.baseline_library)):
            parser.error("--replay-log reads a saved test log and takes no benchmark options")
        replay_summary(options.replay_log)
        raise SystemExit(0)
    if (options.baseline_bench or options.baseline_library) and not (
            options.baseline_bench and options.baseline_library and options.runs > 0 and not options.fixtures):
        parser.error("paired comparison requires both baseline paths and --runs > 0 without --fixtures")
    if options.fixtures:
        options.fixtures.mkdir(parents=True, exist_ok=True)
        run_suite(options, options.fixtures)
    elif not options.bench or not options.library or options.runs < 0:
        parser.error("supply --bench and --library with a nonnegative run count")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run_suite(options, Path(tmp))
