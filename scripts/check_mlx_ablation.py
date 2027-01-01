"""Exercise MLX weight dispatch through nxrt-bench and a fusion-ablation dylib."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from ablation_outputs import paired_timings, reference_args, repeated_timings
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

# Vary route occupancy across the direct and tiled kernel boundaries. The first
# dimension of W is the number of experts. K and N remain 256 and 128.
GROUPED = {
    f"qdq_grouped_m{m}_e{experts}_s{selections}": (m, experts, selections)
    for m, experts, selections in [
        (1, 2, 1), (1, 2, 2), (2, 2, 2), (4, 2, 2), (8, 2, 2),
        (15, 2, 2), (16, 2, 2), (32, 2, 2), (2, 8, 2), (8, 8, 2), (32, 8, 2),
        (33, 2, 2), (64, 2, 2), (128, 2, 2), (256, 2, 2), (512, 2, 2),
        (1024, 2, 2), (2048, 2, 2),
    ]
}


def fixture(kind, root):
    # Dyadic weights and small integral dot products make zero tolerance meaningful.
    m, experts, selections = GROUPED.get(kind, (2, 2, 2))
    if kind in GROUPED:
        kind = "qdq_grouped"
    empty = kind.startswith("empty_")
    kind = kind.removeprefix("empty_")
    rng = np.random.default_rng(32)
    nodes, inputs, constants, info = [], [], [], []
    feeds = []

    def put(name, a, feed=False):
        if feed:
            path = root / name
            a.tofile(path)
            feeds.extend(["--input", f"{name}={path}"])
            inputs.append(h.make_tensor_value_info(name, h.np_dtype_to_tensor_dtype(a.dtype), a.shape))
        else:
            constants.append(numpy_helper.from_array(a, name))
        return name

    def ints(*v):
        return put(f"c{len(constants)}", np.array(v, np.int64))

    def emit(op, args, dims, dtype=T.FLOAT, **attrs):
        name = f"v{len(nodes)}"
        nodes.append(h.make_node(op, args, [name], **attrs))
        info.append(h.make_tensor_value_info(name, dtype, dims))
        return name

    def values(shape):
        return rng.integers(-8, 9, shape).astype(np.float32) / 32

    if kind.startswith("lut4"):
        packed = put("packed", rng.integers(256, size=8192, dtype=np.uint8))
        data = emit("Cast", [packed], [8192], T.INT64, to=T.INT64)
        halves = []
        for op in ("Div", "Mod"):
            codes = emit(op, [data, ints(16)], [8192], T.INT64)
            halves.append(emit("Unsqueeze", [codes, ints(1)], [8192, 1], T.INT64))
        both = emit("Concat", halves, [8192, 2], T.INT64, axis=1)
        idx = emit("Reshape", [both, ints(-1, 64)], [256, 64], T.INT64)
        book = put("book", np.arange(-8, 8, dtype=np.float32))
        lookup = emit("Gather", [book, idx], [256, 64])
        scale = emit("Unsqueeze", [put("scales", values(256)), ints(1)], [256, 1])
        scaled = emit("Mul", [lookup, scale], [256, 64])
        flat = emit("Reshape", [scaled, ints(-1)], [16384])
        sliced = emit("Slice", [flat, ints(0), ints(16384), ints(0)], [16384])
        w = emit("Reshape", [sliced, ints(128, 128)], [128, 128])
        if kind.endswith(("_fp16", "_bf16")):
            dtype = T.FLOAT16 if kind.endswith("_fp16") else T.BFLOAT16
            w = emit("Cast", [w], [128, 128], dtype, to=dtype)
            w = emit("Cast", [w], [128, 128], to=T.FLOAT)
        if "_transposed" in kind:
            w = emit("Transpose", [w], [128, 128], perm=[1, 0])
        rows = 0 if empty else 1
        emit("MatMul", [put("x", values((rows, 128)), True), w], [rows, 128])
    else:
        shape = [experts, 256, 128] if kind in ("grouped", "qdq_grouped") else [128, 256]
        if kind.startswith("qdq"):
            codes = put("codes", rng.integers(-16, 16, shape, np.int8), True)
            w = emit("DequantizeLinear", [codes, put("scale", np.array(1/32, np.float32))], shape)
        else:
            raw = rng.integers(256, size=(int(np.prod(shape)) // 32, 34), dtype=np.uint8)
            raw[:, :2] = np.frombuffer(np.float16(1/32).tobytes(), np.uint8)
            w = emit("DequantizePacked", [put("packed", raw.flatten(), True)], shape,
                     format="gguf:q8_0", shape=shape)
        if kind == "gather":
            ids = np.array([] if empty else [-1, 0, 4], np.int64)
            emit("Gather", [w, put("ids", ids, True)], [len(ids), 256])
        elif kind in ("grouped", "qdq_grouped"):
            x = put("x", values((m, 256)), True)
            routes = np.arange(m, dtype=np.int64)[:, None] + np.arange(selections, dtype=np.int64)
            ids = put("ids", routes % experts, True)
            emit("GroupedMatMul", [x, w, ids], [m, selections, 128])
        elif kind == "conv":
            w = emit("Reshape", [w, ints(128, 256, 1, 1)], [128, 256, 1, 1])
            batch = 0 if empty else 1
            x = put("x", values((batch, 256, 1, 4)), True)
            emit("Conv", [x, w, put("bias", values(128))], [batch, 128, 1, 4])
        elif kind == "qdq_both":
            codes = put("x_codes", rng.integers(-8, 8, (2, 128), np.int8), True)
            x = emit("DequantizeLinear", [codes, put("x_scale", np.array(1/16, np.float32)),
                                           put("x_zero", np.array(2, np.int8))], [2, 128])
            emit("MatMul", [x, w], [2, 256])
        elif kind in ("matmul", "qdq_matmul"):
            emit("MatMul", [put("x", values((2, 128)), True), w], [2, 256])
        else:
            x = put("x", values((1, 256)), True)
            emit("Gemm", [x, w, put("bias", values(128))], [1, 128], transB=1)
    graph = h.make_graph(nodes, kind, inputs, info[-1:], constants, value_info=info[:-1])
    path = root / f"{kind}.onnx"
    # export-precision: synthetic ablation fixtures require exact FP32 and encoded bank bytes
    onnx.save(h.make_model(graph, ir_version=12, opset_imports=[h.make_opsetid("", 29)]), path)
    return path, feeds


CASES = {
    "regional": ("MlxRegional", "capture/0..2"),
    "gemm": ("MlxPackedMatMul", "mlx_packed_matvec"),
    "matmul": ("MlxPackedMatMul", "mlx_packed_tiled_matmul"),
    "conv": ("MlxPackedConv", "mlx_packed_pointwise_conv"),
    "grouped": ("MlxPackedGrouped", "mlx_packed_tiled_matmul"),
    "gather": ("MlxPackedGather", "mlx_packed_gather"),
    "qdq": ("MlxQdq", "mlx_qdq_matvec"),
    "qdq_grouped": ("MlxQdq", "mlx_qdq_grouped_n"),
    "qdq_both": ("MlxQdq", "mlx_qdq_integer_matmul"),
    "qdq_matmul": ("MlxQdq", "mlx_qdq_tiled_matmul"),
    **{"lut4" + layout + rounding: ("MlxLut4", "lookup4 decode + MLX GEMM" if rounding else "mlx_lookup4_matmul")
       for layout in ("", "_transposed") for rounding in ("", "_fp16", "_bf16")},
}


def source_cases(args, root):
    # The strict test checks an independently authored private node against the
    # CPU oracle before exporting its standard source graph and identical feed.
    env = dict(os.environ, NXRT_MLX_PLUGIN_PATH=str(Path(args.library).resolve()),
               NXRT_MLX_ABLATION_FIXTURES=str(root))
    tests = [
        "encoded_consumers_reload_without_weight_producers",
        "encoded_consumers_decline_invalid_private_contracts",
        "reloaded_grouped_qdq_checks_live_routes_before_every_launch",
        "lookup4_reloads_without_decoder_or_source_graph",
        "private_projection_does_not_drop_extra_rounding",
    ]
    cmd = [args.strict_session, "--ignored", "--exact", *tests]
    # libtest exits successfully even when an exact filter matched nothing.
    listing = subprocess.check_output([*cmd, "--list"], env=env, text=True).splitlines()
    missing = [name for name in tests if f"{name}: test" not in listing]
    if missing:
        raise RuntimeError(f"Missing MLX private contract tests: {missing}")
    subprocess.run([*cmd, "--test-threads=1"], check=True, env=env, stdout=sys.stderr)
    yield from bank_cases(root)


def bank_cases(root):
    kinds = {"PackedMatMul": "gemm", "PackedGemm": "gemm", "PackedConv": "conv",
             "PackedGather": "gather", "PackedGroupedMatMul": "grouped",
             "QdqGemm": "qdq", "QdqMatMul": "qdq", "QdqGroupedMatMul": "qdq_grouped"}
    banks = {}
    for op, kind in kinds.items():
        paths = sorted(root.glob(op + "--*.onnx"))
        tags = {path.stem.split("--")[1] for path in paths}
        packed = op.startswith("Packed")
        if not packed:
            types = {tag for tag in tags if "+" not in tag}
            if len(types) != 8 or tags != types | {f"{x}+{w}" for x in types for w in types}:
                raise RuntimeError(f"Incomplete QDQ cross product for {op}: {tags}")
        if len(paths) != len(tags) or (packed and len(tags) != 28) or tags != banks.setdefault(packed, tags):
            raise RuntimeError(f"Incomplete format coverage for {op}: {tags}")
        for path in paths:
            rule, kernel = CASES[kind]
            tag = path.stem.split("--")[1]
            if "+" in tag:
                if "Float8" in tag:
                    kernel = "mlx_qdq_fp8_matmul"
                elif any(t in ("Int4", "Uint4") for t in tag.split("+")):
                    kernel = "mlx_qdq_packed4_integer_matmul"
                else:
                    kernel = "mlx_qdq_integer_matmul"
            elif tag.startswith("Float8"):
                kernel = "mlx_fp8_gemv_n" if kind == "qdq_grouped" else "mlx_fp8_gemv_k"
            elif tag in ("Int4", "Uint4"):
                kernel = "mlx_qdq_packed4_matmul"
            yield kind, rule, kernel, path


def references(path, feeds, root):
    """Read the exact model and input bytes supplied to both plugins."""
    model = onnx.load(path)
    files = dict(arg.split("=", 1) for arg in feeds[1::2])
    arrays = {}
    for port in model.graph.input:
        tensor = port.type.tensor_type
        # TensorProto handles packed INT4/UINT4 and float8 input lanes.
        raw = T(name=port.name, data_type=tensor.elem_type,
                dims=[dim.dim_value for dim in tensor.shape.dim],
                raw_data=Path(files[port.name]).read_bytes())
        arrays[port.name] = numpy_helper.to_array(raw)
    # ONNX 1.24 does not recognize this GGUF spelling. The fixture has
    # unscaled E4M3FN bytes, so use a typed initializer and standard Cast.
    for node in model.graph.node:
        if node.op_type != "DequantizePacked":
            continue
        attrs = {attr.name: h.get_attribute_value(attr) for attr in node.attribute}
        if attrs["format"] != b"gguf:f8_e4m3":
            continue
        bank, = (t for t in model.graph.initializer if t.name == node.input[0])
        if (bank.data_type != T.UINT8 or len(bank.raw_data) != math.prod(attrs["shape"])
                or set(attrs) != {"format", "shape"}):
            raise ValueError(f"{path.name}: expected inline unscaled E4M3FN weights")
        model.graph.initializer.append(T(name="e4m3fn", data_type=T.FLOAT8E4M3FN,
                                         dims=attrs["shape"], raw_data=bank.raw_data))
        node.CopyFrom(h.make_node("Cast", ["e4m3fn"], list(node.output), to=T.FLOAT))
    return reference_args(model, arrays, root)


def check_host(directory):
    """CI checks the fixture arithmetic independently of Apple device access."""
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for _, _, _, path in bank_cases(directory):
            feeds = ["--input", f"x={path.with_suffix('.bin')}"]
            flag, pb = references(path, feeds, Path(tmp))
            if flag != "--reference-output":
                raise RuntimeError(f"{path.name}: missing independent value")
            actual = numpy_helper.to_array(T.FromString(Path(pb).read_bytes()))
            expected = np.fromfile(path.with_suffix(".f32"), dtype="<f4")
            if actual.dtype != expected.dtype or not np.array_equal(actual.ravel(), expected):
                raise RuntimeError(f"{path.name}: ONNX output disagrees with the host weight oracle")
            count += 1
        for kind in [*CASES, *GROUPED, "empty_gather", "empty_conv", "empty_lut4"]:
            path, feeds = fixture(kind, Path(tmp))
            references(path, feeds, None)
    print(f"Validated {count} weight references and {len(CASES) + len(GROUPED) + 3} graph signatures")


def expected_plans(path, kind, rule, kernel):
    # The session serializes public ONNX. Compiler markers and private
    # rewrites live inside the plugin partition, not in that model.
    source = [f"{n.domain}::{n.op_type}" for n in onnx.load(path).graph.node]

    def plan(ops, *dispatch):
        partition = ["path/eager", *dispatch, *ops]
        return [*source, "partition " + json.dumps(partition)]

    if kind == "regional":
        return plan(source, kernel), plan(source, "MlxPackedMatMul/mlx_packed_matvec")
    ops = ["pkg.nxrt._private.mlx::Lookup4MatMul"] if rule == "MlxLut4" else source
    active = plan(ops) if kind.startswith("empty_") else plan(ops, f"{rule}/{kernel}")
    return active, None if kind == "grouped" else plan(source)


def measure(args, kind, rule, kernel, library, label, path, feeds):
    key = "mlx/" + rule
    cmd = [args.bench, "ablate", "--ep", "mlx", "--library", library,
           "--model", path, "--fusion", key, "--exact", "--atol", "0", "--rtol", "0", *feeds]
    cmd += ["--warmup", "5", "--runs", str(args.runs)] if args.runs else ["--verify-only"]
    cmd.append("--verify-reload")
    if args.baseline_library or args.repeat > 1:
        cmd.append("--output-digest")
    env = os.environ.copy()
    # Opaque regions prove capture but cannot attest to individual kernel dispatches.
    env["ONNXRUNTIME_EP_MLX_NO_COMPILE"] = "0" if kind == "regional" else "1"
    env.pop("ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE", None)
    run = subprocess.run(cmd, check=False, text=True, capture_output=True, env=env)
    try:
        active, off, *extra = map(json.loads, run.stdout.splitlines())
    except ValueError as exc:
        raise RuntimeError(run.stdout + run.stderr) from exc
    expected, control = expected_plans(path, kind, rule, kernel)
    if active.get("plan") != expected or off.get("plan") != control:
        raise RuntimeError(f"{label}: expected {expected} / {control}, "
                           f"got {active.get('plan')} / {off.get('plan')}")
    if args.runs and active.get("profile") != "release":
        raise RuntimeError(f"{label}: timed MLX evidence requires a release bench")
    if len(extra) != 1:
        raise RuntimeError(f"{label}: unexpected reload count {len(extra)}")
    replay, = extra
    if (replay["status"] != "reloaded" or replay["plan"] != expected
            or replay["outputs"] != feeds.count("--reference-output") or replay["bytes"] <= 0
            or replay["stats"][key] != active["stats"][key]):
        raise RuntimeError(f"{label}: public graph did not recompile identically: {replay}")
    if kind == "grouped" or kind.startswith("empty_"):
        timing = {"speedup", "default_ms", "disabled_ms", "default_startup", "disabled_startup",
                  "warmup", "runs", "kernel_cache"}
        if ("1 ablation arms failed validation" not in run.stderr
                or any(timing.intersection(row) for row in (active, off, replay))):
            raise RuntimeError(run.stdout + run.stderr)
    if active.get("reference_max_abs") != 0:
        raise RuntimeError(f"{label}: enabled output lacks exact independent parity: {run.stderr}")
    evidence = [(row.get("plan"), row.get("stats", {}).get(key)) for row in (active, off)]
    if kind.startswith("empty_"):
        stat = active["stats"][key]
        if (run.returncode != 1 or off["status"] != "unverified" or off["rules"] != [key]
                or off["observed_rules"] or off["max_abs"] != 0
                or off.get("reference_max_abs") != {"default": 0, "disabled": 0}
                or stat["proposals"] != 1 or stat["changed"]):
            raise RuntimeError(run.stdout + run.stderr)
        return {"case": label, "rule": key, "dispatch": False, "public_recompile": True,
                "reference_max_abs": off["reference_max_abs"]}, evidence
    if active["stats"][key]["changed"] != 1:
        raise RuntimeError(run.stdout + run.stderr)
    if kind == "grouped":
        # Never expand the whole expert bank just to manufacture a timing control.
        if (run.returncode != 1 or off["status"] != "unsupported" or off["rules"] != [key]
                or "did not claim node #0" not in off["reason"]
                or "(DequantizePacked)" not in off["reason"]):
            raise RuntimeError(run.stdout + run.stderr)
        return {"case": label, "rule": key, "kernel": kernel, "disabled": "unsupported",
                "public_recompile": True, "reference_max_abs": {"default": 0}}, evidence
    if run.returncode:
        raise RuntimeError(run.stdout + run.stderr)
    if (off["status"] != ("ok" if args.runs else "verified")
            or off["rules"] != [key] or off["observed_rules"] != [key]
            or off.get("reference_max_abs") != {"default": 0, "disabled": 0}
            or off["max_abs"] != 0
            or [(s["proposals"], s["changed"], s["skipped"])
                for s in (active["stats"][key], off["stats"][key])] != [(1, 1, 0), (1, 0, 1)]):
        raise RuntimeError(run.stdout)
    row = {"case": label, "rule": key, "kernel": kernel, "max_abs": off["max_abs"],
           "reference_max_abs": off["reference_max_abs"], "public_recompile": True,
           "plan": expected, "control": control}
    if args.runs:
        if "kernel_cache" in off:
            row["kernel_cache"] = off["kernel_cache"]
        for metric in ("default_ms", "disabled_ms"):
            value = off[metric]
            if not math.isfinite(value) or value <= 0:
                raise RuntimeError(f"{label}: invalid {metric} {value}")
            row[metric] = value
        if args.baseline_library or args.repeat > 1:
            for arm in ("default", "disabled"):
                row[f"{arm}_output_sha256"] = off.get(f"{arm}_output_sha256")
    return row, evidence


def check(args, root, kind, rule, kernel, source=None):
    label = source.stem if source else kind
    if source:
        path, feeds = source, ["--input", f"x={source.with_suffix('.bin')}"]
    else:
        path, feeds = fixture(kind, root)
    feeds.extend(references(path, feeds, root))
    if not args.baseline_library and args.repeat == 1:
        result, _ = measure(args, kind, rule, kernel, args.library, label, path, feeds)
    else:
        # Only the plugin changes. Keep the bench, model and input bytes fixed.
        order = "ABBA" if args.baseline_library else "B" * args.repeat
        trials = [measure(args, kind, rule, kernel, args.baseline_library if arm == "A" else args.library,
                          label, path, feeds) for arm in order]
        result, reference = trials[0]
        if any(trace != reference for _, trace in trials[1:]):
            raise RuntimeError(f"{result['case']}: plugin changed plans or rule counts")
        # No timing for empty dispatch or a refused control.
        if any(("default_ms" in row) != ("default_ms" in result) for row, _ in trials):
            raise RuntimeError(f"{label}: inconsistent timing eligibility")
        if "default_ms" in result:
            rows = [row for row, _ in trials]
            if args.baseline_library:
                result.update(paired_timings(rows, order))
            else:
                result.update(repeated_timings(rows, args.runs, feeds.count("--reference-output")))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench")
    parser.add_argument("--library")
    parser.add_argument("--check-host", type=Path, help="validate weight_reference exports without Metal")
    parser.add_argument("--runs", type=int, default=0)
    parser.add_argument("--strict-session", help="MLX strict_session test executable for all weight banks")
    parser.add_argument("--baseline-library", help="compare plugin A to --library B in ABBA order")
    parser.add_argument("--repeat", type=int, default=1,
                        help="fresh bench processes per case for one plugin")
    parser.add_argument("--case", action="append", default=[], help="exact case label, repeatable")
    parser.add_argument("--grouped-sweep", action="store_true", help="only run the QDQ route occupancy sweep")
    args = parser.parse_args()
    if args.grouped_sweep and (args.strict_session or args.check_host):
        parser.error("--grouped-sweep uses synthetic fixtures without bank exports")
    if args.repeat < 1 or (args.repeat > 1 and (args.runs <= 0 or args.baseline_library)):
        parser.error("--repeat must be positive and repeats require one plugin and positive --runs")
    remaining = set(args.case)
    if args.check_host:
        if args.bench or args.library or args.strict_session or args.runs or args.baseline_library or args.case:
            parser.error("--check-host cannot certify plugin or timing paths, use it alone")
        check_host(args.check_host)
        raise SystemExit(0)
    if not args.bench or not args.library or args.runs < 0:
        parser.error("supply --bench and --library with a nonnegative run count")
    if args.baseline_library and args.runs <= 0:
        parser.error("paired plugin timings require positive --runs")
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        cases = {**CASES, **{"empty_" + k: CASES[k] for k in ("gather", "conv", "lut4")}}
        if args.grouped_sweep:
            cases = dict.fromkeys(GROUPED, CASES["qdq_grouped"])
            for m in (1024, 2048):
                cases[f"qdq_grouped_m{m}_e2_s2"] = ("MlxQdq", "mlx_qdq_tiled_matmul")
        for kind, (rule, kernel) in cases.items():
            if args.case and kind not in remaining:
                continue
            remaining.discard(kind)
            try:
                check(args, Path(tmp), kind, rule, kernel)
            except (RuntimeError, KeyError, ValueError) as exc:
                failures.append(f"{kind}: {exc}")
        if args.strict_session:
            for kind, rule, kernel, source in source_cases(args, Path(tmp)):
                if args.case and source.stem not in remaining:
                    continue
                remaining.discard(source.stem)
                try:
                    check(args, Path(tmp), kind, rule, kernel, source)
                except (RuntimeError, KeyError, ValueError) as exc:
                    failures.append(f"{source.stem}: {exc}")
    if remaining:
        failures.append(f"Cases not run (bank fixtures require --strict-session): {sorted(remaining)}")
    if failures:
        raise SystemExit("\n".join(failures))
