"""Verify the default plugin route for Drift spatial compiler choices."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ablation_outputs import paired_timings, reference_args, repeated_timings
from onnx import TensorProto as T
from onnx import helper as h
from onnx import save


def cases():
    n = h.make_node
    yield resize_case(12, False, T.FLOAT)
    for op, perm, dims, output in [
        ("Conv", [0, 3, 1, 2], [3, 5, 2, 3], [2, 3, 3, 7]),
        ("ConvTranspose", [3, 0, 1, 2], [5, 3, 2, 3], [2, 3, 5, 11]),
    ]:
        yield (
            "DriftChannelsLastFilter",
            {"x": [2, 5, 4, 9], "w": [3, 2, 3, 5]}, dims, output,
            [n("Transpose", ["w"], ["z"], perm=perm), n(op, ["x", "z"], ["y"])],
            [],
        )
    yield group_case(2, 16, 32, 2, 1.)


def resize_case(width, bias, dtype):
    shape = [2, 32, 6, width * 2]
    feeds = {"x": [2, 32, 3, width], "w": [32, 32, 3, 3]}
    if bias:
        feeds["b"] = [32]
    return (
        "DriftResizeConv", feeds, shape, shape,
        [h.make_node("Resize", ["x", "", "scales"], ["z"], axes=[-1, 2],
                     coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
         h.make_node("Conv", ["z", "w", "b"] if bias else ["z", "w"], ["y"], pads=[1] * 4)],
        [h.make_tensor("scales", T.FLOAT, [2], [2., 2.])], dtype,
    )


def group_case(batch, height, width, groups, alpha):
    shape = [batch, 4, height, width]
    n = h.make_node
    return (
        "DriftGroupSwish", {"x": shape, "w": [4], "b": [4]}, shape, shape,
        [n("GroupNormalization", ["x", "w", "b"], ["z"], num_groups=groups, epsilon=1e-5),
         n("Swish", ["z"], ["y"], alpha=alpha)],
        [],
    )


def check(args, root, rule, feeds, mid, output, nodes, init, dtype=T.FLOAT):
    def value(name, shape):
        return h.make_tensor_value_info(name, dtype, shape)

    graph = h.make_graph(nodes, rule, [value(k, d) for k, d in feeds.items()],
                         [value("y", output)], init, value_info=[value("z", mid)])
    suffix = "-" + "x".join(map(str, output)) if args.group_matrix else ""
    if args.resize_matrix:
        suffix = f"-{T.DataType.Name(dtype)}-{output[-1]}-bias{int('b' in feeds)}"
    model = root / f"{rule}-{nodes[-1].op_type}{suffix}.onnx"
    # export-precision: synthetic convolution probes pin the selected spatial dtype
    proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=10)
    # export-precision: Synthetic operator checks preserve the explicitly selected test dtype.
    save(proto, model)
    arrays = {}
    for name, shape in feeds.items():
        arrays[name] = ((np.arange(np.prod(shape)) % 19 - 9) / 16).astype(h.tensor_dtype_to_np_dtype(dtype)).reshape(shape)
    # Run the public graph independently, before either plugin is loaded.
    if dtype != T.FLOAT:
        # Preserve the nearest Resize boundary. Compute the Conv sum in
        # FP32, then round once to the declared output type.
        conv = graph.node[-1]
        wide = [f"{v}_wide" for v in conv.input]
        casts = [h.make_node("Cast", [v], [w], to=T.FLOAT) for v, w in zip(conv.input, wide, strict=True)]
        del proto.graph.node[-1]
        proto.graph.node.extend(casts)
        proto.graph.node.append(h.make_node("Conv", wide, ["sum"], pads=[1] * 4))
        proto.graph.node.append(h.make_node("Cast", ["sum"], ["y"], to=dtype))
    source = ["::" + node.op_type for node in nodes]
    verify(args, root, rule, model, arrays, source, proto)


def check_channels(args, root, rule, width, prefix, parts):
    """Check one-token convolution and its raw history against a depthwise Conv."""
    n = h.make_node
    channels = width * 4
    row = [1, 1, channels]
    col = [1, channels, 1]
    past = [1, channels, 3]
    feeds = {"x": [1, 1, channels + 4] if prefix else col,
             "w": [channels, 1, 4], "past": past}
    arrays = {k: ((np.arange(np.prod(v)) % 19 - 9) / 16).astype("<f4").reshape(v)
              for k, v in feeds.items()}
    nodes, init, facts = [], [], {}

    def slice_row(src, dst, start, end):
        keys = [f"{dst}_{k}" for k in ("start", "end", "axis")]
        init.extend(h.make_tensor(k, T.INT64, [1], [v])
                    for k, v in zip(keys, (start, end, -1), strict=True))
        nodes.append(n("Slice", [src, *keys], [dst]))

    if prefix:
        slice_row("x", "prefix", 0, channels)
        nodes.append(n("Transpose", ["prefix"], ["chunk"], perm=[0, 2, 1]))
        facts.update(prefix=row, chunk=col)
    chunk = "chunk" if prefix else "x"
    anchor = len(nodes)
    nodes.append(n("CausalConvWithState", [chunk, "w", "", "past"], ["y", "present"]))
    outputs = {}
    if parts:
        nodes.append(n("Transpose", ["y"], ["t"], perm=[0, 2, 1]))
        facts.update(y=col, t=row)
        # Deliberately publish out of channel order, with unequal widths.
        for name, start, end in (("v", 2, 4), ("q", 0, 1), ("k", 1, 2)):
            slice_row("t", name, start * width, end * width)
            outputs[name] = [1, 1, (end - start) * width]
    else:
        outputs["y"] = col
    outputs["present"] = past

    def model(ops):
        def ports(items):
            return [h.make_tensor_value_info(k, T.FLOAT, v) for k, v in items.items()]

        graph = h.make_graph(ops, rule, ports(feeds), ports(outputs), init, value_info=ports(facts))
        # export-precision: synthetic stateful convolution probes pin FP32
        return h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=10)

    path = root / f"{rule}-{width}-{int(prefix)}-{int(parts)}.onnx"
    # export-precision: Synthetic operator checks preserve the explicitly selected test dtype.
    save(model(nodes), path)
    # Evaluate the recurrence independently with ordinary ONNX operations.
    init.extend(h.make_tensor(k, T.INT64, [1], [v]) for k, v in
                [("first", 1), ("last", 4), ("time", 2)])
    oracle = model(nodes[:anchor] + [
        n("Concat", ["past", chunk], ["history"], axis=2),
        n("Conv", ["history", "w"], ["y"], group=channels),
        n("Slice", ["history", "first", "last", "time"], ["present"]),
    ] + nodes[anchor + 1:])
    verify(args, root, rule, path, arrays, ["::" + op.op_type for op in nodes], oracle)


def verify(args, root, rule, model, arrays, source, oracle):
    if args.fixtures:
        # Keep the source on disk. The independent oracle can use a
        # different graph, including a decomposition of the recurrence.
        reference_args(oracle, arrays, None)
        return
    count = len(oracle.graph.output)
    key = f"drift/{rule}"
    cmd = ["--model", model, "--fusion", key, "--exact", "--verify-reload",
           "--atol", "0" if args.group_matrix or args.resize_matrix or args.channel_matrix else "1e-5", "--rtol", "0"]
    if args.group_matrix:
        # The two shader paths preserve operation order. Only the independent
        # ONNX evaluator may use a different reduction order.
        cmd.extend(["--reference-atol", "1e-5"])
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "5"])
    else:
        cmd.append("--verify-only")
    if args.baseline_library or args.repeat > 1:
        cmd.append("--output-digest")
    for name, array in arrays.items():
        data = root / name
        array.tofile(data)
        cmd.extend(["--input", f"{name}={data}"])
    cmd.extend(reference_args(oracle, arrays, root))
    order = "ABBA" if args.baseline_library else "B" * args.repeat
    trials = [measure(args, args.baseline_library if arm == "A" else args.library,
                      cmd, key, source, count) for arm in order]
    control, evidence = trials[0]
    result = {"model": model.name, "rule": key, "max_abs": control["max_abs"],
                  "reference_max_abs": control["reference_max_abs"], "reloaded_outputs": count}
    if args.baseline_library or args.repeat > 1:
        if any(trace != evidence or row["max_abs"] != control["max_abs"]
               or row["reference_max_abs"] != control["reference_max_abs"]
               for row, trace in trials[1:]):
            raise RuntimeError(f"{model.name} changed plans, rule counts or numerical errors")
        rows = [row for row, _ in trials]
        result.update(paired_timings(rows, order, count) if args.baseline_library
                      else repeated_timings(rows, args.runs, count))
    elif args.runs:
        if "kernel_cache" in control:
            result["kernel_cache"] = control["kernel_cache"]
        for metric in ("default_ms", "disabled_ms"):
            result[metric] = control[metric]
    if args.all:
        # Retain the actual compiler choices after checking every repetition.
        # Keep the historical single-matrix JSON format unchanged.
        result["compiler"] = evidence
    print(json.dumps(result), flush=True)


def measure(args, library, cmd, key, source, count):
    env = os.environ.copy()
    env.pop("NXRT_DRIFT_COMPILE_PARTITION", None)
    command = [args.bench, "ablate", "--ep", "ml_drift", "--plugin", "--library", library, *cmd]
    run = subprocess.run(command, env=env, text=True, capture_output=True, check=False)
    if run.returncode:
        raise RuntimeError(f"{key}: bench exit {run.returncode}: {run.stderr} {run.stdout}")
    active, control, replay = map(json.loads, run.stdout.splitlines())
    if args.runs and active["profile"] != "release":
        raise RuntimeError("timed Drift evidence requires a release bench")
    if (args.all or args.group_matrix or args.resize_matrix or args.channel_matrix) and args.runs:
        for arm in ("default", "disabled"):
            counters = control["kernel_cache"][arm]
            if (counters["prebind_hits"] != args.runs
                    or counters["entries_before"] != counters["entries_after"]
                    or any(counters[k] for k in ("misses", "evictions", "rebinds"))):
                raise RuntimeError(f"{key} unstable warm {arm} partition: {counters}")
    arms = {"default": active, "disabled": control, "reload": replay}
    rows = arms.values()
    stats = [row["stats"][key] for row in rows]
    evidence = {
        name: {"plan": row["plan"], "stats": row["stats"][key]}
        for name, row in arms.items()
    }
    # In the combined graph each rule must survive disabling its sibling.
    if args.channel_matrix and source.count("::Slice") == 4:
        sibling, = {"drift/DriftConvInputPrefix", "drift/DriftConvChannelParts"} - {key}
        if any(row["stats"].get(sibling) != {"attempts": 1, "proposals": 1, "changed": 1, "skipped": 0}
               for row in rows):
            raise RuntimeError(f"{key} interfered with {sibling}: {run.stdout}")
        for name, row in arms.items():
            evidence[name]["sibling"] = {sibling: row["stats"][sibling]}
    # Every source node must survive, including on fresh public reload.
    if (control["status"] != ("ok" if args.runs else "verified")
            or control["rules"] != [key] or control["observed_rules"] != [key]
            or replay["status"] != "reloaded" or replay["outputs"] != count
            or replay["plan"] != active["plan"] or active["plan"] == control["plan"]
            or any(row["plan"][:-1] != source or not row["plan"][-1].startswith("partition ")
                   for row in rows)
            or [(s["proposals"], s["attempts"], s["changed"], s["skipped"]) for s in stats]
            != [(1, 1, 1, 0), (1, 0, 0, 1), (1, 1, 1, 0)]):
        raise RuntimeError(f"{key} failed compiler ablation: {run.stdout}")
    return control, evidence


def run_matrix(args, root):
    if args.channel_matrix:
        for width in (4, 128):
            for rule in ("DriftConvInputPrefix", "DriftConvChannelParts"):
                check_channels(args, root, rule, width,
                               rule == "DriftConvInputPrefix", rule == "DriftConvChannelParts")
                check_channels(args, root, rule, width, True, True)
        return
    # Keep the four historical cases stable for saved plugin comparisons.
    fixtures = cases()
    if args.resize_matrix:
        fixtures = (resize_case(width, bias, dtype)
                    for dtype in (T.FLOAT, T.FLOAT16, T.BFLOAT16)
                    for width, bias in ((4, False), (12, True), (16, False)))
    elif args.group_matrix:
        fixtures = (
            group_case(2, 16, 32, 2, 1.),
            group_case(2, 43, 12, 2, -0.75),
            group_case(2, 32, 64, 4, 0.5),
            group_case(2, 129, 260, 2, -0.75),
            group_case(1, 128, 128, 1, 1.),
        )
    for fixture in fixtures:
        check(args, root, *fixture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    matrix = parser.add_mutually_exclusive_group()
    matrix.add_argument("--fixtures", type=Path, help="write all source graphs and check references without a GPU")
    matrix.add_argument("--all", action="store_true", help="verify all four matrices with the plugin")
    matrix.add_argument("--channel-matrix", action="store_true",
                        help="check stateful convolution prefix, channel parts and both together")
    matrix.add_argument("--resize-matrix", action="store_true",
                        help="check FP32, FP16 and BF16 resize tiles, partial rows and bias")
    matrix.add_argument("--group-matrix", action="store_true",
                        help="exercise aligned FP32 GroupSwish across reduction and affine layouts")
    parser.add_argument("--bench")
    parser.add_argument("--library", help="Drift plugin built with fusion-ablation")
    parser.add_argument("--baseline-library", help="compare plugin A to --library B in ABBA order")
    parser.add_argument("--repeat", type=int, default=1, help="fresh bench processes per case")
    parser.add_argument("--runs", type=int, default=0, help="time each arm after verification")
    with tempfile.TemporaryDirectory() as tmp:
        options = parser.parse_args()
        if options.runs < 0 or options.repeat < 1 or (options.repeat > 1 and (options.runs <= 0 or options.baseline_library)):
            parser.error("use positive --repeat with a single timed build and standard cases")
        if options.baseline_library and options.runs <= 0:
            parser.error("paired timings require positive --runs")
        root = options.fixtures or Path(tmp)
        if options.fixtures:
            if options.bench or options.library or options.runs:
                parser.error("use --fixtures alone for host validation or --all with a plugin")
            root.mkdir(parents=True, exist_ok=True)
            if any(root.glob("*.onnx")):
                parser.error("choose an empty fixture directory to avoid stale ONNX graphs")
        elif not (options.bench and options.library):
            parser.error("provide --bench and --library to execute the plugin")
        if options.all or options.fixtures:
            for mode in ("default", "resize", "group", "channel"):
                options.resize_matrix = mode == "resize"
                options.group_matrix = mode == "group"
                options.channel_matrix = mode == "channel"
                run_matrix(options, root)
            if len(list(root.glob("*.onnx"))) != 26:
                raise RuntimeError("expected 26 distinct spatial models across four matrices")
        else:
            run_matrix(options, root)
