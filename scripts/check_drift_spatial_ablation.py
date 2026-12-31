"""Verify the default plugin route for Drift spatial compiler choices."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from onnx import helper as h, save


def cases():
    n = h.make_node
    yield (
        "DriftResizeConv",
        {"x": [2, 32, 3, 12], "w": [32, 32, 3, 3]},
        [2, 32, 6, 24], [2, 32, 6, 24],
        [n("Resize", ["x", "", "scales"], ["z"], axes=[-1, 2],
           coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
         n("Conv", ["z", "w"], ["y"], pads=[1] * 4)],
        [h.make_tensor("scales", 1, [2], [2., 2.])],
    )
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
    shape = [2, 4, 16, 32]
    yield (
        "DriftGroupSwish", {"x": shape, "w": [4], "b": [4]}, shape, shape,
        [n("GroupNormalization", ["x", "w", "b"], ["z"], num_groups=2, epsilon=1e-5),
         n("Swish", ["z"], ["y"], alpha=1.)],
        [],
    )


def check(args, root, rule, feeds, mid, output, nodes, init):
    def value(name, shape):
        return h.make_tensor_value_info(name, 1, shape)

    graph = h.make_graph(nodes, rule, [value(k, d) for k, d in feeds.items()],
                         [value("y", output)], init, value_info=[value("z", mid)])
    model = root / f"{rule}-{nodes[-1].op_type}.onnx"
    # export-precision: synthetic convolution probes pin the selected spatial dtype
    save(h.make_model(graph, opset_imports=[h.make_opsetid("", 29)], ir_version=10), model)
    key = f"drift/{rule}"
    cmd = [args.bench, "ablate", "--ep", "ml_drift", "--plugin", "--library", args.library,
           "--model", model, "--fusion", key, "--exact", "--atol", "1e-5", "--rtol", "0"]
    if args.runs:
        cmd.extend(["--runs", str(args.runs), "--warmup", "5"])
    else:
        cmd.append("--verify-only")
    for name, shape in feeds.items():
        data = root / name
        ((np.arange(np.prod(shape)) % 19 - 9) / 16).astype("<f4").tofile(data)
        cmd.extend(["--input", f"{name}={data}"])
    env = os.environ.copy()
    env.pop("NXRT_DRIFT_COMPILE_PARTITION", None)
    active, control = map(json.loads, subprocess.check_output(cmd, env=env, text=True).splitlines())
    plans = [[p for p in row["plan"] if p.startswith("partition ")] for row in (active, control)]
    if (control["status"] != ("ok" if args.runs else "verified")
            or len(plans[0]) != 1 or len(plans[1]) != 1 or plans[0] == plans[1]
            or [(r["stats"][key]["changed"], r["stats"][key]["skipped"])
                for r in (active, control)] != [(1, 0), (0, 1)]):
        raise SystemExit(f"{model.name} failed compiler ablation: {active} {control}")
    print(model.name, {k: control[k] for k in ("max_abs", "default_ms", "disabled_ms") if k in control})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--library", required=True, help="Drift plugin built with fusion-ablation")
    parser.add_argument("--runs", type=int, default=0, help="time each arm after verification")
    with tempfile.TemporaryDirectory() as tmp:
        options = parser.parse_args()
        for fixture in cases():
            check(options, Path(tmp), *fixture)
