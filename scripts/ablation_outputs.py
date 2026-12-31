"""Qualify repeated rule timings and paired build comparisons."""

import math
import re
import statistics


def paired_outputs(trials, expected_count=None):
    """Compare like arms across builds. Within-build tolerances are separate."""
    reference = {}
    for index, row in enumerate(trials):
        for arm in ("default", "disabled"):
            key = f"{arm}_output_sha256"
            values = row.get(key)
            if (not isinstance(values, list) or not values
                    or any(not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                           for digest in values)):
                raise RuntimeError(f"trial {index} lacks valid {key}, rebuild both nxrt-bench binaries")
            if expected_count is None:
                expected_count = len(values)
            if len(values) != expected_count:
                raise RuntimeError(f"trial {index} {arm} returned {len(values)} outputs, expected {expected_count}")
            for slot, (before, after) in enumerate(zip(reference.setdefault(key, values), values)):
                if before != after:
                    raise RuntimeError(f"trial {index} {arm} output {slot} changed dtype, shape or bytes")
    return reference


def repeated_timings(trials, runs, expected_count):
    """Compare the enabled path with its control within each fresh process."""
    rows = list(trials)
    if len(rows) < 2 or runs < 1:
        raise RuntimeError("repeated timings need multiple processes and positive runs")
    result = paired_outputs(rows, expected_count)
    for key in ("default_ms", "disabled_ms"):
        samples = [row[key] for row in rows]
        if not all(math.isfinite(x) and x > 0 for x in samples):
            raise RuntimeError(f"invalid {key} samples: {samples}")
        result[key] = samples
    for key in ("kernel_cache", "default_startup", "disabled_startup"):
        if any(key in row for row in rows):
            result[key] = [row.get(key) for row in rows]
    ratios = [row["default_ms"] / row["disabled_ms"] for row in rows]
    if not all(math.isfinite(x) and x > 0 for x in ratios):
        raise RuntimeError(f"invalid active/disabled ratios: {ratios}")
    return dict(result, runs_per_process=runs, active_over_disabled=ratios,
                median_ratio=statistics.median(ratios))


def paired_timings(trials, order, expected_count=None):
    """Publish ratios only after every trial qualifies."""
    rows = list(trials)
    if len(rows) != len(order) or set(order) != {"A", "B"}:
        raise RuntimeError("paired timing needs a baseline and candidate label for every trial")
    result = dict(order=order, **paired_outputs(rows, expected_count))
    if any("kernel_cache" in row for row in rows):
        result["kernel_cache"] = [row.get("kernel_cache") for row in rows]
    for key in ("default_ms", "disabled_ms"):
        samples = [row[key] for row in rows]
        if not all(math.isfinite(x) and x > 0 for x in samples):
            raise RuntimeError(f"invalid {key} samples: {samples}")
        a, b = (statistics.median(x for x, label in zip(samples, order) if arm == label)
                for arm in "AB")
        result[key] = {"samples": samples, "baseline": a, "candidate": b, "ratio": b / a}
    return result


def reference_args(model, arrays, root):
    """Evaluate an authored ONNX graph once, independently of any optimized arm."""
    import numpy as np
    from onnx import helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    args = []
    outputs = ReferenceEvaluator(model).run(None, arrays)
    for index, (port, array) in enumerate(zip(model.graph.output, outputs, strict=True)):
        tensor = port.type.tensor_type
        shape = tuple(dim.dim_value for dim in tensor.shape.dim)
        if (array.dtype != helper.tensor_dtype_to_np_dtype(tensor.elem_type)
                or array.shape != shape or not np.isfinite(array).all()):
            raise ValueError(f"{model.graph.name}: invalid reference for {port.name}, "
                             f"expected finite {tensor.elem_type} {shape}, got {array.dtype} {array.shape}")
        if root is None:
            continue  # CI validates the oracle without adding files to the model directory.
        path = root / f"reference-{index}.pb"
        path.write_bytes(numpy_helper.from_array(array, port.name).SerializeToString())
        args.extend(["--reference-output", str(path)])
    return args
