"""Check the three graphs emitted by the Mobius state_kv example with ONNX 1.24."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


def verify(directory: Path) -> None:
    explicit = onnx.load(directory / "explicit.onnx")
    # ONNX checks structure here. NXRT validates the experimental operator schemas.
    onnx.checker.check_model(explicit, full_check=True)
    assert {o.domain: o.version for o in explicit.opset_import} == {
        "": 29,
        "pkg.nxrt.state": 1,
    }
    assert {n.op_type for n in explicit.graph.node if n.domain == "pkg.nxrt.state"} == {
        "KVImport", "KVAppend", "KVAttention", "KVExport"
    }
    for variant in ("portable", "expanded"):
        model = onnx.load(directory / f"{variant}.onnx")
        assert {o.domain: o.version for o in model.opset_import} == {"": 29}
        assert all(not n.domain for n in model.graph.node)
        onnx.checker.check_model(model, full_check=True)
        inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        runner = ReferenceEvaluator(inferred)
        rng = np.random.default_rng(2026)
        k = np.empty((1, 1, 0, 2), dtype=np.float32)
        v = np.empty((1, 1, 0, 3), dtype=np.float32)
        for count in (1, 3, 12, 1, 47):
            q, dk, dv = (
                rng.standard_normal((1, 1, count, width), dtype=np.float32)
                for width in (2, 2, 3)
            )
            feeds = {
                "past_key_values.0.key": k,
                "past_key_values.0.value": v,
                "query": q,
                "key": dk,
                "value": dv,
            }
            k = np.concatenate((k, dk), axis=2)
            v = np.concatenate((v, dv), axis=2)
            scores = q.astype(np.float64) @ k.swapaxes(-2, -1) / np.sqrt(2.0)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v
            context, key, value = runner.run(None, feeds)
            np.testing.assert_array_equal(key, k, strict=True)
            np.testing.assert_array_equal(value, v, strict=True)
            np.testing.assert_allclose(context, expected, rtol=2e-5, atol=2e-5)
        print(f"{variant} passed checker, shape inference and 5 steps through length 64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
