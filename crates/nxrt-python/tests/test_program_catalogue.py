"""Exercise direct catalogue programs with small matching graphs."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import nxrt
from google.protobuf import text_format
from onnx import TensorProto, helper

CATALOGUE = Path(__file__).resolve().parents[3] / "examples/inference_metadata/v3"


def test_indexed_scatter(tmp_path):
    """Ordinary graph indices carry no scheduler authority."""
    i, f = TensorProto.INT64, TensorProto.FLOAT16
    port = helper.make_tensor_value_info
    cache = ["batch", "heads", "capacity", "head_dim"]
    nodes = [
        helper.make_node("Unsqueeze", ["write_indices", "axes"], ["indices"]),
        helper.make_node("Unsqueeze", ["input_ids", "expand"], ["ids"]),
        helper.make_node("Cast", ["ids"], ["values"], to=f),
        helper.make_node(
            "ScatterElements",
            ["past_cache", "indices", "values"],
            ["present_cache"],
            axis=2,
        ),
        helper.make_node("Squeeze", ["values", "squeeze"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "write_one",
        [
            port("input_ids", i, ["batch", 1]),
            port("past_cache", f, cache),
            port("write_indices", i, ["batch"]),
            port("cache_lengths", i, ["batch"]),
        ],
        [
            port("logits", f, ["batch", "sequence", "vocab"]),
            port("present_cache", f, cache),
        ],
        [
            helper.make_tensor("axes", i, [3], [1, 2, 3]),
            helper.make_tensor("expand", i, [2], [2, 3]),
            helper.make_tensor("squeeze", i, [1], [1]),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    path = tmp_path / "scatter.nxrtpackage"
    with ZipFile(path, "w") as z:
        z.write(CATALOGUE / "18-static-cache-indexed-scatter.yaml", "inference_metadata.yaml")
        z.writestr("static_cache/decoder.onnx.textproto", text_format.MessageToString(model))
    run = nxrt.load(path, program="main")
    initial = np.arange(8, dtype=np.float16).reshape(2, 1, 4, 1)
    original = initial.copy()
    for indices, ids in [([1, 2], [8, 9]), ([2, 3], [10, 11])]:
        before = initial.copy()
        feeds = {
            "request.input_ids": np.array(ids, np.int64)[:, None],
            "request.cache": initial,
            "request.write_indices": np.array(indices, np.int64),
            "request.cache_lengths": np.array(indices, np.int64),
        }
        result = run.run(feeds)
        for row in range(2):
            single = run.run({k: v[row : row + 1] for k, v in feeds.items()})
            for key in ("next_cache", "logits"):
                np.testing.assert_array_equal(single[key][0], result[key][row])
        np.testing.assert_array_equal(initial, before)
        original[[0, 1], 0, indices, 0] = ids
        np.testing.assert_array_equal(result["next_cache"], original)
        np.testing.assert_array_equal(result["logits"].reshape(-1), ids)
        initial = result["next_cache"]
