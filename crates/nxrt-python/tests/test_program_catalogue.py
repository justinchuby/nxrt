"""Exercise direct catalogue programs with small matching graphs."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import nxrt
import pytest
from google.protobuf import text_format
from onnx import ModelProto, TensorProto, helper
from onnx.reference import ReferenceEvaluator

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


def test_guided_image_and_latent(tmp_path):
    fixture = CATALOGUE.parents[2] / "tests/fixtures/comfyui_workflows/txt2img_sd15"
    ref = json.loads((fixture / "reference.json").read_text())
    path = tmp_path / "guided.nxrtpackage"
    with ZipFile(path, "w") as z:
        z.write(next(CATALOGUE.glob("28-*.yaml")), "inference_metadata.yaml")
        for f in fixture.rglob("*.onnx.textproto"):
            z.write(f, f.relative_to(fixture))
    run = nxrt.load(path, program="main")
    inputs = {
        "request.input_ids": np.asarray([ref["prompt_tokens"]], np.int64),
        "request.negative_input_ids": np.asarray([ref["negative_tokens"]], np.int64),
    }
    for _ in range(2):
        result = run.run(inputs)
        for name in ("image", "latent"):
            expected = np.asarray(ref[name]).reshape(ref[name + "_shape"])
            np.testing.assert_allclose(result[name], expected, rtol=0, atol=ref["tolerance"])


@pytest.mark.parametrize(
    ("entry", "source"),
    [
        ("starlingFeatures", "starling_features"),
        ("nanoFeatures", "cohere_features"),
        ("nemoFeatures", "nemo_features"),
        ("normalize", "mobilenet_input"),
    ],
)
def test_frontend(tmp_path, entry, source):
    path = tmp_path / "frontend.nxrtpackage"
    graph = CATALOGUE.parents[2] / f"mobile/catalog/{source}.onnx.textproto"
    with ZipFile(path, "w") as z:
        z.write(CATALOGUE / "mobile" / f"{entry}.yaml", "inference_metadata.yaml")
        z.write(graph, "model.onnx.textproto")
    run = nxrt.load(path, program="main")
    oracle = ReferenceEvaluator(text_format.Parse(graph.read_text(), ModelProto()))
    if entry == "normalize":
        cases = [{"rgb": np.arange(224 * 224 * 3, dtype=np.uint8).reshape(1, 224, 224, 3)}]
    else:
        pcm = (0.1 * np.sin(np.arange(12560) * 0.05)).astype(np.float32)
        if entry == "starlingFeatures":
            cases = [{"pcm": pcm[i : i + 7440]} for i in (0, 5120)]
        else:
            cases = [{"pcm": pcm[None, :n]} for n in (8000, 12560)]
    for feeds in cases:
        actual = run.run(feeds)
        expected = oracle.run(None, feeds)
        assert actual.keys() == set(oracle.output_names)
        for key, target in zip(oracle.output_names, expected, strict=True):
            assert actual[key].dtype == target.dtype
            assert np.isfinite(actual[key]).all()
            np.testing.assert_allclose(actual[key], target, rtol=1e-4, atol=1e-4)
