"""Run the published contract examples through the direct Native tensor API."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import nxrt
import pytest
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "specs/contracts/examples"
HEAD = ROOT / "tests/fixtures/onnx_genai_workflows/decision_sets"


def package(path, example, graph_name, graph, with_tokenizer=True):
    with ZipFile(path, "w") as z:
        z.write(EXAMPLES / f"{example}.yaml", "inference_metadata.yaml")
        z.writestr(graph_name, graph)
        if with_tokenizer:
            z.write(HEAD / "tokenizer.json", "tokenizer.json")


def test_tools_direct(tmp_path):
    path = tmp_path / "tokens.nxrtpackage"
    tokens = TensorProto.INT64
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input_ids"], ["tokens"])],
        "echo",
        [helper.make_tensor_value_info("input_ids", tokens, [1, "prompt"])],
        [helper.make_tensor_value_info("tokens", tokens, [1, "generated"])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
    ).SerializeToString()
    package(path, "tools", "generate.onnx", model, with_tokenizer=False)
    with pytest.raises(ValueError, match="tokenizer.json"):
        nxrt.load(path, program="generate")
    package(path, "tools", "generate.onnx", model)
    run = nxrt.load(path, program="generate")
    ids = np.array([[4, 6, 9]], dtype=np.int64)
    np.testing.assert_array_equal(run.run({"prompt_ids": ids})["reply_ids"], ids)


def test_packed_head_direct(tmp_path):
    path = tmp_path / "decide.nxrtpackage"
    name = "model.onnx.textproto"
    package(path, "decision", name, (HEAD / name).read_bytes())
    run = nxrt.load(path, program="main")
    # Isolated attention, two and three options, a two-token label and padding.
    args = {
        "set.tokens": [[4, 6]],
        "set.token_spans": [[0, 0, 0, 0], [1, 1, 0, 1]],
        "set.answer_positions": [0, 1],
        "set.label_ids": [[4, 0], [5, 0], [4, 6], [5, 0], [6, 0]],
        "set.label_mask": [[1, 0], [1, 0], [1, 1], [1, 0], [1, 0]],
        "set.label_questions": [0, 0, 1, 1, 1],
    }
    feeds = {k: np.asarray(v, dtype=np.int64) for k, v in args.items()}
    feeds["set.attention_bias"] = np.array([[[[0, -1000], [-1000, 0]]]], np.float32)
    out = run.run(feeds)
    assert out["prompt_tokens"].item() == 2
    # Fixture embedding (id - 4) / 8 times role scale (role + 1).
    weights = (-1.0) ** np.arange(32) * np.arange(1, 33) / 16
    np.testing.assert_allclose(out["label_logits"], np.outer([0, 0.5], weights))
    scores = np.exp(0.5 * np.array([weights[4] + weights[6], weights[5], weights[6]]))
    expected = np.r_[0.5, 0.5, scores / scores.sum()]
    np.testing.assert_allclose(out["probabilities"], expected, atol=1e-6)
