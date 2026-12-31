"""Numerical smoke test for tiny graph fixtures, independent of NXRT.

Only handles 28, 30 and the Starling frontend. Assumes a successful,
single-row turn. No storage, transaction, revision or driver implementation.
"""

import json
from pathlib import Path

import numpy as np
import onnx
import yaml
from google.protobuf import text_format
from onnx.reference import ReferenceEvaluator

HERE = Path(__file__).resolve().parent


def run_fixture(number, inputs):
    text = next(HERE.glob(f"{number}-*.yaml")).read_text()
    base = (HERE.parents[2] / text.splitlines()[0].removeprefix("# Source: ")).parent
    doc = yaml.safe_load(text)
    program = doc["programs"][doc["default"]]
    graphs, history, outputs = {}, {}, {}
    for name, component in doc["components"].items():
        path = base / component["graph"]
        if "slots" in component:
            # ACE test double only. Feed the original tensor graph with
            # independent histories for each bound instance of the same graph.
            path = base / (path.name + ".textproto")
        graph = text_format.Parse(path.read_text(), onnx.ModelProto())
        graphs[name] = ReferenceEvaluator(graph)
        history[name] = {}
        for port in graph.graph.input:
            if "slots" in component and port.name.endswith(".0"):
                shape = [
                    {"batch": 1, "past_seq": 0}[dim.dim_param]
                    if dim.dim_param
                    else dim.dim_value
                    for dim in port.type.tensor_type.shape.dim
                ]
                history[name][port.name] = np.zeros(shape, dtype=np.float32)

    def execute(body, values):
        for step in body:
            [(op, args)] = step.items()
            if op == "invoke":
                key = args["component"]
                graph = graphs[key]
                feed = {k: values[v] for k, v in args["inputs"].items()}
                results = graph.run(None, feed | history[key])
                for port, result in zip(graph.output_names, results, strict=True):
                    if port in args["outputs"]:
                        values[args["outputs"][port]] = result
                    else:
                        prior = port.replace("present_", "past_").replace(
                            "_out.", "_in."
                        )
                        assert prior in history[key]
                        history[key][prior] = result
            elif op == "branch":
                arm = "then" if values[args["when"]].item() else "else"
                execute(args[arm], values.copy())
            elif op == "loop":
                local = values.copy()
                execute(args.get("setup", []), local)
                carry = args["carry"]
                current = {k: local[v["initial"]] for k, v in carry.items()}
                for i in range(local[args["limit"]].item()):
                    inner = local | current
                    if not inner[args["while"]].item():
                        break
                    if "index" in args:
                        inner[args["index"]] = np.array([i], dtype=np.int64)
                    execute(args["body"], inner)
                    current = {k: inner[v["next"]] for k, v in carry.items()}
                values.update(current)
            elif op == "emit":
                key = args["output"]
                mode = args.get("mode", "replace")
                if mode == "finalize":
                    continue
                value = values[args["value"]]
                if mode == "append":
                    value = np.concatenate([outputs[key], value], axis=args["axis"])
                else:
                    assert mode == "replace"
                outputs[key] = value
            else:
                raise ValueError(op)

    for key, spec in (program["inputs"] | program["constants"]).items():
        if key not in inputs:
            inputs[key] = np.full(
                spec["shape"],
                spec.get("fill", spec.get("default")),
                dtype=spec["dtype"],
            )
    execute(program["body"], inputs)
    return outputs


def compare():
    tests = HERE.parents[2] / "tests/fixtures"
    sd = json.loads(
        (tests / "comfyui_workflows/txt2img_sd15/reference.json").read_text()
    )
    result = run_fixture(
        28,
        {
            "request.input_ids": np.array([sd["prompt_tokens"]], dtype=np.int64),
            "request.negative_input_ids": np.array(
                [sd["negative_tokens"]], dtype=np.int64
            ),
        },
    )
    for name in ("image", "latent"):
        expected = np.array(sd[name]).reshape(sd[name + "_shape"])
        np.testing.assert_allclose(result[name], expected, rtol=0, atol=sd["tolerance"])
    ace = json.loads(
        (
            tests / "onnx_genai_workflows/ace_music_streaming/reference_parity.json"
        ).read_text()
    )
    result = run_fixture(
        30,
        {
            "request.input_ids": np.array([[1, 5, 9]], dtype=np.int64),
            "request.text_cond_ids": np.array([[2, 4, 6, 8]], dtype=np.int64),
        },
    )
    np.testing.assert_array_equal(result["tokens"], [ace["tokens"]])
    np.testing.assert_allclose(
        result["audio"], np.array(ace["pcm"]).reshape(1, 2, 48), rtol=0, atol=1e-6
    )
    print("Matched SD image and latent, ACE tokens and stereo PCM")


def check_frontend():
    doc = yaml.safe_load((HERE / "mobile/starlingEncoder-transducer.yaml").read_text())
    params = doc["interfaces"]["transducer"]["parameters"]
    window, hop = params["window"], params["hop"]
    feature_path = HERE.parents[2] / "mobile/catalog/starling_features.onnx.textproto"
    op = ReferenceEvaluator(
        text_format.Parse(feature_path.read_text(), onnx.ModelProto())
    )
    expected = yaml.safe_load((HERE / "mobile/starlingEncoder.yaml").read_text())[
        "programs"
    ]["main"]["inputs"]["x"]
    pcm = np.zeros(window + hop, dtype=np.float32)
    pcm[hop:window] = np.sin(np.arange(window - hop) * 0.05) * 0.1
    for start in (0, hop):
        (features,) = op.run(None, {params["pcm"]: pcm[start : start + window]})
        assert list(features.shape) == expected["shape"]
        assert (
            features.dtype == np.dtype(expected["dtype"])
            and np.isfinite(features).all()
        )
    print("Checked two overlapping Starling frontend windows")


if __name__ == "__main__":
    compare()
    check_frontend()
