"""Regenerate offline graph fixtures and check the resulting v3 packages."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import onnx

if __package__:
    from .tiny_graph_workflows import compose
else:
    from tiny_graph_workflows import compose

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent


def check_native_export(directory, doc, verify=None):
    """Compare all declared calls against a new reader with only the moved archive."""
    import numpy as np
    import nxrt

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        archive = directory / "stages.nxrtpackage"
        with ZipFile(archive, "w") as package:
            for path in directory.rglob("*"):
                if path != archive and path.is_file():
                    package.write(path, path.relative_to(directory))
        # Exercise distinct query and borrowed-cache lengths in assistant calls.
        dims = {"groups": 4, "total_sequence": 2, "total_seq_len": 2, "q": 3, "kv_len": 5}
        rng = np.random.default_rng(7007)
        for name, program in doc["programs"].items():
            feeds = {}
            for key, port in program["inputs"].items():
                shape = tuple(d if isinstance(d, int) else dims.get(d, 1) for d in port["shape"])
                dtype = np.dtype(port["dtype"])
                data = rng.random(shape) if dtype.kind == "f" else np.ones(shape)
                feeds[key] = data.astype(dtype)
            scope = dict(feeds)
            expected = {}
            for step in program["body"]:
                if "invoke" in step:
                    call = step["invoke"]
                    graph = doc["components"][call["component"]]["graph"]
                    args = {k: scope[v] for k, v in call["inputs"].items()}
                    values = nxrt.load(directory / graph).run(list(call["outputs"]), args)
                    scope.update(zip(call["outputs"].values(), values, strict=True))
                else:
                    emit = step["emit"]
                    expected[emit["output"]] = scope[emit["value"]]
            if verify:
                verify(name, feeds, expected)
            np.savez(target / f"{name}.inputs.npz", **feeds)
            np.savez(target / f"{name}.outputs.npz", **expected)
        shutil.move(archive, target / "moved.nxrtpackage")
        shutil.rmtree(directory)
        subprocess.run(
            [sys.executable, __file__, "--read-export", tmp, *doc["programs"]],
            check=True,
        )


def read_export(directory, names):
    import numpy as np
    import nxrt

    for name in names:
        model = nxrt.load(directory / "moved.nxrtpackage", program=name)
        with np.load(directory / f"{name}.inputs.npz") as feeds:
            actual = model.run(dict(feeds))
        with np.load(directory / f"{name}.outputs.npz") as expected:
            np.testing.assert_equal(set(actual), set(expected))
            for key, values in actual.items():
                np.testing.assert_equal(values.shape, expected[key].shape)
                np.testing.assert_equal(values.dtype, expected[key].dtype)
                np.testing.assert_equal(np.isfinite(values).all(), True)
                np.testing.assert_allclose(values, expected[key], rtol=1e-5, atol=1e-5)


class TinyWorkflows(unittest.TestCase):
    def validate(self, directory):
        validator = os.environ.get("NXRT_VALIDATE_METADATA")
        if validator:
            subprocess.run([validator, str(directory)], check=True)

    def test_regenerated_packages(self):
        builders = [
            "codec", "diffusion", "gemma4_vlm", "gemma4_vlm_cuda",
            "gemma4_vlm_cuda_f16", "gemma4_vlm_cuda_routed", "gqa_embeds_cuda",
            "masked_diffusion", "tts", "tts_nested", "tts_nested_preembed",
            "tts_nested_prefill", "txt2img", "vlm", "vlm_image_input",
            "vlm_multibinding", "whisper", "whisper_cross_kv",
        ]
        native = os.environ.get("NXRT_CHECK_TINY_NATIVE") == "1"
        for name in builders:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "source"
                script = SCRIPTS / f"build_tiny_{name}.py"
                command = [sys.executable, str(script)]
                if name not in {"codec", "gqa_embeds_cuda", "vlm_multibinding"} and not name.startswith("gemma4"):
                    command.append("--output")
                command.append(str(path))
                if name not in {"codec", "gqa_embeds_cuda", "masked_diffusion", "txt2img",
                                "vlm_image_input", "whisper_cross_kv"} and not (
                    native and name == "gemma4_vlm_cuda_routed"
                ):
                    command.append("--no-validate")
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
                doc = json.loads((path / "inference_metadata.yaml").read_text())
                self.assertEqual(doc["schema_version"], "v3")
                programs = doc["programs"]
                self.assertIn(doc["default"], programs)
                self.assertEqual(set(programs), set(doc["components"]) | {doc["default"]})
                declarations = doc["components"].values()
                self.assertCountEqual(
                    [m["graph"] for m in declarations],
                    [p.name for p in path.glob("*.onnx.textproto")],
                )
                for component, declaration in doc["components"].items():
                    model = onnx.load(path / declaration["graph"], format="textproto")
                    onnx.checker.check_model(model)
                    self.assertEqual({op.domain: op.version for op in model.opset_import}[""], 29)
                    call = programs[component]["body"][0]["invoke"]
                    self.assertEqual(call["component"], component)
                    self.assertCountEqual(call["outputs"], [v.name for v in model.graph.output])
                if name == "whisper_cross_kv":
                    body = programs[doc["default"]]["body"]
                    encoder, decoder = [step["invoke"] for step in body[:2]]
                    for part in ("key", "value"):
                        self.assertEqual(encoder["outputs"][f"present_{part}_cross_0"],
                                         decoder["inputs"][f"past_{part}_cross_0"])
                self.validate(path)
                if native:
                    check_native_export(path, doc)

    def test_invalid_links_fail_before_export(self):
        x = {"dtype": "float32", "shape": [2]}
        y = {"dtype": "float32", "shape": [3]}
        stages = {
            "a": {"inputs": {"x": x}, "outputs": {"out": x}},
            "b": {"inputs": {"x": y}, "outputs": {"out": y}},
        }
        for edges, message in [
            ({"x": "missing"}, "Invalid a.missing"),
            ({"x": "out"}, "Incompatible a.out"),
            ({}, "Conflicting application contracts for x"),
        ]:
            with self.subTest(edges=edges), self.assertRaisesRegex(ValueError, message):
                compose(stages, "a", [("b", edges)])

    def test_assistant_graphs(self):
        import numpy as np

        def verify(name, feeds, expected):
            if name == "assistant":
                carry = feeds["inputs_embeds"][..., 16:]
                weights = np.random.default_rng(20260713 + sum(map(ord, "assist")))
                projection = (weights.standard_normal((16, 32)) * 0.1).astype(np.float32)
                np.testing.assert_array_equal(expected["projected_state"], carry)
                np.testing.assert_allclose(expected["logits"], carry @ projection, atol=1e-5)

        for suffix in ("", "_mixed"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "source"
                script = SCRIPTS / f"build_tiny_gemma4_assistant{suffix}.py"
                subprocess.run([sys.executable, str(script), "--output", str(target)], check=True)
                checked = ROOT / "tests/fixtures" / ("tiny-gemma4-assistant" + suffix.replace("_", "-"))
                metadata = "inference_metadata.yaml"
                self.assertEqual((target / metadata).read_bytes(), (checked / metadata).read_bytes())
                doc = json.loads((target / metadata).read_text())
                self.assertEqual(doc["default"], "target")
                self.assertEqual(set(doc["programs"]), {"target", "assistant"})
                for name, component in doc["components"].items():
                    graph = component["graph"]
                    model = onnx.load(target / graph, format="textproto")
                    onnx.checker.check_model(model)
                    self.assertEqual(model, onnx.load(checked / graph, format="textproto"))
                    self.assertEqual({op.domain: op.version for op in model.opset_import}[""], 29)
                    self.assertEqual(doc["programs"][name]["body"][0]["invoke"]["component"], name)
                self.validate(target)
                if os.environ.get("NXRT_CHECK_TINY_NATIVE") == "1":
                    check_native_export(target, doc, verify)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--read-export"]:
        read_export(Path(sys.argv[2]), sys.argv[3:])
    else:
        unittest.main()
