import tempfile
import unittest
from pathlib import Path

import onnx
import onnx_ir as ir

if __package__:
    from .build_tiny_diffusion import build_denoiser
    from .tiny_onnx import ort_reference_bytes, save_model, textproto_bytes
else:
    from build_tiny_diffusion import build_denoiser
    from tiny_onnx import ort_reference_bytes, save_model, textproto_bytes


class TinyOnnxTests(unittest.TestCase):
    def test_runtime_bytes_follow_saved_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "denoiser.onnx.textproto"
            build_denoiser(path)
            expected = onnx.load(path, format="textproto")
            actual = onnx.load_from_string(textproto_bytes(path))
            onnx.checker.check_model(actual)
            self.assertEqual(actual.graph.node, expected.graph.node)
            self.assertEqual(actual.graph.initializer, expected.graph.initializer)
            self.assertEqual(actual.opset_import, expected.opset_import)
            original = path.read_bytes()
            reference = onnx.load_from_string(ort_reference_bytes(path))
            self.assertEqual(reference.opset_import[0].version, 28)
            self.assertEqual(actual.opset_import[0].version, 29)
            self.assertEqual(path.read_bytes(), original)

    def test_invalid_onnx_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.onnx.textproto"
            build_denoiser(path)
            model = ir.load(path, format="textproto")
            model.graph[0].op_type = "UnknownFixtureOperator"
            with self.assertRaisesRegex(
                onnx.checker.ValidationError, "UnknownFixtureOperator"
            ):
                save_model(model, path)
