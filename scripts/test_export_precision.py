"""Run with python -m unittest discover -s scripts -p test_export_precision.py."""

import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import onnx_ir as ir

import export_precision as precision


def model_with_weight(dtype):
    tensor = ir.tensor(np.arange(8, dtype=dtype))
    weight = ir.val("projection", const_value=tensor)
    graph = ir.Graph([], [weight], nodes=[], initializers=[weight], name="tower")
    return ir.Model(graph, ir_version=10)


class ExportPrecisionTest(unittest.TestCase):
    def test_preserve_payload_and_type(self):
        for dtype in (np.float16, np.int8, np.uint8):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "model.onnx"
                model = model_with_weight(dtype)
                weight = model.graph.initializers["projection"]
                precision.record_source(weight, weight.dtype)
                precision.save_model(model, path)
                actual = onnx.load(path).graph.initializer[0]
                self.assertEqual(actual.data_type, weight.dtype)
                self.assertEqual(actual.raw_data, np.arange(8, dtype=dtype).tobytes())

    def test_no_repacking_existing_checkpoint_references(self):
        with tempfile.TemporaryDirectory() as root:
            model = model_with_weight(np.float16)
            weight = model.graph.initializers["projection"]
            weight.const_value = ir.ExternalTensor(
                "weights.safetensors", 96, 16, ir.DataType.FLOAT16, shape=ir.Shape([8]),
                name=weight.name, base_dir=root,
            )
            path = Path(root) / "model.onnx"
            for options in ({"external": True}, {"external_data": "weights.bin"}):
                with self.assertRaisesRegex(ValueError, "weights.safetensors.*original byte ranges"):
                    precision.save_model(model, path, **options)
            self.assertFalse(list(Path(root).iterdir()))

    def test_reject_before_overwriting_external_data(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.onnx"
            data = path.with_suffix(".onnx.data")
            data.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "projection.*--allow-fp32"):
                precision.save_model(model_with_weight(np.float32), path, external=True)
            self.assertFalse(path.exists())
            self.assertEqual(data.read_bytes(), b"existing")

    def test_opt_in_is_scoped_and_does_not_authorize_retyping(self):
        with self.assertRaisesRegex(ValueError, "nonempty"), precision.export_scope("  "):
            self.fail()
        model = model_with_weight(np.float32)
        with precision.export_scope("FP32 reference weights"):
            precision.check_model(model, "lm")
            self.assertEqual(model.metadata_props["nxrt.export.fp32_reason"], "FP32 reference weights")
            for dtype in (ir.DataType.BFLOAT16, ir.DataType.FLOAT16, ir.DataType.INT8):
                with self.assertRaisesRegex(ValueError, "projection.*changed dtype"):
                    precision.record_source(model.graph.initializers["projection"], dtype)
        with self.assertRaisesRegex(ValueError, "--allow-fp32"):
            precision.check_model(model_with_weight(np.float32), "next")

    def test_nested_cast_and_state_port(self):
        model = model_with_weight(np.float16)
        for node in (
            ir.node("Cast", [model.graph.outputs[0]], {"to": int(ir.DataType.FLOAT)}),
            ir.node("Constant", [], {"value_float": 0.0}),
        ):
            branch = ir.Graph([], [node.outputs[0]], nodes=[node], name="branch")
            outer = ir.node("If", [], {"then_branch": branch})
            model.graph.append(outer)
            with self.assertRaisesRegex(ValueError, "branch.*--allow-fp32"):
                precision.check_model(model, "nested")
            model.graph.remove(outer)
        model.graph.inputs.append(ir.val("past_key", ir.DataType.FLOAT))
        with self.assertRaisesRegex(ValueError, "past_key.*--allow-fp32"):
            precision.check_model(model, "lm")

    def test_validate_all_components_before_package_save(self):
        package = Mock(mtp_head=None)
        package.items.return_value = [("a", model_with_weight(np.float16)), ("b", model_with_weight(np.float32))]
        with self.assertRaisesRegex(ValueError, "b graph.*FP32"):
            precision.save_package(package, "package")
        package.save.assert_not_called()

    def test_production_writers_use_precision_boundary(self):
        # Text fixtures, synthetic operator probes and diagnostics are not
        # checkpoint exports. Other raw writers must explain their use at the call.
        root = Path(__file__).parent
        for path in root.rglob("*.py"):
            if (path.name.startswith(("test_", "build_tiny_")) or "ort_ab" in path.parts
                    or path.name == "export_precision.py"):
                continue
            source = path.read_text(encoding="utf-8")
            lines = source.splitlines()
            tree = ast.parse(source)
            writers = {"save", "save_model", "export"}
            aliases = {
                alias.asname or alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module in {"onnx", "onnx_ir", "torch.onnx"}
                for alias in node.names if alias.name in writers
            }
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call):
                    continue
                if isinstance(call.func, ast.Attribute):
                    if call.func.attr not in writers or ast.unparse(call.func.value) == "export_precision":
                        continue
                elif not isinstance(call.func, ast.Name) or call.func.id not in aliases:
                    continue
                if any(k.arg == "format" and isinstance(k.value, ast.Constant)
                       and k.value.value == "textproto" for k in call.keywords):
                    continue
                self.assertRegex(
                    lines[call.lineno - 2], r"# export-precision: .+",
                    f"{path}:{call.lineno} use export_precision.save_model or save_package",
                )
