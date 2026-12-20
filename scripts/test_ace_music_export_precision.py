"""Run in the converter environment with PyTorch and Mobius installed."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import onnx

import export_precision


@unittest.skipUnless(importlib.util.find_spec("mobius"), "requires the Mobius exporter")
class CheckpointPrecisionTest(unittest.TestCase):
    def test_no_implicit_fp32_workflow(self):
        import convert_ace_music_v1_flash_mobius_opset29 as ace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "--allow-fp32"):
                ace.convert_all(root, root / "out", only={"metadata"})
            self.assertFalse((root / "out").exists())

    def test_mixed_checkpoint_survives_layout_changes(self):
        import torch
        from safetensors.torch import save_file

        import convert_ace_music_v1_flash_mobius_opset29 as ace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "weights.safetensors"
            source = {
                "table": torch.arange(1024, dtype=torch.bfloat16).reshape(32, 32),
                "projection": torch.arange(1024, dtype=torch.float16).reshape(32, 32),
                "bias": torch.arange(32, dtype=torch.float32),
            }
            save_file(source, snapshot)
            with self.assertRaisesRegex(ValueError, "bias.*--allow-fp32"):
                ace.map_safetensors(snapshot)
            with export_precision.export_scope("FP32 source bias and workflow output"):
                weights = ace.map_safetensors(snapshot)
                gb, op = ace._start_builder("mixed")
                ids = gb.input("ids", dtype=ace.ir.DataType.INT64, shape=[1])
                table = ace._initializer(gb, "table", weights["table"][2:30])
                projection = ace._initializer(gb, "projection", weights["projection"])
                bias = ace._initializer(gb, "bias", weights["bias"])
                hidden = op.Gather(table, ids, axis=0)
                result = op.Add(op.MatMul(hidden, op.Transpose(projection, perm=[1, 0])), bias)
                result.type = ace.ir.TensorType(ace.ir.DataType.FLOAT)
                result.shape = ace.ir.Shape([1, 32])
                gb.add_output(result, "output")
                path = root / "mixed.onnx"
                ace._save_model_external(ace.ir.Model(gb.graph, ir_version=14), path)
            model = onnx.load(path)
            values = {value.name: value for value in model.graph.initializer}
            for name, expected, dtype in (
                ("table", source["table"][2:30], onnx.TensorProto.BFLOAT16),
                ("projection_T", source["projection"].T, onnx.TensorProto.FLOAT16),
                ("bias", source["bias"], onnx.TensorProto.FLOAT),
            ):
                self.assertEqual(values[name].data_type, dtype)
                self.assertEqual(values[name].raw_data, expected.contiguous().view(torch.uint8).numpy().tobytes())
            for node in model.graph.node:
                if node.op_type == "Cast":
                    self.assertNotIn(node.input[0], values)

    def test_looped_lm_preserves_each_stage(self):
        import torch

        import convert_ace_music_v1_flash_mobius_opset29 as ace

        arch = ace._qwen35_arch_config(
            dict(
                hidden_size=32, intermediate_size=64, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, num_hidden_layers=2,
                vocab_size=100, layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2, linear_num_value_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16,
            ),
            max_pos=16,
        )
        for dtype in (torch.bfloat16, torch.float16):
            with (
                self.subTest(dtype=dtype),
                ace.override_flags(experimental_opset29=True),
                ace.build_context(ace.STANDARD_OPSET29_CAPS, ace.ir.DataType.FLOAT),
                export_precision.export_scope("FP32 recurrent state"),
                tempfile.TemporaryDirectory() as directory,
            ):
                weights = {}
                for index in range(2):
                    layer = ace.Qwen35DecoderLayer(arch, layer_idx=index)
                    for key, param in layer.named_parameters():
                        name = f"model.language_model.layers.{index}.{key}"
                        weights[name] = torch.zeros(list(param.shape), dtype=dtype)
                weights["model.language_model.norm.weight"] = torch.ones(32, dtype=dtype)
                weights["model.language_model.embed_tokens.weight"] = torch.ones(100, 32, dtype=dtype)
                loop = {
                    "dt_bias": torch.ones(32, dtype=dtype),
                    "log_a": torch.ones(32, dtype=dtype),
                    "projection.weight": torch.ones(32, 32, dtype=dtype),
                }
                for stage in ("prelude", "recurrent", "coda"):
                    path = Path(directory) / f"{stage}.onnx"
                    ace._build_lm_stage(
                        stage, arch, range(2), weights, loop, 1e-6, path,
                        music_ids=slice(8, 32), stage=stage, max_pos=16,
                    )
                    graph = onnx.load(path).graph
                    types = {t.name: t.data_type for t in graph.initializer}
                    matrices = [types[n.input[1]] for n in graph.node if n.op_type == "MatMul" and n.input[1] in types]
                    self.assertTrue(matrices)
                    self.assertEqual(set(matrices), {ace.tensor_adapters.from_torch_dtype(dtype)})
