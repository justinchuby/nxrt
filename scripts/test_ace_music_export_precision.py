"""Run in the converter environment with PyTorch and Mobius installed."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import onnx

import export_precision


@unittest.skipUnless(importlib.util.find_spec("mobius"), "requires the Mobius exporter")
class CheckpointPrecisionTest(unittest.TestCase):
    def test_staging_is_independent_and_portable(self):
        import torch
        from safetensors.torch import save_file

        import safetensor_export as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.safetensors"
            save_file({"x": torch.ones(16, dtype=torch.float16)}, source)
            original = source.read_bytes()
            self.assertEqual(storage.stage_file(source, source), "in place")
            for target in (root / "automatic.safetensors", root / "copy.safetensors"):
                if target.name == "copy.safetensors":
                    with patch.object(storage, "_clone", return_value=False):
                        self.assertEqual(storage.stage_file(source, target), "copy")
                else:
                    storage.stage_file(source, target)
                self.assertFalse(source.samefile(target))
                self.assertEqual(target.read_bytes(), original)
                target.write_bytes(b"independent")
                self.assertEqual(source.read_bytes(), original)

    def test_only_bit_identical_checkpoint_views_share_ranges(self):
        import torch
        from safetensors.torch import save_file

        import safetensor_export as storage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = torch.zeros(4, 8, dtype=torch.bfloat16)
            table[1, 0] = float("nan")
            draft = table.clone()
            draft[-1, -1] = -0.0
            save_file({"w": table}, root / "target.safetensors")
            save_file({"w": draft, "f16": draft.half()}, root / "draft.safetensors")
            target = storage.map_safetensors(root / "target.safetensors")["w"]
            tensors = storage.map_safetensors(root / "draft.safetensors")
            source = tensors["w"]
            self.assertIs(storage.share_identical_view(source, target), source)
            self.assertIs(storage.share_identical_view(source, tensors["f16"]), source)
            self.assertIs(storage.share_identical_view(source, target.reshape(8, 4)), source)
            candidate = target[1:3]
            shared = storage.share_identical_view(source[1:3], candidate)
            self.assertIs(shared, candidate)
            view = storage.external_tensor("w", shared)
            self.assertEqual(view.location, "target.safetensors")
            self.assertEqual(view.offset, storage.external_tensor("w", target).offset + 16)

    def test_permutations_and_unsupported_strides(self):
        import torch
        from safetensors.torch import save_file

        import safetensor_export as storage

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.safetensors"
            save_file({"conv": torch.zeros(3, 4, 5, 6, dtype=torch.float16)}, path)
            original = storage.map_safetensors(path)["conv"]
            self.assertTrue(original.is_meta)
            view, perm = storage.contiguous_view(original.permute(3, 0, 1, 2))
            self.assertEqual(perm, [3, 0, 1, 2])
            self.assertEqual(view.shape, original.shape)
            self.assertEqual(storage.external_tensor("conv", view).length, original.numel() * 2)
            with self.assertRaisesRegex(ValueError, "contiguous checkpoint view"):
                storage.external_tensor("conv", original[:, ::2])
            with self.assertRaisesRegex(ValueError, "original dtype"):
                storage.external_tensor("conv", original.float())

    def test_no_implicit_fp32_workflow(self):
        import convert_ace_music_v1_flash_mobius_opset29 as ace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "--allow-fp32"):
                ace.convert_all(root, root / "out", only={"metadata"})
            self.assertFalse((root / "out").exists())

    def test_linear_reads_both_storage_orders(self):
        import torch
        import convert_ace_music_v1_flash_mobius_opset29 as ace

        for transposed in (False, True):
            gb, _ = ace._start_builder("linear")
            x = gb.input("x", dtype=ace.ir.DataType.FLOAT, shape=[2, 4, 3])
            stored = torch.arange(15, dtype=torch.float16).reshape((3, 5) if transposed else (5, 3))
            y = ace._linear(gb, x, "linear", stored.T if transposed else stored)
            self.assertEqual([node.op_type for node in gb.graph], ["Gemm"])
            self.assertEqual(y.producer().attributes["transB"].as_int(), int(not transposed))
            self.assertEqual(tuple(y.producer().inputs[1].shape), tuple(stored.shape))
            with self.assertRaisesRegex(ValueError, "bad.weight.*rank-two"):
                ace._linear(gb, x, "bad", stored.unsqueeze(0))

    def test_linear_uses_gemm_bias_only_for_matching_checkpoint_types(self):
        import torch
        import convert_ace_music_v1_flash_mobius_opset29 as ace

        with export_precision.export_scope("Explicit FP32 bias"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                for bias_type in (dtype, torch.float32):
                    gb, _ = ace._start_builder("projection")
                    x = gb.input("x", dtype=ace.ir.DataType.FLOAT, shape=[1, "rows", 3])
                    y = ace._linear(gb, x, "proj", torch.ones(5, 3, dtype=dtype),
                                    torch.ones(5, dtype=bias_type))
                    nodes = list(gb.graph)
                    self.assertEqual(nodes[0].op_type, "Gemm")
                    self.assertEqual(nodes[0].attributes["transB"].as_int(), 1)
                    if dtype == bias_type:
                        self.assertEqual(len(nodes), 1)
                        self.assertEqual(y.producer().inputs[2].name, "proj.bias")
                    else:
                        self.assertEqual(len(nodes[0].inputs), 2)
                        self.assertEqual(y.producer().op_type, "Add")
                        self.assertEqual(y.producer().inputs[1].name, "proj.bias")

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
                package = root / "package"
                weights = ace.map_safetensors(snapshot, destination=package / snapshot.name)
                snapshot.unlink()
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
                path = package / "mixed.onnx"
                ace._save_model_external(ace.ir.Model(gb.graph, ir_version=14), path)
            package.rename(root / "moved")
            path = root / "moved" / path.name
            refs = onnx.load(path, load_external_data=False).graph.initializer
            self.assertFalse(list(root.rglob("*.onnx.data")))
            self.assertEqual(len(refs), 3)
            for tensor in refs:
                fields = {kv.key: kv.value for kv in tensor.external_data}
                self.assertEqual(fields["location"], snapshot.name)
                self.assertFalse(tensor.raw_data)
            model = onnx.load(path)
            values = {value.name: value for value in model.graph.initializer}
            for name, expected, dtype in (
                ("table", source["table"][2:30], onnx.TensorProto.BFLOAT16),
                ("projection", source["projection"], onnx.TensorProto.FLOAT16),
                ("bias", source["bias"], onnx.TensorProto.FLOAT),
            ):
                self.assertEqual(values[name].data_type, dtype)
                self.assertEqual(values[name].raw_data, expected.contiguous().view(torch.uint8).numpy().tobytes())
            for node in model.graph.node:
                if node.op_type == "Cast":
                    self.assertNotIn(node.input[0], values)

    def test_same_dtype_projections_share_input_cast_and_keep_native_edges(self):
        import convert_ace_music_v1_flash_mobius_opset29 as ace

        ir = ace.ir
        x = ir.val("x", ir.DataType.FLOAT, shape=(1, 4))
        w = ir.val("w", ir.DataType.FLOAT16, shape=(4, 4))
        w.meta["checkpoint_dtype"] = ir.DataType.FLOAT16
        a = ir.node("Gemm", [x, w])
        b = ir.node("Gemm", [x, w])
        c = ir.node("Gemm", [a.outputs[0], w])
        graph = ir.Graph([x], [b.outputs[0], c.outputs[0]], nodes=[a, b, c],
                         initializers=[w], opset_imports={"": 29}, name="edges")
        ace._match_weight_operands(graph)
        self.assertIs(a.inputs[0], b.inputs[0])
        self.assertIs(c.inputs[0], a.outputs[0])
        self.assertEqual(sum(n.op_type == "Cast" for n in graph), 3)
        self.assertTrue(all(v.dtype == ir.DataType.FLOAT for v in graph.outputs))

    def test_affine_tied_embedding_and_projection_keep_packed_row_ranges(self):
        import json
        import torch
        from safetensors.torch import save_file

        import convert_ace_music_v1_flash_mobius_opset29 as ace

        with tempfile.TemporaryDirectory() as directory, export_precision.export_scope("FP32 activation ports"):
            base = Path(directory)
            (base / "config.json").write_text(json.dumps({
                "quantization": {"mode": "affine", "group_size": 32, "bits": 4}
            }))
            prefix = "language_model.model.embed_tokens"
            raw = {
                prefix + ".weight": torch.full((12, 8), 0x76543210, dtype=torch.uint32),
                prefix + ".scales": torch.ones(12, 2, dtype=torch.bfloat16),
                prefix + ".biases": torch.zeros(12, 2, dtype=torch.bfloat16),
                "language_model.model.layers.0.linear_attn.conv1d.weight": torch.ones(4, 3, 1, dtype=torch.bfloat16),
            }
            source = base / "model.safetensors"
            save_file(raw, source)
            weights = ace._affine_lm_weights(base, base / "lm.safetensors")
            self.assertEqual((base / "lm.safetensors").read_bytes(), source.read_bytes())
            self.assertEqual(weights["model.language_model.layers.0.linear_attn.conv1d.weight"].shape, (4, 1, 3))
            table = weights["model.language_model.embed_tokens.weight"]
            gb, op = ace._start_builder("tied")
            ids = ace._add_input(gb, "ids", ace.ir.DataType.INT64, ["batch", "sequence"])
            x = op.Gather(ace._initializer(gb, "embed", table), ids, axis=0)
            y = ace._linear(gb, x, "head", table[3:9])
            y.name = "logits"
            y.type = ace.ir.TensorType(ace.ir.DataType.FLOAT)
            y.shape = ace.ir.Shape(["batch", "sequence", 6])
            path = base / "tied.onnx"
            ace._save_model_external(ace._finish_model(gb, [y]), path)
            graph = onnx.load(path, load_external_data=False).graph
            nodes = [node.op_type for node in graph.node]
            self.assertEqual(nodes.count("Unpack"), 2)
            self.assertEqual(nodes.count("Gather"), 3)
            self.assertLess(max(i for i, op in enumerate(nodes) if op == "Gather"), nodes.index("Unpack"))
            self.assertEqual(nodes[-3:], ["Flatten", "Gemm", "Cast"])
            spans = {v.name: {kv.key: kv.value for kv in v.external_data} for v in graph.initializer}
            for part, stride in (("words", 32), ("scales", 4), ("offsets", 4)):
                full, head = spans["embed." + part], spans["head.weight." + part]
                self.assertEqual(head["location"], "lm.safetensors")
                self.assertEqual(int(head["offset"]), int(full["offset"]) + 3 * stride)
                self.assertEqual(int(head["length"]), 6 * stride)
            with self.assertRaisesRegex(ValueError, "whole UINT32"):
                ace.AffineMatrix(table.words, table.scales, table.offsets, 4, 31)

    def test_looped_lm_preserves_each_stage(self):
        import torch
        from safetensors.torch import save_file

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
        with (ace.override_flags(experimental_opset29=True),
              ace.build_context(ace.STANDARD_OPSET29_CAPS, ace.ir.DataType.FLOAT)):
            layer = ace.Qwen35DecoderLayer(arch, layer_idx=0)
            gb, op = ace._start_builder("refiner")
            hidden = ace._add_input(gb, "hidden", ace.ir.DataType.FLOAT, [1, 5, 32])
            _, query = ace._dit_gdn_with_query(op, layer.linear_attn, hidden, return_query=True)
            self.assertEqual(query.producer().op_type, "Split")
            self.assertIs(query, query.producer().outputs[0])
            self.assertEqual(sum(n.op_type == "CausalConvWithState" for n in gb.graph), 1)
            ace._normalize_to_standard_opset29(ace.ir.Model(gb.graph, ir_version=14))
            conv = next(n for n in gb.graph if n.op_type == "CausalConvWithState")
            self.assertEqual(len(conv.inputs), 2)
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
                base = Path(directory)
                save_file(weights, base / "lm.safetensors")
                save_file(loop, base / "loop.safetensors")
                weights = ace.map_safetensors(base / "lm.safetensors")
                loop = ace.map_safetensors(base / "loop.safetensors")
                for stage in ("prelude", "recurrent", "coda"):
                    path = Path(directory) / f"{stage}.onnx"
                    ace._build_lm_stage(
                        stage, arch, range(2), weights, loop, 1e-6, path,
                        projection_rows=slice(8, 32), stage=stage, max_pos=16,
                    )
                    graph = onnx.load(path, load_external_data=False).graph
                    external = {
                        t.name: {kv.key: kv.value for kv in t.external_data}
                        for t in graph.initializer if t.external_data
                    }
                    self.assertTrue(external)
                    if stage == "prelude":
                        table = external["embed_tokens.weight"]
                    if stage == "coda":
                        head = external["lm_head.weight"]
                        self.assertEqual(head["location"], table["location"])
                        self.assertEqual(int(head["offset"]), int(table["offset"]) + 8 * 32 * 2)
                        self.assertEqual(int(head["length"]), 24 * 32 * 2)
                        stop = base / "stop_coda.onnx"
                        ace._build_lm_stage(
                            "stop_coda", arch, range(2), weights, loop, 1e-6, stop,
                            projection_rows=slice(8, 32), stop_rows=(2, 6), stage="coda", max_pos=16,
                        )
                        stopped = onnx.load(stop, load_external_data=False).graph
                        self.assertEqual(stopped.output[0].type.tensor_type.shape.dim[-1].dim_value, 26)
                        for i, row in enumerate((2, 6)):
                            param = next(t for t in stopped.initializer if t.name == f"stop_{i}.weight")
                            span = {item.key: item.value for item in param.external_data}
                            self.assertEqual(span["location"], table["location"])
                            self.assertEqual(int(span["offset"]), int(table["offset"]) + row * 32 * 2)
                            self.assertEqual(int(span["length"]), 32 * 2)
                        text = base / "text_coda.onnx"
                        ace._build_lm_stage(
                            "text_coda", arch, range(2), weights, loop, 1e-6, text,
                            projection_rows=slice(0, 8), stage="coda", max_pos=16,
                        )
                        graph_text = onnx.load(text, load_external_data=False).graph
                        projection = next(t for t in graph_text.initializer if t.name == "lm_head.weight")
                        span = {item.key: item.value for item in projection.external_data}
                        self.assertEqual(span["location"], table["location"])
                        self.assertEqual(span["offset"], table["offset"])
                        self.assertEqual(int(span["offset"]) + int(span["length"]), int(head["offset"]))
                        self.assertEqual(projection.dims, [8, 32])
                    types = {t.name: t.data_type for t in graph.initializer}
                    self.assertIn("SwiGLU", {node.op_type for node in graph.node})
                    norms = {n.output[0] for n in graph.node if n.op_type == "RMSNormalization"}
                    self.assertTrue(norms)
                    matrices = []
                    for node in graph.node:
                        if node.op_type == "CastLike":
                            self.assertNotIn(node.input[0], norms, "redundant FP32 norm boundary")
                        if node.op_type == "Transpose" and node.input[0] in external:
                            self.fail(f"unexpected weight transpose: {node.input[0]}")
                        self.assertNotEqual(node.op_type, "MatMul")
                        if node.op_type == "Gemm":
                            self.assertEqual({a.name: a.i for a in node.attribute}["transB"], 1)
                            self.assertIn(node.input[1], external)
                            matrices.append(types[node.input[1]])
                    self.assertTrue(matrices)
                    self.assertEqual(set(matrices), {ace.tensor_adapters.from_torch_dtype(dtype)})

                    verify = base / f"verify_{stage}.onnx"
                    ace._build_lm_stage(
                        f"verify_{stage}", arch, range(2), weights, loop, 1e-6, verify,
                        projection_rows=slice(8, 32), stage=stage, max_pos=16, tap_ports={"tap.0"}, verify=True,
                    )
                    checked = onnx.load(verify, load_external_data=False).graph
                    self.assertEqual(external, {
                        t.name: {kv.key: kv.value for kv in t.external_data}
                        for t in checked.initializer if t.external_data
                    })
                    outputs = {v.name: v.type.tensor_type.shape.dim for v in checked.output}
                    self.assertEqual(outputs["tap.0"][1].dim_param, "sequence")
                    if stage == "coda":
                        self.assertEqual(outputs["logits"][1].dim_param, "sequence")
                        self.assertEqual(graph.output[0].type.tensor_type.shape.dim[1].dim_value, 1)

                    self.assertFalse(any(v.name.startswith("trace.") for v in graph.output))
                    self.assertEqual(len(outputs["trace.ssm_out.0"]), 5)
                    self.assertEqual(outputs["trace.ssm_out.0"][1].dim_param, "sequence")
                    traces = {v.name: v.type.tensor_type.elem_type for v in checked.output}
                    self.assertEqual(traces["trace.conv_out.0"], ace.tensor_adapters.from_torch_dtype(dtype))
                    for model in (graph, checked):
                        ports = {v.name: v.type.tensor_type.elem_type for v in [*model.input, *model.output]}
                        self.assertEqual(ports["conv_in.0"], traces["trace.conv_out.0"])
                        if model is graph:
                            self.assertEqual(ports["conv_out.0"], ports["conv_in.0"])
                            self.assertEqual(ports["ssm_out.0"], ports["ssm_in.0"])
                        else:
                            self.assertNotIn("conv_out.0", ports)
                            self.assertNotIn("ssm_out.0", ports)
                        self.assertEqual(ports["ssm_in.0"], onnx.TensorProto.FLOAT)
                    commit = onnx.load(base / f"commit_{stage}.onnx").graph
                    for model in (graph, checked, commit):
                        cache_ports = [v for v in [*model.input, *model.output] if v.name.startswith(("past_", "present_"))]
                        self.assertEqual(len(cache_ports), 4)
                        self.assertTrue(all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16 for v in cache_ports))
                    self.assertFalse(any(node.op_type == "Cast" for node in commit.node))
                    self.assertTrue(all(not t.external_data and t.data_type == onnx.TensorProto.INT64
                                        for t in commit.initializer))
                    self.assertEqual({v.name for v in commit.output}, {
                        "conv_in.0", "ssm_in.0", "past_key.1", "past_value.1"
                    })
