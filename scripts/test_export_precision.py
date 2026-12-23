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
from onnx_projections import remove_identity_casts, use_gated_activations, use_linear_gemm, use_optional_state_inputs


def model_with_weight(dtype):
    tensor = ir.tensor(np.arange(8, dtype=dtype))
    weight = ir.val("projection", const_value=tensor)
    graph = ir.Graph([], [weight], nodes=[], initializers=[weight], name="tower")
    return ir.Model(graph, ir_version=10)


class ProjectionTest(unittest.TestCase):
    def test_grouped_affine_embedding_and_gemm_match_dense_weights(self):
        from onnx.reference import ReferenceEvaluator
        from onnx_projections import lower_affine_matrix

        for bits in (2, 4, 8):
            codes = np.arange(4 * 64, dtype=np.uint32).reshape(4, 2, 32) % (1 << bits)
            per_word = 32 // bits
            shifts = np.arange(per_word, dtype=np.uint32) * bits
            words = np.bitwise_or.reduce(codes.reshape(4, 2, -1, per_word) << shifts, axis=-1)
            scales = np.arange(1, 9, dtype=np.float16).reshape(4, 2, 1) / np.float16(64)
            offsets = np.arange(-4, 4, dtype=np.float16).reshape(4, 2, 1) / np.float16(8)
            dense = (codes.astype(np.float16) * scales + offsets).reshape(4, 64)
            table = ir.val("table", const_value=ir.tensor(dense))
            parts = [ir.val(name, const_value=ir.tensor(data)) for name, data in
                     zip(("words", "scales", "offsets"), (words, scales, offsets))]
            ids = ir.val("indices", ir.DataType.INT64, shape=(1, 3))
            x = ir.val("x", ir.DataType.FLOAT16, shape=(1, 64))
            y = ir.val("y", ir.DataType.FLOAT16, shape=(1, 4))
            rows = ir.val("rows", ir.DataType.FLOAT16, shape=(1, 3, 64))
            gather = ir.node("Gather", [table, ids], outputs=[rows])
            product = ir.node("Gemm", [x, table], {"transB": 1}, outputs=[y])
            graph = ir.Graph([x, ids], [rows, y], nodes=[gather, product], initializers=[table, *parts],
                             name="affine", opset_imports={"": 29})
            lower_affine_matrix(graph, table, parts, bits, 32)
            self.assertNotIn("table", graph.initializers)
            proto = ir.to_proto(ir.Model(graph, ir_version=14))
            onnx.checker.check_model(proto, full_check=True)
            indices = np.array([[3, -2, 0]], dtype=np.int64)
            a = np.eye(1, 64, k=35, dtype=np.float16)
            selected, projected = ReferenceEvaluator(proto).run(["rows", "y"], {"x": a, "indices": indices})
            np.testing.assert_array_equal(selected, dense[indices])
            np.testing.assert_array_equal(projected, a @ dense.T)

    def test_private_layout_stays_native_without_retyping_shared_edges(self):
        for dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
            other = ir.DataType.BFLOAT16 if dtype == ir.DataType.FLOAT16 else ir.DataType.FLOAT16
            for shared, target in [(False, dtype), (True, dtype), (False, other)]:
                x = ir.val("x", dtype, shape=(2, 3))
                wide = ir.node("Cast", [x], {"to": int(ir.DataType.FLOAT)})
                transpose = ir.node("Transpose", [wide.outputs[0]], {"perm": [1, 0]})
                flat = ir.node("Flatten", [transpose.outputs[0]])
                narrow = ir.node("Cast", [flat.outputs[0]], {"to": int(target)})
                y = ir.val("y", target, shape=(3, 2))
                out = ir.node("Identity", [narrow.outputs[0]], outputs=[y])
                outputs = [y]
                if shared:
                    transpose.outputs[0].type = ir.TensorType(ir.DataType.FLOAT)
                    transpose.outputs[0].shape = ir.Shape([3, 2])
                    outputs.append(transpose.outputs[0])
                graph = ir.Graph([x], outputs, nodes=[wide, transpose, flat, narrow, out],
                                 opset_imports={"": 29}, name="layout")
                remove_identity_casts(graph)
                if shared or target != dtype:
                    self.assertIs(out.inputs[0], narrow.outputs[0])
                    self.assertIs(transpose.inputs[0], wide.outputs[0])
                else:
                    self.assertEqual(list(graph), [transpose, flat, out])
                    self.assertIs(transpose.inputs[0], x)
                    self.assertEqual(flat.outputs[0].dtype, dtype)
                onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_identity_casts_follow_schema_types_and_keep_rounding(self):
        for dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
            with self.subTest(dtype=dtype):
                x = ir.val("x", ir.DataType.FLOAT, shape=(1, 4))
                scale = ir.val("scale", dtype, shape=(4,))
                norm = ir.node("RMSNormalization", [x, scale])
                # RMS output follows scale, even if a stale annotation says FP32.
                norm.outputs[0].dtype = ir.DataType.FLOAT
                same = ir.node("CastLike", [norm.outputs[0], scale])
                widen = ir.node("Cast", [same.outputs[0]], {"to": int(ir.DataType.FLOAT)})
                redundant = ir.node("Cast", [widen.outputs[0]], {"to": int(ir.DataType.FLOAT)})
                narrow = ir.node("CastLike", [redundant.outputs[0], scale])
                public = ir.node("CastLike", [narrow.outputs[0], scale])
                public.outputs[0].name = "output"
                graph = ir.Graph([x, scale], [public.outputs[0]],
                                 nodes=[norm, same, widen, redundant, narrow, public],
                                 opset_imports={"": 29}, name="typed")
                remove_identity_casts(graph)
                self.assertEqual(list(graph), [norm, widen, narrow, public])
                self.assertIs(widen.inputs[0], norm.outputs[0])
                self.assertIs(narrow.inputs[0], widen.outputs[0])
                self.assertEqual(graph.outputs[0].name, "output")

    def test_identity_casts_do_not_guess_custom_output_types(self):
        x = ir.val("x", ir.DataType.FLOAT)
        custom = ir.node("Add", [x, x], domain="test")
        cast = ir.node("CastLike", [custom.outputs[0], x])
        consume = ir.node("Relu", [cast.outputs[0]])
        graph = ir.Graph([x], [consume.outputs[0]], nodes=[custom, cast, consume],
                         opset_imports={"": 29, "test": 1}, name="unknown")
        remove_identity_casts(graph)
        self.assertIs(consume.inputs[0], cast.outputs[0])

    def test_decomposed_silu_product_requires_same_gate(self):
        for same in (False, True):
            x, up = [ir.val(name, ir.DataType.FLOAT, shape=(2, 3)) for name in ("x", "up")]
            sig = ir.node("Sigmoid", [x])
            act = ir.node("Mul", [sig.outputs[0], x if same else up])
            y = ir.val("y", ir.DataType.FLOAT, shape=(2, 3))
            product = ir.node("Mul", [up, act.outputs[0]], outputs=[y])
            graph = ir.Graph([x, up], [y], nodes=[sig, act, product], opset_imports={"": 29}, name="gate")
            use_gated_activations(graph)
            if same:
                self.assertEqual(list(graph), [product])
                self.assertEqual(product.op_type, "SwiGLU")
                self.assertEqual(list(product.inputs), [x, up])
            else:
                self.assertEqual([n.op_type for n in graph], ["Sigmoid", "Mul", "Mul"])
            onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_half_attention_casts_only_current_rows_and_preserves_shape_reads(self):
        from onnx_projections import use_half_attention_cache

        for mode in ("private", "shared", "unpaired"):
            fp32 = ir.DataType.FLOAT
            q, k, v, y = [ir.val(name, fp32, shape=[1, 2, 3, 4]) for name in "qkvy"]
            past = [ir.val(name, fp32, shape=[1, 2, "past", 4]) for name in ("pk", "pv")]
            present = [ir.val(name, fp32, shape=[1, 2, "total", 4]) for name in ("nk", "nv")]
            attention = ir.node("Attention", [q, k, v, None, *past], {"is_causal": 1}, outputs=[y, *present])
            read = ir.node("Identity" if mode == "shared" else "Shape", [past[0]])
            g = ir.Graph([q, k, v, *past], [y, *present], nodes=[read, attention], opset_imports={"": 29}, name="cached")
            pairs = [(x, z.name) for x, z in zip(past, present)]
            if mode != "private":
                with self.assertRaisesRegex(ValueError, "paired private"):
                    use_half_attention_cache(g, pairs[:1] if mode == "unpaired" else pairs)
                continue
            use_half_attention_cache(g, pairs)
            self.assertTrue(all(v.dtype == ir.DataType.FLOAT16 for v in past + present))
            self.assertEqual([n.inputs[0] for n in g if n.op_type == "Cast"], [q, k, v, y])
            self.assertEqual(g.outputs[0].dtype, fp32)
            self.assertEqual(g.outputs[0].name, "y")
            onnx.checker.check_model(ir.to_proto(ir.Model(g, ir_version=14)), full_check=True)

    def test_feedback_cast_pair_requires_private_matching_ports(self):
        from onnx_projections import keep_native_state_precision

        for mode in ("private", "shared", "mixed", "unpaired"):
            with self.subTest(mode=mode):
                fp32, bf16 = ir.DataType.FLOAT, ir.DataType.BFLOAT16
                past = ir.val("history", fp32, shape=(1, 5))
                raw = ir.val("raw", bf16, shape=(1, 5))
                present = ir.val("next", fp32, shape=(1, 5))
                dtype = ir.DataType.FLOAT16 if mode == "mixed" else bf16
                narrow = ir.node("Cast", [past], {"to": int(dtype)})
                update = ir.node("Cast", [narrow.outputs[0]], {"to": int(bf16)}, outputs=[raw])
                widen = ir.node("Cast", [raw], {"to": int(fp32)}, outputs=[present])
                nodes = [narrow, update, widen]
                if mode == "shared":
                    nodes.append(ir.node("Identity", [past]))
                graph = ir.Graph([past], [present], nodes=nodes, opset_imports={"": 29}, name="state")
                keep_native_state_precision(graph, [] if mode == "unpaired" else [(past, "next")])
                expected = bf16 if mode == "private" else fp32
                self.assertEqual((past.dtype, graph.outputs[0].dtype), (expected, expected))
                self.assertEqual(graph.outputs[0].name, "next")
                self.assertEqual(update.inputs[0] is past, mode == "private")
                onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_attention_omits_only_unobserved_present_pairs(self):
        for observed in (None, 1, 2):
            q = ir.val("q", ir.DataType.BFLOAT16, shape=(1, 2, 4))
            y = ir.val("y", ir.DataType.BFLOAT16, shape=(1, 2, 4))
            kv = [ir.val(name, ir.DataType.BFLOAT16, shape=(1, 1, 2, 4)) for name in ("k", "v")]
            node = ir.node("Attention", [q, q, q, None, None, None],
                           {"q_num_heads": 1, "kv_num_heads": 1}, outputs=[y, *kv])
            outputs = [y] if observed is None else [y, node.outputs[observed]]
            graph = ir.Graph([q], outputs, nodes=[node], opset_imports={"": 29}, name="cache")
            use_optional_state_inputs(graph)
            self.assertEqual(list(node.inputs), [q, q, q])
            self.assertEqual(len(node.outputs), 1 if observed is None else 3)
            onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_zero_state_does_not_change_recurrence_precision(self):
        for dtype in (ir.DataType.FLOAT, ir.DataType.FLOAT16):
            q = ir.val("q", dtype, shape=(1, 2, 4))
            zero = ir.node("Constant", [], {"value_float": 0.0})
            dims = ir.node("Constant", [], {"value_ints": [1, 1, 4, 4]})
            state = ir.node("Expand", [zero.outputs[0], dims.outputs[0]])
            y = ir.val("y", dtype, shape=(1, 2, 4))
            present = ir.val("present", ir.DataType.FLOAT, shape=(1, 1, 4, 4))
            attention = ir.node("LinearAttention", [q, q, q, state.outputs[0]],
                                {"q_num_heads": 1, "kv_num_heads": 1, "update_rule": "linear"}, outputs=[y, present])
            graph = ir.Graph([q], list(attention.outputs), nodes=[zero, dims, state, attention],
                             name="state", opset_imports={"": 29})
            use_optional_state_inputs(graph)
            self.assertEqual(len(attention.inputs), 3 if dtype == ir.DataType.FLOAT else 4)
            self.assertEqual(len(graph), 1 if dtype == ir.DataType.FLOAT else 4)
            onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_optional_zero_conv_inputs_preserve_observed_values(self):
        x = ir.val("x", ir.DataType.FLOAT, shape=(1, 2, 3))
        w = ir.val("w", ir.DataType.FLOAT, shape=(2, 1, 4))
        zero = ir.node("Constant", [], {"value_float": 0.0})
        cast = ir.node("CastLike", [zero.outputs[0], w])
        channels = ir.node("Constant", [], {"value_ints": [2]})
        bias = ir.node("Expand", [cast.outputs[0], channels.outputs[0]])
        shape = ir.node("Shape", [x])
        past = ir.node("Expand", [cast.outputs[0], shape.outputs[0]])
        y, state = [ir.val(name, ir.DataType.FLOAT, shape=(1, 2, 3)) for name in ("y", "state")]
        conv = ir.node("CausalConvWithState", [x, w, bias.outputs[0], past.outputs[0]], outputs=[y, state])
        graph = ir.Graph([x, w], [y, state, channels.outputs[0]],
                         nodes=[zero, cast, channels, bias, shape, past, conv], name="conv", opset_imports={"": 29})
        use_optional_state_inputs(graph)
        self.assertEqual(list(conv.inputs), [x, w])
        self.assertEqual(list(graph), [channels, conv])
        graph.outputs.pop()
        graph.remove(channels)
        onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_glu_preserves_attributes_order_and_observable_activations(self):
        for op, attr, fused in [("Swish", {"alpha": 1.702}, "SwiGLU"),
                                ("Gelu", {"approximate": "tanh"}, "GeGLU")]:
            for width, expose in [(5, False), (1, False), (5, True)]:
                gate = ir.val("gate", ir.DataType.FLOAT, shape=("tokens", 5))
                up = ir.val("up", ir.DataType.FLOAT, shape=("tokens", width))
                activated = ir.val("act", ir.DataType.FLOAT, shape=("tokens", 5))
                act = ir.node(op, [gate], attr, outputs=[activated])
                y = ir.val("y", ir.DataType.FLOAT, shape=("tokens", 5))
                mul = ir.node("Mul", [up, activated], outputs=[y])
                graph = ir.Graph([gate, up], [y, activated] if expose else [y],
                                 nodes=[act, mul], opset_imports={"": 29}, name="gate")
                use_gated_activations(graph)
                if expose or width == 1:
                    self.assertEqual([n.op_type for n in graph], [op, "Mul"])
                else:
                    self.assertEqual([n.op_type for n in graph], [fused])
                    self.assertEqual(list(mul.inputs), [gate, up])
                    self.assertEqual(dict(mul.attributes), dict(act.attributes))
                onnx.checker.check_model(ir.to_proto(ir.Model(graph, ir_version=14)), full_check=True)

    def test_gemm_29_preserves_leading_dimensions_and_weight_bytes(self):
        from onnx.reference import ReferenceEvaluator

        matrix = np.arange(15, dtype=np.float32).reshape(5, 3)
        for shape in ((3,), (2, 3), (2, 4, 3), (2, 1, 4, 3)):
            with self.subTest(shape=shape):
                x = ir.val("x", ir.DataType.FLOAT, shape=shape)
                w = ir.val("weight", const_value=ir.tensor(matrix))
                transpose = ir.node("Transpose", [w], {"perm": [1, 0]})
                y = ir.val("y", ir.DataType.FLOAT, shape=(*shape[:-1], 5))
                projection = ir.node("MatMul", [x, transpose.outputs[0]], outputs=[y])
                graph = ir.Graph([x], [y], nodes=[transpose, projection],
                                 initializers=[w], opset_imports={"": 29}, name="projection")
                use_linear_gemm(graph)
                model = ir.to_proto(ir.Model(graph, ir_version=14))
                onnx.checker.check_model(model, full_check=True)
                self.assertEqual([n.op_type for n in model.graph.node], ["Gemm"])
                self.assertEqual(model.graph.initializer[0].raw_data, matrix.tobytes())
                values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                actual, = ReferenceEvaluator(model).run(None, {"x": values})
                np.testing.assert_array_equal(actual, values @ matrix.T)

    def test_direct_weight_keeps_storage_and_dynamic_products_stay_matmul(self):
        from onnx.reference import ReferenceEvaluator

        matrix = np.arange(15, dtype=np.float32).reshape(3, 5)
        x = ir.val("x", ir.DataType.FLOAT, shape=[2, 4, 3])
        w = ir.val("w", const_value=ir.tensor(matrix))
        y = ir.val("y", ir.DataType.FLOAT, shape=[2, 4, 5])
        other = ir.val("other", ir.DataType.FLOAT, shape=[2, 5, 4])
        z = ir.val("z", ir.DataType.FLOAT, shape=[2, 4, 4])
        nodes = [ir.node("MatMul", [x, w], outputs=[y]), ir.node("MatMul", [y, other], outputs=[z])]
        graph = ir.Graph([x, other], [z], nodes=nodes, initializers=[w], opset_imports={"": 29}, name="mixed")
        use_linear_gemm(graph)
        model = ir.to_proto(ir.Model(graph, ir_version=14))
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual([n.op_type for n in model.graph.node], ["Gemm", "MatMul"])
        self.assertEqual(model.graph.initializer[0].raw_data, matrix.tobytes())
        values = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        right = np.arange(40, dtype=np.float32).reshape(2, 5, 4)
        actual, = ReferenceEvaluator(model).run(None, {"x": values, "other": right})
        np.testing.assert_array_equal(actual, values @ matrix @ right)

    def test_shared_transpose_and_unsupported_layouts(self):
        for opset, shape, perm in (
            (28, (5, 3), [1, 0]),
            (29, (3, 5), [0, 1]),
            (29, (2, 5, 3), [0, 2, 1]),
            (29, (5, 3), None),
        ):
            with self.subTest(opset=opset, shape=shape, perm=perm):
                x = ir.val("x", ir.DataType.FLOAT, shape=[2, 3])
                w = ir.val("weight", const_value=ir.tensor(np.ones(shape, np.float32)))
                t = ir.node("Transpose", [w], {"perm": perm} if perm else {})
                mm = ir.node("MatMul", [x, t.outputs[0]])
                graph = ir.Graph([x], [mm.outputs[0], t.outputs[0]], nodes=[t, mm],
                                 initializers=[w], opset_imports={"": opset})
                if opset != 29:
                    with self.assertRaisesRegex(ValueError, "requires ONNX opset 29, got 28"):
                        use_linear_gemm(graph)
                    self.assertEqual(mm.op_type, "MatMul")
                    continue
                use_linear_gemm(graph)
                self.assertEqual(list(graph), [t, mm])
                linear = len(shape) == 2
                self.assertEqual(mm.op_type, "Gemm" if linear else "MatMul")
                self.assertIs(mm.inputs[1], w if linear else t.outputs[0])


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
