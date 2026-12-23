"""Standard ONNX projections over checkpoint storage in its original layout."""

import numpy as np
import onnx
import onnx_ir as ir

OPSET = 29


def _keep_layout_precision(graph, node, types):
    """Bypass a lossless FP32 round trip around private data rearrangements."""
    result = node.outputs[0]
    dtype = types.get(result)
    if result.is_graph_output() or dtype not in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
        return
    value = node.inputs[0]
    layouts = []
    while (layout := _standard(value, "Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "Slice")):
        if layout.graph is not graph or value.is_graph_output() or len(value.uses()) != 1:
            return
        layouts.append(layout)
        value = layout.inputs[0]
    widen = _standard(value, "Cast")
    if (not layouts or widen is None or widen.graph is not graph or types.get(value) != ir.DataType.FLOAT
            or types.get(widen.inputs[0]) != dtype):
        return
    layouts[-1].replace_input_with(0, widen.inputs[0])
    for layout in layouts:
        types[layout.outputs[0]] = dtype
        layout.outputs[0].dtype = dtype
    if not value.uses() and not value.is_graph_output():
        graph.remove(widen, safe=True)


def remove_identity_casts(graph: ir.Graph) -> None:
    """Follow ONNX type variables after inserting checkpoint precision boundaries."""
    if graph.opset_imports.get("") != OPSET:
        return
    # Builder annotations on intermediate values may predate operand matching.
    # Only trust ports and initializers, then propagate schema equalities.
    types = {v: v.dtype for v in (*graph.inputs, *graph.initializers.values()) if v.dtype}
    schemas = {}
    for node in list(graph):
        if node.domain or node.overload:
            continue
        if node.op_type not in schemas:
            if not onnx.defs.has(node.op_type, OPSET, ""):
                continue
            schemas[node.op_type] = onnx.defs.get_schema(node.op_type, OPSET)
        schema = schemas[node.op_type]
        bindings = {
            port.type_str: types[value]
            for port, value in zip(schema.inputs, node.inputs)
            if value in types and port.is_homogeneous
        }
        for port, value in zip(schema.outputs, node.outputs):
            if port.is_homogeneous and port.type_str in bindings:
                types[value] = bindings[port.type_str]
        if node.op_type not in ("Cast", "CastLike"):
            continue
        source, result = node.inputs[0], node.outputs[0]
        if node.op_type == "Cast":
            target = node.attributes["to"]
            if target.is_ref():
                continue
            types[result] = ir.DataType(target.as_int())
            _keep_layout_precision(graph, node, types)
        if (not result.is_graph_output() and source in types
                and types[source] in (ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16)
                and types[source] == types.get(result)):
            result.replace_all_uses_with(source)
            graph.remove(node, safe=True)


def use_linear_gemm(graph: ir.Graph) -> None:
    """Lower floating Linear projections, preserving every leading axis of A."""
    version = graph.opset_imports.get("")
    if version != OPSET:
        raise ValueError(f"Linear export requires ONNX opset {OPSET}, got {version}. Convert the graph before export.")
    for node in list(graph):
        if node.domain or node.overload or node.op_type != "MatMul":
            continue
        rhs = node.inputs[1]
        transpose = rhs.producer()
        weight = rhs
        trans_b = False
        if transpose is not None:
            if transpose.domain or transpose.overload or transpose.op_type != "Transpose":
                continue
            weight = transpose.inputs[0]
            perm = transpose.attributes.get("perm")
            axes = tuple(perm.as_ints()) if perm is not None else (1, 0)
            if axes not in ((1, 0), (0, 1)):
                continue
            trans_b = axes == (1, 0)
        if not weight.is_initializer() or weight.shape is None or len(weight.shape) != 2:
            continue
        if weight.dtype not in (ir.DataType.FLOAT, ir.DataType.DOUBLE, ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
            continue
        node.op_type = "Gemm"
        node.version = OPSET
        if transpose is not None:
            node.replace_input_with(1, weight)
            if trans_b:
                node.attributes["transB"] = ir.AttrInt64("transB", 1)
            if not rhs.uses() and not rhs.is_graph_output():
                graph.remove(transpose, safe=True)


def _same_shape(gate: ir.Value, up: ir.Value) -> bool:
    if gate.shape is not None and up.shape is not None:
        if gate.shape != up.shape:
            return False
        if all(isinstance(d, int) or d.value is not None for d in gate.shape):
            return True
    # Mobius may omit intermediate shapes. Sibling Gemms preserve identical
    # leading dimensions when they read the same input without transposing A.
    widths = []
    source = None
    for value in (gate, up):
        node = value.producer()
        if node is None or node.domain or node.overload or node.op_type != "Gemm":
            return False
        if "transA" in node.attributes or (source is not None and node.inputs[0] is not source):
            return False
        source, weight = node.inputs[:2]
        if weight.shape is None or len(weight.shape) != 2:
            return False
        trans_b = node.attributes.get("transB")
        widths.append(weight.shape[0 if trans_b and trans_b.as_int() else 1])
    return isinstance(widths[0], int) and widths[0] == widths[1]


def _standard(value, *kinds):
    node = value.producer() if value is not None else None
    if node is not None and not node.domain and not node.overload and node.op_type in kinds:
        return node
    return None


def _drop_unused(graph, value):
    # Only prune the generated scalar and shape expressions we disconnected.
    node = _standard(value, "Constant", "Cast", "CastLike", "Expand", "Shape", "Concat")
    if node is None or node.graph is not graph or len(node.outputs) != 1 or value.uses() or value.is_graph_output():
        return
    inputs = tuple(node.inputs)
    graph.remove(node, safe=True)
    for operand in inputs:
        _drop_unused(graph, operand)


def use_half_attention_cache(graph: ir.Graph, state_pairs) -> None:
    """Select FP16 for declared FP32 self-attention state before binding ports.

    ONNX ties Q, K and Y to the key cache and V to the value cache. Convert
    only this invocation's rows. Never cast an entire history or a weight.
    """
    pairs = dict(state_pairs)
    for node in list(graph):
        if node.domain or node.overload or node.op_type != "Attention" or len(node.inputs) < 6:
            continue
        past = node.inputs[4:6]
        if not any(value in pairs for value in past):
            continue
        if (len(node.inputs) != 6 or len(node.outputs) != 3 or node.inputs[3] is not None
                or any(v is None or v.is_initializer() or v.dtype not in (None, ir.DataType.FLOAT)
                       for v in node.inputs[:3])
                or any(value not in graph.inputs or value.is_initializer() or value.is_graph_output()
                       or value.dtype != ir.DataType.FLOAT
                       or pairs.get(value) != present.name or present not in graph.outputs
                       or present.dtype != ir.DataType.FLOAT or present.uses()
                       or any((user is node and slot < 4)
                              or (user is not node and (user.domain or user.op_type != "Shape"))
                              for user, slot in value.uses())
                       for value, present in zip(past, node.outputs[1:]))):
            raise ValueError(f"{node.name} requires paired private FP32 Attention caches before FP16 export")
        for value in (*past, *node.outputs[1:]):
            value.dtype = ir.DataType.FLOAT16
        for index, value in enumerate(node.inputs[:3]):
            cast = ir.node("Cast", [value], {"to": int(ir.DataType.FLOAT16)})
            cast.outputs[0].dtype = ir.DataType.FLOAT16
            graph.insert_before(node, cast)
            node.replace_input_with(index, cast.outputs[0])
        result = node.outputs[0]
        restored = ir.val(result.name, dtype=ir.DataType.FLOAT, shape=result.shape)
        result.name = f"{result.name}_fp16"
        result.dtype = ir.DataType.FLOAT16
        result.replace_all_uses_with(restored, replace_graph_outputs=True)
        graph.insert_after(node, ir.node("Cast", [result], {"to": int(ir.DataType.FLOAT)}, outputs=[restored]))


def keep_native_state_precision(graph: ir.Graph, state_pairs) -> None:
    """Drop a lossless widening round trip across declared private feedback edges.

    Call before deriving package contracts. Only the state initializer and the
    corresponding next-state output may supply these ports across invocations.
    """
    outputs = {v.name: v for v in graph.outputs}
    for past, name in state_pairs:
        present = outputs[name]
        if (past not in graph.inputs or past.is_initializer() or past.is_graph_output() or len(past.uses()) != 1
                or present.uses() or past.dtype != ir.DataType.FLOAT or present.dtype != ir.DataType.FLOAT):
            continue
        (narrow, _), = past.uses()
        widen = _standard(present, "Cast")
        if (widen is None or widen.graph is not graph or narrow.graph is not graph
                or narrow.domain or narrow.overload or narrow.op_type != "Cast"):
            continue
        raw = widen.inputs[0]
        selected = narrow.outputs[0]
        if (raw.dtype not in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16)
                or raw.producer() is None or raw.producer().graph is not graph
                or raw is selected or len(raw.uses()) != 1
                or raw.is_graph_output() or selected.is_graph_output()
                or narrow.attributes["to"].as_int() != int(raw.dtype)
                or widen.attributes["to"].as_int() != int(ir.DataType.FLOAT)):
            continue
        past.dtype = raw.dtype
        selected.replace_all_uses_with(past)
        present.replace_all_uses_with(raw, replace_graph_outputs=True)
        graph.remove([narrow, widen], safe=True)
        raw.name = name


def use_optional_state_inputs(graph: ir.Graph) -> None:
    """Omit generated zero defaults and unobserved Attention cache pairs."""
    if graph.opset_imports.get("") != OPSET:
        raise ValueError(f"State export requires ONNX opset {OPSET}")
    for node in list(graph):
        if not node.domain and not node.overload and node.op_type == "Attention":
            # Keep paired caches together if either is observable.
            if len(node.outputs) == 3 and all(
                not value.uses() and not value.is_graph_output() for value in node.outputs[1:]
            ):
                node.resize_outputs(1)
            while len(node.inputs) > 3 and node.inputs[-1] is None:
                node.resize_inputs(len(node.inputs) - 1)
            continue
        if node.domain or node.overload or node.op_type not in ("CausalConvWithState", "LinearAttention"):
            continue
        linear = node.op_type == "LinearAttention"
        for slot in ((3,) if linear else (2, 3)):
            if slot >= len(node.inputs):
                continue
            value = node.inputs[slot]
            expand = _standard(value, "Expand")
            if expand is None:
                continue
            scalar = expand.inputs[0]
            cast = _standard(scalar, "Cast", "CastLike")
            zero = _standard(cast.inputs[0] if cast is not None else scalar, "Constant")
            if zero is None or set(zero.attributes) != {"value_float"} or zero.attributes["value_float"].as_float() != 0:
                continue
            if linear:
                # Omitting past_state changes present_state to the query dtype.
                dtype = ir.DataType.FLOAT
                if cast is not None:
                    dtype = (ir.DataType(cast.attributes["to"].as_int()) if cast.op_type == "Cast"
                             else cast.inputs[1].dtype)
                if dtype is None or dtype != node.inputs[0].dtype:
                    continue
            node.replace_input_with(slot, None)
            _drop_unused(graph, value)
        while node.inputs[-1] is None:
            node.resize_inputs(len(node.inputs) - 1)


def _use_swish(graph):
    # A sigmoid output gate alone is not SiLU. The multiplier must be the
    # exact same value that went into Sigmoid.
    for node in list(graph):
        if node.domain or node.overload or node.op_type != "Mul" or node.attributes:
            continue
        for x, gate in (node.inputs, node.inputs[::-1]):
            sigmoid = _standard(gate, "Sigmoid")
            if (sigmoid is None or sigmoid.attributes or sigmoid.inputs[0] is not x
                    or gate.is_graph_output() or len(gate.uses()) != 1):
                continue
            node.replace_input_with(0, x)
            node.resize_inputs(1)
            node.op_type = "Swish"
            node.version = OPSET
            graph.remove(sigmoid, safe=True)
            break


def use_gated_activations(graph: ir.Graph) -> None:
    """Fuse private activation products only when Mul cannot broadcast."""
    if graph.opset_imports.get("") != OPSET:
        raise ValueError(f"Gated activation export requires ONNX opset {OPSET}")
    _use_swish(graph)
    for node in list(graph):
        if node.domain or node.overload or node.op_type != "Mul" or node.attributes:
            continue
        for activated, up in (node.inputs, node.inputs[::-1]):
            act = activated.producer()
            if act is None or act.domain or act.overload or act.op_type not in ("Swish", "Gelu"):
                continue
            if activated.is_graph_output() or len(activated.uses()) != 1:
                continue
            gate = act.inputs[0]
            if not _same_shape(gate, up):
                continue
            node.op_type = "SwiGLU" if act.op_type == "Swish" else "GeGLU"
            node.version = OPSET
            node.attributes.update(act.attributes)
            node.replace_input_with(0, gate)
            node.replace_input_with(1, up)
            graph.remove(act, safe=True)
            break


def lower_affine_matrix(graph, value, parts, bits, group_size):
    """Replace a logical Linear or embedding table with grouped packed operands."""
    name = value.name
    width = value.shape[1]
    if graph.opset_imports.get("") != OPSET or value.is_graph_output():
        raise ValueError(f"{name}: expected an internal opset-{OPSET} affine table")
    target = None
    count = ir.val(f"{name}.count", const_value=ir.tensor(np.array(group_size, dtype=np.int64)))
    graph.register_initializer(count)
    for consumer, slot in list(value.uses()):
        def emit(op, *inputs, **attrs):
            node = ir.node(op, inputs, attrs)
            graph.insert_before(consumer, node)
            return node.outputs[0]

        gather = consumer.op_type == "Gather" and slot == 0
        if consumer.domain or consumer.overload:
            raise ValueError(f"{name}: affine matrices require standard ONNX operators")
        if gather and consumer.attributes.get_int("axis", 0) == 0:
            # Gather only requested rows. For [batch, sequence] indices
            # the last two dimensions remain [groups, group_size].
            words, scales, offsets = (emit("Gather", p, consumer.inputs[1], axis=0) for p in parts)
        elif consumer.op_type == "Gemm" and slot == 1 and consumer.attributes.get_int("transB", 0) == 1:
            words, scales, offsets = parts
        else:
            raise ValueError(f"{name}: unsupported affine consumer {consumer.op_type} input {slot}")
        codes = emit("Unpack", words, count, bits=bits)
        typed = emit("Cast", codes, to=int(value.dtype))
        decoded = emit("Add", emit("Mul", typed, scales), offsets)
        if gather:
            if consumer.inputs[1].shape is None or len(consumer.inputs[1].shape) != 2:
                raise ValueError(f"{name}: affine embedding requires [batch, sequence] indices")
            if target is None:
                target = ir.val(f"{name}.shape", const_value=ir.tensor(np.array([0, 0, width], dtype=np.int64)))
                graph.register_initializer(target)
            output = emit("Reshape", decoded, target)
            before = consumer.outputs[0]
            output.type, output.shape = before.type, before.shape
            before.replace_all_uses_with(output, replace_graph_outputs=True)
            output_name = before.name
            graph.remove(consumer, safe=True)
            output.name = output_name
        else:
            consumer.replace_input_with(slot, emit("Flatten", decoded, axis=1))
    graph.initializers.pop(name)
