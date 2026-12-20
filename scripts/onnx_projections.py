"""Standard ONNX projections over checkpoint storage in its original layout."""

import onnx_ir as ir

OPSET = 29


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


def use_gated_activations(graph: ir.Graph) -> None:
    """Fuse private activation products only when Mul cannot broadcast."""
    if graph.opset_imports.get("") != OPSET:
        raise ValueError(f"Gated activation export requires ONNX opset {OPSET}")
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
