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
