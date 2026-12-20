"""Standard ONNX projections over checkpoint storage in its original layout."""

import onnx_ir as ir


def use_transposed_gemm(graph: ir.Graph) -> None:
    """Gemm-29 preserves every leading axis of A, including for vector inputs."""
    if graph.opset_imports.get("", 0) < 29:
        return
    for node in list(graph):
        if node.domain or node.op_type != "MatMul":
            continue
        rhs = node.inputs[1]
        transpose = rhs.producer()
        if transpose is None or transpose.domain or transpose.op_type != "Transpose":
            continue
        weight = transpose.inputs[0]
        if not weight.is_initializer() or weight.shape is None or len(weight.shape) != 2:
            continue
        perm = transpose.attributes.get("perm")
        if perm is not None and tuple(perm.as_ints()) != (1, 0):
            continue
        node.replace_input_with(1, weight)
        node.op_type = "Gemm"
        node.version = 29
        node.attributes["transB"] = ir.AttrInt64("transB", 1)
        if not rhs.uses() and not rhs.is_graph_output():
            graph.remove(transpose, safe=True)
