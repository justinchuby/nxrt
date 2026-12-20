"""ONNX prefix commit for a batch of speculative tokens with a shared boundary."""

import onnx_ir as ir
from onnxscript import GraphBuilder

if __package__:
    from .onnx_projections import OPSET
else:
    from onnx_projections import OPSET


def prefix_commit(graph, states):
    """Expose traces on a short verification graph and build a weight-free selector.

    states contains pairs of the actual input and output values for each cache.
    Call after activation casts so history includes exactly the values consumed
    by the convolution. The caller supplies 0 <= rejected < verified token count.
    """
    commit = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name="prefix_commit")
    gb = GraphBuilder(commit)
    op = gb.op
    rejected = gb.input("rejected", dtype=ir.DataType.INT64, shape=[1])
    step = None

    def expose(value, port, dtype, shape):
        value.name = port
        value.type = ir.TensorType(dtype)
        value.shape = ir.Shape(shape)
        graph.outputs.append(value)
        return gb.input(port, dtype=dtype, shape=shape)

    for past, present in states:
        raw = present
        node = raw.producer()
        if node is not None and not node.domain and node.op_type == "Cast":
            raw = node.inputs[0]
            node = raw.producer()
        if node is None or present.shape is None or past.dtype != present.dtype:
            raise ValueError(f"Expected a typed state output {present.name} matching {past.name}")
        kind = node.op_type
        shape = list(present.shape)
        if node.domain or raw not in node.outputs[1:]:
            raise ValueError(f"Expected standard state output for {present.name}, got {node.domain}:{kind}")
        if kind == "LinearAttention":
            if len(shape) != 4 or len(node.outputs) != 2 or len(node.inputs) < 4 or node.inputs[3] is not past:
                raise ValueError(f"Expected a single recurrent state pair for {present.name}")
            node.resize_outputs(3)
            trace = expose(node.outputs[2], "trace." + present.name, raw.dtype,
                           [shape[0], "sequence", *shape[1:]])
            if step is None:
                step = op.Squeeze(op.Sub([-1], rejected), [0])
            selected = op.Gather(trace, step, axis=1)
        elif kind == "CausalConvWithState":
            # Stitch history in the compute dtype. Earlier history can survive
            # when the accepted prefix is shorter than the convolution window.
            if len(shape) != 3 or not isinstance(shape[2], int) or len(node.inputs) < 4:
                raise ValueError(f"Expected [batch, channels, fixed history] for {present.name}")
            history = node.inputs[3]
            source = history.producer() if history is not None else None
            if history is not past and not (
                source is not None and not source.domain and source.op_type == "Cast" and source.inputs[0] is past
            ):
                raise ValueError(f"Expected {past.name} as convolution history for {present.name}")
            joined = ir.node("Concat", [history, node.inputs[0]], {"axis": 2})
            graph.append(joined)
            trace = expose(joined.outputs[0], "trace." + present.name, raw.dtype,
                           [*shape[:2], "history_and_sequence"])
            end = op.Sub(op.Shape(trace, start=2, end=3), rejected)
            selected = op.Slice(trace, op.Sub(end, [shape[2]]), end, [2])
        elif kind == "Attention":
            slot = raw.index() + 3
            if len(shape) != 4 or slot not in (4, 5) or len(node.inputs) <= slot or node.inputs[slot] is not past:
                raise ValueError(f"Expected {past.name} as attention cache for {present.name}")
            cache = gb.input(present.name, dtype=present.dtype, shape=shape)
            end = op.Sub(op.Shape(cache, start=2, end=3), rejected)
            selected = op.Slice(cache, [0], end, [2])
            shape[2] = "committed_seq"
        else:
            raise ValueError(f"Cannot commit {present.name} from {kind}. Supply a prefix state rule.")
        if raw.dtype != present.dtype and kind != "Attention":
            selected = op.Cast(selected, to=present.dtype)
        selected.type = ir.TensorType(present.dtype)
        selected.shape = ir.Shape(shape)
        gb.add_output(selected, past.name)
    return ir.Model(commit, ir_version=14)
