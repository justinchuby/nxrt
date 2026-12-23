"""ONNX prefix commit for a batch of speculative tokens with a shared boundary."""

import onnx_ir as ir
from onnxscript import GraphBuilder

if __package__:
    from .onnx_projections import OPSET
else:
    from onnx_projections import OPSET


def proposal_window(op, tokens, index, draws, *, history, width):
    """Rebase a finite-history sampler onto a fixed-size speculative workspace.

    Both vectors have the same nonzero capacity. The sampler reads only the
    preceding history and the current draw, then writes the proposed token.
    Callers discard proposals beyond the remaining generation budget.
    """
    if type(history) is not int or history < 0 or type(width) is not int or width < 1:
        raise ValueError(f"Expected nonnegative proposal history and positive width, got {history}, {width}")
    cursor = op.Min(index, [history])
    start = op.Sub(index, cursor)
    # An unrolled draft can run past the final draw. Clamp only discarded
    # slots, preserving every live token and its absolute-position uniform.
    positions = op.Min(op.Add(start, list(range(history + width))), op.Sub(op.Shape(tokens), [1]))
    return op.Gather(tokens, positions), cursor, op.Gather(draws, positions)


def prefix_commit(graph, states):
    """Expose traces on a short verification graph and build a weight-free selector.

    states contains pairs of the actual input and output values for each cache.
    Call after activation casts so history includes exactly the values consumed
    by the convolution. For fixed-size state, publish the trace in place of
    the final state. Attention still publishes its growing cache directly.
    The caller supplies 0 <= rejected < verified token count.
    """
    commit = ir.Graph([], [], nodes=[], opset_imports={"": OPSET}, name="prefix_commit")
    gb = GraphBuilder(commit)
    op = gb.op
    rejected = gb.input("rejected", dtype=ir.DataType.INT64, shape=[1])
    step = None

    def expose(value, present, dtype, shape):
        port = "trace." + present.name
        value.name = port
        value.type = ir.TensorType(dtype)
        value.shape = ir.Shape(shape)
        # The trace contains every legal boundary, including full acceptance.
        # Leave required operator outputs and any internal users intact.
        if present in graph.outputs:
            graph.outputs[graph.outputs.index(present)] = value
        else:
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
            trace = expose(node.outputs[2], present, raw.dtype,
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
            trace = expose(joined.outputs[0], present, raw.dtype,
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


def through_first(op, values, terminal):
    """Keep a 1-D prefix including its first terminal, or all values if absent."""
    flags = op.Concat(op.Cast(terminal, to=ir.DataType.INT64), [1], axis=0)
    first = op.ArgMax(flags, axis=0, keepdims=1)
    return op.Slice(values, [0], op.Add(first, [1]), [0])


def sampled_prefix(op, draft, proposal_ids, proposal_probs, target_ids, target_probs, accept, redraw):
    """Sample a speculative prefix from normalized categorical distributions.

    Rows include one bonus row with zero proposal mass. Draft IDs are local to
    the vocabulary. Target rows can be sparse, with distinct IDs for each
    support entry. Uniform draws are independent of the proposal and each other.
    """
    def column(values):
        return op.Unsqueeze(values, [1])

    proposed = column(op.Concat(draft, [0], axis=0))

    def mass_at(ids, probs):
        return op.ReduceSum(op.Where(op.Equal(ids, proposed), probs, 0.0), [1], keepdims=1)

    q = mass_at(proposal_ids, proposal_probs)
    p = mass_at(target_ids, target_probs)
    # Compare masses directly. The zero-mass bonus always takes the redraw.
    accepted = op.And(op.Greater(q, 0.0), op.Less(op.Mul(column(accept), q), p))
    rejected = op.Cast(op.Not(op.Squeeze(accepted, [1])), to=ir.DataType.INT64)
    boundary = op.ArgMax(rejected, axis=0, keepdims=1)

    # Only the first rejection needs a correction. For the bonus q is zero,
    # so this also implements an ordinary draw from p.
    ids = op.Gather(target_ids, boundary)
    # Align just these two short supports without expanding the vocabulary.
    matches = op.Equal(
        op.Transpose(ids, perm=[1, 0]), op.Gather(proposal_ids, boundary)
    )
    aligned = op.ReduceSum(
        op.Where(matches, op.Gather(proposal_probs, boundary), 0.0), [1], keepdims=0
    )
    residual = op.Relu(op.Sub(op.Gather(target_probs, boundary), aligned))
    cdf = op.CumSum(residual, 1)
    mass = op.Gather(cdf, [-1], axis=1)
    # Strict comparison skips zero mass even at draw zero.
    threshold = op.Mul(op.Gather(redraw, boundary), mass)
    rank = op.ArgMax(op.Cast(op.Greater(cdf, threshold), to=ir.DataType.FLOAT), axis=1, keepdims=1)
    correction = op.Squeeze(op.GatherElements(ids, rank, axis=1), [1])
    return op.Concat(op.Slice(draft, [0], boundary, [0]), correction, axis=0)
