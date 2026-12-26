"""Replay the standard state fixtures on an independent opset 28 CPU backend.

This test-only decomposition covers the exact recovery example. It never
writes the generated models or changes the Native generation and replay gate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h
from onnx import numpy_helper, version_converter
from run_state_tests import CASES, arrays, check_outputs, datasets


def attrs(node):
    return {a.name: h.get_attribute_value(a) for a in node.attribute}


def expand_recovery(model):
    """Unroll the two-value-head gated recurrence and keep every requested carry."""
    g = model.graph
    conv, transpose, linear = (n for n in g.node if n.op_type != "Identity")
    assert (len(conv.input), len(conv.output)) == (4, 2)
    assert (len(transpose.input), len(transpose.output)) == (1, 1)
    assert len(linear.input) == 5 and len(linear.output) in (2, 3)
    # Lowering exposes both state reads and replacements as tensor identities.
    # Prove the four edges explicitly before substituting the reference math.
    identities = [n for n in g.node if n.op_type == "Identity"]
    assert len(identities) == 4
    assert all(
        not n.attribute and len(n.input) == len(n.output) == 1 for n in identities
    )
    assert {(n.input[0], n.output[0]) for n in identities} == {
        ("history", conv.input[3]),
        ("matrix", linear.input[3]),
        (conv.output[1], "next_history"),
        (linear.output[1], "next_matrix"),
    }
    (taps,) = g.initializer
    assert all(not node.domain and not node.overload for node in g.node)
    assert (conv.op_type, transpose.op_type, linear.op_type) == (
        "CausalConvWithState",
        "Transpose",
        "LinearAttention",
    )
    assert attrs(conv) == {"activation": b"none", "dilation": 2}
    assert attrs(transpose) == {"perm": [0, 2, 1]}
    assert attrs(linear) == {
        "q_num_heads": 1,
        "kv_num_heads": 1,
        "v_num_heads": 2,
        "scale": 1.0,
        "update_rule": b"gated",
    }
    assert list(conv.input[:3]) == ["raw", taps.name, ""]
    assert list(transpose.input) == [conv.output[0]]
    assert list(linear.input[:3]) == ["q", "k", transpose.output[0]]
    assert list(linear.input[4:]) == ["decay"]
    assert linear.output[0] == "readout" and list(linear.output[2:]) in ([], ["trace"])
    steps = 4 if len(linear.output) == 3 else 1
    expected = {
        "raw": [2, 2, steps],
        "history": [2, 2, 4],
        "matrix": [2, 2, 2, 1],
        "q": [2, steps, 2],
        "k": [2, steps, 2],
        "decay": [2, steps, 2],
    }
    assert {
        p.name: [d.dim_value for d in p.type.tensor_type.shape.dim] for p in g.input
    } == expected
    assert all(p.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for p in g.input)
    assert list(taps.dims) == [2, 1, 3]
    assert [p.name for p in g.output] == [
        "readout",
        "next_history",
        "next_matrix",
        *linear.output[2:],
    ]

    nodes = []

    def op(kind, *inputs, name=None, **kw):
        out = name or f"tmp_{len(nodes)}"
        nodes.append(h.make_node(kind, inputs, [out], **kw))
        return out

    def constant(name, values):
        g.initializer.append(
            numpy_helper.from_array(np.array(values, dtype=np.int64), name)
        )
        return name

    # No padding. Each window reads raw samples at offsets 0, 2 and 4.
    data = op("Concat", "history", "raw", axis=2)
    filtered = op("Conv", data, taps.name, group=2, dilations=[2])
    values = op("Transpose", filtered, perm=[0, 2, 1])
    op(
        "Slice",
        data,
        constant("start", [steps]),
        constant("end", [steps + 4]),
        constant("axis2", [2]),
        name="next_history",
    )

    # The two value heads share one key and query. Decay is per value head.
    shared = constant("shared", [2, 1, 2, 1])
    heads = constant("heads", [2, 2, 1, 1])
    if steps > 1:
        constant("axis1", [1])
    matrix = "matrix"
    outputs, states = [], []
    for t in range(steps):
        index = constant(f"index_{t}", [t])

        def row(port, shape, index=index):
            return op("Reshape", op("Gather", port, index, axis=1), shape)

        prior = op("Mul", matrix, op("Exp", row("decay", heads)))
        delta = op("Mul", row("k", shared), row(values, heads))
        matrix = op("Add", prior, delta, name="next_matrix" if t == steps - 1 else None)
        dot = op("ReduceSum", op("Mul", matrix, row("q", shared)), "axis2", keepdims=0)
        outputs.append(op("Transpose", dot, perm=[0, 2, 1]))
        if steps > 1:
            states.append(op("Unsqueeze", matrix, "axis1"))
    op("Concat", *outputs, axis=1, name="readout")
    if states:
        op("Concat", *states, axis=1, name="trace")
    del g.node[:]
    del g.value_info[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)


def replay(directory: Path, count: int):
    model = onnx.load(directory / "model.onnx")
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 29)]
    onnx.checker.check_model(model, full_check=True)
    graph = model.graph
    if directory.name in ("test_state_verify", "test_state_step"):
        expand_recovery(model)
    converted = version_converter.convert_version(model, 28)
    onnx.checker.check_model(converted, full_check=True)
    assert [(o.domain, o.version) for o in converted.opset_import] == [("", 28)]
    session = ort.InferenceSession(
        converted.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert [x.name for x in session.get_outputs()] == [p.name for p in graph.output]
    assert [x.name for x in session.get_inputs()] == [p.name for p in graph.input]
    for case in datasets(directory, count):
        names = (p.name for p in graph.input)
        feeds = dict(zip(names, arrays(case, graph.input, "input"), strict=True))
        check_outputs(case, graph.output, session.run(None, feeds), feeds)
    print(f"{directory.name} passed {count} datasets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", type=Path, help="backend directory generated by run_state_tests.py"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run Python without -O to enable conformance assertions")
    for name, count in CASES.items():
        replay(args.backend / f"test_{name}", count)
    print(
        f"ORT {ort.__version__} CPU passed {sum(CASES.values())} converted datasets at opset 28"
    )


if __name__ == "__main__":
    main()
