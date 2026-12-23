"""Compare stock ONNX 1.24 and NumPy on per-row speculative recovery."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

from verify_state_kv import backend_case


def load(directory, name, vectors):
    model = onnx.load(directory / f"{name}.onnx")
    assert {o.domain: o.version for o in model.opset_import} == {"": 29}
    assert all(not n.domain for n in model.graph.node)
    onnx.checker.check_model(model, full_check=True)
    # Remove exporter-supplied answers so missing inference is observable.
    bare = onnx.ModelProto()
    bare.CopyFrom(model)
    del bare.graph.value_info[:]
    for port in bare.graph.output:
        port.ClearField("type")
    inferred = onnx.shape_inference.infer_shapes(
        bare, check_type=True, strict_mode=True, data_prop=True
    )
    for actual, declared in zip(inferred.graph.output, model.graph.output, strict=True):
        assert actual.type == declared.type, (name, actual, declared)
    if name != "select":
        (linear,) = (n for n in model.graph.node if n.op_type == "LinearAttention")
        assert len(linear.output) == (3 if name == "verify" else 2)
    runner = ReferenceEvaluator(model)
    if vectors:
        target = vectors / f"test_state_{name}"
        target.mkdir(parents=True, exist_ok=True)
        # export-precision: synthetic FP32 backend test for coupled state recovery
        onnx.save(model, target / "model.onnx")

    indices = itertools.count()

    def run(feeds, expected):
        actual = runner.run(None, feeds)
        compare(actual, expected)
        if vectors:
            backend_case(target, model, next(indices), feeds, expected)
        return actual

    return run


def compare(actual, expected):
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        # Raw history and validity never undergo floating-point arithmetic.
        if i == 1 or want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, strict=True)
        else:
            np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-5, strict=True)


def data(shape, seed):
    values = (np.arange(np.prod(shape)) * 7 + seed) % 19
    return (values * 0.25 - 2).astype(np.float32).reshape(shape)


def reference(raw, q, k, decay, history, matrix):
    """One sample at a time, keeping the raw chronological queue explicitly."""
    queue = history.copy()
    state = matrix[..., 0].astype(np.float64)
    taps = np.array([[0.25, -0.5, 1], [-0.5, 0.25, 1]])
    outputs, snapshots = [], []
    for t in range(raw.shape[2]):
        extended = np.concatenate((queue, raw[:, :, t : t + 1]), axis=2)
        filtered = (extended[:, :, ::2] * taps).sum(axis=2)
        queue = extended[:, :, 1:]
        state *= np.exp(decay[:, t].astype(np.float64))[:, :, None]
        state += filtered[:, :, None] * k[:, None, t, :]
        outputs.append((state * q[:, None, t, :]).sum(axis=2))
        snapshots.append(state.copy())
    trace = np.stack(snapshots, axis=1).astype(np.float32)[..., None]
    return [np.stack(outputs, axis=1).astype(np.float32), queue, trace[:, -1], trace]


def at_cut(inputs, trace, cuts):
    # Slice only the accepted raw inputs. The first (zero) cut precedes trace.
    matrix, history = inputs["matrix"].copy(), inputs["history"].copy()
    for row, count in enumerate(cuts):
        if count:
            matrix[row] = trace[row, count - 1]
            samples = np.concatenate((history[row], inputs["raw"][row, :, :count]), axis=1)
            history[row] = samples[:, -4:]
    return history, matrix


def witness(run_block, select, step):
    """Two indistinguishable terminal results require different continuations."""
    inputs = dict(
        raw=np.ones((2, 2, 4), np.float32),
        history=np.ones((2, 2, 4), np.float32),
        matrix=np.zeros((2, 2, 2, 1), np.float32),
        q=np.tile(np.array([0, 1], np.float32), (2, 4, 1)),
        k=np.zeros((2, 4, 2), np.float32),
        decay=np.zeros((2, 4, 2), np.float32),
    )
    inputs["k"][0, [0, 2], 0] = [1, -1]
    outputs = run_block(inputs, reference(**inputs))
    for y in outputs[:3]:
        np.testing.assert_array_equal(y[0], y[1], strict=True)
    trace = outputs[3]
    counts = np.full((2, 1), 2, np.int64)
    feeds = {name: inputs[name] for name in ("history", "matrix", "raw")}
    feeds.update(accepted=counts, trace=trace)
    _, history, matrix = select(
        feeds, [np.ones_like(counts, dtype=bool), *at_cut(inputs, trace, [2, 2])]
    )
    resume = dict(
        raw=np.ones((2, 2, 1), np.float32),
        history=history,
        matrix=matrix,
        q=np.tile(np.array([1, 0], np.float32), (2, 1, 1)),
        k=np.zeros((2, 1, 2), np.float32),
        decay=np.zeros((2, 1, 2), np.float32),
    )
    readout, _, _ = step(resume, reference(**resume)[:3])
    np.testing.assert_array_equal(readout.ravel(), [0.75, 0.75, 0, 0])


def verify(directory: Path, vectors: Path | None):
    run_block, select, step = (
        load(directory, name, vectors) for name in ("verify", "select", "step")
    )
    inputs = dict(
        raw=data((2, 2, 4), 1),
        q=data((2, 4, 2), 2),
        k=data((2, 4, 2), 3),
        decay=np.tile(np.array([-0.25, -0.5], np.float32), (2, 4, 1)),
        history=data((2, 2, 4), 4),
        matrix=data((2, 2, 2, 1), 5),
    )
    replacement = dict(
        raw=data((2, 2, 1), 6),
        q=data((2, 1, 2), 7),
        k=data((2, 1, 2), 8),
        decay=np.tile(np.array([-0.5, -0.25], np.float32), (2, 1, 1)),
    )
    expected = reference(**inputs)
    block = run_block(inputs, expected)
    np.testing.assert_array_equal(block[2], block[3][:, -1], strict=True)

    counts = list(itertools.product(range(5), repeat=2))
    counts.extend([(-1, 5), (-(2**63), 2**63 - 1), (3, -1)])
    for pair in counts:
        accepted = np.array(pair, dtype=np.int64)[:, None]
        valid = (accepted >= 0) & (accepted <= 4)
        cuts = np.where(valid, accepted, 0).ravel()
        feeds = {name: inputs[name] for name in ("history", "matrix", "raw")}
        feeds.update(accepted=accepted, trace=block[3])
        history, matrix = at_cut(inputs, block[3], cuts)
        # Each backend must copy the exact slices of its own trace.
        result = select(feeds, [valid, history, matrix])
        np.testing.assert_array_equal(result[2], matrix, strict=True)
        if not valid.all():
            continue

        past, state = at_cut(inputs, expected[3], cuts)
        want = reference(**replacement, history=past, matrix=state)[:3]
        resume = dict(**replacement, history=result[1], matrix=result[2])
        resumed = step(resume, reference(**resume)[:3])
        compare(resumed, want)
        if pair == (2, 2):
            # Holding either carry at the unaccepted end changes the next readout.
            for h, m in ((expected[1], state), (past, expected[2])):
                wrong = reference(**replacement, history=h, matrix=m)
                assert not np.allclose(wrong[0], want[0])
    witness(run_block, select, step)
    print("Passed 25 cut pairs and continuations, 3 invalid controls "
          "and a terminal-state counterexample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--vectors", type=Path, help="write ONNX backend test cases")
    args = parser.parse_args()
    verify(args.directory, args.vectors)
