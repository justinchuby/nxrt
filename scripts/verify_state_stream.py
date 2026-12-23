"""Independent ONNX backend vectors for recurrent cells and audio framing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from verify_state_kv import backend_case


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def unroll(cell, inputs):
    """Evaluate one lane at a time, excluding all padded positions."""
    x, w, r, b = (inputs[name].astype(np.float64) for name in ("x", "w", "r", "b"))
    wb, rb = np.split(b[0], 2)
    sequence = np.zeros((len(x), 1, 3, 2), dtype=np.float32)
    hidden = inputs["h"].astype(np.float64)
    if cell == "lstm":
        memory = inputs["c"].astype(np.float64)
    for lane, length in enumerate(inputs["lens"]):
        h = hidden[0, lane]
        for t in range(length):
            value = w[0] @ x[t, lane] + wb
            gates = value + r[0] @ h + rb
            if cell == "rnn":
                h = np.tanh(gates)
            elif cell == "gru":
                update, reset = np.split(sigmoid(gates[:4]), 2)
                proposal = np.tanh(value[4:] + r[0, 4:] @ (reset * h) + rb[4:])
                h = update * h + (1 - update) * proposal
            else:
                i, o, f = np.split(sigmoid(gates[:6]), 3)
                memory[0, lane] = f * memory[0, lane] + i * np.tanh(gates[6:])
                h = o * np.tanh(memory[0, lane])
            sequence[t, 0, lane] = h
        hidden[0, lane] = h
    result = {} if cell == "gru" else {"sequence": sequence}
    result["next_h"] = hidden.astype(np.float32)
    if cell == "lstm":
        result["next_c"] = memory.astype(np.float32)
    return result


def recurrent(cell):
    def data(shape, offset):
        values = (np.arange(np.prod(shape)) * 7 + offset) % 31 - 15
        return values.astype(np.float32).reshape(shape) / 16

    width = {"rnn": 2, "gru": 6, "lstm": 8}[cell]
    weights = {
        "w": data((1, width, 2), 2),
        "r": data((1, width, 2), 5),
        "b": data((1, 2 * width), 9),
    }
    seed = {"h": data((1, 3, 2), 1)}
    if cell == "lstm":
        seed["c"] = data((1, 3, 2), 8)

    def step(state, lengths, offset):
        inputs = dict(
            x=data((max(1, *lengths), 3, 2), offset),
            lens=np.asarray(lengths, np.int32),
            **weights,
            **state,
        )
        return inputs, unroll(cell, inputs)

    first, output = step(seed, [3, 1, 0], 6)
    yield first, output
    checkpoint = {key: output["next_" + key] for key in seed}
    yield step(checkpoint, [0, 2, 1], 11)
    # A sibling reorders two streams and resets the last one. Move H and C together.
    sibling = {key: x[:, [2, 0, 1]] for key, x in checkpoint.items()}
    for x in sibling.values():
        x[:, 2] = 0
    yield step(sibling, [1, 0, 2], 11)
    yield step(checkpoint, [2, 1, 2], 17)
    yield step(checkpoint, [0, 0, 0], 23)


def checkpoint(samples, origin, ended):
    tail = np.zeros(3, np.float32)
    tail[: len(samples) - origin] = samples[origin:]
    return {
        "state.overlap": tail,
        "state.cursor": np.asarray(len(samples), np.int64),
        "state.origin": np.asarray(origin, np.int64),
        "state.ended": np.asarray(ended),
    }


def framing(pad):
    """Slice the original signal by absolute position, without joining overlap."""
    signal = np.arange(1, 10, dtype=np.float32)
    for boundaries in ([3, 3, 5, 9, 9], [9]):
        begin = origin = 0
        state = checkpoint(signal[:0], 0, False)
        for index, stop in enumerate(boundaries):
            end = index == len(boundaries) - 1
            inputs = dict(audio=signal[begin:stop], end=np.asarray(end), **state)
            starts = list(range(origin, stop - 3, 2))
            origin += 2 * len(starts)
            if end and pad and origin < stop:
                starts.append(origin)
            if end:
                origin = stop
            frames = np.zeros((len(starts), 4), np.float32)
            for row, start in enumerate(starts):
                values = signal[start : min(start + 4, stop)]
                frames[row, : len(values)] = values
            state = checkpoint(signal[:stop], origin, end)
            yield inputs, window_outputs(frames, starts, True, state)
            begin = stop

    # Repeated flush, input after finalization, an unreachable phase and overflow.
    for cursor, origin, ended, count, accepted in [
        (9, 9, True, 0, True),
        (9, 9, True, 1, False),
        (9, 6, True, 0, False),
        (3, 2, False, 1, False),
        (2**63 - 1, 2**63 - 4, False, 1, False),
    ]:
        state = {
            "state.overlap": np.zeros(3, np.float32) if ended else signal[:3],
            "state.cursor": np.asarray(cursor, np.int64),
            "state.origin": np.asarray(origin, np.int64),
            "state.ended": np.asarray(ended),
        }
        inputs = dict(audio=signal[:count], end=np.asarray(count == 0), **state)
        yield inputs, window_outputs(np.zeros((0, 4), np.float32), [], accepted, state)


def window_outputs(frames, origins, accepted, state):
    return {
        "frames": frames,
        "origins": np.asarray(origins, np.int64),
        "accepted": np.asarray(accepted),
        **{name.replace("state.", "next."): value for name, value in state.items()},
    }


def check_unpadded(reference, inputs, outputs):
    # ONNX 1.24 ReferenceEvaluator processes padding in variable-length batches.
    # Truncate to each distinct positive length and compare just its lanes.
    for length in np.unique(inputs["lens"]):
        if not length:
            continue
        lanes = inputs["lens"] == length
        feeds = {
            **inputs,
            "x": inputs["x"][:length],
            "lens": np.full_like(inputs["lens"], length),
        }
        actual = reference.run(None, feeds)
        for got, (name, want) in zip(actual, outputs.items(), strict=True):
            if name == "sequence":
                want = want[:length]
            np.testing.assert_allclose(
                got[..., lanes, :],
                want[..., lanes, :],
                atol=2e-5,
                rtol=2e-5,
                strict=True,
            )


def verify(directory, vectors):
    for name in ("rnn", "gru", "lstm", "window_drop", "window_pad"):
        model = onnx.load(directory / f"{name}.onnx")
        assert [(o.domain, o.version) for o in model.opset_import] == [("", 29)]
        onnx.checker.check_model(model, full_check=True)
        window = name.startswith("window_")
        if window:
            # A Boolean Where passes the checker but fails ORT CPU 1.32 loading.
            graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
            types = {
                v.name: v.type.tensor_type.elem_type
                for v in [*graph.value_info, *graph.output]
            }
            for node in graph.node:
                if node.op_type == "Where":
                    assert types[node.output[0]] in (
                        onnx.TensorProto.INT64,
                        onnx.TensorProto.FLOAT,
                    )
        cases = framing(name == "window_pad") if window else recurrent(name)
        reference = ReferenceEvaluator(model)
        if vectors:
            target = vectors / f"test_{name}"
            target.mkdir(parents=True, exist_ok=True)
            # export-precision: synthetic FP32 stream transition tests
            onnx.save(model, target / "model.onnx")
        for index, (inputs, outputs) in enumerate(cases):
            assert set(inputs) == {port.name for port in model.graph.input}
            assert list(outputs) == [port.name for port in model.graph.output]
            if window:
                for got, want in zip(
                    reference.run(None, inputs), outputs.values(), strict=True
                ):
                    np.testing.assert_array_equal(got, want, strict=True)
            else:
                check_unpadded(reference, inputs, outputs)
            if vectors:
                backend_case(target, model, index, inputs, outputs.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--vectors", type=Path)
    args = parser.parse_args()
    verify(args.directory, args.vectors)
