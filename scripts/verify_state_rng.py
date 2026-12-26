"""Check the portable Mobius Philox example with stock ONNX and known raw blocks."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from verify_state_kv import backend_case

FIRST = [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
SECOND = [0xF8E4CCA4, 0x5CB200DB, 0xB1A574EB, 0x097EFF67]


def distributions(expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unit = ((expected >> 8) / 2**24).astype(np.float32)
    mid = ((expected >> 9) + 0.5) / 2**23
    radius = np.sqrt(-2 * np.log(mid[::2]))
    angle = 2 * np.pi * mid[1::2]
    gaussian = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    gaussian = gaussian.ravel().astype(np.float32)
    return unit, gaussian


def check_draws(path: Path, vectors: Path | None, name: str, cases) -> None:
    model = onnx.load(path)
    assert {op.domain: op.version for op in model.opset_import} == {"": 29}
    assert all(not n.domain and not n.op_type.startswith("Random") for n in model.graph.node)
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    runner = ReferenceEvaluator(inferred)
    if vectors:
        target = vectors / f"test_philox_{name}"
        target.mkdir(parents=True, exist_ok=True)
        # export-precision: synthetic Philox conformance vectors with FP32 samples
        onnx.save(model, target / "model.onnx")

    for index, (feeds, expected) in enumerate(cases):
        observed = runner.run(None, feeds)
        for port, actual, want in zip(model.graph.output, observed, expected, strict=True):
            if port.name == "normal":
                np.testing.assert_allclose(actual, want, atol=2e-6, rtol=2e-6, strict=True)
            else:
                np.testing.assert_array_equal(actual, want, strict=True)
        if vectors:
            backend_case(target, model, index, feeds, expected)


def tensor_cases():
    # Transform complete pairs before trimming. The fifth normal uses the
    # sixth raw lane as its angle even though that sample is discarded.
    raw = np.array(FIRST + SECOND, dtype=np.uint32)
    columns = (raw, *distributions(raw))
    # Cases 3 and 4 together draw 1 + 4 values. Case 1 draws 5 at once.
    # Both end at block 2 but only the split calls discard lanes 1..3.
    cases = [(0, (2, 4)), (0, (1, 5)), (0, (2, 0)), (0, (1, 1)), (1, (1, 4)), (0, (3, 2))]
    for start, shape in cases:
        feeds = {
            "state": np.array([start] + [0] * 5, dtype=np.uint32),
            "like": np.ones(shape, dtype=np.float32),
        }
        n = feeds["like"].size
        lo = 4 * start
        expected = [column[lo : lo + n].reshape(shape) for column in columns]
        expected.append(np.array([start + (n + 3) // 4] + [0] * 5, dtype=np.uint32))
        yield feeds, expected


def block_cases():
    # Random123 Philox4x32-10 zero and all-ones vectors, plus the second
    # block of stream zero. The counter occupies only the first two words.
    limit = (1 << 32) - 1
    for words, block, successor in (
        ([0] * 6, FIRST, [1, 0] + [0] * 4),
        ([1] + [0] * 5, SECOND, [2, 0] + [0] * 4),
        ([limit] * 6, [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD], [0, 0] + [limit] * 4),
    ):
        feeds = {"state": np.array(words, dtype=np.uint32)}
        raw = np.array(block, dtype=np.uint32)
        yield feeds, [raw, *distributions(raw), np.array(successor, dtype=np.uint32)]


def verify_loop(path: Path, vectors: Path | None) -> None:
    model = onnx.load(path)
    assert {op.domain: op.version for op in model.opset_import} == {"": 29}
    # Two StateRead fields and two StateReplace fields become identities.
    assert all(not n.domain for n in model.graph.node)
    (loop,) = (n for n in model.graph.node if n.op_type == "Loop")
    aliases = {
        n.output[0]: n.input[0] for n in model.graph.node if n.op_type == "Identity"
    }
    assert len(model.graph.node) == 5 and len(aliases) == 4
    assert list(loop.input[:2]) == ["trips", "start"]
    assert [aliases[name] for name in loop.input[2:]] == ["x", "r"]
    assert list(loop.output) == [aliases["y"], aliases["s"], "draws"]
    body = next(a.g for a in loop.attribute if a.name == "body")
    assert all(not n.domain and not n.op_type.startswith("Random") for n in body.node)
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(
        model, check_type=True, strict_mode=True
    )
    runner = ReferenceEvaluator(inferred)
    if vectors:
        target = vectors / "test_philox_loop"
        target.mkdir(parents=True, exist_ok=True)
        # export-precision: synthetic FP32 latent with exactly representable updates
        onnx.save(model, target / "model.onnx")

    # The second invocation continues the first. A single request for seven
    # iterations must stop after two. Empty calls preserve a nonzero counter.
    blocks = np.array([FIRST, SECOND], dtype=np.uint32)
    latents = np.array([[0, 2, 4, 6], [1, 2, 1, 2], [-0.5, 2, 1.5, 2]], dtype=np.float32)
    states = np.zeros((3, 6), dtype=np.uint32)
    states[:, 0] = [0, 1, 2]
    cases = [
        (1, True, 0, 1),
        (1, True, 1, 2),
        (7, True, 0, 2),
        (0, True, 1, 1),
        (7, False, 1, 1),
    ]
    for index, (trips, start, base, end) in enumerate(cases):
        feeds = {
            "trips": np.array(trips, dtype=np.int64),
            "start": np.array(start),
            "x": latents[base],
            "r": states[base],
        }
        expected = [latents[end], states[end], blocks[base:end]]
        # ONNX 1.24 ReferenceEvaluator uses vstack([]) on a zero-trip scan.
        # Supply the empty [0,4] result directly to the Native backend tests.
        if end != base:
            observed = runner.run(None, {key: value.copy() for key, value in feeds.items()})
            for actual, want in zip(observed, expected, strict=True):
                np.testing.assert_array_equal(actual, want, strict=True)
        if vectors:
            backend_case(target, model, index, feeds, expected)
    print("Philox Loop passed 3 nonempty reference cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("loop", type=Path, nargs="?", help="optional serialized denoising Loop")
    parser.add_argument("tensor", type=Path, nargs="?", help="optional symbolic tensor draw")
    parser.add_argument("--vectors", type=Path, help="write optional ONNX backend test cases")
    args = parser.parse_args()
    check_draws(args.model, args.vectors, "block", block_cases())
    print("Philox4x32-10 passed 3 blocks including wraparound")
    if args.loop:
        verify_loop(args.loop, args.vectors)
    if args.tensor:
        check_draws(args.tensor, args.vectors, "tensor", tensor_cases())
        print("Philox tensor passed 6 symbolic shapes")
