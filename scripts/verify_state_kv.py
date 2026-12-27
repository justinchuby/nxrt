"""Check Mobius state_kv graphs and an independent Attention control with ONNX 1.24."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


def backend_case(directory, model, index, feeds, outputs):
    """Write ONNX backend-test TensorProtos in declared port order."""
    case = directory / f"test_data_set_{index}"
    case.mkdir(parents=True, exist_ok=True)
    for role, ports, values in (
        ("input", model.graph.input, [feeds[x.name] for x in model.graph.input]),
        ("output", model.graph.output, outputs),
    ):
        for i, (port, array) in enumerate(zip(ports, values, strict=True)):
            tensor = onnx.numpy_helper.from_array(array, name=port.name)
            (case / f"{role}_{i}.pb").write_bytes(tensor.SerializeToString())


def verify_indexed(directory, vectors, mode, steps):
    model = onnx.load(directory / f"{mode}.onnx")
    imports = {o.domain: o.version for o in model.opset_import}
    onnx.checker.check_model(model, full_check=True)
    assert imports == {"": 29}
    runner = ReferenceEvaluator(
        onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    )
    op = "ScatterElements" if mode == "positions" else "TensorScatter"
    writers = [n for n in model.graph.node if n.op_type == op]
    assert len(writers) == 2
    for writer in writers:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in writer.attribute}
        expected_attrs = {"axis": 2}
        if mode != "positions":
            expected_attrs["mode"] = mode.encode()
        assert attrs == expected_attrs
    target = None
    if vectors:
        target = vectors / f"test_kv_{mode}"
        target.mkdir(parents=True, exist_ok=True)
        # export-precision: synthetic FP32 indexed KV backend fixtures
        onnx.save(model, target / "model.onnx")
    rng = np.random.default_rng(4200)

    def data(count, width):
        return rng.standard_normal((2, 1, count, width), dtype=np.float32)

    k, v = data(5, 2), data(5, 3)
    for index, (count, start, oldest, valid) in enumerate(steps):
        query, dk, dv = data(2, 2), data(count, 2), data(count, 3)
        # Two readers at the same version. A true bit beyond valid is harmless.
        mask = np.ones((2, 1, 2, 5), dtype=bool)
        mask[:, :, 0, 1::2] = False
        mask[:, :, 1, 0] = False
        bias = np.array([0.5, -0.25, 0.75, 1.0, -1.5], np.float32)
        feeds = {
            "bias": bias.reshape(1, 1, 1, 5),
            "past_state.0.key": k,
            "past_state.0.value": v,
            "key": dk,
            "value": dv,
            "query": query,
            ("positions" if mode == "positions" else "start"): np.asarray(start, np.int64),
            "valid": np.asarray(valid, np.int64),
            "mask": mask,
        }
        if mode == "circular":
            feeds["oldest"] = np.asarray(oldest, np.int64)
        k, v = k.copy(), v.copy()
        expected = np.empty((2, 1, 2, 3), np.float32)
        local = np.empty_like(expected)
        for lane in range(2):
            for t in range(count):
                slot = start[lane][t] if mode == "positions" else start[lane] + t
                if mode == "circular":
                    slot %= 5
                k[lane, 0, slot] = dk[lane, 0, t]
                v[lane, 0, slot] = dv[lane, 0, t]
            # Unlike the graph, put K and V in chronological order before
            # selecting keys. Never include an invalid cell in the softmax.
            order = (oldest[lane] + np.arange(valid[lane])) % 5
            for row in range(2):
                slots = order[mask[lane, 0, row, : valid[lane]]]
                q = query[lane, 0, row].astype(np.float64)
                scores = k[lane, 0, slots] @ q / np.sqrt(2.0)
                weights = np.exp(scores - scores.max())
                expected[lane, 0, row] = np.average(
                    v[lane, 0, slots], axis=0, weights=weights
                )
                # The second reader uses a two-key causal window. Apply
                # bias to chronological scores after scaling and softcap.
                end = valid[lane] - 1 + row
                window = slice(max(0, end - 2), end)
                slots = order[window]
                scores = 2 * np.tanh((k[lane, 0, slots] @ q) / 8) + bias[window]
                local[lane, 0, row] = np.average(
                    v[lane, 0, slots], axis=0, weights=np.exp(scores - scores.max())
                )
        context, actual_local, key, value = runner.run(None, feeds)
        np.testing.assert_allclose(actual_local, local, rtol=2e-5, atol=2e-5, strict=True)
        np.testing.assert_array_equal(key, k, strict=True)
        np.testing.assert_array_equal(value, v, strict=True)
        np.testing.assert_allclose(context, expected, rtol=2e-5, atol=2e-5, strict=True)
        if target:
            backend_case(target, model, index, feeds, [expected, local, k, v])
    print(f"{mode} portable passed {len(steps)} fixed-capacity transitions")


def local_reader(q, k, v, valid):
    """Right-align each query chunk to its lane, ignoring the stored suffix."""
    count = q.shape[2]
    local = np.zeros((*q.shape[:3], v.shape[-1]), dtype=np.float64)
    for lane, length in enumerate(valid):
        for i in range(count):
            end = length - count + i + 1
            if end <= 0:
                continue
            rows = slice(max(0, end - 2), end)
            query = q[lane, 0, i].astype(np.float64)
            scores = k[lane, 0, rows] @ query / np.sqrt(2.0)
            local[lane, 0, i] = np.average(
                v[lane, 0, rows], axis=0, weights=np.exp(scores - scores.max())
            )
    return local


def verify(directory: Path, vectors: Path | None) -> None:
    # Each tuple holds the chunk size, write addresses, oldest positions and lengths.
    verify_indexed(
        directory,
        vectors,
        "linear",
        [
            (2, [1, 0], [0, 0], [3, 2]),
            (2, [3, 2], [0, 0], [5, 4]),
            (1, [0, 4], [0, 0], [5, 5]),
            (5, [0, 0], [0, 0], [5, 5]),
            (1, [2, 1], [0, 0], [3, 2]),
        ],
    )
    verify_indexed(
        directory,
        vectors,
        "circular",
        [
            (2, [4, 1], [4, 0], [2, 3]),
            (2, [6, 3], [4, 0], [4, 5]),
            (3, [8, 5], [6, 3], [5, 5]),
            (5, [11, 8], [11, 8], [5, 5]),
            (1, [16, 13], [13, 11], [4, 3]),
        ],
    )
    verify_indexed(
        directory,
        vectors,
        "positions",
        [
            (2, [[3, 1], [-5, -1]], [0, 0], [4, 5]),
            (2, [[0, -3], [3, 2]], [0, 0], [4, 3]),
            (1, [[-1], [0]], [0, 0], [5, 2]),
            (5, [[2, 1, 4, 3, 0], [-1, -2, -3, -4, -5]], [0, 0], [5, 5]),
            (3, [[4, 1, 0], [0, 1, 4]], [0, 0], [2, 4]),
        ],
    )
    # Check the actual author's signature independently of the Rust loader.
    native = onnx.load(directory / "native.onnx")
    onnx.checker.check_model(native)
    domain = "pkg.nxrt.state"
    assert {i.domain: i.version for i in native.opset_import} == {"": 29, domain: 2}
    for port in (native.graph.input[0], native.graph.output[1]):
        assert port.type.WhichOneof("value") == "opaque_type"
        assert port.type.opaque_type.domain == domain
        assert port.type.opaque_type.name == "KVCache"
    assert [(n.domain, n.op_type) for n in native.graph.node] == [
        (domain, "KVAppend"), (domain, "KVAttention")
    ]
    readers = onnx.load(directory / "readers_native.onnx")
    onnx.checker.check_model(readers)
    assert [list(n.input) for n in readers.graph.node if n.op_type == "KVAttention"] == [
        ["query", "next"],
        ["query", "next", "", "valid"],
    ]
    for variant in ("portable", "direct", "readers"):
        if variant == "direct":
            # Independent control using the same public ABI. Do not infer
            # equivalence of arbitrary Concat graphs from this fixture.
            model = onnx.load(directory / "portable.onnx")
            del model.graph.node[:]
            model.graph.node.append(onnx.helper.make_node(
                "Attention",
                ["query", "key", "value", "", "past_key_values.0.key", "past_key_values.0.value"],
                [port.name for port in model.graph.output],
                is_causal=0,
            ))
        else:
            model = onnx.load(directory / f"{variant}.onnx")
        paired = variant == "readers"
        if paired:
            # Both readers consume the very same K/V. Neither needs a dense mask.
            full, local = [n for n in model.graph.node if n.op_type == "Attention"]
            assert list(full.input) == ["query", "present.0.key", "present.0.value", ""]
            assert list(local.input) == [*full.input, "", "", "valid"]
        assert {o.domain: o.version for o in model.opset_import} == {"": 29}
        assert all(not n.domain for n in model.graph.node)
        onnx.checker.check_model(model, full_check=True)
        inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        runner = ReferenceEvaluator(inferred)
        if vectors:
            target = vectors / f"test_kv_{variant}"
            target.mkdir(parents=True, exist_ok=True)
            # export-precision: synthetic KV conformance graphs for backend comparison
            onnx.save(model, target / "model.onnx")
        rng = np.random.default_rng(2026)
        batch = 2 if paired else 1
        k = np.empty((batch, 1, 0, 2), dtype=np.float32)
        v = np.empty((batch, 1, 0, 3), dtype=np.float32)
        # Hide, expose and hide rows again while the stored state keeps growing.
        lengths = [(0, 1), (4, 3), (13, 16), (17, 0), (48, 63)]
        for index, count in enumerate((1, 3, 12, 1, 47)):
            q, dk, dv = (
                rng.standard_normal((batch, 1, count, width), dtype=np.float32)
                for width in (2, 2, 3)
            )
            feeds = {
                "past_key_values.0.key": k,
                "past_key_values.0.value": v,
                "query": q,
                "key": dk,
                "value": dv,
            }
            k = np.concatenate((k, dk), axis=2)
            v = np.concatenate((v, dv), axis=2)
            scores = q.astype(np.float64) @ k.swapaxes(-2, -1) / np.sqrt(2.0)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v
            contexts = [expected]
            if paired:
                feeds["valid"] = np.asarray(lengths[index], np.int64)
                contexts.append(local_reader(q, k, v, feeds["valid"]))
            *actual, key, value = runner.run(None, feeds)
            np.testing.assert_array_equal(key, k, strict=True)
            np.testing.assert_array_equal(value, v, strict=True)
            for got, want in zip(actual, contexts, strict=True):
                assert got.shape == want.shape and got.dtype == np.float32
                np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)
            if vectors:
                outputs = [x.astype(np.float32) for x in contexts]
                backend_case(target, model, index, feeds, [*outputs, k, v])
        print(f"{variant} passed 5 steps through length 64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--vectors", type=Path, help="write optional ONNX backend test cases")
    args = parser.parse_args()
    verify(args.directory, args.vectors)
