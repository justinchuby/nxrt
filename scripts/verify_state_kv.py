"""Check Mobius state_kv graphs and an independent Attention control with ONNX 1.24."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

DOMAIN = "pkg.nxrt.state"


# Python-only representation for ReferenceEvaluator. Never serialized.
class KVImport(OpRun):
    op_domain = DOMAIN

    def _run(self, k, v, capacity=None):
        if k.shape[:3] != v.shape[:3] or k.shape[2] > capacity:
            raise ValueError("invalid initial history")
        return ({"k": k, "v": v, "capacity": capacity},)


class KVAppend(OpRun):
    op_domain = DOMAIN

    def _run(self, past, k, v):
        if k.shape[:3] != v.shape[:3] or not k.shape[2]:
            raise ValueError("invalid step")
        if past["k"].shape[2] + k.shape[2] > past["capacity"]:
            raise ValueError("capacity exceeded")
        return ({
            "k": np.concatenate((past["k"], k), axis=2),
            "v": np.concatenate((past["v"], v), axis=2),
            "capacity": past["capacity"],
        },)


class KVUpdate(OpRun):
    op_domain = DOMAIN

    def _run(self, past, k, v, start, mode=None):
        capacity = past["capacity"]
        batch, heads, rows, _ = k.shape
        if start.dtype != np.int64 or not 1 <= rows <= capacity:
            raise ValueError("invalid update type or length")
        if mode == "positions":
            if (start.shape != (batch, rows) or np.any(start < -capacity)
                    or np.any(start >= capacity)
                    or any(np.unique(lane % capacity).size != rows for lane in start)):
                raise ValueError("positions must address distinct slots per lane")
        elif (mode not in ("linear", "circular") or start.shape != (batch,)
                or np.any(start < 0)
                or (mode == "linear" and np.any(start > capacity - rows))):
            raise ValueError("invalid indexed KV write")
        result = {"capacity": capacity}
        for name, delta in (("k", k), ("v", v)):
            bank = past[name].copy()
            if (bank.shape != (batch, heads, capacity, delta.shape[3])
                    or delta.shape[:3] != (batch, heads, rows)):
                raise ValueError("inconsistent indexed KV geometry")
            for lane, offset in enumerate(start):
                if mode == "positions":
                    bank[lane][:, offset, :] = delta[lane]
                    continue
                first = int(offset) % capacity
                n = min(rows, capacity - first)
                bank[lane, :, first:first + n] = delta[lane, :, :n]
                bank[lane, :, :rows - n] = delta[lane, :, n:]
            result[name] = bank
        return (result,)


class KVExport(OpRun):
    op_domain = DOMAIN

    def _run(self, state):
        return state["k"], state["v"]


class KVAttention(OpRun):
    op_domain = DOMAIN

    def _run(self, q, state, mask=None):
        k, v = state["k"], state["v"]
        b, h, u, d = q.shape
        length = k.shape[2]
        if not length or h % k.shape[1] or k.shape[0] != b or k.shape[3] != d:
            raise ValueError("invalid read")
        if mask is not None and (
            mask.dtype != np.bool_ or mask.shape != (b, 1, u, length)
            or not mask.any(axis=-1).all()
        ):
            raise ValueError("invalid visibility")
        out = np.empty((b, h, u, v.shape[3]), dtype=np.float32)
        for batch, head, row in np.ndindex(b, h, u):
            group = head // (h // k.shape[1])
            scores = k[batch, group] @ q[batch, head, row] / np.float32(np.sqrt(d))
            if mask is not None:
                scores[~mask[batch, 0, row]] = -np.inf
            weights = np.exp(scores - scores.max())
            out[batch, head, row] = np.average(v[batch, group], axis=0, weights=weights)
        return (out,)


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
    runners = []
    for variant in (mode, f"{mode}_expanded", f"{mode}_explicit"):
        model = onnx.load(directory / f"{variant}.onnx")
        imports = {o.domain: o.version for o in model.opset_import}
        onnx.checker.check_model(model, full_check=True)
        if variant.endswith("_explicit"):
            assert imports == {"": 29, DOMAIN: 1}
            assert [n.op_type for n in model.graph.node if n.domain == DOMAIN] == [
                "KVImport", "KVUpdate", "KVExport"
            ]
            runner = ReferenceEvaluator(model, new_ops=[KVImport, KVUpdate, KVExport])
        else:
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
            target = vectors / f"test_kv_{variant}"
            target.mkdir(parents=True, exist_ok=True)
            # export-precision: synthetic FP32 indexed KV backend fixtures
            onnx.save(model, target / "model.onnx")
        runners.append((runner, model, target))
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
        feeds = {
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
        for lane in range(2):
            for t in range(count):
                slot = start[lane][t] % 5 if mode == "positions" else start[lane] + t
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
        for runner, model, target in runners:
            context, key, value = runner.run(None, feeds)
            np.testing.assert_array_equal(key, k, strict=True)
            np.testing.assert_array_equal(value, v, strict=True)
            np.testing.assert_allclose(context, expected, rtol=2e-5, atol=2e-5, strict=True)
            if target:
                backend_case(target, model, index, feeds, [expected, k, v])
    print(f"{mode} portable, expanded and explicit passed {len(steps)} fixed-capacity transitions")


def verify(directory: Path, vectors: Path | None) -> None:
    # Each tuple holds the chunk size, write offsets, oldest positions and lengths.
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
    explicit = onnx.load(directory / "explicit.onnx")
    # ONNX checks structure here. NXRT validates the experimental operator schemas.
    onnx.checker.check_model(explicit, full_check=True)
    assert {o.domain: o.version for o in explicit.opset_import} == {
        "": 29,
        DOMAIN: 1,
    }
    assert {n.op_type for n in explicit.graph.node if n.domain == DOMAIN} == {
        "KVImport", "KVAppend", "KVAttention", "KVExport"
    }
    for variant in ("explicit", "portable", "expanded", "direct"):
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
        if variant == "explicit":
            runner = ReferenceEvaluator(model, new_ops=[KVImport, KVAppend, KVExport, KVAttention])
        else:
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
        k = np.empty((1, 1, 0, 2), dtype=np.float32)
        v = np.empty((1, 1, 0, 3), dtype=np.float32)
        for index, count in enumerate((1, 3, 12, 1, 47)):
            q, dk, dv = (
                rng.standard_normal((1, 1, count, width), dtype=np.float32)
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
            context, key, value = runner.run(None, feeds)
            np.testing.assert_array_equal(key, k, strict=True)
            np.testing.assert_array_equal(value, v, strict=True)
            np.testing.assert_allclose(context, expected, rtol=2e-5, atol=2e-5)
            assert context.shape == expected.shape and context.dtype == np.float32
            if vectors:
                backend_case(target, model, index, feeds, [expected.astype(np.float32), k, v])
        if variant == "explicit":
            feeds["past_key_values.0.key"] = k
            feeds["past_key_values.0.value"] = v
            try:
                runner.run(None, feeds)
            except ValueError as exc:
                assert "capacity exceeded" in str(exc)
            else:
                raise AssertionError("append beyond capacity should have failed")
        print(f"{variant} passed 5 steps through length 64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--vectors", type=Path, help="write optional ONNX backend test cases")
    args = parser.parse_args()
    verify(args.directory, args.vectors)
