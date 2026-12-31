"""Logical package IO independent of model family and public input spellings."""

import json
import zipfile

import numpy as np
import nxrt
import onnx
import pytest
from onnx import TensorProto, helper


def make_loop(tmp_path):
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "offset"], ["y"])],
            "advance",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [2]),
                helper.make_tensor_value_info("offset", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=10,
    )
    onnx.save(model, tmp_path / "advance.onnx")
    vector = {"dtype": "float32", "shape": [2]}
    scalar = {"dtype": "float32", "shape": []}
    opaque = {"kind": "opaque"}
    wf = {
        "inputs": {
            "initial": {
                "contract": vector,
                "source": {"kind": "application", "name": "start"},
                "role": opaque,
            },
            "increment": {
                "contract": scalar,
                "source": {"kind": "application", "name": "delta"},
                "role": opaque,
                "required": False,
                "default": 0.5,
            },
            "limit": {
                "contract": {"dtype": "int64", "shape": []},
                "source": {"kind": "application", "name": "cycles"},
                "role": {"kind": "runtime", "version": "1.0", "role": "max_iterations"},
                "required": False,
                "default": 3,
            },
            "again": {
                "contract": {"dtype": "bool", "shape": []},
                "source": {"kind": "literal"},
                "role": opaque,
                "default": True,
            },
        },
        "outputs": {
            "result": {"contract": vector, "role": "tensor", "stage": "pre_adapter"}
        },
        "components": {
            "advance": {
                "implementation": {"kind": "onnx", "artifact": "advance.onnx"},
                "ports": {
                    "inputs": {"x": vector, "offset": scalar},
                    "outputs": {"y": vector},
                },
            }
        },
        "state": {
            "current": {
                "contract": vector,
                "scope": "invocation",
                "initializer": "initial",
                "recurrence": {"kind": "invariant"},
            }
        },
        "steps": [
            {
                "kind": "loop",
                "max_iterations": "limit",
                "continue_when": "again",
                "carried": [{"cell": "current", "next": "next"}],
                "steps": [
                    {
                        "kind": "invoke",
                        "component": "advance",
                        "inputs": {"x": "current", "offset": "increment"},
                        "outputs": {"y": "next"},
                    },
                    {
                        "kind": "emit",
                        "value": "next",
                        "output": "result",
                        "mode": "replace",
                    },
                ],
            }
        ],
    }
    return wf


def write_loop(tmp_path, wf):
    (tmp_path / "inference_metadata.json").write_text(
        json.dumps({"schema_version": "v2", "pipeline": {"workflow": wf}})
    )


def test_tensor_iteration(tmp_path):
    write_loop(tmp_path, make_loop(tmp_path))
    session = nxrt.load(tmp_path)
    assert set(session.inputs) == {"start", "cycles", "delta"}
    assert session.inputs["cycles"]["default"] == 3
    x = np.array([1, 2], dtype=np.float32)
    np.testing.assert_array_equal(session.run({"start": x})["result"], x + 1.5)
    np.testing.assert_array_equal(
        session.run({"start": x, "cycles": 2, "delta": 3.0})["result"], x + 6
    )
    for bad in (
        {"cycles": 0},
        {"cycles": True},
        {"cycles": 1.1},
        {"limit": 3},
        {"start": x[:1]},
    ):
        with pytest.raises(ValueError):
            session.run({"start": x, **bad})

    with pytest.raises(ValueError, match="start"):
        session.run({})
    archive = tmp_path / "loop.nxrtpackage"
    with zipfile.ZipFile(archive, "w") as z:
        for file in ("inference_metadata.json", "advance.onnx"):
            z.write(tmp_path / file, file)
    packed = nxrt.load(archive)
    assert packed.describe() == session.describe()
    np.testing.assert_array_equal(packed.run({"start": x})["result"], x + 1.5)


@pytest.mark.parametrize("allow_override", [False, True])
def test_package_seed_is_a_per_call_default(tmp_path, allow_override):
    wf = make_loop(tmp_path)
    seed = np.array([1, 2], dtype="<f4")
    (tmp_path / "seed.f32").write_bytes(seed.tobytes())
    initial = wf["inputs"]["initial"]
    initial["source"] = {"kind": "artifact", "path": "seed.f32"}
    initial["externally_suppliable"] = allow_override
    write_loop(tmp_path, wf)
    archive = tmp_path / "loop.nxrtpackage"
    with zipfile.ZipFile(archive, "w") as z:
        for file in ("inference_metadata.json", "advance.onnx", "seed.f32"):
            z.write(tmp_path / file, file)
    for path in (tmp_path, archive):
        app = nxrt.load(path)
        np.testing.assert_array_equal(app.run({})["result"], seed + 1.5)
        replacement = np.array([8, 9], dtype=np.float32)
        if allow_override:
            assert app.inputs["initial"]["required"] is False
            assert app.inputs["initial"]["source"]["kind"] == "artifact"
            np.testing.assert_array_equal(
                app.run({"initial": replacement, "cycles": 1})["result"],
                replacement + 0.5,
            )
            with pytest.raises(ValueError, match="initial"):
                app.run({"initial": replacement[:1]})
        else:
            assert "initial" not in app.inputs
            with pytest.raises(ValueError, match="initial"):
                app.run({"initial": replacement})
        np.testing.assert_array_equal(app.run({})["result"], seed + 1.5)


@pytest.mark.parametrize("alias", ["initial", "again", "cycles"])
def test_public_input_names_cannot_select_two_sources(tmp_path, alias):
    wf = make_loop(tmp_path)
    wf["inputs"]["increment"]["source"]["name"] = alias
    write_loop(tmp_path, wf)
    with pytest.raises(ValueError, match=rf"application input.*{alias}.*increment"):
        nxrt.load(tmp_path)


def test_opaque_history_limits(tmp_path):
    domain = "pkg.nxrt.state"

    def history(name):
        port = onnx.ValueInfoProto(name=name)
        port.type.opaque_type.domain = domain
        port.type.opaque_type.name = "KVCache"
        return port

    rows = {"dtype": "float32", "shape": [1, 1, 2, 1]}
    row = {"dtype": "float32", "shape": [1, 1, 1, 1]}
    step = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "KVAppend", ["past", "x", "x"], ["next"], domain=domain
                ),
                helper.make_node("KVAttention", ["q", "next"], ["y"], domain=domain),
            ],
            "read",
            [
                history("past"),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, rows["shape"]),
                helper.make_tensor_value_info("q", TensorProto.FLOAT, row["shape"]),
            ],
            [
                history("next"),
                helper.make_tensor_value_info("y", TensorProto.FLOAT, row["shape"]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 29), helper.make_opsetid(domain, 2)],
        ir_version=14,
    )
    onnx.save(step, tmp_path / "step.onnx")
    slot = {
        "value_type": {"domain": domain, "name": "KVCache"},
        "initializer": "empty",
        "bindings": {"read": {"input": "past", "successor": "next"}},
    }
    workflow = {
        "inputs": {
            name: {
                "contract": contract,
                "source": {"kind": "application", "name": name},
                "role": {"kind": "opaque"},
            }
            for name, contract in [("rows", rows), ("query", row)]
        },
        "outputs": {
            "mean": {"contract": row, "role": "tensor", "stage": "pre_adapter"}
        },
        "components": {
            "read": {"implementation": {"kind": "onnx", "artifact": "step.onnx"}}
        },
        "slot_groups": {"history": {"binding": {"slots": {"bank": slot}}}},
        "steps": [
            {
                "kind": "invoke",
                "component": "read",
                "inputs": {"x": "rows", "q": "query"},
                "outputs": {"y": "observed"},
            },
            {"kind": "emit", "value": "observed", "output": "mean", "mode": "replace"},
        ],
    }
    doc = {"schema_version": "v2", "pipeline": {"workflow": workflow}}
    metadata = tmp_path / "inference_metadata.json"
    metadata.write_text(json.dumps(doc))
    feeds = {
        "rows": np.array([2, 6], dtype=np.float32).reshape(rows["shape"]),
        "query": np.zeros(row["shape"], dtype=np.float32),
    }
    with pytest.raises(ValueError, match="bank.*context_limit"):
        nxrt.load(tmp_path)
    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="context_limit"):
            nxrt.load(tmp_path, context_limit=bad)
    with pytest.raises(ValueError, match="context_limit"):
        nxrt.load(tmp_path / "step.onnx", context_limit=2)

    app = nxrt.load(tmp_path, context_limit=2)
    assert set(app.inputs) == set(feeds)
    np.testing.assert_array_equal(app.run(feeds)["mean"], 4)
    np.testing.assert_array_equal(app.run(feeds)["mean"], 4)

    archive = tmp_path / "reader.nxrtpackage"
    for declared, host in [(1, 2), (2, 1)]:
        doc["model"] = {"max_sequence_length": declared}
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr(metadata.name, json.dumps(doc))
            z.write(tmp_path / "step.onnx", "step.onnx")
        # The component always writes two rows. Reject the smaller bound at load.
        with pytest.raises(ValueError, match=r"KV write.*1\.\.=1 new rows"):
            nxrt.load(archive, context_limit=host)
    np.testing.assert_array_equal(nxrt.load(archive).run(feeds)["mean"], 4)


def test_authored_program_and_projection(tmp_path):
    """Author a new function after loading the extension, with no task plugin."""
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "increment"], ["y"])],
        "advance",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        initializer=[helper.make_tensor("increment", TensorProto.FLOAT, [], [1.0])],
    )
    model = helper.make_model(
        graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)]
    )
    path = tmp_path / "moved.onnx"
    onnx.save(model, path)
    vector = {"dtype": "float32", "shape": [2]}
    function = "org.example.add_one@1"

    def apply(source, result):
        return {
            "call": {
                "function": function,
                "components": {"worker": "advance"},
                "inputs": {"source": source},
                "outputs": {},
                "returns": {"next": result},
            }
        }

    doc = {
        "schema_version": "v3",
        "default": "twice",
        "components": {"advance": {"graph": path.name}},
        "functions": {
            function: {
                "components": {
                    "worker": {"inputs": {"x": vector}, "outputs": {"y": vector}}
                },
                "inputs": {"source": vector},
                "outputs": {},
                "returns": {"next": {"source": "added", "type": vector}},
                "body": [
                    {
                        "invoke": {
                            "component": "worker",
                            "inputs": {"x": "source"},
                            "outputs": {"y": "added"},
                        }
                    }
                ],
            }
        },
        "programs": {
            "twice": {
                "inputs": {"seed": vector},
                "outputs": {"answer": vector},
                "body": [
                    apply("seed", "intermediate"),
                    apply("intermediate", "final"),
                    {"emit": {"output": "answer", "value": "final"}},
                ],
            }
        },
        "interfaces": {
            "renamed": {
                "program": "twice",
                "inputs": {"start": "seed"},
                "outputs": {"finish": "answer"},
            },
            "extra": {
                "program": "twice",
                "contract": "org.example.uninstalled@1",
                "requirement": "optional",
            },
        },
    }
    sidecar = tmp_path / "inference_metadata.json"
    sidecar.write_text(json.dumps(doc))
    seed = np.array([2, 4], dtype=np.float32)
    for args in ({}, {"program": "twice"}):
        runner = nxrt.load(tmp_path, **args)
        np.testing.assert_array_equal(runner.run({"seed": seed})["answer"], seed + 2)
    archive = tmp_path / "app.nxrtpackage"
    with zipfile.ZipFile(archive, "w") as z:
        for member in (path, sidecar):
            z.write(member, member.name)
    runner = nxrt.load(archive, projection="renamed")
    assert set(runner.inputs) == {"start"} and set(runner.outputs) == {"finish"}
    np.testing.assert_array_equal(runner.run({"start": seed})["finish"], seed + 2)
    with pytest.raises(ValueError, match="program or projection"):
        nxrt.load(tmp_path, program="twice", projection="renamed")
    with pytest.raises(ValueError, match="loose graphs"):
        nxrt.load(path, program="twice")
    doc["interfaces"]["extra"]["requirement"] = "required"
    sidecar.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="org.example.uninstalled"):
        nxrt.load(tmp_path, program="twice")
