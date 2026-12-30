"""Build v2 tensor entrypoints for synthetic graph-level test fixtures.

The caller declares graph order and tensor edges. Other inputs come from the application.
No generation policy can be recovered from the graph signature. Full model
workflows are authored separately under tests/fixtures/onnx_genai_workflows.
"""

import json
from pathlib import Path

import onnx
from google.protobuf import text_format


def contract(port):
    if not port.type.HasField("tensor_type") or not port.type.tensor_type.HasField("shape"):
        raise ValueError(f"{port.name} requires a typed tensor with a declared rank")
    tensor = port.type.tensor_type
    dtype = {onnx.TensorProto.FLOAT: "float32", onnx.TensorProto.DOUBLE: "float64"}
    return {
        "dtype": dtype.get(tensor.elem_type, onnx.TensorProto.DataType.Name(tensor.elem_type).lower()),
        "shape": [
            d.dim_value if d.HasField("dim_value") else d.dim_param or f"{port.name}_dim_{i}"
            for i, d in enumerate(tensor.shape.dim)
        ],
    }


def stage(component, graph):
    initializers = {item.name for item in graph.initializer}
    inputs = {
        port.name: {
            "contract": contract(port),
            "source": {"kind": "application", "name": port.name},
            "role": {"kind": "opaque"},
        }
        for port in graph.input
        if port.name not in initializers
    }
    outputs = {
        port.name: {
            "contract": contract(port),
            "family": {"kind": "materialized"},
            "role": "tensor",
            "stage": "pre_adapter",
        }
        for port in graph.output
    }
    invoke = {
        "kind": "invoke",
        "component": component,
        "inputs": {name: name for name in inputs},
        "outputs": {name: f"result.{name}" for name in outputs},
    }
    return {
        "publication_mode": "commit_only",
        "inputs": inputs,
        "outputs": outputs,
        "steps": [invoke] + [
            {"kind": "emit", "mode": "replace", "value": value, "output": key}
            for key, value in invoke["outputs"].items()
        ],
    }


def compose(stages, first, links):
    """Compose explicitly connected stages for a single forward pass."""
    inputs = {}
    steps = []
    current = first
    for name, edges in [(first, {}), *links]:
        step = stages[name]["steps"][0]
        bindings = dict(step["inputs"])
        for target, source in edges.items():
            if target not in bindings or source not in stages[current]["outputs"]:
                raise ValueError(f"Invalid {current}.{source} -> {name}.{target} edge")
            bindings[target] = f"{current}.{source}"
        for key, spec in stages[name]["inputs"].items():
            if key not in edges and inputs.setdefault(key, spec) != spec:
                raise ValueError(f"Conflicting application contracts for {key}")
        outputs = {key: f"{name}.{key}" for key in step["outputs"]}
        steps.append(dict(step, inputs=bindings, outputs=outputs))
        current = name
    for emit in stages[current]["steps"][1:]:
        steps.append(dict(emit, value=outputs[emit["output"]]))
    return dict(publication_mode="commit_only", inputs=inputs, steps=steps,
                outputs=stages[current]["outputs"])


def write_stages(directory: Path, first: str, *others: str, links=()) -> None:
    components = {}
    stages = {}
    for name in (first, *others):
        filename = f"{name}.onnx.textproto"
        model = text_format.Parse((directory / filename).read_text(), onnx.ModelProto())
        components[name] = {"implementation": {"kind": "onnx", "artifact": filename}}
        stages[name] = stage(name, model.graph)
    workflow = compose(stages, first, links) if links else stages.pop(first)
    workflow["components"] = components
    doc = {"schema_version": "v2", "pipeline": {"workflow": workflow, "additional_workflows": stages}}
    # JSON is valid YAML. Keep these fixture filenames stable without a YAML dependency.
    (directory / "inference_metadata.yaml").write_text(json.dumps(doc, indent=2) + "\n")
