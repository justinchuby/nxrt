"""Build v3 tensor entrypoints for synthetic graph-level test fixtures.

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


def stage(graph):
    initializers = {item.name for item in graph.initializer}
    inputs = {
        port.name: contract(port)
        for port in graph.input
        if port.name not in initializers
    }
    outputs = {port.name: contract(port) for port in graph.output}
    return {"inputs": inputs, "outputs": outputs}


def compose(stages, first, links=()):
    """Expose unconnected ports and emit only the last invocation's results."""
    inputs = {}
    body = []
    previous = None
    values = {}
    for index, (name, edges) in enumerate([(first, {}), *links]):
        if name not in stages:
            raise ValueError(f"Unknown component {name}")
        current = stages[name]
        bindings = {}
        for target, source in edges.items():
            if target not in current["inputs"] or source not in values:
                raise ValueError(f"Invalid {previous}.{source} -> {name}.{target} edge")
            upstream = stages[previous]["outputs"][source]
            downstream = current["inputs"][target]
            if upstream != downstream:
                raise ValueError(
                    f"Incompatible {previous}.{source} {upstream} -> {name}.{target} {downstream}"
                )
            bindings[target] = values[source]
        for key, spec in current["inputs"].items():
            if key in edges:
                continue
            if inputs.setdefault(key, spec) != spec:
                raise ValueError(f"Conflicting application contracts for {key}")
            bindings[key] = key
        values = {key: f"call{index}.{key}" for key in current["outputs"]}
        body.append({"invoke": {"component": name, "inputs": bindings, "outputs": values}})
        previous = name
    body.extend({"emit": {"output": key, "value": value}} for key, value in values.items())
    return {"inputs": inputs, "outputs": current["outputs"], "body": body}


def write_stages(directory: Path, first: str, *others: str, links=()) -> None:
    write_graphs(directory, [(name, f"{name}.onnx.textproto") for name in (first, *others)], links)


def write_graphs(directory: Path, graphs: list[tuple[str, str]], links=()) -> None:
    """Expose each named graph, including nested assets, with the first as default."""
    first = graphs[0][0]
    components = {}
    stages = {}
    for name, filename in graphs:
        if name in components or (links and name == "main"):
            raise ValueError(f"Duplicate program name {name}")
        model = text_format.Parse((directory / filename).read_text(), onnx.ModelProto())
        components[name] = {"graph": filename}
        stages[name] = stage(model.graph)
    programs = {name: compose(stages, name) for name in stages}
    if links:
        programs["main"] = compose(stages, first, links)
    doc = {
        "schema_version": "v3",
        "default": "main" if links else first,
        "components": components,
        "programs": programs,
    }
    # JSON is valid YAML. Keep these fixture filenames stable without a YAML dependency.
    (directory / "inference_metadata.yaml").write_text(json.dumps(doc, indent=2) + "\n")
