"""Precision checks for ONNX producers. Never read tensor payloads to validate types."""

from contextlib import contextmanager
from contextvars import ContextVar
from itertools import chain
from pathlib import Path

import onnx_ir as ir

_fp32_reason = ContextVar("fp32_export_reason", default=None)


def add_precision_argument(parser):
    parser.add_argument(
        "--allow-fp32", metavar="REASON", type=nonempty_reason,
        help="Declare why this export needs FP32. Never converts checkpoint weights.",
    )


def nonempty_reason(reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("provide a nonempty reason for --allow-fp32")
    return reason.strip()


@contextmanager
def export_scope(allow_fp32=None):
    """Scope an explicit exception to one conversion, including its helper graphs."""
    token = _fp32_reason.set(None if allow_fp32 is None else nonempty_reason(allow_fp32))
    try:
        yield
    finally:
        _fp32_reason.reset(token)


def require_fp32(location):
    if _fp32_reason.get() is None:
        raise ValueError(
            f"{location} declares FP32. Preserve checkpoint dtypes and use "
            '--allow-fp32 "reason" only for intentional FP32 exports.'
        )


def check_weight(name, source_dtype, tensor):
    if tensor is None:
        raise ValueError(f"Weight {name!r} has no payload. Bind the checkpoint tensor before export.")
    if source_dtype != tensor.dtype:
        raise ValueError(
            f"Weight {name!r} changed dtype from {source_dtype} to {tensor.dtype}. "
            "Preserve the original dtype even when --allow-fp32 is set."
        )
    if source_dtype == ir.DataType.FLOAT:
        require_fp32(f"Source weight {name!r}")


def record_source(value, dtype):
    """Keep provenance through layout changes without writing it to ONNX."""
    check_weight(value.name, dtype, value.const_value)
    value.meta["checkpoint_dtype"] = dtype


def _declares_float(node, name, attr):
    if attr.is_ref():
        return False
    if attr.type == ir.AttributeType.TENSOR:
        return attr.as_tensor().dtype == ir.DataType.FLOAT
    if attr.type == ir.AttributeType.TENSORS:
        return any(t.dtype == ir.DataType.FLOAT for t in attr.as_tensors())
    if node.op_type == "Constant" and name in ("value_float", "value_floats"):
        return True
    if name == "dtype" or (name == "to" and node.op_type == "Cast"):
        return attr.type == ir.AttributeType.INT and attr.as_int() == ir.DataType.FLOAT
    return False


def check_model(model, path):
    """Check declared graph types, constants and Cast targets, including function bodies."""
    def graphs():
        yield from model.graphs()
        for function in model.functions.values():
            yield function.graph
            yield from function.graph.subgraphs()

    for graph in graphs():
        location = f"{path} graph {graph.name!r}"
        for value in chain(graph.initializers.values(), graph.inputs, graph.outputs,
                           chain.from_iterable(node.outputs for node in graph)):
            tensor = value.const_value
            if "checkpoint_dtype" in value.meta:
                check_weight(value.name, value.meta["checkpoint_dtype"], tensor)
            if tensor is not None and value.dtype is not None and tensor.dtype != value.dtype:
                raise ValueError(
                    f"{location} {value.name!r} declares {value.dtype} but stores "
                    f"{tensor.dtype}. Use the checkpoint dtype for both."
                )
            if value.dtype == ir.DataType.FLOAT or (tensor is not None and tensor.dtype == ir.DataType.FLOAT):
                require_fp32(f"{location} value {value.name!r}")
        for node in graph:
            for name, attr in node.attributes.items():
                if _declares_float(node, name, attr):
                    require_fp32(f"{location} {node.op_type} {node.name!r} attribute {name}")
    if reason := _fp32_reason.get():
        model.metadata_props["nxrt.export.fp32_reason"] = reason


def save_model(model, path, *, external=False, **options):
    check_model(model, path)
    if external or options.get("external_data") is not None:
        for graph in model.graphs():
            for value in graph.initializers.values():
                if isinstance(value.const_value, ir.ExternalTensor):
                    raise ValueError(
                        f"{path} already references {value.const_value.location} for {value.name!r}. "
                        "Omit external and external_data to preserve the original byte ranges."
                    )
    if external:
        data_path = Path(str(path) + ".data")
        data_path.unlink(missing_ok=True)
        options["external_data"] = data_path.name
    ir.save(model, path, **options)


def save_package(package, directory, **options):
    def validate(components):
        for name, model in components.items():
            check_model(model, name)
        if getattr(components, "mtp_head", None) is not None:
            validate(components.mtp_head)

    validate(package)
    package.save(directory, **options)
