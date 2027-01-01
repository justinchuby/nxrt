"""Checked ONNX text fixtures and binary input for runtime validation."""

from pathlib import Path

import onnx
import onnx_ir as ir


def save_model(model: ir.Model, path: Path) -> None:
    proto = ir.to_proto(model)
    onnx.checker.check_model(proto)
    # Convert older fixture operators (including reduction axes) before export.
    if any(not opset.domain and opset.version < 29 for opset in proto.opset_import):
        proto = onnx.version_converter.convert_version(proto, 29)
        onnx.checker.check_model(proto)
    onnx.save(proto, path, format="textproto")


def textproto_bytes(path: Path) -> bytes:
    """Read the saved fixture so runtime validation exercises the text round trip."""
    return ir.to_proto(ir.load(str(path), format="textproto")).SerializeToString()


def ort_reference_bytes(path: Path) -> bytes:
    """Build an in-memory oracle for ORT 1.32, which supports up to opset 28."""
    exported = onnx.load_from_string(textproto_bytes(path))
    reference = onnx.version_converter.convert_version(exported, 28)
    onnx.checker.check_model(reference)
    return reference.SerializeToString()
