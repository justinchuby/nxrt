"""Checked ONNX text fixtures and binary input for runtime validation."""

from pathlib import Path

import onnx
import onnx_ir as ir


def save_model(model: ir.Model, path: Path) -> None:
    ir.save(model, path, format="textproto")
    onnx.checker.check_model(ir.to_proto(model))


def textproto_bytes(path: Path) -> bytes:
    """Read the saved fixture so runtime validation exercises the text round trip."""
    return ir.to_proto(ir.load(str(path), format="textproto")).SerializeToString()
