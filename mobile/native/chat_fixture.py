"""Build a variable-length text workflow from the fixed-width generation fixture.

Run with uv run --with onnx==1.24.0 mobile/native/chat_fixture.py.
"""

import json
from pathlib import Path
import struct
import zipfile

import onnx


def build(root: Path) -> bytes:
    from io import BytesIO

    with zipfile.ZipFile(root / "generation.nxrtpackage") as source:
        entries = {name: source.read(name) for name in source.namelist()}

    # The prompt encoder gathers one row per ID and adds the head axis.
    for name in ("prompt.onnx", "prefill.onnx", "embed.onnx"):
        model = onnx.load_from_string(entries[name])
        graph = model.graph
        if name == "prompt.onnx":
            graph.input[0].type.tensor_type.shape.dim[1].dim_param = "history"
            graph.output[0].type.tensor_type.shape.dim[2].dim_param = "history"
            graph.value_info[0].type.tensor_type.shape.dim[1].dim_param = "history"
            shape = graph.initializer[1]
            shape.CopyFrom(onnx.helper.make_tensor(shape.name, onnx.TensorProto.INT64, [4], [1, 1, -1, 2]))
        if name == "prefill.onnx":
            value = next(port for port in graph.input if port.name == "x")
            value.type.tensor_type.shape.dim[2].dim_param = "history"
        else:
            # The zero query scores the mean. Positive selects reply (-8),
            # negative selects EOS. With history, the next prompt scores
            # 3 - 8 + 11 = 6. In isolation it scores 11 and emits twice.
            table = graph.initializer[0]
            table.CopyFrom(onnx.helper.make_tensor(
                table.name, onnx.TensorProto.FLOAT, [6, 2],
                [0, 0, -5, 0, 8, 0, 0, 0, -8, 0, 0, 0],
            ))
        entries[name] = model.SerializeToString()

    metadata = json.loads(entries["inference_metadata.json"])
    workflow = metadata["pipeline"]["workflow"]
    workflow["inputs"]["prompt"]["contract"]["shape"][1] = "history"
    encode = workflow["components"]["encode"]["ports"]
    encode["inputs"]["id"]["shape"][1] = "history"
    encode["outputs"]["row"]["shape"][2] = "history"
    workflow["components"]["prefill"]["ports"]["inputs"]["x"]["shape"][2] = "history"
    entries["inference_metadata.json"] = json.dumps(metadata, separators=(",", ":")).encode()

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            # Keep stored model data page aligned for direct mapping.
            padding = -(buffer.tell() + 30 + len(name) + 4) % 4096
            info.extra = struct.pack("<HH", 0xFFFF, padding) + bytes(padding)
            archive.writestr(info, data)
    return buffer.getvalue()


if __name__ == "__main__":
    root = Path(__file__).parent
    (root / "chat.nxrtpackage").write_bytes(build(root))
