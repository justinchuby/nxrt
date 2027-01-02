"""Build an offline SegFormer-B0 workflow from a pinned local ONNX export."""

import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path


def verified(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(
            f"Unexpected SHA-256 for {path}. Download the pinned revision."
        )
    return data


def stage(root: Path):
    import onnx

    export = root / "onnx-export"
    config = verified(
        export / "config.json",
        "435799652b2b64c3e422dea20fed4c59651dae9f0e291fd885e9e067fee0ce2a",
    )
    graph = verified(
        export / "onnx/model.onnx",
        "3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2",
    )
    # This export reuses "height"/"width" for both pixels and quarter-resolution
    # logits. Specialize only the public shapes for this fixed preprocessing grid.
    model = onnx.load_model_from_string(graph)
    (image,) = model.graph.input
    (logits,) = model.graph.output
    for port, sizes in ((image, (1, 3, 512, 512)), (logits, (1, 150, 128, 128))):
        for dim, size in zip(port.type.tensor_type.shape.dim, sizes, strict=True):
            dim.dim_value = size
    onnx.checker.check_model(model)
    labels = json.loads(config)["id2label"]
    metadata = {
        "schema_version": "v3",
        "default": "segment",
        "components": {
            "prepare": {"graph": "input.onnx.textproto"},
            "encoder": {"graph": "model.onnx"},
            "align": {"graph": "output.onnx.textproto"},
        },
        "programs": {
            "segment": {
                "inputs": {
                    "rgb": {"dtype": "uint8", "shape": [1, "height", "width", 3]}
                },
                "outputs": {
                    "classes": {"dtype": "int64", "shape": [1, "height", "width"]}
                },
                "body": [
                    {
                        "invoke": {
                            "component": "prepare",
                            "inputs": {"rgb": "rgb"},
                            "outputs": {"image": "pixels"},
                        }
                    },
                    {
                        "invoke": {
                            "component": "encoder",
                            "inputs": {"pixel_values": "pixels"},
                            "outputs": {"logits": "scores"},
                        }
                    },
                    {
                        "invoke": {
                            "component": "align",
                            "inputs": {"rgb": "rgb", "logits": "scores"},
                            "outputs": {"classes": "ids"},
                        }
                    },
                    {"emit": {"output": "classes", "value": "ids"}},
                ],
            }
        },
        "interfaces": {
            "photo": {
                "program": "segment",
                "contract": "pkg.nxrt.semantic_segmentation@1",
                "parameters": {
                    "rgb": "rgb",
                    "classes": "classes",
                    "labels": [labels[str(i)] for i in range(150)],
                },
            }
        },
    }
    entries = {
        "inference_metadata.json": json.dumps(metadata).encode(),
        "model.onnx": model.SerializeToString(),
    }
    for name in ("input.onnx.textproto", "output.onnx.textproto"):
        entries[name] = Path(__file__).with_name(name).read_bytes()
    with (
        (root / "segformer.nxrtpackage").open("wb") as stream,
        zipfile.ZipFile(stream, "w") as package,
    ):
        for name, data in entries.items():
            info = zipfile.ZipInfo(name)
            # Local header, ASCII filename, extra field header and payload.
            padding = -(stream.tell() + 30 + len(name) + 4) % 4096
            info.extra = struct.pack("<HH", 0xFFFF, padding) + bytes(padding)
            package.writestr(info, data)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
