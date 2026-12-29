"""Build small .nxrtpackage fixtures from the same graphs used by mobile tests."""

import json
from pathlib import Path
import struct
import sys
import zipfile


def write_package(root: Path, name: str) -> Path:
    model = name + ".onnx.textproto"
    variant = {
        "variant_directory": "cpu",
        "executor_info": {"nxrt": {"model_file": model}},
    }
    manifest = {
        "schema_version": "1.0",
        "components": {
            "model": {"component_name": "model", "variants": {"portable": variant}},
        },
    }
    path = root / (name + ".nxrtpackage")

    def member(filename: str) -> zipfile.ZipInfo:
        # Keep checked-in SDK fixtures stable across platforms and zlib versions.
        info = zipfile.ZipInfo(filename)
        info.create_system = 3
        info.external_attr = 0o600 << 16
        if name == "relu":
            info.compress_type = zipfile.ZIP_DEFLATED
        return info

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member("manifest.json"), json.dumps(manifest))
        archive.writestr(member("cpu/" + model), Path(__file__).with_name(model).read_bytes())
        if name == "external":
            payload = struct.pack("<ff", 100, 2)
            archive.writestr(member("cpu/weights/w.bin"), payload)
    if name == "external":
        data = path.read_bytes()
        assert data.count(payload) == 1
        (root / "corrupt.nxrtpackage").write_bytes(data.replace(payload, bytes(8)))
    return path


if __name__ == "__main__":
    for graph in ("relu", "history", "external"):
        write_package(Path(sys.argv[1]), graph)
