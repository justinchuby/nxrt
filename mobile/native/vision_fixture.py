"""Stage two offline Playground packages from verified local catalog weights."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "catalog"


def stage(root: Path, name: str, graph: Path, recipe: str, assets: dict[str, Path]):
    pin = json.loads((CATALOG / f"{name}.json").read_bytes())
    data = graph.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"Expected the catalog revision of {pin['filename']}")
    metadata = json.loads((CATALOG / "workflows" / name / recipe).read_bytes())
    (interface,) = metadata["interfaces"].values()
    metadata["interfaces"] = {"photo": interface}
    if name == "mobilenet":
        ids = dict(interface["parameters"])
        del ids["labels"]
        metadata["interfaces"]["unlabeled"] = {**interface, "parameters": ids}
        # This classifier accepts a tensor without source image geometry.
        raw = dict(interface["parameters"])
        del raw["canvas"]
        metadata["interfaces"]["tensor_only"] = {**interface, "parameters": raw}
    with zipfile.ZipFile(root / f"{name}.nxrtpackage", "w") as package:
        package.writestr("inference_metadata.json", json.dumps(metadata))
        package.writestr("model.onnx", data)
        for path, source in assets.items():
            package.writestr(path, source.read_bytes())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stage(
        root,
        "mobilenet",
        root / "mobilenet.onnx",
        "rgb.json",
        {
            "input.onnx.textproto": CATALOG / "mobilenet_input.onnx.textproto",
            "synset.txt": CATALOG / "synset.txt",
        },
    )
    stage(
        root,
        "u2netp",
        root / "u2netp.onnx",
        "inference_metadata.json",
        {
            "input.onnx.textproto": CATALOG / "workflows/u2netp/input.onnx.textproto",
        },
    )
