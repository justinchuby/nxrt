"""Stage a named sampler from the pinned Kolam generator."""

import json
import sys
import zipfile
from pathlib import Path

from catalog_fixture import CATALOG, verified


def stage(model: Path, output: Path):
    metadata = json.loads(
        (CATALOG / "workflows/kolam/inference_metadata.json").read_bytes()
    )
    del metadata["default"]
    metadata["interfaces"]["draw"] = metadata["interfaces"].pop("generate")
    graph = verified(model, "kolam")
    with zipfile.ZipFile(output, "x") as package:
        package.writestr("inference_metadata.json", json.dumps(metadata))
        package.writestr("model.onnx", graph)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
