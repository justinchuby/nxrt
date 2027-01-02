"""Build a named short-utterance test package from the local NeMo graph."""

import json
import sys
import zipfile
from pathlib import Path

from catalog_fixture import CATALOG, verified


def stage(model: Path, output: Path):
    metadata = json.loads((CATALOG / "workflows/nemo/ctc.json").read_bytes())
    del metadata["default"]
    view = metadata["interfaces"].pop("ctc")
    view["parameters"]["max_samples"] = 32640
    metadata["interfaces"]["listen"] = view
    graph = verified(model, "nemo")
    with zipfile.ZipFile(output, "x") as package:
        package.writestr("inference_metadata.json", json.dumps(metadata))
        package.writestr("model.onnx", graph)
        package.write(
            CATALOG / "nemo_features.onnx.textproto", "features.onnx.textproto"
        )
        package.write(CATALOG / "nemo_tokens.txt", "tokens.txt")


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
