"""Build a named, short-input entailment fixture using pinned local MobileBERT files."""

import json
import sys
import zipfile
from pathlib import Path

from catalog_fixture import CATALOG, verified


def stage(root: Path, output: Path):
    metadata = json.loads(
        (CATALOG / "workflows/mnli/inference_metadata.json").read_bytes()
    )
    view = metadata["interfaces"].pop("entailment")
    view["parameters"].update(max_utf8_bytes=64, max_tokens=48)
    metadata["interfaces"]["verify"] = view
    graph = verified(root / "model_quantized.onnx", "mnli")
    tokenizer = verified(root / "tokenizer.json", "mnli_tokenizer")
    with zipfile.ZipFile(output, "x") as package:
        package.writestr("inference_metadata.json", json.dumps(metadata))
        package.writestr("model.onnx", graph)
        package.writestr("pair.json", tokenizer)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
