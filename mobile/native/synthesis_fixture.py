"""Stage a named synthesis workflow from the pinned, locally available MMS files."""

import json
import sys
import zipfile
from pathlib import Path

from catalog_fixture import CATALOG, verified


def stage(root: Path):
    metadata = json.loads(
        (CATALOG / "workflows/mms/inference_metadata.json").read_bytes()
    )
    voice = metadata["interfaces"].pop("characters")
    voice["parameters"]["max_utf8_bytes"] = 24
    metadata["interfaces"]["narrate"] = voice
    graph = verified(root / "model.onnx", "mms")
    vocab = verified(root / "vocab.json", "mms_vocab")
    with zipfile.ZipFile(root / "voice.nxrtpackage", "w") as package:
        package.writestr("inference_metadata.json", json.dumps(metadata))
        package.writestr("model.onnx", graph)
        package.writestr("vocab.json", vocab)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
