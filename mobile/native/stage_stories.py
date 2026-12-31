"""Stage the optional pinned story fixture for simulator consumers."""

import hashlib
import json
import shutil
import sys
from pathlib import Path


def stage(source: Path, target: Path) -> None:
    catalog = Path(__file__).resolve().parents[1] / "catalog"
    target.mkdir()
    for pin, leaf in [("tiny", "model.onnx"), ("tiny_tokenizer", "text.json")]:
        descriptor = json.loads((catalog / f"{pin}.json").read_text())
        with (source / leaf).open("rb") as stream:
            data = stream.read(descriptor["bytes"] + 1)
        if len(data) != descriptor["bytes"] or hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
            raise ValueError(f"{leaf} does not match the {pin} pin")
        (target / leaf).write_bytes(data)
    shutil.copy(catalog / "workflows/tiny/inference_metadata.json", target)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
