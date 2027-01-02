"""Build a two-entry package from the verified local transducer test files."""

import json
import sys
import tempfile
import zipfile
from pathlib import Path

from stage_transducer import stage


def build(source: Path, output: Path):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "verified"
        stage(source, root)
        metadata = json.loads((root / "inference_metadata.json").read_bytes())
        del metadata["default"]
        view = metadata["interfaces"].pop("transducer")
        metadata["interfaces"] = {"first": view, "listen": view}
        with zipfile.ZipFile(output, "x") as package:
            package.writestr("inference_metadata.json", json.dumps(metadata))
            for name in (
                "encoder.onnx",
                "decoder.onnx",
                "joiner.onnx",
                "tokens.txt",
                "features.onnx.textproto",
            ):
                package.write(root / name, name)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
