"""Check local model files before assembling Playground UI fixtures."""

import hashlib
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "catalog"


def verified(path: Path, name: str) -> bytes:
    pin = json.loads((CATALOG / f"{name}.json").read_bytes())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"Expected the catalog revision of {pin['filename']}")
    return data
