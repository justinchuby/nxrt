"""Extract verified Qwen4 Q4_K_M projection fixtures from the second GGUF shard."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

HEADER = (
    Path(__file__).resolve().parent.parent
    / "2026-12-05-qwen4-full-native/reference-generation/headers/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.json"
)
BANK_SIZE = 150_994_944
BANKS = {
    "gate": (
        "bank.q4k",
        "7d72095fe1a47f1eaa98ea6278958bce032e232de2bc6a668afacbb6cc61264d",
    ),
    "up": (
        "up.q4k",
        "e22af3b379104bf8c7ec6d10f767147c6e53f4cfbf5ceff21034bbb29df01ef5",
    ),
    "down": (
        "down.q4k",
        "f52993778dadb181a9f6ebbf0830e01151e3cf346e8772252b15dd0a35723959",
    ),
}


def extract(shard: Path, output: Path):
    """Copy only the verified expert ranges. Never replace files in a fixture."""
    header = json.loads(HEADER.read_text())
    tensors = {t["name"]: t for t in header["tensors"]}
    output.mkdir(parents=True, exist_ok=True)
    with shard.open("rb") as source, tempfile.TemporaryDirectory(dir=output) as temp:
        prefix = source.read(header["header_bytes"])
        if hashlib.sha256(prefix).hexdigest() != header["header_sha256"]:
            raise ValueError(
                f"{shard}: expected the archived Qwen4 Q4_K_M shard two header"
            )
        for name, (filename, digest) in BANKS.items():
            tensor = tensors[f"blk.0.ffn_{name}_exps.weight"]
            path = output / filename
            if path.exists():
                raise FileExistsError(f"{path}: use a fresh fixture directory")
            start = len(prefix) + tensor["offset"]
            source.seek(start)
            hasher = hashlib.sha256()
            with (Path(temp) / filename).open("xb") as target:
                remaining = BANK_SIZE
                while remaining:
                    chunk = source.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError(
                            f"{shard}: truncated {name} bank at byte {source.tell()}"
                        )
                    target.write(chunk)
                    hasher.update(chunk)
                    remaining -= len(chunk)
            if hasher.hexdigest() != digest:
                raise ValueError(
                    f"{shard}: {name} bank at offset {start} failed SHA-256 verification"
                )
        for filename, digest in BANKS.values():
            (output / filename).hardlink_to(Path(temp) / filename)
            print(filename, BANK_SIZE, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.shard, args.output)
