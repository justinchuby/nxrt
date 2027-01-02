"""Stage the offline transducer parity test from the seven pinned Starling files."""

import hashlib
import json
import shutil
import struct
import sys
import tempfile
import wave
from pathlib import Path


def stage(source: Path, target: Path) -> None:
    catalog = Path(__file__).resolve().parents[1] / "catalog"
    pins = [json.loads(pin) for pin in json.loads((catalog / "starling.json").read_text())]
    by_path = {pin["filename"]: pin for pin in pins}
    manifest = json.loads((catalog / "workflows/starlingEncoder/hub.json").read_text())
    files = list(manifest["files"].items()) + [(Path(path).name, path) for path in manifest["samples"]]
    if not (len(files) == len(by_path) == len(pins)) or {path for _, path in files} != by_path.keys():
        raise ValueError("The transducer manifest must bind each pinned file exactly once")
    if target.exists():
        raise FileExistsError(f"Choose a new package directory, got {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        package = Path(tmp) / "package"
        package.mkdir()
        for name, remote in files:
            if not name or name in {".", ".."} or Path(name).name != name:
                raise ValueError(f"Expected a local filename, got {name!r}")
            pin = by_path[remote]
            path = source / name
            if path.stat().st_size != pin["bytes"]:
                raise ValueError(f"Supply {pin['filename']} as {path} with the pinned size")
            digest = hashlib.sha256()
            member = package / name
            with path.open("rb") as src, member.open("xb") as dest:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    digest.update(chunk)
                    dest.write(chunk)
            if digest.hexdigest() != pin["sha256"]:
                raise ValueError(f"Supply {pin['filename']} as {path} with the pinned SHA-256")
            if member.suffix == ".wav":
                with wave.open(str(member)) as clip:
                    if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 16000):
                        raise ValueError(f"Expected mono PCM16 at 16 kHz in {path}")
                    samples = struct.iter_unpack("<h", clip.readframes(clip.getnframes()))
                    member.with_suffix(".f32").write_bytes(
                        b"".join(struct.pack("<f", value / 32768) for value, in samples)
                    )
                member.unlink()
        shutil.copyfile(catalog / "starling_features.onnx.textproto", package / "features.onnx.textproto")
        shutil.copyfile(catalog / "workflows/starlingEncoder/transducer.json", package / "inference_metadata.json")
        package.rename(target)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
