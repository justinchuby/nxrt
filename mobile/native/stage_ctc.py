"""Build the offline PCM fixture from a pinned acoustic graph and bundled WAV."""

import hashlib
import json
import shutil
import struct
import sys
import wave
from pathlib import Path


def stage(source: Path, target: Path) -> None:
    catalog = Path(__file__).resolve().parents[1] / "catalog"
    pin = json.loads((catalog / "nemo.json").read_text())
    with (source / "model.onnx").open("rb") as stream:
        data = stream.read(pin["bytes"] + 1)
    if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError("Supply the graph pinned by mobile/catalog/nemo.json as model.onnx")
    with wave.open(str(catalog / "brother.wav")) as clip:
        if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected brother.wav to be mono PCM16 at 16 kHz")
        samples = struct.iter_unpack("<h", clip.readframes(clip.getnframes()))
        pcm = b"".join(struct.pack("<f", sample / 32768) for (sample,) in samples)
    target.mkdir()
    (target / "model.onnx").write_bytes(data)
    (target / "audio.f32").write_bytes(pcm)
    shutil.copy(catalog / "workflows/nemo/ctc.json", target / "inference_metadata.json")
    shutil.copy(catalog / "nemo_tokens.txt", target / "tokens.txt")
    shutil.copy(catalog / "nemo_features.onnx.textproto", target / "features.onnx.textproto")


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
