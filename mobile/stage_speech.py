"""Prepare local, opt-in SwiftPM and Maven speech conformance inputs."""
import argparse
import json
from pathlib import Path
import struct
import wave


def stage(log: Path, samples: Path, package: Path, output: Path):
    records = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        tag, _, data = line.partition(" ")
        if tag not in ("NXRT_SPEECH_DESCRIPTOR", "NXRT_SPEECH_TRACE"):
            continue
        value = json.loads(data)
        key = "descriptor" if tag == "NXRT_SPEECH_DESCRIPTOR" else value["locale"]
        if key in records:
            raise ValueError(f"Duplicate {key} in {log}. Supply one importer test run.")
        records[key] = value
    locales = ("en", "zh", "ja")
    if set(records) != {"descriptor", *locales}:
        raise ValueError(f"Incomplete speech traces in {log}. Run with NXRT_SPEECH_TRACE=1 and --nocapture.")
    source = package.resolve(strict=True)
    audio = {}
    for locale in locales:
        record = records[locale]
        path = samples / f"{locale}.wav"
        with wave.open(str(path)) as wav:
            frames = wav.getnframes()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), frames) != (
                1, 2, record["rate"], record["end"] - record["origin"]
            ):
                raise ValueError(f"{path} must match the traced mono PCM16 recording")
            raw = wav.readframes(frames)
            if len(raw) != frames * 2:
                raise ValueError(f"Truncated samples in {path}")
            audio[locale] = struct.pack(f"<{frames}f", *(x / 32768 for x, in struct.iter_unpack("<h", raw)))
    output.mkdir()
    (output / "speech.nxrtpackage").symlink_to(source)
    for locale, data in audio.items():
        (output / f"{locale}.pcm").write_bytes(data)
    (output / "expected.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "samples", "package", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.log, args.samples, args.package, args.output)
