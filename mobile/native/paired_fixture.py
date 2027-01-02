"""Give a local Transcribe 2 Nano test package two distinct speech profiles."""

import argparse
import copy
import json
import shutil
import zipfile
from pathlib import Path


def build(source: Path, output: Path, *, multiple=False):
    with zipfile.ZipFile(source) as package:
        metadata = json.loads(package.read("inference_metadata.json"))
        view = metadata["interfaces"]["speech"]
        if not {"clean", "verbatim"} <= view["parameters"]["modes"].keys():
            raise ValueError("Choose a speech package with clean and verbatim modes.")
        metadata.pop("default", None)
        metadata["interfaces"] = {
            name: copy.deepcopy(view) for name in ("first", "listen")
        }
        metadata["interfaces"]["first"]["parameters"]["default_mode"] = "clean"
        metadata["interfaces"]["listen"]["parameters"]["default_mode"] = "verbatim"
        metadata["interfaces"]["live"] = {
            "contract": "pkg.nxrt.speech.utterances@1",
            "programs": view["programs"],
            "parameters": {
                "recognizer": "listen",
                "segments": {
                    "version": 1,
                    "sample_rate": 16000,
                    "frame_samples": 800,
                    "silence_mean_square": 0.00000625,
                    "silence_samples": 12800,
                    "keep_silence_samples": 2400,
                    "minimum_samples": 4800,
                    "maximum_samples": 240000,
                    "draft_samples": [16000],
                },
            },
        }
        if multiple:
            alternate = copy.deepcopy(metadata["interfaces"]["live"])
            alternate["parameters"]["recognizer"] = "first"
            metadata["interfaces"]["alternate"] = alternate
        with zipfile.ZipFile(output, "x") as fixture:
            fixture.writestr("inference_metadata.json", json.dumps(metadata))
            for name in package.namelist():
                if name != "inference_metadata.json":
                    with package.open(name) as src, fixture.open(name, "w") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--multiple", action="store_true", help="Expose two utterance bindings.")
    args = parser.parse_args()
    build(args.source, args.output, multiple=args.multiple)
