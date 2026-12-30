#!/usr/bin/env python3
"""Build a tiny VLM with a placeholder tokenizer and tensor input.

The caller supplies pixel_values [1, 3, 2, 2] and token IDs. Use the authored
tests/fixtures/onnx_genai_workflows/vlm package to exercise preprocessing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

if __package__:
    from .tiny_graph_workflows import write_stages
else:
    from tiny_graph_workflows import write_stages

SCRIPTS = Path(__file__).resolve().parent


def load_tiny_vlm_builder():
    spec = importlib.util.spec_from_file_location(
        "build_tiny_vlm", SCRIPTS / "build_tiny_vlm.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TOKENIZER = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [
        {
            "id": 3,
            "content": "<image>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {
        "type": "WordLevel",
        "vocab": {
            "[UNK]": 0,
            "[EOS]": 1,
            "describe": 2,
            "<image>": 3,
            "img": 4,
            "tiny": 5,
            "vlm": 6,
            ".": 7,
        },
        "unk_token": "[UNK]",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPTS.parent / "tests/fixtures/tiny-vlm-image-input",
        help="Fixture directory to write.",
    )
    arguments = parser.parse_args()

    builder = load_tiny_vlm_builder()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    builder.build_encoder(output / "encoder.onnx.textproto")
    builder.build_decoder(output / "decoder.onnx.textproto")
    (output / "tokenizer.json").write_text(json.dumps(TOKENIZER, indent=2) + "\n")
    write_stages(
        output, "encoder", "decoder",
        links=[
            ("decoder", {"image_features": "image_features"}),
        ],
    )

    total = sum(path.stat().st_size for path in output.iterdir())
    print(f"Wrote {output} ({total} bytes)")


if __name__ == "__main__":
    main()
