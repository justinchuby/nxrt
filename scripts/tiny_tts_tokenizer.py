"""Word-level tokenizer shared by the synthetic TTS fixture builders."""

import json
from pathlib import Path


def write_tokenizer(path: Path, vocab_size: int) -> None:
    special = {"[UNK]": 0, "[EOS]": 1}
    if vocab_size < len(special):
        raise ValueError(f"TTS vocabulary size {vocab_size} must accommodate [UNK] and [EOS]")
    vocab = special | {f"c{i}": i for i in range(len(special), vocab_size)}
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": index,
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for token, index in special.items()
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    path.write_text(json.dumps(tokenizer, indent=2) + "\n")
