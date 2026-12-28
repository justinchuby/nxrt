"""Exercise each TTS fixture CLI without model downloads or ONNX Runtime."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .tiny_tts_tokenizer import write_tokenizer
else:
    from tiny_tts_tokenizer import write_tokenizer


class TinyTtsTokenizerTests(unittest.TestCase):
    def test_fixture_vocabularies(self):
        for suffix, size in (
            ("", 16),
            ("_nested", 16),
            ("_nested_preembed", 64),
            ("_nested_prefill", 64),
        ):
            script = Path(__file__).with_name(f"build_tiny_tts{suffix}.py")
            with self.subTest(script=script.name), tempfile.TemporaryDirectory() as output:
                subprocess.run(
                    [sys.executable, str(script), "--no-validate", "--output", output],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                doc = json.loads((Path(output) / "tokenizer.json").read_text())
                vocab = doc["model"]["vocab"]
                self.assertEqual(len(vocab), size)
                self.assertEqual(doc["model"]["unk_token"], "[UNK]")
                self.assertEqual(
                    [(t["content"], t["id"]) for t in doc["added_tokens"] if t["special"]],
                    [("[UNK]", 0), ("[EOS]", 1)],
                )
                self.assertEqual([vocab["[UNK]"], vocab["[EOS]"]], [0, 1])
                for i in range(2, size):
                    self.assertEqual(vocab[f"c{i}"], i)

    def test_rejects_missing_special_token_slot_before_writing(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "tokenizer.json"
            with self.assertRaisesRegex(ValueError, "size 1 must accommodate"):
                write_tokenizer(path, 1)
            self.assertFalse(path.exists())
