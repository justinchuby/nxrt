"""Regression checks for v3 graph-to-program axis rewriting."""

import json
import unittest
from pathlib import Path

if __package__:
    from .name_sequence_axes import rewrite
else:
    from name_sequence_axes import rewrite


class SequenceAxes(unittest.TestCase):
    def test_renamed_bindings_and_scope(self):
        source = """schema_version: v3
programs:
  decode:
    inputs:
      cache: {dtype: float32, shape: [1, 2, "sequence", 8]} # old
      mask: {dtype: int64, shape: [1, sequence]}
    outputs:
      next: {dtype: float32, shape: [1, 2, sequence, 8]}
    body:
      - invoke:
          component: decoder
          inputs: {past_key_values.0.key: cache, attention_mask: mask}
          outputs: {present.0.key: temp}
      - emit: {output: next, value: temp}
"""
        expected = source.replace('"sequence"', '"past_sequence"').replace(
            "2, sequence", "2, total_sequence"
        )
        self.assertEqual(rewrite(source, "sequence"), (expected, 2))
        self.assertEqual(rewrite(expected, "sequence"), (expected, 0))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            rewrite(source.replace("attention_mask: mask", "attention_mask: cache"), "sequence")

    def test_mixed_cache_geometry(self):
        root = Path(__file__).resolve().parents[1] / "tests/fixtures/tiny-gemma4-assistant-mixed"
        source = (root / "inference_metadata.yaml").read_text()
        updated, count = rewrite(source, "kv_len")
        self.assertEqual(count, 5)
        ports = json.loads(updated)["programs"]["assistant"]["inputs"]
        self.assertEqual(ports["attention_mask"]["shape"][1], "full_kv_sequence")
        for kind, width in [("full", 16), ("sliding", 8)]:
            for part in ("key", "value"):
                shape = ports[f"shared_kv.{kind}_attention.{part}"]["shape"]
                self.assertEqual(shape, ["batch", 2, f"{kind}_kv_sequence", width])
        self.assertEqual(ports["inputs_embeds"]["shape"][1], "q")

    def test_reject_unsafe_edits(self):
        with self.assertRaisesRegex(ValueError, "v3"):
            rewrite("schema_version: v2", "sequence")
        with self.assertRaisesRegex(ValueError, "anchor"):
            rewrite("schema_version: v3\nprograms: &programs {}", "sequence")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            rewrite("""schema_version: v3
programs:
  main:
    body:
      - invoke:
          inputs: {shared_kv.full_attention.key: a, shared_kv.sliding_attention.key: a}
          outputs: {}
""", "sequence")


if __name__ == "__main__":
    unittest.main()
