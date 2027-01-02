# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Run with uv for optional benchmark dependencies."""

import tempfile
import unittest
from pathlib import Path

try:
    import gguf
    import numpy as np
    from benchmark_gguf_draft_buckets import COUNT, SCORER, convert
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        "Run with uv run scripts/test_benchmark_gguf_draft_buckets.py"
    ) from exc


class BucketArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source.gguf"
        self.output = Path(temp.name) / "out.gguf"

    def write(self, values):
        w = gguf.GGUFWriter(self.source, "qwen4exp")
        try:
            w.add_uint32("qwen4exp.nextn_predict_layers", 1)
            w.add_tensor("prefix", np.arange(3, dtype="f4"))
            raw = (values.view("u4") >> 16).astype("<u2").view("u1")
            w.add_tensor("output.weight", raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
            w.add_tensor("suffix", np.arange(13, dtype="f4"))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
        finally:
            w.close()

    def test_preserves_payloads_and_appends_signed_blocks(self):
        values = np.ones((3, 256), dtype="f4")
        values[0, ::2] = -1
        values[1] *= 2
        values[2] *= 0
        self.write(values)
        prior = self.source.read_bytes()
        convert(self.source, self.output, 2)
        self.assertEqual(prior, self.source.read_bytes())
        new = gguf.GGUFReader(self.output)
        self.assertEqual(new.fields[COUNT].contents(), 2)
        for a, b in zip(
            gguf.GGUFReader(self.source).tensors, new.tensors[:-1], strict=True
        ):
            self.assertEqual(a.name, b.name)
            self.assertEqual(a.tensor_type, b.tensor_type)
            np.testing.assert_array_equal(a.data, b.data)
        scorer = new.tensors[-1]
        self.assertEqual(scorer.name, SCORER)
        self.assertEqual(scorer.tensor_type, gguf.GGMLQuantizationType.Q1_0)
        self.assertEqual(list(scorer.shape), [256, 3])
        blocks = scorer.data.reshape(6, 18)
        np.testing.assert_array_equal(
            blocks[:, :2].copy().view("<f2").ravel(), [1, 1, 2, 2, 0, 0]
        )
        np.testing.assert_array_equal(blocks[:2, 2:], 170)
        np.testing.assert_array_equal(blocks[2:, 2:], 255)
        with self.assertRaises(FileExistsError):
            convert(self.source, self.output, 2)
        with self.assertRaisesRegex(ValueError, "existing"):
            convert(self.output, self.source.with_name("duplicate.gguf"), 1)

    def test_no_partial_artifact(self):
        self.write(np.full((2, 128), np.nan, dtype="f4"))
        for count, reason in [(0, "buckets"), (3, "buckets"), (2, "finite")]:
            with self.assertRaisesRegex(ValueError, reason):
                convert(self.source, self.output, count)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
