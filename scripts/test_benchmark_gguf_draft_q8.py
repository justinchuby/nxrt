# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Run with uv to exercise the optional GGUF benchmark dependencies."""

import tempfile
import unittest
from pathlib import Path

try:
    import gguf
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        "Run with uv run scripts/test_benchmark_gguf_draft_q8.py"
    ) from exc

from benchmark_gguf_draft_q8 import convert


class DraftCopyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "original.gguf"
        self.dst = Path(tmp.name) / "copy.gguf"

    def write(self, values):
        writer = gguf.GGUFWriter(self.src, "test")
        try:
            writer.add_tensor("first", np.arange(4, dtype="f4"))
            words = (values.view("u4") >> 16).astype("u2")
            writer.add_tensor(
                "projection", words.view("u1"), raw_dtype=gguf.GGMLQuantizationType.BF16
            )
            writer.add_tensor("last", np.arange(13, dtype="f4"))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()

    def test_only_selected_payload_changes(self):
        values = np.zeros((3, 32), dtype="f4")
        values[1, :5] = [127, -127, 0.5, 1.5, -2.5]
        values[2] = 63.5
        self.write(values)
        original = self.src.read_bytes()
        convert(self.src, self.dst, "projection")
        self.assertEqual(self.src.read_bytes(), original)
        first, projection, last = gguf.GGUFReader(self.dst).tensors
        self.assertEqual(projection.tensor_type, gguf.GGMLQuantizationType.Q8_0)
        self.assertEqual(last.data_offset % 32, 0)
        np.testing.assert_array_equal(first.data, np.arange(4))
        np.testing.assert_array_equal(last.data, np.arange(13))
        values[1, 2:5] = [0, 2, -2]
        np.testing.assert_array_equal(
            gguf.dequantize(projection.data, projection.tensor_type), values
        )
        with self.assertRaises(FileExistsError):
            convert(self.src, self.dst, "projection")

    def test_invalid_sources_do_not_publish(self):
        self.write(np.full((2, 32), np.nan, dtype="f4"))
        for name, message in [
            ("absent", "Missing"),
            ("first", "BF16"),
            ("projection", "finite"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                convert(self.src, self.dst, name)
            self.assertFalse(self.dst.exists())

    def test_unrepresentable_scale_does_not_publish(self):
        self.write(np.full((1, 32), 1e20, dtype="f4"))
        with self.assertRaisesRegex(ValueError, "FP16 range"):
            convert(self.src, self.dst, "projection")
        self.assertFalse(self.dst.exists())

    def test_incomplete_block(self):
        self.write(np.ones((2, 33), dtype="f4"))
        with self.assertRaisesRegex(ValueError, "divisible"):
            convert(self.src, self.dst, "projection")
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
