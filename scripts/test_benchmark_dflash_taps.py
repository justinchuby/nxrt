# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Exercise the benchmark helper with a synthetic draft."""

import tempfile
import unittest
from pathlib import Path

try:
    import gguf
    import numpy as np
    from benchmark_dflash_taps import KEY, convert
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        "Run with uv run scripts/test_benchmark_dflash_taps.py"
    ) from exc


class CaptureTests(unittest.TestCase):
    def test_preserves_payload_and_rejects_ambiguous_rewrites(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "draft.gguf"
            dest = source.with_name("mixed.gguf")
            writer = gguf.GGUFWriter(source, "dflash")
            try:
                writer.add_array("dflash.target_layers", [4, 2])
                for i in (7, 13):
                    writer.add_tensor(f"tensor{i}", np.arange(i, dtype="f4"))
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            convert(source, dest, "hc_mix")
            old = gguf.GGUFReader(source)
            new = gguf.GGUFReader(dest)
            self.assertEqual(new.fields[KEY].contents(), "hc_mix")
            self.assertEqual(new.fields["dflash.target_layers"].contents(), [4, 2])
            self.assertEqual(
                bytes(old.data[old.data_offset :]), bytes(new.data[new.data_offset :])
            )
            with self.assertRaises(FileExistsError):
                convert(source, dest, "hc_mean")
            with self.assertRaises(ValueError):
                convert(dest, source.with_name("extra.gguf"), "hc_mean")


if __name__ == "__main__":
    unittest.main()
