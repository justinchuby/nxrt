"""Check that the mobile packaging gate rejects mixed SDK configurations."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from verify_mobile_archive import check


class MobileArchive(unittest.TestCase):
    def test_archive_labels_are_ignored_but_duplicate_and_missing_exports_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            headers = Path(directory)
            archive = headers / "libnxrt_mobile_capi.a"
            archive.touch()
            for name in ("nxrt", "nxrt_hub", "nxrt_text"):
                (headers / f"{name}.h").write_text(f"void {name}_open(void);")
            symbols = "nxrt_capi.o:\n_nxrt_open\n_nxrt_text_open\n_nxrt_hub_open\n"
            with patch("verify_mobile_archive.subprocess.check_output") as nm:
                nm.return_value = symbols
                check(archive, headers, False, "nm")
                nm.return_value += "_oge_run\n"
                with self.assertRaisesRegex(SystemExit, "unexpected .*oge_run"):
                    check(archive, headers, False, "nm")
                (headers / "onnx_genai.h").write_text("void oge_run(void);")
                check(archive, headers, True, "nm")
                nm.return_value += "_oge_run\n"
                with self.assertRaisesRegex(SystemExit, "duplicates .*oge_run"):
                    check(archive, headers, True, "nm")
                nm.return_value = symbols
                with self.assertRaisesRegex(SystemExit, "missing .*oge_run"):
                    check(archive, headers, True, "nm")
