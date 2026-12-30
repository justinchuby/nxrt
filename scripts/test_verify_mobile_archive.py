"""Check that the mobile packaging gate rejects mixed SDK configurations."""

import tempfile
import unittest
from pathlib import Path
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
                (headers / "nxrt_workflow.h").write_text("void nxrt_workflow_run(void);")
                nm.return_value += "_nxrt_workflow_run\n"
                (headers / "onnx_genai.h").write_text("void oge_run(void);")
                check(archive, headers, True, "nm")
                nm.return_value += "_oge_run\n"
                with self.assertRaisesRegex(SystemExit, "duplicates .*oge_run"):
                    check(archive, headers, True, "nm")
                nm.return_value = symbols
                with self.assertRaisesRegex(SystemExit, "missing .*oge_run"):
                    check(archive, headers, True, "nm")


class AppleProviderBoundary(unittest.TestCase):
    def test_private_dependency_is_rejected_even_without_literal_symbols(self):
        from verify_apple_mobile import check_dependencies

        base = "nxrt-mobile-capi v1\nnxrt-ep-cpu v1\nnxrt-ep-drift v1\n"
        with patch("verify_apple_mobile.subprocess.check_output") as tree:
            tree.return_value = base
            check_dependencies("aarch64-apple-ios", "genai")
            for package in ("nxrt-ane-bindings", "nxrt-ep-ane"):
                tree.return_value = base + f"{package} v1 (/path with spaces) (*)\n"
                with self.assertRaisesRegex(SystemExit, package):
                    check_dependencies("aarch64-apple-ios", "genai")
            tree.return_value = ""
            with self.assertRaisesRegex(SystemExit, "missing mobile CPU"):
                check_dependencies("aarch64-apple-ios", "sdk")

    def test_private_binary_markers(self):
        from verify_apple_mobile import check_binary

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "consumer"
            public = b"\x00Metal.framework/Metal\x00CoreML.framework/CoreML\x00ane\x00"
            path.write_bytes(public)
            check_binary(path)
            for marker in (
                b"_OBJC_CLASS_$__ANEClient",
                b"/System/Library/PrivateFrameworks/Example.framework",
                b"nxrt_ep_ane",
                "AppleNeuralEngine.framework".encode("utf-16le"),
            ):
                path.write_bytes(public + marker)
                with self.assertRaisesRegex(SystemExit, "private Apple"):
                    check_binary(path)
