"""Regression checks for the standalone Native C ABI gate."""

import contextlib
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import generate_capi as abi


class NativeHeaders(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cbindgen"), "run the Native ABI gate with cbindgen installed")
    def test_rust_and_header_edits_are_detected_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            crate = Path(directory) / "nxrt-capi"
            shutil.copytree(abi.CRATE, crate)
            genai = crate.parent / abi.GENAI.name
            shutil.copytree(abi.GENAI, genai)
            shutil.copyfile(abi.ROOT / "Cargo.lock", crate.parent / "Cargo.lock")
            with (
                patch.object(abi, "CRATE", crate),
                patch.object(abi, "GENAI", genai),
                patch.object(abi, "ROOT", Path(directory)),
                patch.object(abi, "INCLUDE", crate / "include"),
                patch.object(abi.sys, "argv", ["generate_capi.py", "--check"]),
            ):
                for path, old, new in [
                    ("src/workflow/decoder.rs", b"logits_len: usize", b"logits_len: u32"),
                    ("../nxrt-genai-capi/include/onnx_genai.h", b"oge_engine_load(", b"oge_wrong("),
                    ("src/workflow/completion.rs", b"MaxTokens = 1", b"MaxTokens = 101"),
                    ("src/workflow.rs", b"capacity: usize", b"capacity: u32"),
                    ("include/nxrt_workflow.h", b"nxrt_run_workflow(", b"nxrt_run_wrong("),
                    ("src/text.rs", b"ids: *const i64", b"ids: *const i32"),
                    ("include/nxrt_text.h", b"nxrt_tokenizer_encode(", b"nxrt_tokenizer_wrong("),
                    ("src/hub.rs", b"max_bytes: u64", b"max_bytes: u32"),
                    ("src/state.rs", b"pub state: *const NxrtState", b"pub state: *mut NxrtState"),
                    ("src/ports.rs", b"pub rank: i64", b"pub rank: i32"),
                    ("include/nxrt.h", b"NXRT_OK = 0", b"NXRT_OK = 9"),
                    ("include/nxrt_hub.h", b"nxrt_hub_open(", b"nxrt_hub_wrong("),
                ]:
                    with self.subTest(path=path):
                        file = crate / path
                        before = file.read_bytes()
                        self.assertIn(old, before)
                        file.write_bytes(before.replace(old, new, 1))
                        expected = {f: f.read_bytes() for f in crate.parent.glob("*/include/*.h")}
                        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(
                            SystemExit, "Stale NXRT headers"
                        ):
                            abi.main()
                        self.assertEqual(expected, {f: f.read_bytes() for f in expected})
                        file.write_bytes(before)

    def test_export_check_reports_both_directions(self):
        headers = {
            "nxrt.h": "void nxrt_run(void); /* nxrt_ignored() */",
            "nxrt_workflow.h": "void nxrt_run_workflow(void);",
            "nxrt_text.h": "void nxrt_tokenizer_create(void);",
            "nxrt_hub.h": "void nxrt_hub_open(void);",
        }

        def exports(features):
            names = {"nxrt_run"}
            if "workflow" in features:
                names.add("nxrt_run_workflow")
            if "text" in features:
                names.add("nxrt_tokenizer_create")
            if "hub" in features:
                names.add("nxrt_extra")
            return names

        with (
            patch.object(abi, "exports", side_effect=exports),
            self.assertRaisesRegex(SystemExit, "hub ABI mismatch.*nxrt_hub_open.*nxrt_extra"),
        ):
            abi.check_exports(headers)

    def test_genai_checks_its_own_binary_and_namespace(self):
        headers = {
            "nxrt.h": "void nxrt_run(void);",
            "nxrt_workflow.h": "void nxrt_run_workflow(void);",
            "nxrt_text.h": "void nxrt_encode(void);",
            "nxrt_hub.h": "void nxrt_open(void);",
            "onnx_genai.h": "void oge_engine_free(void); /* oge_ignored() */",
        }

        def exports(features, crate="nxrt-capi", prefix="nxrt_"):
            if crate == "nxrt-genai-capi":
                self.assertEqual((features, prefix), ("", "oge_"))
                return {"oge_extra"}
            names = {"nxrt_run"}
            if "workflow" in features:
                names.add("nxrt_run_workflow")
            if "text" in features:
                names.add("nxrt_encode")
            if "hub" in features:
                names.add("nxrt_open")
            return names

        with (
            patch.object(abi, "exports", side_effect=exports),
            self.assertRaisesRegex(SystemExit, "GenAI ABI mismatch.*oge_engine_free.*oge_extra"),
        ):
            abi.check_exports(headers)
