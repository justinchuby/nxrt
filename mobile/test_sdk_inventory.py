"""The NDK runs only at staging. Downstream validation works from the two downloads."""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sdk_inventory import VARIANTS, snapshot_checksums, symbol_pairs, verify_pairs


class AndroidSymbolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.packages = {}
        for kind in VARIANTS:
            name = kind.replace("hub-text", "hubText").replace("-workflow", "Workflow")
            file = self.root / "1" / name / "arm64-v8a/libnxrt_jni.so"
            file.parent.mkdir(parents=True)
            file.write_bytes(kind.encode() + b"-unstripped")
            self.packages[f"ai.nxrt:nxrt-{kind}:1"] = {
                "abi": "arm64-v8a",
                "jniSha256": hashlib.sha256(kind.encode()).hexdigest(),
            }

    def stage(self, details="Build ID: aabbccdd\n.symtab SYMTAB"):
        def strip(command, check):
            self.assertTrue(check)
            self.assertEqual(command[1:3], ["--strip-unneeded", "-o"])
            command[3].write_bytes(command[4].read_bytes().removesuffix(b"-unstripped"))

        with (
            patch("subprocess.check_output", return_value=details),
            patch("subprocess.run", side_effect=strip),
        ):
            return symbol_pairs(self.packages, "1", self.root, self.root)

    def test_offline_pairs(self):
        expected = self.stage()
        with (
            patch("subprocess.run", side_effect=AssertionError),
            patch("subprocess.check_output", side_effect=AssertionError),
        ):
            actual = symbol_pairs(self.packages, "1", self.root)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            verify_pairs(expected, actual)
        self.assertEqual(output.getvalue().count("Build ID aabbccdd"), len(VARIANTS))
        self.assertIn("1/hubText/arm64-v8a", output.getvalue())

    def test_snapshot_matches_coordinates(self):
        pairs = self.stage()
        snapshot_checksums(self.root, pairs)
        manifest = self.root / "SHA256SUMS"
        expected = sorted((p["path"], p["sha256"]) for p in pairs.values())
        self.assertEqual(
            manifest.read_text(), "".join(f"{sha}  {path}\n" for path, sha in expected)
        )
        snapshot_checksums(self.root, pairs)
        # A stale library replacing a missing one preserves the file count.
        original = self.root / expected[0][0]
        original.rename(self.root / "stale.so")
        with self.assertRaisesRegex(ValueError, "stale.so"):
            snapshot_checksums(self.root, pairs)
        original.symlink_to(self.root / "stale.so")
        with self.assertRaisesRegex(ValueError, "symlink"):
            snapshot_checksums(self.root, pairs)

    def test_wrong_build_or_variant(self):
        expected = self.stage()
        core = "ai.nxrt:nxrt-core:1"
        self.packages[core]["jniSha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            self.stage()
        with self.assertRaisesRegex(ValueError, "nxrt-core"):
            verify_pairs(expected, symbol_pairs(self.packages, "1", self.root))
        self.packages[core]["jniSha256"] = expected[core]["jniSha256"]
        (self.root / expected[core]["path"]).write_bytes(b"core")
        with self.assertRaisesRegex(ValueError, "nxrt-core"):
            verify_pairs(expected, symbol_pairs(self.packages, "1", self.root))

    def test_missing_symbols_or_build_id(self):
        for details in (
            "Build ID: deadbeef",
            ".symtab SYMTAB",
            "Build ID: ab\nBuild ID: cd\n.symtab SYMTAB",
        ):
            with (
                self.subTest(details=details),
                self.assertRaisesRegex(ValueError, "symbol table"),
            ):
                self.stage(details)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            verify_pairs({}, symbol_pairs(self.packages, "1", self.root))


if __name__ == "__main__":
    unittest.main()
