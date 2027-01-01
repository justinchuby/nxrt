"""Exercise the native release boundary without placing symbols in a wheel."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import package_native


class Packaging(unittest.TestCase):
    def test_api_build_excludes_default_features_and_keeps_metrics(self):
        report = b'{"reason":"compiler-artifact","target":{"name":"nxrt-server"},"executable":"path"}'
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, report)) as run:
            self.assertEqual(package_native.build("api"), Path("path"))
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-p") + 1], "nxrt-server")
        self.assertIn("--no-default-features", command)
        self.assertEqual(command[command.index("--features") + 1], "metrics")

    def test_failed_rebuild_preserves_matching_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "libnxrt.so"
            output = root / "dist"
            symbols = root / "symbols"
            argv = ["package_native", str(source), "--out", str(output), "--symbols", str(symbols)]
            with patch.object(package_native.sys, "argv", argv):
                source.write_bytes(b"original")
                with patch.object(subprocess, "run"):
                    package_native.main()
                source.write_bytes(b"new")
                with patch.object(package_native, "stage", side_effect=OSError("strip failed")):
                    with self.assertRaisesRegex(OSError, "strip failed"):
                        package_native.main()
            self.assertEqual((output / source.name).read_bytes(), b"original")
            self.assertEqual([p.read_bytes() for p in symbols.rglob(source.name)], [b"original"])

    def test_strip_only_the_copy_and_do_not_publish_failed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "libnxrt.so"
            original.write_bytes(b"code+symbols")
            target = original.parent / "dist" / original.name
            with self.assertRaisesRegex(ValueError, "retain symbols"):
                package_native.stage(original, original)

            def strip(args, *, check):
                self.assertTrue(check)
                self.assertEqual(args[1], "--strip-unneeded")
                Path(args[-1]).write_bytes(b"code")

            with patch.object(package_native.sys, "platform", "linux"):
                with patch.object(subprocess, "run", side_effect=strip):
                    package_native.stage(original, target)
                with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "strip")):
                    with self.assertRaises(subprocess.CalledProcessError):
                        package_native.stage(original, target)
            self.assertEqual(original.read_bytes(), b"code+symbols")
            self.assertEqual(target.read_bytes(), b"code")


if __name__ == "__main__":
    unittest.main()
