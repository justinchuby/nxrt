"""Exercise the allowlist shared by both standalone consumer checks."""

import json
import tempfile
import unittest
from pathlib import Path

from replay import FIXTURES, arguments, stage_mnist


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((FIXTURES / "replay.json").read_text())

    def test_only_execution_options_cross_the_boundary(self):
        self.report["unknown"] = "/private/model"
        self.assertEqual(arguments(self.report), "auto-268435456-2")
        self.report["requestedPlacement"] = "CPU only"
        self.report["before"]["callLimit"] = 1
        self.assertEqual(arguments(self.report), "cpu-268435456-1")

    def test_mnist_is_a_fixed_recipe(self):
        self.report["replay"]["recipe"] = "mnist-zero-v1"
        self.assertEqual(arguments(self.report), "auto-268435456-2-mnist")
        self.report["replay"]["path"] = "/private/file"
        with self.assertRaises(ValueError):
            arguments(self.report)

    def test_only_copy_verified_mnist_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            for size in (0, 26142, 26143, 26144):
                with self.subTest(size=size):
                    source.write_bytes(bytes(size))
                    with self.assertRaises(ValueError):
                        stage_mnist(source, root)
                    self.assertFalse((root / "mnist-12.onnx").exists())

    def test_reject_unsupported_options(self):
        for patch in (
            {"schema": "unknown"},
            {"requestedPlacement": "Require QNN"},
            {"before": {"callLimit": True}},
            {"replay": None},
            {"replay": dict(self.report["replay"], maxLoadBytes=-1)},
            {"replay": dict(self.report["replay"], recipe="unknown")},
            {"replay": dict(self.report["replay"], url="https://example.com")},
        ):
            with self.subTest(patch=patch), self.assertRaises((KeyError, ValueError, TypeError)):
                arguments(self.report | patch)


if __name__ == "__main__":
    unittest.main()
