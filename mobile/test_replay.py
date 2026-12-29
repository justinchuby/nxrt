"""Exercise the allowlist shared by both standalone consumer checks."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

from replay import FIXTURES, arguments, stage_mnist, window_seconds


summarize = runpy.run_path(str(Path(__file__).with_name("check-sustained.py")))["summarize"]


class SustainedTests(unittest.TestCase):
    def setUp(self):
        sample = {"thermal": "unavailable", "lowPower": False}
        self.window = {"after": sample, "meanNs": 12.5, "stdDevNs": 0.5, "checked": 4, "elapsedNs": 1_000_000_000}
        self.record = {
            "schema": "nxrt.sustained.v1", "recipe": "external-zero-v1", "environment": "unknown", "os": "test",
            "before": sample, "windows": [self.window] * 10, "config": "cpu", "route": "cpu:0", "runtime": "1",
            "windowSeconds": 1,
        }

    def test_local_opt_in(self):
        for value in (0, 1, 30):
            self.assertEqual(window_seconds(str(value)), value)
        for value in ("", "01", "-1", "31", "1.0", " 3", "1;echo", "2\n"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                window_seconds(value)
        report = json.loads((FIXTURES / "replay.json").read_text())
        self.assertEqual(arguments(report | {"window": 30}), arguments(report))

    def test_honest_unavailable_and_complete(self):
        self.assertIn("40 checked calls", summarize(self.record, 1, "cpu"))
        with self.assertRaises(ValueError):
            summarize(self.record, 2, "cpu")
        with self.assertRaises(ValueError):
            summarize(self.record, 1, "auto")

    def test_reject_short_or_invalid_results(self):
        for patch in ({"checked": False}, {"checked": 0}, {"stdDevNs": -1}, {"meanNs": float("nan")},
                      {"elapsedNs": 999999999}, {"after": {"thermal": "critical", "lowPower": False}}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.record | {"windows": [self.window | patch] * 10}, 1, "cpu")
        for count in (0, 9, 11):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize(self.record | {"windows": [self.window] * count}, 1, "cpu")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((FIXTURES / "replay.json").read_text())

    def test_only_execution_options_cross_the_boundary(self):
        self.report["unknown"] = "/private/model"
        self.assertEqual(arguments(self.report), "auto-268435456-2")
        self.report["requestedPlacement"] = "CPU only"
        for session in (self.report, self.report["cpuReference"]):
            for edge in ("before", "after"):
                session[edge]["callLimit"] = 1
        self.assertEqual(arguments(self.report), "cpu-268435456-1")

    def test_reject_changing_grants_across_either_session(self):
        self.report["conditionCheck"] = "matched"
        for session in (self.report, self.report["cpuReference"]):
            for edge in ("before", "after"):
                for value in (1, 2.0, True, 0, None):
                    with self.subTest(edge=edge, value=value), self.assertRaises(ValueError):
                        session[edge]["callLimit"] = value
                        arguments(self.report)
                session[edge]["callLimit"] = 2
        self.report["conditionCheck"] = "grantChanged"
        with self.assertRaises(ValueError):
            arguments(self.report)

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
            {"schema": "nxrt.mobile.run.v6"},
            {"cpuReference": {}},
            {"cpuReference": None},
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
