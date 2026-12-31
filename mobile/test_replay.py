"""Exercise the allowlist shared by both standalone consumer checks."""

import hashlib
import json
import math
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from replay import CASES, FIXTURES, arguments, recipe_for, stage_case, window_seconds


summarize = runpy.run_path(str(Path(__file__).with_name("check-sustained.py")))["summarize"]


class SustainedTests(unittest.TestCase):
    def setUp(self):
        sample = {"thermal": "unavailable", "lowPower": False}
        self.window = {"after": sample, "meanNs": 12.5, "stdDevNs": 0.5, "checked": 4, "elapsedNs": 1_000_000_000}
        self.record = {
            "schema": "nxrt.sustained.v1", "recipe": "external-zero-v1", "environment": "unknown", "os": "test",
            "before": sample, "windows": [self.window] * 10, "config": "cpu-67108864-1", "route": "cpu:0", "runtime": "1",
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
        self.assertIn("40 checked calls", summarize(self.record, 1, "cpu-67108864-1"))
        with self.assertRaises(ValueError):
            summarize(self.record, 2, "cpu-67108864-1")
        with self.assertRaises(ValueError):
            summarize(self.record, 1, "auto")

    def test_reject_sustained_results_for_a_different_model(self):
        config = "cpu-67108864-1-mobilenet"
        record = self.record | {"config": config}
        with self.assertRaises(ValueError):
            summarize(record, 1, config)
        self.assertIn("40 checked calls", summarize(record | {"recipe": "mobilenet-zero-v1"}, 1, config))

    def test_reject_short_or_invalid_results(self):
        for patch in ({"checked": False}, {"checked": 0}, {"stdDevNs": -1}, {"meanNs": float("nan")},
                      {"elapsedNs": 999999999}, {"after": {"thermal": "critical", "lowPower": False}}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.record | {"windows": [self.window | patch] * 10}, 1, "cpu-67108864-1")
        for count in (0, 9, 11):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize(self.record | {"windows": [self.window] * count}, 1, "cpu-67108864-1")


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

    def test_catalog_and_expected_values_match(self):
        expected = json.loads((FIXTURES / "replay_outputs.json").read_text())
        self.assertEqual(set(CASES), set(expected))
        for name, case in CASES.items():
            self.report["replay"]["recipe"] = name
            self.assertEqual(recipe_for(arguments(self.report)), name)
            self.assertEqual(len(expected[name]), math.prod(case["outputShape"]))
            self.assertTrue(all(math.isfinite(v) for v in expected[name]))
            if name == "external-zero-v1":
                with tempfile.TemporaryDirectory() as folder:
                    stage_case(name, Path(folder))
                    staged = json.loads((Path(folder) / "replay-case.json").read_text())
                    self.assertEqual(staged["expected"], [2])
                continue
            catalog = FIXTURES.parent / "catalog"
            stage = name.split("-")[0]
            pin = json.loads((catalog / f"{stage}.json").read_text())
            for field in ["bytes", "sha256"]:
                self.assertEqual(case[field], pin[field], (name, field))

            # Replay targets the physical graph. The workflow maps those
            # ports to logical contracts, while the pin identifies the file.
            document = catalog / "workflows" / stage / "inference_metadata.json"
            workflow = json.loads(document.read_text())["pipeline"]["workflow"]
            invoke, = (step for step in workflow["steps"]
                       if step["kind"] == "invoke" and step["component"] == stage)
            self.assertEqual(list(invoke["inputs"]), [case["input"]], name)
            self.assertEqual(list(invoke["outputs"]), [case["output"]], name)
            source = invoke["inputs"][case["input"]]
            result = invoke["outputs"][case["output"]]
            emit, = (step for step in workflow["steps"]
                     if step["kind"] == "emit" and step["value"] == result)
            self.assertEqual(workflow["inputs"][source]["contract"]["shape"], case["shape"], name)
            self.assertEqual(workflow["outputs"][emit["output"]]["contract"]["shape"], case["outputShape"], name)

    def test_mobilenet_identity_and_staging(self):
        self.report["replay"]["recipe"] = "mobilenet-zero-v1"
        config = arguments(self.report)
        self.assertEqual(config, "auto-268435456-2-mobilenet")
        with self.assertRaises(ValueError):
            recipe_for(config + "-extra")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "local.onnx"
            source.write_bytes(b"wrong")
            with patch.dict(os.environ, NXRT_REPLAY_MOBILENET=str(source)):
                with self.assertRaises(ValueError):
                    stage_case(recipe_for(config), root)
                self.assertFalse((root / "replay.onnx").exists())
                self.assertFalse((root / "replay-case.json").exists())
                with patch.dict(CASES[recipe_for(config)], bytes=5, sha256=hashlib.sha256(b"wrong").hexdigest()):
                    stage_case(recipe_for(config), root)
                self.assertEqual((root / "replay.onnx").read_bytes(), source.read_bytes())
                case = json.loads((root / "replay-case.json").read_text())
                self.assertEqual(len(case["expected"]), 1000)

    def test_only_copy_verified_mnist_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            for size in (0, 26142, 26143, 26144):
                with self.subTest(size=size):
                    source.write_bytes(bytes(size))
                    with self.assertRaises(ValueError):
                        with patch.dict(os.environ, NXRT_REPLAY_MNIST=str(source)):
                            stage_case("mnist-zero-v1", root)
                    self.assertFalse((root / "replay.onnx").exists())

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
