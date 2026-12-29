"""Check the paired timing contract without using wall-clock thresholds."""

import runpy
import unittest
from pathlib import Path

diagnostics = runpy.run_path(str(Path(__file__).with_name("check-startup.py")))["diagnostics"]


class DiagnosticsTests(unittest.TestCase):
    def test_pair_before_aggregating(self):
        # Differences are +1, +2 and -9 ns/call. Subtracting medians would give -1.
        result = diagnostics({
            "batchSize": 32,
            "offNs": [32, 96, 352] * 4,
            "onNs": [64, 160, 64] * 4,
        })
        self.assertEqual(result, {"off": 3, "on": 2, "pairedDelta": 1, "deltaMAD": 1})

    def test_negative_difference_is_valid(self):
        result = diagnostics({"batchSize": 32, "offNs": [64] * 12, "onNs": [32] * 12})
        self.assertEqual(result["pairedDelta"], -1)
        self.assertEqual(result["deltaMAD"], 0)

    def test_reject_incomplete_or_invalid_batches(self):
        valid = {"batchSize": 32, "offNs": [64] * 12, "onNs": [32] * 12}
        for patch in (
            {"batchSize": 32.0}, {"batchSize": 16}, {"offNs": [64] * 11},
            {"onNs": [32] * 13}, {"offNs": [True] * 12}, {"onNs": [0] * 12},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                diagnostics(valid | patch)


if __name__ == "__main__":
    unittest.main()
