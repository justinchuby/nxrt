"""Exercise the allowlist shared by both standalone consumer checks."""

import json
import unittest

from replay import FIXTURES, arguments


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((FIXTURES / "replay.json").read_text())

    def test_only_execution_options_cross_the_boundary(self):
        self.report["unknown"] = "/private/model"
        self.assertEqual(arguments(self.report), "auto-268435456-2")
        self.report["requestedPlacement"] = "CPU only"
        self.report["before"]["callLimit"] = 1
        self.assertEqual(arguments(self.report), "cpu-268435456-1")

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
