"""Qualify graph lifetime accounting without requiring a Metal device."""

import unittest

from check_drift_ablation import context_memory


class ContextMemory(unittest.TestCase):
    def test_distinct_live_arms_and_reload(self):
        events = [
            "live 1 128 16", "{}", "live 2 24 0", "live 3 4 4", "{}",
            "drop 2", "drop 3", "drop 1", "live 4 128 16", "{}", "drop 4",
        ]

        def parse(lines, verify=True):
            log = "\n".join(s if s == "{}" else f"drift-metal-context {s}" for s in lines)
            return context_memory(log, verify)[1]

        totals = parse(events)
        self.assertEqual(totals["default"], totals["reload"])
        self.assertEqual(
            totals["disabled"],
            {"contexts": 2, "intermediate_bytes": 28, "constant_bytes": 4},
        )
        self.assertNotIn("reload", parse(events[:8], False))
        for invalid in (
            events[:-1],  # no final retirement
            events[:2] + events[4:],  # missing control
            events[:2] + ["live 1 64 16"] + events[2:],  # active changed
            events[:7] + [events[8], "drop 1", "{}", "drop 4"],  # overlap
            events[:7] + ["{}", "drop 1"],  # old active survived into replay
            events[:8] + ["live 4 0 16", "{}", "drop 4"],  # different scratch
            events[:8] + ["live 1 128 16", "{}", "drop 1"],  # retired ID
        ):
            with self.subTest(events=invalid), self.assertRaises(ValueError):
                parse(invalid)


if __name__ == "__main__":
    unittest.main()
