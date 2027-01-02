"""Reject partial, duplicate and mislabeled Drift replay evidence."""

import unittest

from check_drift_replay import ARMS, CONTROLS, SHAPES, suite, validate


def fixture():
    lines = []
    for test in suite():
        lines.append(f"test {test} ... ok")
        for op, shapes in SHAPES.items():
            if not test.endswith("::metal_affine_" + op):
                continue
            for dt in ("Float16", "BFloat16"):
                for bits in (2, 4, 8):
                    for shape in shapes:
                        arms = (
                            ARMS if op == "embedding" else (*ARMS, "reload-small-slab")
                        )
                        for arm in arms:
                            lines.append(
                                f"drift-affine-ns {op} {dt} {bits} {shape} {arm} 5 100 120"
                            )
    for call, (variants, rules) in CONTROLS.items():
        for _ in range(variants):
            for rule in sorted(rules):
                for arm in ("enabled", "disabled"):
                    lines.append(f"drift-replay-ns {call} {rule} {arm} 5 50 90 100 120")
            lines.append(f"drift-replay-ns {call} reload reload 5 50 90 100 120")
    lines.append(f"test result: ok. {len(suite())} passed; 0 failed; 0 ignored;")
    return "\n".join(lines)


class Replay(unittest.TestCase):
    def test_complete(self):
        rows, affine = validate(fixture())
        self.assertEqual(
            (len(rows), sum(map(len, rows.values())), len(affine)), (19, 168, 210)
        )

    def test_incomplete_or_relabelled(self):
        log = fixture()
        for old, new in (
            (suite()[0], suite()[1]),
            ("requested-off", "enabled"),
            ("reload-small-slab", "disabled"),
            ("DriftResizeConv enabled", "DriftGroupSwish enabled"),
            ("enabled 5", "enabled 6"),
            ("100 120", "121 120"),
            ("drift-affine-ns", "missing"),
            ("drift-replay-ns", "missing"),
            ("0 failed", "1 failed"),
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(log.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
