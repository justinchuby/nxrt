"""Exercise the paired comparison gate without accelerator dependencies."""

import unittest

from ablation_outputs import paired_timings, repeated_timings


class PairedTimings(unittest.TestCase):
    def test_identical_within_build_errors_do_not_prove_cross_build_parity(self):
        first, second = "0" * 64, "1" * 64
        base = {
            "default_ms": 2,
            "disabled_ms": 3,
            "max_abs": 0,
            "default_output_sha256": [first, first],
            "disabled_output_sha256": [first, first],
        }
        for change in (
            {
                "default_output_sha256": [first, second],
                "disabled_output_sha256": [first, second],
            },
            {"disabled_output_sha256": [first, second]},
            {"default_output_sha256": [first]},
            {"default_output_sha256": None},
            {"disabled_output_sha256": [first, "invalid"]},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(RuntimeError, "trial 2"),
            ):
                paired_timings([base, base, dict(base, **change), base], "ABBA", 2)

    def test_ratios_preserve_process_pairing(self):
        def trial(a, b):
            return {
                "default_ms": a,
                "disabled_ms": b,
                "default_output_sha256": ["0" * 64],
                "disabled_output_sha256": ["1" * 64],
            }

        rows = [trial(2, 1), trial(8, 4), trial(3, 6)]
        result = repeated_timings(rows, 100, 1)
        self.assertEqual(result["active_over_disabled"], [2, 2, 0.5])
        self.assertEqual(result["median_ratio"], 2)
        for change in (
            {"disabled_ms": 0},
            {"default_ms": float("nan")},
            {"disabled_output_sha256": ["2" * 64]},
        ):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                repeated_timings([*rows, rows[0] | change], 100, 1)

    def test_compare_like_arms_with_distinct_outputs(self):
        base = {
            "default_ms": 2,
            "disabled_ms": 3,
            "default_output_sha256": ["0" * 64],
            "disabled_output_sha256": ["1" * 64],
        }
        cache = {"default": {"prebind_hits": 3}}
        candidate = dict(base, default_ms=1, disabled_ms=6, kernel_cache=cache)
        result = paired_timings([base, candidate, candidate, base], "ABBA")
        self.assertEqual(result["kernel_cache"], [None, cache, cache, None])
        self.assertEqual(result["default_ms"]["ratio"], 0.5)
        self.assertEqual(result["disabled_ms"]["ratio"], 2)


if __name__ == "__main__":
    unittest.main()
