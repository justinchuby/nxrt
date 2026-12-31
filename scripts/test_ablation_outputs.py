"""Exercise the paired comparison gate without accelerator dependencies."""

import unittest

from ablation_outputs import paired_timings


class PairedTimings(unittest.TestCase):
    def test_identical_within_build_errors_do_not_prove_cross_build_parity(self):
        first, second = "0" * 64, "1" * 64
        base = dict(default_ms=2, disabled_ms=3, max_abs=0,
                    default_output_sha256=[first, first], disabled_output_sha256=[first, first])
        for change in (
            dict(default_output_sha256=[first, second], disabled_output_sha256=[first, second]),
            dict(disabled_output_sha256=[first, second]),
            dict(default_output_sha256=[first]),
            dict(default_output_sha256=None),
            dict(disabled_output_sha256=[first, "invalid"]),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "trial 2"):
                paired_timings([base, base, dict(base, **change), base], "ABBA", 2)

    def test_compare_like_arms_with_distinct_outputs(self):
        base = dict(default_ms=2, disabled_ms=3,
                    default_output_sha256=["0" * 64], disabled_output_sha256=["1" * 64])
        cache = {"default": {"prebind_hits": 3}}
        candidate = dict(base, default_ms=1, disabled_ms=6, kernel_cache=cache)
        result = paired_timings([base, candidate, candidate, base], "ABBA")
        self.assertEqual(result["kernel_cache"], [None, cache, cache, None])
        self.assertEqual(result["default_ms"]["ratio"], 0.5)
        self.assertEqual(result["disabled_ms"]["ratio"], 2)


if __name__ == "__main__":
    unittest.main()
