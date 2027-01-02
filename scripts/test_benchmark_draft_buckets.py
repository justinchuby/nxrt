# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf==0.19.0", "numpy==2.6.0"]
# ///
"""Check the optional one-bit candidate recall oracle."""

import unittest

try:
    import numpy as np
    from benchmark_draft_buckets import bf16, rescore, scores
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        "Run with uv run scripts/test_benchmark_draft_buckets.py"
    ) from exc


class BucketTests(unittest.TestCase):
    def test_layout_tails_and_ties(self):
        coarse = np.array([[4, 3, 2, 1, 5], [1, 1, 1, 1, 1]], dtype="f4")
        full = np.array([[10, 9, 0, 0, 1], [1, 1, 1, 1, 1]], dtype="f4")
        np.testing.assert_array_equal(rescore(coarse, full, 2, strided=True), [1, 0])
        np.testing.assert_array_equal(rescore(coarse, full, 2, strided=False), [0, 0])
        for layout in (True, False):
            np.testing.assert_array_equal(
                rescore(coarse, full, 5, strided=layout), [0, 0]
            )
            np.testing.assert_array_equal(
                rescore(coarse, full, 1, strided=layout), [4, 0]
            )
            for count in (0, 6):
                with self.assertRaisesRegex(ValueError, "buckets"):
                    rescore(coarse, full, count, strided=layout)

    def test_constant_and_two_level_groups(self):
        values = np.full((2049, 256), -2, dtype="f4")
        values[-1, :64] = 3
        values[-1, 128:] = 1
        words = (values.view("u4") >> 16).astype("u2")
        inputs = np.array([[0] * 256, [1] * 128 + [-1] * 128], dtype="f4")
        coarse, full = scores(words, inputs)
        np.testing.assert_array_equal(full, inputs @ values.T)
        np.testing.assert_array_equal(coarse, full)

    def test_bf16_ties(self):
        values = np.array([0x3F808000, 0x3F818000], dtype="u4").view("f4")
        np.testing.assert_array_equal(bf16(values), [1.0, 1.015625])

    def test_reject_bad_activation_or_shape(self):
        with self.assertRaisesRegex(ValueError, "128"):
            scores(np.zeros((1, 127), dtype="u2"), np.zeros((1, 127), dtype="f4"))
        with self.assertRaisesRegex(ValueError, "finite"):
            scores(
                np.zeros((1, 128), dtype="u2"), np.full((1, 128), np.nan, dtype="f4")
            )


if __name__ == "__main__":
    unittest.main()
