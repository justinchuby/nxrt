import unittest

from measure_draft_lookup import measure


class LookupTests(unittest.TestCase):
    def test_overlapping_matches_count_positions_once(self):
        result = measure(
            list(range(10)) + [0, 1], list(range(2, 10)), [1, 2, 5], minimum=3
        )
        self.assertEqual(
            result,
            {"oracle_saved": 1, "rounds": 2, "eligible": 2, "full": 2, "unique": 6},
        )

    def test_latest_tie_and_first_mismatch(self):
        result = measure(
            [1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 2], [3, 4, 5, 7], [1, 3], minimum=3
        )
        self.assertEqual(
            result,
            {"oracle_saved": 0, "rounds": 1, "eligible": 1, "full": 0, "unique": 1},
        )

    def test_no_future_reads_or_short_copies(self):
        for prompt in ([1, 2], [3, 3, 3, 3]):
            self.assertEqual(
                measure(prompt, [3, 4, 5, 6], [1, 3], minimum=3)["eligible"], 0
            )
        self.assertEqual(
            measure([1, 2, 3, 4, 5, 1, 2], [3, 4, 5], [1, 2], minimum=3)["eligible"], 0
        )

    def test_disjoint_replacements(self):
        result = measure(
            list(range(14)) + [0, 1],
            list(range(2, 11)),
            [1, 2, 2, 2, 2],
            minimum=3,
            width=3,
        )
        self.assertEqual(result["oracle_saved"], 2)

    def test_invalid_partition(self):
        for chunks in ([], [0, 2], [1], [True, 1]):
            with self.assertRaises(ValueError):
                measure([], [1, 2], chunks)


if __name__ == "__main__":
    unittest.main()
