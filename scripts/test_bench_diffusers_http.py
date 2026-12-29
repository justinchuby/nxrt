"""Exercise the replay protocol without a checkpoint, accelerator or Python ML stack."""

import unittest
from unittest.mock import patch

import bench_diffusers_http as bench


class DiffusionReplay(unittest.TestCase):
    def setUp(self):
        self.cases = [((512, 512), b"A", "a"), ((768, 512), b"B", "b")]

    @patch.object(bench, "pixels", side_effect=lambda png, size: png[:1])
    @patch.object(bench, "request")
    def test_first_use_and_revisit(self, request, pixels):
        request.side_effect = zip(
            [90, 2, 80, 4, 6, 8], [b"A1", b"A2", b"B", b"B", b"A", b"B"]
        )
        report = bench.replay(8080, self.cases, 2)
        self.assertEqual(
            [c.args[1] for c in request.call_args_list], [bytes([n]) for n in b"AABBAB"]
        )
        self.assertEqual(
            [r["first"] for r in report["samples"]],
            [True, False, True, False, False, False],
        )
        self.assertEqual(report["sizes"]["512x512"]["warm_median_s"], 4)
        self.assertEqual(report["sizes"]["768x512"]["warm_median_s"], 6)
        self.assertEqual(pixels.call_count, 6)

    @patch.object(bench, "pixels", side_effect=list("AABBCB"))
    @patch.object(bench, "request", return_value=(1, b"png"))
    def test_revisit_detects_changed_pixels(self, request, pixels):
        with self.assertRaisesRegex(ValueError, "request 5"):
            bench.replay(8080, self.cases, 2)

    def test_duplicate_shapes_and_missing_revisit(self):
        for cases, rounds in [(self.cases * 2, 2), (self.cases, 1)]:
            with self.assertRaises(ValueError):
                bench.replay(8080, cases, rounds)

    @patch.object(bench.http.client, "HTTPConnection")
    def test_failed_responses_are_never_samples(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 400
        response.read.return_value = b"invalid shape"
        with self.assertRaisesRegex(RuntimeError, "400.*invalid shape"):
            bench.request(8080, b"{}")
        connection.return_value.close.assert_called_once()
        response.status = 200
        response.read.return_value = b'{"images":[]}'
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bench.request(8080, b"{}")


if __name__ == "__main__":
    unittest.main()
