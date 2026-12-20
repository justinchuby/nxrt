"""Exercise both ACE-Music projection layouts without model weights."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from ace_music_generation import CODE_COUNT, _write_policy
from onnx.reference import ReferenceEvaluator


class CodePolicyTest(unittest.TestCase):
    def test_full_and_restricted_projections(self):
        first = 7
        for width in (CODE_COUNT, CODE_COUNT + first):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as directory:
                _write_policy(Path(directory), first, width)
                policy = ReferenceEvaluator(str(Path(directory) / "token_policy.onnx"))
                logits = np.full((1, 1, width), -100, np.float32)
                # Nonmusic tokens must be excluded even when they dominate.
                logits[..., : width - CODE_COUNT] = 100
                scores = logits[0, 0, -CODE_COUNT:]
                scores[1:3] = [13, 10]

                def run(index, draw, policy=policy, logits=logits):
                    return policy.run(
                        None,
                        {
                            "logits": logits,
                            "codes": np.array([1, 1, 0], np.int64),
                            "index": np.array([index], np.int64),
                            "draws": np.full(3, draw, np.float32),
                        },
                    )

                # The best token alone crosses the nucleus cutoff.
                token, _, active, done, _ = run(0, 0.999)
                self.assertEqual(token.item(), first + 1)
                self.assertTrue(active.item())
                self.assertFalse(done.item())
                # One penalty keeps token 1 first, two switch the ranking.
                self.assertEqual(run(1, 0)[0].item(), first + 1)
                token, codes, active, done, accepted = run(2, 0)
                self.assertEqual(token.item(), first + 2)
                np.testing.assert_array_equal(codes, [1, 1, 2])
                self.assertFalse(active.item())
                self.assertTrue(done.item())
                self.assertEqual(accepted.item(), 1)
                self.assertEqual(run(2, 0.99)[0].item(), first + 1)
