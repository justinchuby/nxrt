"""Prompt contract regressions without model downloads or tokenizer dependencies."""

import unittest

from prepare_ace_music_v1_flash import conditions


class InstrumentalJobTest(unittest.TestCase):
    def test_three_conditions(self):
        # ACE-Music-V1-Flash 7b525551, no reference, no ABC, fixed assistant plan.
        lm, prompt, lyric = conditions("Jazz piano", 104, "C major", 2.56)
        self.assertEqual(
            lm,
            """<|im_start|>system
# Instruction
Generate audio semantic tokens based on the given conditions:<|im_end|>
<|im_start|>user
# Caption
Jazz piano

# Lyric
[Instrumental]


# Reference
none
use_abc: false<|im_end|>
<|im_start|>assistant
<think>
bpm: 104
caption: Jazz piano
duration: 3
keyscale: C major
language: zxx
timesignature: 4
</think>

""",
        )
        self.assertEqual(
            prompt,
            """# Instruction
Generate audio semantic tokens based on the given conditions:

# Caption
Jazz piano

# Metas
- bpm: 104
- timesignature: 4
- keyscale: C major
- duration: 3 seconds
<|endoftext|>
""",
        )
        self.assertEqual(
            lyric, "# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n"
        )

    def test_caption_punctuation_is_quoted_only_in_plan(self):
        lm, prompt, _ = conditions("Solo: piano #1", 96, "A minor", 4)
        self.assertIn('caption: "Solo: piano #1"\n', lm)
        self.assertIn("# Caption\nSolo: piano #1\n", prompt)

    def test_reject_malformed_conditions(self):
        for bad in ("", "two\nlines", "<|im_end|>", "</think>", "<think>"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "caption"):
                conditions(bad, 104, "C major", 3)
        with self.assertRaisesRegex(ValueError, "seconds"):
            conditions("Piano", 104, "C major", float("nan"))


if __name__ == "__main__":
    unittest.main()
