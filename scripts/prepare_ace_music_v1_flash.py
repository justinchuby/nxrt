"""Author instrumental prompt templates for the ACE-Music package.

Supply a fixed plan to skip the separate planning pass. Keep the LM chat and
the two DiT conditions separate. See ACE-Music-V1-Flash acemusic/lm/{contract,
conditions,stages}.py at 7b525551 for the prompt wire format.
"""

import json
import math


def conditions(caption, bpm, key, seconds):
    """Return the no-ABC music prefix and the two instrumental text conditions."""
    caption = caption.strip()
    key = key.strip()
    for field, text in (("caption", caption), ("key", key)):
        if (
            not text
            or len(text.splitlines()) != 1
            or "<|" in text
            or "<think>" in text
            or "</think>" in text
        ):
            raise ValueError(
                f"{field} must be one nonempty line without control tokens"
            )
    if bpm <= 0 or not 0 < seconds <= 600:
        raise ValueError("bpm must be positive and seconds must be in (0, 600]")
    task = "Generate audio semantic tokens based on the given conditions:"
    duration = math.ceil(seconds)
    user = f"# Caption\n{caption}\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false"

    # A JSON string is also a valid quoted YAML scalar. Quote punctuation
    # that could otherwise turn a caption into a mapping or comment.
    def scalar(text):
        if text[0] in "-?:,[]{}#&*!|>'\"%@`" or ": " in text or " #" in text:
            return json.dumps(text, ensure_ascii=False)
        return text

    plan = (
        f"<think>\nbpm: {bpm}\ncaption: {scalar(caption)}\nduration: {duration}\n"
        f"keyscale: {scalar(key)}\nlanguage: zxx\ntimesignature: 4\n</think>\n\n"
    )
    lm = (
        f"<|im_start|>system\n# Instruction\n{task}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{plan}"
    )
    prompt = (
        f"# Instruction\n{task}\n\n# Caption\n{caption}\n\n# Metas\n"
        f"- bpm: {bpm}\n- timesignature: 4\n- keyscale: {key}\n"
        f"- duration: {duration} seconds\n<|endoftext|>\n"
    )
    lyric = "# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n"
    return lm, prompt, lyric
