"""Author fixed-plan song prompt templates for the ACE-Music package.

Supply a fixed plan to skip the separate planning pass. Keep the LM chat and
the two DiT conditions separate. See ACE-Music-V1-Flash acemusic/lm/{contract,
conditions,stages}.py at 7b525551 for the prompt wire format.
"""

import json
import math
import re


RESERVED = ("<|", "<think>", "</think>", "<abc>", "</abc>")


TASK = "Generate audio semantic tokens based on the given conditions:"


def lm_chat(caption, lyrics, *, use_abc):
    user = f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n"
    if len(user) > 4096:
        raise ValueError("Shorten the caption and lyrics to fit 4096 characters with headings")
    return (
        f"<|im_start|>system\n# Instruction\n{TASK}<|im_end|>\n"
        f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}"
        "<|im_end|>\n<|im_start|>assistant\n"
    )


def conditions(caption, bpm, key, seconds, *, lyrics=None, language=None, score=None):
    """Build the chat prefix and separate DiT text and lyric conditions."""
    if (language is None) != (lyrics is None):
        raise ValueError("supply both lyrics and their language, or omit both for an instrumental")
    if language is not None and not re.fullmatch("[a-z]{2,3}", language):
        raise ValueError("lyrics language must be a two- or three-letter lowercase language code")
    for name, value in (("lyrics", lyrics), ("ABC score", score)):
        if value is not None and (not value.strip() or any(m in value for m in RESERVED)):
            raise ValueError(f"{name} must be nonempty and contain no control tags")
    lyrics = lyrics if lyrics is not None else "[Instrumental]"
    language = language or "zxx"
    caption = caption.strip()
    key = key.strip()
    for field, text in (("caption", caption), ("key", key)):
        if (
            not text
            or len(text.splitlines()) != 1
            or any(marker in text for marker in RESERVED)
        ):
            raise ValueError(
                f"{field} must be one nonempty line without control tokens"
            )
    if bpm <= 0 or not 0 < seconds <= 600:
        raise ValueError("bpm must be positive and seconds must be in (0, 600]")
    duration = math.ceil(seconds)
    lm_lyrics = "[Instrumental]" if language == "zxx" else lyrics
    # A JSON string is also a valid quoted YAML scalar. Quote punctuation
    # that could otherwise turn a caption into a mapping or comment.
    def scalar(text):
        if text[0] in "-?:,[]{}#&*!|>'\"%@`" or ": " in text or " #" in text:
            return json.dumps(text, ensure_ascii=False)
        return text

    plan_language = f"'{language}'" if language in {"on", "no", "yes", "off"} else language
    plan = (
        f"<think>\nbpm: {bpm}\ncaption: {scalar(caption)}\nduration: {duration}\n"
        f"keyscale: {scalar(key)}\nlanguage: {plan_language}\ntimesignature: 4\n</think>\n\n"
    )
    if score is not None:
        plan = plan.rstrip() + f"\n<abc>\n{score.strip()}\n</abc>\n\n"
    lm = lm_chat(caption, lm_lyrics, use_abc=score is not None) + plan
    return lm, *dit_conditions(caption, bpm, key, duration, lyrics, language, 4)


def dit_conditions(caption, bpm, key, seconds, lyrics, language, timesignature):
    duration = math.ceil(seconds)
    prompt = (
        f"# Instruction\n{TASK}\n\n# Caption\n{caption}\n\n# Metas\n"
        f"- bpm: {bpm}\n- timesignature: {timesignature}\n- keyscale: {key}\n"
        f"- duration: {duration} seconds\n<|endoftext|>\n"
    )
    lyric = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"
    return prompt, lyric
