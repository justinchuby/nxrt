"""Prepare an instrumental job for ace_music_v1_flash_render from a local HF snapshot.

Supply a fixed plan to skip the separate planning pass. Keep the LM chat and
the two DiT conditions separate. See ACE-Music-V1-Flash acemusic/lm/{contract,
conditions,stages}.py at 7b525551 for the prompt wire format.
"""

import argparse
import json
import math
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path, help="New renderer job JSON")
    parser.add_argument("--caption", required=True)
    parser.add_argument("--bpm", type=int, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16, help="AB3 model evaluations")
    args = parser.parse_args()
    if args.steps < 2 or not 0 <= args.seed < 2**64:
        parser.error("AB3 requires at least two evaluations and seed must fit uint64")
    try:
        texts = conditions(args.caption, args.bpm, args.key, args.seconds)
    except ValueError as error:
        parser.error(str(error))

    import numpy as np
    from tokenizers import Tokenizer

    lm = Tokenizer.from_file(str(args.snapshot / "lm/tokenizer.json"))
    dit = Tokenizer.from_file(str(args.snapshot / "dit/tokenizer/tokenizer.json"))
    first = lm.token_to_id("<|00000|>")
    last = lm.token_to_id("<|32767|>")
    eos = [lm.token_to_id(t) for t in ("<|endoftext|>", "<|im_end|>")]
    if first is None or last != first + 32767 or None in eos:
        parser.error(
            "expected the ACE-Music Flash tokenizer with 32768 music codes and EOS markers"
        )
    ids = [
        t.encode(s, add_special_tokens=False).ids for t, s in zip((lm, dit, dit), texts)
    ]
    if len(ids[1]) > 512:
        parser.error("DiT prompt exceeds 512 tokens, shorten the caption")
    frames = math.ceil(args.seconds * 25)
    noise = args.output.with_suffix(".noise.bin").resolve()
    job = {
        "lm_prompt_ids": ids[0],
        "dit_prompt_ids": ids[1],
        "dit_lyric_ids": ids[2],
        "first_music_id": first,
        "last_music_id": last,
        "eos_ids": eos,
        "num_frames": frames,
        "min_frames": frames,
        "seed": args.seed,
        "dit_sampler": "ab3",
        "dit_steps": args.steps,
        "noise_bin": str(noise),
    }
    if noise == args.output.resolve() or noise.exists() or args.output.exists():
        parser.error("job and noise files need distinct, unused paths")
    with noise.open("xb") as stream:
        np.random.default_rng(args.seed).standard_normal((frames, 128)).astype(
            "<f4"
        ).tofile(stream)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(job, stream)


if __name__ == "__main__":
    main()
