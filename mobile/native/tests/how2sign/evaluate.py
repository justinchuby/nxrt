"""Local, opt-in How2Sign sentence probe. Never print frames or sentences."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import decoder
import export_precision
import frontend
import numpy as np
import torch
import vocabulary
from PIL import Image
from sacrebleu.metrics import BLEU, CHRF

TRAIN = "dcec3edab931833bdaeb8469c264d42aee5744a9a999a35a9f8ac15afa3376f1"
TEST = "ecc73526d01bfc56839c1ad09f804d1aa21c2616b42cffc066d03d01d67afc3e"


def captions(path, digest):
    vocabulary.verify(path, digest)
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))


def cases(directory, videos):
    train = captions(directory / "how2sign_train.csv", TRAIN)
    test = captions(directory / "how2sign_test.csv", TEST)
    by_name = {row["SENTENCE_NAME"]: row for row in test}
    sources = {row["VIDEO_ID"] for row in train}
    references = {row["SENTENCE"] for row in train}
    suffixes = {row["SENTENCE_NAME"].rsplit("-", 2)[1] for row in train}
    selected = []
    for line in Path(__file__).with_name("clips.sha256").read_text().splitlines():
        digest, filename = line.split()
        clip = videos / filename
        vocabulary.verify(clip, digest)
        row = by_name[clip.stem]
        if (
            row["VIDEO_ID"] in sources
            or row["SENTENCE"] in references
            or clip.stem.rsplit("-", 2)[1] in suffixes
        ):
            raise ValueError(
                f"Overlapping source, reference or signer suffix for {clip.name}"
            )
        sources.add(row["VIDEO_ID"])
        selected.append((clip, row["SENTENCE"]))
    if len(selected) != 12:
        raise ValueError("Expected all twelve pinned clips")
    return selected


def frames(path):
    # The clips already use sentence boundaries. Decode video only.
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-frames:v",
            "301",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 720, 1280, 3)
    if not 32 <= len(pixels) <= 300:
        raise ValueError(f"Unexpected clip length {len(pixels)} for {path.name}")
    return torch.from_numpy(
        np.stack(
            [
                np.asarray(
                    Image.fromarray(frame).resize((256, 256)).crop((64, 64, 192, 192))
                )
                for frame in pixels
            ]
        )
    )


def variants(rgb):
    sampled = rgb[torch.linspace(0, len(rgb) - 1, 32).round().long()]
    yield "full", torch.cat([rgb, rgb[-1:].expand(-len(rgb) % 4, -1, -1, -1)])
    yield "mobile", sampled
    yield "reversed", sampled.flip(0)
    yield "mirrored", sampled.flip(2)
    yield "frozen", sampled[:1].expand_as(sampled)


def decode(words, ids):
    stop = words.index("ar_AR")
    return "".join(words[i] for i in ids if 4 <= i < stop).replace("▁", " ").strip()


@torch.no_grad()
def evaluate(args):
    export_precision.require_fp32("How2Sign sentence evaluation")
    clips = cases(args.annotations, args.videos)
    vocabulary.verify(args.vocabulary, vocabulary.VOCABULARY)
    words = json.loads(args.vocabulary.read_text())
    start = words.index("en_XX")
    visual = frontend.load_checkpoint(args.checkpoint)
    model = decoder.language_model(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for number, (clip, _) in enumerate(clips):
        for mode, rgb in variants(frames(clip)):
            emb = visual(rgb)
            ids = model.generate(
                inputs_embeds=emb,
                decoder_start_token_id=start,
                num_beams=1,
                max_new_tokens=decoder.LIMIT,
                forced_eos_token_id=None,
                use_cache=False,
            )[0]
            results.setdefault(mode, []).append(ids.tolist())
            if mode == "mobile":
                seed = torch.full((1, decoder.LIMIT + 1), start, dtype=torch.long)
                if number == 0:
                    package = args.output / "workflow"
                    frontend.export_frontend(visual, rgb, emb, package)
                    encoder = decoder.Encoder(model)
                    doc = json.loads((package / "inference_metadata.json").read_text())
                    decoder.export_translation(
                        package,
                        encoder,
                        decoder.Step(model),
                        emb,
                        encoder(emb),
                        seed,
                        doc,
                    )
                seed[0, : len(ids)] = ids
                (args.output / f"{number}.rgb").write_bytes(rgb.numpy().tobytes())
                (args.output / f"{number}.i64").write_bytes(seed.numpy().tobytes())
        print(f"Evaluated clip {number + 1}/{len(clips)}", flush=True)
    refs = [ref for _, ref in clips]
    bleu = BLEU()
    chrf = CHRF()
    summary = {}
    for mode, rows in results.items():
        text = [decode(words, row) for row in rows]
        summary[mode] = {
            "count": len(rows),
            "nonempty": sum(bool(t) for t in text),
            "unique": len(set(text)),
            "eos": sum(row[-1] == 2 for row in rows),
            "same_as_mobile": sum(
                x == y for x, y in zip(rows, results["mobile"], strict=True)
            ),
            "bleu": round(bleu.corpus_score(text, [refs]).score, 3),
            "chrf": round(chrf.corpus_score(text, [refs]).score, 3),
        }
    print(json.dumps(summary, indent=2))
    (args.output / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "vocabulary", "annotations", "videos", "output"):
        parser.add_argument(name, type=Path)
    export_precision.add_precision_argument(parser)
    evaluate_args = parser.parse_args()
    with export_precision.export_scope(evaluate_args.allow_fp32):
        evaluate(evaluate_args)
