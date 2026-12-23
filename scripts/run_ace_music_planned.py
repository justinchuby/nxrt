"""Run the plan, ABC and planned song variants of one ACE-Music package."""

import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
import wave

import numpy as np
from tokenizers import Tokenizer
import yaml

from ace_music_sampling import CODE_COUNT, FPS, MAX_PLAN_SECONDS, draws_for, noise_for, verification_draws
from prepare_ace_music_v1_flash import RESERVED, dit_conditions, lm_chat


def chat_prompt(caption, lyrics):
    caption = caption.strip()
    words = "\n".join(line.strip() for line in lyrics.splitlines())
    if not caption or any(marker in caption or marker in words for marker in RESERVED):
        raise ValueError("Supply a nonempty caption and exclude control tags from caption and lyrics")
    if not re.sub(r"\[[^\]]*\]", "", words).strip():
        words = "[Instrumental]"
    return lm_chat(caption, words, use_abc=True)


def score_fields(score):
    """Convert ABC header units to quarter notes per minute and a metre numerator."""
    fields = {}
    for line in score.splitlines():
        tag, _, value = line.partition(":")
        value = value.strip()
        if tag == "K" and (m := re.fullmatch(r"([A-G][b#]?)(m|min|minor|maj|major)?", value)):
            mode = "minor" if m[2] in {"m", "min", "minor"} else "major"
            fields["keyscale"] = m[1].replace("b", "♭") + " " + mode
        elif tag == "M" and (m := re.fullmatch(r"(\d+)/\d+", value)):
            fields["timesignature"] = int(m[1])
        elif tag == "Q" and (m := re.fullmatch(r"(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)", value)):
            if not int(m[2]):
                raise ValueError(f"Invalid ABC tempo denominator in {line!r}")
            bpm = round(float(m[3]) * (4 * int(m[1]) / int(m[2])), 1)
            fields["bpm"] = int(bpm) if bpm.is_integer() else bpm
    return fields


def parse_plan(plan):
    if not plan.startswith("<think>") or not plan.endswith("</think>"):
        raise ValueError("Incomplete plan. Increase --lm-positions or try a different seed")
    meta = yaml.safe_load(plan[len("<think>"):-len("</think>")])
    if not isinstance(meta, dict) or type(meta.get("duration")) not in (float, int) or not math.isfinite(meta["duration"]):
        raise ValueError("Expected a finite numeric duration in the generated YAML plan")
    if meta.get("caption") is not None and not isinstance(meta["caption"], str):
        raise ValueError("Expected a text caption in the generated YAML plan")
    return meta


def song_inputs(chat, plan, score, caption, lyrics, language=None):
    meta = parse_plan(plan)
    if not score.endswith("</abc>") or not score.removesuffix("</abc>").strip():
        raise ValueError("Incomplete ABC score. Increase --lm-positions or try a different seed")
    duration = min(MAX_PLAN_SECONDS, max(30, meta["duration"]))
    for key, value in dict(score_fields(score), duration=duration).items():
        if str(meta.get(key)) == str(value):
            continue
        pattern = rf"^{key}:.*$"
        if re.search(pattern, plan, re.M):
            plan = re.sub(pattern, f"{key}: {value}", plan, count=1, flags=re.M)
        else:
            plan = plan.replace("</think>", f"{key}: {value}\n</think>")
        meta[key] = value
    if not re.sub(r"\[[^\]]*\]", "", lyrics).strip():
        language = "zxx"
    elif not language:
        language = str(meta.get("language", "")).split(",")[0].strip()
        if language in ("unknown", "und", "zxx", ""):
            raise ValueError("The plan did not identify the vocals. Supply --lyrics-language")
    if not re.fullmatch("[a-z]{2,3}", language):
        raise ValueError("Supply a lowercase language code with --lyrics-language")
    prompt, lyric = dit_conditions(
        meta.get("caption") or caption, meta.get("bpm") or "N/A", meta.get("keyscale") or "N/A",
        duration, lyrics=lyrics, language=language, timesignature=meta.get("timesignature") or "N/A",
    )
    return chat + plan + "\n<abc>\n" + score + "\n\n", prompt, lyric, math.floor(duration * FPS)


def music_prompt_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def verification_stats(directory, manifest, count, *, stopped=False):
    info = manifest.get("verification_counts")
    path = directory / "verification_counts.bin"
    if (not info or info.get("dtype") != "int64" or info.get("shape") != [2]
            or not path.is_file() or path.stat().st_size != 16):
        raise ValueError(f"Expected two int64 verification counters at {path}, got {info}")
    rounds, proposed = np.fromfile(path, dtype="<i8").tolist()
    # Prefill samples one code. Each nonfinal round adds one correction or bonus.
    # The final position can instead be an accepted terminal. In all three
    # cases exclude that position when counting committed music proposals.
    accepted = count + int(stopped) - 1 - rounds
    if not (0 <= accepted <= proposed and (rounds > 0 or (not stopped and count == 1 and rounds == proposed == 0))):
        raise ValueError(f"Inconsistent verification counts at {path}: {count} codes, {rounds} rounds, {proposed} proposals")
    return {
        "rounds": rounds, "proposed": proposed, "accepted": accepted,
        "acceptance": accepted / proposed if proposed else None,
        "codes_per_round": (count - 1) / rounds if rounds else None,
    }


def write_audio(directory, manifest, count, path):
    audio = "audio"
    if audio not in manifest:
        raise ValueError(f"Missing audio output in {directory}/outputs.json")
    info = manifest[audio]
    if info["dtype"] != "float32":
        raise ValueError(f"Expected float32 audio, got {info}")
    pcm = np.fromfile(directory / f"{audio}.bin", dtype="<f4").reshape(info["shape"]).squeeze()
    if pcm.shape == (2, count * 1920):
        pcm = pcm.T
    if pcm.shape != (count * 1920, 2) or not np.isfinite(pcm).all() or not np.any(pcm):
        raise ValueError(f"Expected finite non-silent stereo for {count} frames, got {pcm.shape}")
    peak = float(np.max(np.abs(pcm)))
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
    peak_samples = int(np.count_nonzero(np.abs(pcm) > 1.0))
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, 48000, 0, "NONE", ""))
        out.writeframes(np.rint(pcm * (32767 / max(1, peak))).astype("<i2").tobytes())
    return {"peak": peak, "rms": rms, "samples_over_full_scale": peak_samples}


def request_variates(programs, name, seed, count):
    if not 0 <= seed < 2**64 - 1:
        raise ValueError("Use a seed from 0 through 2**64 - 2 to reserve seed + 1 for music")
    program = "sample_" + name
    if program not in programs:
        raise ValueError(f"Missing {program}. Re-export --planning --only metadata for per-request seeds")
    stage_seed = seed + int(name == "planned")
    values = {"draws": draws_for(stage_seed, count)}
    if name == "planned":
        width = programs[program]["inputs"]["noise"]["contract"]["shape"][1]
        values["noise"] = noise_for(stage_seed, count, width)
        if "accept_draws" in programs[program]["inputs"]:
            values["accept_draws"], values["redraws"] = verification_draws(stage_seed, count)
    return program, values


def render_codes(root, manifest, count):
    """Pass one request row to the vector renderer without rewriting the file."""
    info = manifest.get("music_codes", {})
    path = root / "codes" / "music_codes.bin"
    if (info.get("dtype") != "int64" or info.get("shape") != [1, count]
            or count <= 0 or path.stat().st_size != count * 8):
        raise ValueError(f"Expected one row of {count} int64 music codes in {path}")
    codes = np.memmap(path, dtype="<i8", mode="r")
    if codes.min() < 0 or codes.max() >= CODE_COUNT:
        raise ValueError(f"Expected local music codes in [0, {CODE_COUNT}) in {path}")
    return dict(name="music_codes", dtype="i64", file=str(path.relative_to(root)), shape=[count])


def add_plugin_arguments(parser):
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--mapped-plugin", nargs=2, metavar=("PROVIDER", "LIBRARY"))
    placement.add_argument("--component-plugins", type=Path, metavar="ROUTES.json",
                           help="Use a trusted workflow plugin deployment file")


@contextmanager
def session(args):
    """Open the package once, with independent workflow state for each song."""
    package = args.package.resolve()
    if not (package / "lm_tokenizer.json").is_file():
        raise ValueError(f"Missing lm_tokenizer.json in {package}. Re-export with --planning --only lm metadata")
    lm = Tokenizer.from_file(str(package / "lm_tokenizer.json"))
    dit = Tokenizer.from_file(str(package / "tokenizer.json"))
    variant = "planned_dspark" if args.dspark else "planned"
    path = package / f"{variant}.yaml"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Export with --planning and include --drafter for DSpark")
    pipeline = json.loads(path.read_text())["pipeline"]
    programs = pipeline.get("additional_workflows", {})
    if not {"plan", "abc"}.issubset(programs):
        raise ValueError("Re-export --planning --only metadata to include resident plan and abc programs")

    if args.until_stop and "sample_until_stop" not in programs:
        raise ValueError("Re-export --planning --only lm metadata to include the music stop rows")
    if (args.split_stages or args.until_stop) and not {"sample_codes", "render_audio"}.issubset(programs):
        raise ValueError("Re-export --planning --only metadata for separate code and render stages")
    plugin = ["--mapped-plugin", *args.mapped_plugin] if args.mapped_plugin else []
    if args.component_plugins is not None:
        plugin = ["--component-plugins", args.component_plugins]
    command = [args.runner, "--variant", variant, *plugin, package, "-"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:
        yield partial(generate, worker, lm, dit, pipeline, split_stages=args.split_stages, until_stop=args.until_stop)
    if worker.returncode:
        raise subprocess.CalledProcessError(worker.returncode, command)


def generate(worker, lm, dit, pipeline, root, caption, lyrics, language, seed, *,
             started=None, split_stages=False, until_stop=False, frozen_score=None):
    if started is None:
        started = time.monotonic()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    chat = chat_prompt(caption, lyrics)
    programs = pipeline["additional_workflows"]
    timing = {"stages_ms": {}, "tokens": {}}

    split_stages = split_stages or until_stop
    if split_stages and seed is None:
        raise ValueError("Supply --seed with --split-stages or --until-stop for reproducible noise and sampling")

    def submit(name, program, ids, inputs, count):
        spec = root / f"{name}.json"
        spec.write_text(json.dumps(dict(
            program=program,
            prompt_tokens=ids, inputs=inputs, outputs_dir=name, max_new_tokens=count,
        )))
        worker.stdin.write(json.dumps(str(spec)) + "\n")
        worker.stdin.flush()
        if worker.stdout.readline() != "ok\n":
            raise ValueError(f"Workflow runner did not finish {name}. Check the diagnostics for {spec}")
        directory = root / name
        manifest = json.loads((directory / "outputs.json").read_text())
        timing["stages_ms"][name] = manifest["__timing_ms"]
        return directory, manifest

    def invoke(name, prefix, count, **texts):
        workflow = pipeline["workflow"] if name == "planned" else programs[name]
        capacity = workflow["inputs"]["package.sequence_capacity"]["default"]
        ids = lm.encode(prefix, add_special_tokens=False).ids
        if name == "planned":
            if frozen_score is not None and ids != frozen_score["prompt_tokens"]:
                raise ValueError("Music prompt differs from the saved score. Check the tokenizer, plan and ABC text")
            timing["music_prompt_sha256"] = music_prompt_digest(ids)
        remaining = capacity - len(ids)
        if name == "planned" and until_stop:
            timing["condition_frames"] = count
            count = max(1, min(MAX_PLAN_SECONDS * FPS, remaining))
            timing["music_budget"] = count
        if remaining <= 0 or (name == "planned" and count > remaining):
            raise ValueError(f"{name} needs {len(ids) + count} positions. Re-export with more --lm-positions")
        count = min(count, remaining)
        inputs = []
        program = None if name == "planned" else name
        if seed is not None:
            if name == "planned" and until_stop:
                values = {"draws": draws_for(seed + 1, count)}
                if "accept_draws" in programs["sample_until_stop"]["inputs"]:
                    values["accept_draws"], values["redraws"] = verification_draws(seed + 1, count)
            else:
                program, values = request_variates(programs, name, seed, count)
            timing["seed"] = seed
            for port, data in values.items():
                filename = f"{name}.{port}.f32"
                data.tofile(root / filename)
                inputs.append(dict(name=port, dtype="f32", file=filename, shape=data.shape))
        for port, text in texts.items():
            row = dit.encode(text, add_special_tokens=False).ids
            filename = port + ".i64"
            np.asarray(row, dtype="<i8").tofile(root / filename)
            inputs.append(dict(name=port, dtype="i64", file=filename, shape=[1, len(row)]))
        split = name == "planned" and split_stages
        if split:
            program = "sample_until_stop" if until_stop else "sample_codes"
            code_inputs = [x for x in inputs if x["name"] in programs[program]["inputs"]]
            directory, manifest = submit("codes", program, ids, code_inputs, count)
        else:
            directory, manifest = submit(name, program, ids, inputs, count)
        if name == "planned":
            if until_stop:
                shape = manifest["music_codes"]["shape"]
                if len(shape) != 2 or not 0 < shape[1] <= count:
                    raise ValueError(f"Expected at least one music code within the {count} frame budget, got {shape}")
                timing["music_end"] = "stop" if shape[1] < count else "budget"
                count = shape[1]
                width = programs["render_audio"]["inputs"]["noise"]["contract"]["shape"][1]
                noise = noise_for(seed + 1, count, width)
                noise.tofile(root / "planned.noise.f32")
                inputs.append(dict(name="noise", dtype="f32", file="planned.noise.f32", shape=noise.shape))
            if "verification_counts" in workflow["outputs"]:
                timing["music_verification"] = verification_stats(
                    directory, manifest, count, stopped=timing.get("music_end") == "stop"
                )
            if split:
                render_inputs = [x for x in inputs if x["name"] in programs["render_audio"]["inputs"]]
                render_inputs.append(render_codes(root, manifest, count))
                directory, manifest = submit("render", "render_audio", [], render_inputs, count)
            # Buffered requests publish all PCM together. The runner has closed
            # the output file, but WAV conversion and quality checks have not run.
            timing["generation_seconds"] = time.monotonic() - started
            timing.update(write_audio(directory, manifest, count, root / "song.wav"))
            return count
        ids = np.fromfile(directory / "tokens.row.0.bin", dtype="<i8")
        timing["tokens"][name] = int(ids.size)
        result = lm.decode(ids.tolist(), skip_special_tokens=False)
        (root / f"{name}.txt").write_text(result)
        return result

    if frozen_score is None:
        plan = invoke("plan", chat, 1024)
        parse_plan(plan)
        score = invoke("abc", chat + plan + "\n<abc>\n", 8192)
    else:
        plan, score = frozen_score["plan"], frozen_score["abc"]
        (root / "plan.txt").write_text(plan)
        (root / "abc.txt").write_text(score)
    prefix, prompt, words, frames = song_inputs(chat, plan, score, caption, lyrics, language)
    frames = invoke("planned", prefix, frames, prompt_ids=prompt, lyric_ids=words)
    timing["wall_seconds"] = time.monotonic() - started
    timing["tokens"]["music"] = frames
    timing["audio_seconds"] = frames / FPS
    (root / "timing.json").write_text(json.dumps(timing, indent=2))
    return timing


def run(args):
    started = time.monotonic()
    lyrics = args.lyrics.read_text(encoding="utf-8-sig").strip() if args.lyrics else "[Instrumental]"
    with session(args) as render:
        return render(args.output, args.caption, lyrics, args.lyrics_language, args.seed, started=started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("caption")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, help="Override the exported seed for this request")
    parser.add_argument("--lyrics", type=Path)
    parser.add_argument("--lyrics-language")
    add_plugin_arguments(parser)
    parser.add_argument("--until-stop", action="store_true", help="Sample through the first music stop or context budget, then render the actual codes")
    parser.add_argument("--split-stages", action="store_true", help="Time music codes and rendering separately using a request seed")
    parser.add_argument("--dspark", action="store_true", help="Verify draft blocks during music-code generation")
    parser.add_argument("--runner", default="target/release/examples/run_workflow_package")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ACE generation failed: {exc}")
