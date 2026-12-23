"""Run the ten-song ACE-Music V1 Flash reference workload on one resident package."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np
import onnx
import yaml

from run_ace_music_planned import add_plugin_arguments, music_prompt_digest, session


# The published suite-v2 digest covers all ten input texts, seeds and their order.
SUITE_SHA256 = "aac33c434835a408abecdbd04eafcfa67df2dae1de81d91ac8d99132a13e0643"


def load_cases(suite, examples):
    if suite.get("version") != 2 or suite.get("duration_policy") != "model":
        raise ValueError("Use the ten-song suite-v2.json with model-selected duration")
    by_id = {item["id"]: item for item in examples}
    cases = []
    for case in suite["samples"]:
        item = by_id.get(case["example_id"])
        if item is None:
            raise ValueError(f"Missing example {case['example_id']} in examples.json")
        cases.append({**case, "caption": item["caption"], "lyrics": item["lyrics"]})
    data = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != SUITE_SHA256 or suite["sha256"] != SUITE_SHA256:
        raise ValueError("Reference prompts, order or seeds differ from suite v2. Use matching examples.json")
    return cases


def weight_types(package, components):
    """Report observed storage types separately from execution precision."""
    observed = {}
    for name, spec in components.items():
        path = package / spec["implementation"]["artifact"]
        model = onnx.load(path, load_external_data=False)
        types = Counter(onnx.TensorProto.DataType.Name(t.data_type)
                        for t in model.graph.initializer if t.external_data)
        if types:
            observed[name] = dict(types)
    return observed


def audio_quality(path):
    """Measure treble energy and silent blocks in the delivered stereo WAV."""
    import wave

    energy = 0.0
    treble = 0.0
    silent = 0
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (2, 48000, 2):
            raise ValueError(f"Expected 48 kHz stereo 16-bit PCM in {path}")
        # Non-overlapping 100 ms windows. Keep memory bounded for long songs.
        window = np.hanning(4800)[:, None]
        while data := wav.readframes(48000):
            pairs = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
            if len(pairs) % 4800:
                pairs = np.pad(pairs, ((0, -len(pairs) % 4800), (0, 0)))
            blocks = pairs.reshape(-1, 4800, 2)
            silent += int(np.sum(~np.any(blocks, axis=(1, 2))))
            power = np.abs(np.fft.rfft(blocks * window, axis=1)) ** 2
            energy += float(power.sum())
            treble += float(power[:, 1200:, :].sum())
    if not energy:
        raise ValueError(f"No measurable audio in {path}. Check decoder and gain.")
    return {"energy_fraction_above_12khz": treble / energy, "silent_100ms_blocks": silent}


def frozen_scores(source, cases):
    """Load only plan and score inputs. Always resample the codes and audio."""
    report = json.loads((source / "results.json").read_text())
    expected = [(case["id"], case["seed"]) for case in cases]
    if (report.get("status") != "complete" or report.get("suite_sha256") != SUITE_SHA256
            or [(s["id"], s["seed"]) for s in report["samples"]] != expected):
        raise ValueError("Use a completed benchmark with the same suite, song order and seeds")
    scores = {}
    for (name, _), sample in zip(expected, report["samples"], strict=True):
        root = source / name
        request = root / ("planned.json" if report["mode"] == "whole" else "codes.json")
        ids = json.loads(request.read_text())["prompt_tokens"]
        if "music_prompt_sha256" in sample and sample["music_prompt_sha256"] != music_prompt_digest(ids):
            raise ValueError(f"Saved prompt for {name} differs from the completed benchmark")
        scores[name] = {
            "plan": (root / "plan.txt").read_text(),
            "abc": (root / "abc.txt").read_text(),
            "prompt_tokens": ids,
        }
    return scores


def summarize(samples):
    """Aggregate sequential requests through buffered PCM delivery, excluding WAV export."""
    durations = [s["generation_seconds"] for s in samples]
    elapsed = sum(durations)
    audio = sum(s["audio_seconds"] for s in samples)
    stages = {}
    for name, key in (("plan", "plan"), ("abc", "abc"), ("music", "codes")):
        # Whole-song runs combine music generation and rendering in one call.
        if samples and all(key in s["stages_ms"] for s in samples):
            seconds = sum(s["stages_ms"][key]["run"] for s in samples) / 1000
            tokens = sum(s["tokens"][name] for s in samples)
            stages[name] = {"tokens": tokens, "active_seconds": seconds,
                            "tok_s": tokens / seconds if seconds else None}
    summary = {
        "succeeded": len(samples),
        "generation_seconds": elapsed,
        "audio_seconds": audio,
        "realtime": audio / elapsed if elapsed else None,
        "rtf": elapsed / audio if audio else None,
        "mean_seconds": elapsed / len(samples) if samples else None,
        "median_seconds": median(durations) if samples else None,
        "slowest_seconds": max(durations, default=None),
        "stages": stages,
    }
    if samples and all("music_verification" in s for s in samples):
        totals = {key: sum(s["music_verification"][key] for s in samples)
                  for key in ("rounds", "proposed", "accepted")}
        rounds, proposed = totals["rounds"], totals["proposed"]
        # One prefill code per request. Terminal tokens are absent from the audio.
        generated = sum(s["tokens"]["music"] - 1 for s in samples)
        summary["music_verification"] = {
            **totals,
            "acceptance": totals["accepted"] / proposed if proposed else None,
            "codes_per_round": generated / rounds if rounds else None,
        }
    return summary


def run(args):
    cases = load_cases(json.loads(args.suite.read_text()), json.loads(args.examples.read_text()))
    variant = "planned_dspark" if args.dspark else "planned"
    pipeline = json.loads((args.package / f"{variant}.yaml").read_text())["pipeline"]
    settings = pipeline["workflow"]["inputs"]
    steps = settings["package.solver_evaluations"]["default"]
    if steps != 15:
        raise ValueError(f"Found {steps} solver evaluations. Export with --planning --steps 15")
    source = args.scores_from
    if source is not None and source.resolve() == args.output.resolve():
        raise ValueError("Use a separate output directory to preserve the saved scores")
    scores = frozen_scores(source, cases) if source is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "results.json"
    report = {
        "suite_sha256": SUITE_SHA256,
        "package": str(args.package.resolve()),
        "provider": args.mapped_plugin[0] if args.mapped_plugin else "cpu",
        "variant": variant, "mode": "until_stop" if args.until_stop else "split" if args.split_stages else "whole", "concurrency": 1, "solver_evaluations": steps,
        "sequence_capacity": settings["package.sequence_capacity"]["default"],
        "external_weight_types": weight_types(args.package, pipeline["workflow"]["components"]),
        "scores_from": str(source.resolve()) if source is not None else None,
        "timing_scope": "score_to_pcm" if scores is not None else "caption_to_pcm",
        "samples": [], "status": "running",
    }

    if args.component_plugins is not None:
        routes = args.component_plugins
        report.update(provider="component_plugins", component_plugins=str(routes.resolve()),
                      component_plugins_sha256=hashlib.sha256(routes.read_bytes()).hexdigest())

    def save():
        report["summary"] = summarize(report["samples"])
        temporary = results.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(results)

    save()
    started = time.monotonic()
    try:
        with session(args) as render:
            for case in cases:
                name = case["id"]
                print(f"Generating {name} with seed {case['seed']}", flush=True)
                metrics = render(args.output / name, case["caption"], case["lyrics"],
                                 case["language"], case["seed"],
                                 frozen_score=scores[name] if scores is not None else None)
                metrics.update(audio_quality(args.output / name / "song.wav"))
                report["samples"].append({"id": name, **metrics})
                save()
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report["wall_seconds"] = time.monotonic() - started
        save()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    add_plugin_arguments(parser)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--until-stop", action="store_true", default=True,
                          help="Use the reference model-selected song length (default)")
    duration.add_argument("--fixed-duration", action="store_false", dest="until_stop",
                          help="Use the planned length for a non-reference comparison")
    parser.add_argument("--split-stages", action="store_true", help="Time music codes and rendering separately using a request seed")
    parser.add_argument("--dspark", action="store_true", help="Verify draft blocks during music-code generation")
    parser.add_argument("--scores-from", type=Path,
                        help="Reuse plan and ABC from a completed suite. Time only score to PCM")
    parser.add_argument("--runner", default="target/release/examples/run_workflow_package")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, ValueError, KeyError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ACE benchmark failed: {exc}")
