"""Exercise both ACE-Music projection layouts without model weights."""

import tempfile
import unittest
from pathlib import Path

import export_precision
import numpy as np
from ace_music_generation import CODE_COUNT, _write_policy
from onnx.reference import ReferenceEvaluator


class FloatWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(export_precision.export_scope("FP32 workflow fixture"))


class CodePolicyTest(FloatWorkflowTest):
    def test_stop_rows_are_scored_but_never_rendered(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import _finished_row, _policy_graph, _until_stop

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stops = (3, 8)
            width = CODE_COUNT + len(stops)
            _policy_graph(root, "stop", width, _until_stop(20, stops))
            audio._save_helper(root, "trim", _finished_row, {"codes": audio.IDS},
                               {"row": (audio.I, [1, "music_length"])})
            policy = ReferenceEvaluator(str(root / "stop.onnx"))
            trim = ReferenceEvaluator(str(root / "trim.onnx"))
            for column, expected in [(0, 3), (1, 8), (2, 20), (width - 1, 20 + CODE_COUNT - 1)]:
                logits = np.full((1, 1, width), -100, np.float32)
                logits[0, 0, column] = 100
                for index in (0, 2, 3):
                    codes = np.array([4, 7, 0, 0], np.int64)
                    token, updated, active, done, accepted = policy.run(None, {
                        "logits": logits, "codes": codes, "index": np.array([index], np.int64),
                        "draws": np.full(4, 0.25, np.float32),
                    })
                    self.assertEqual(token.item(), expected)
                    self.assertEqual(accepted.item(), 1)
                    self.assertEqual(done.item(), column < 2 or index == 3)
                    self.assertNotEqual(active.item(), done.item())
                    if done.item():
                        row, = trim.run(None, {"codes": updated})
                        expected_row = codes[:index] if column < 2 else np.array([4, 7, 0, column - 2])
                        np.testing.assert_array_equal(row, expected_row[None])

    def test_text_sampling_stops_on_complete_marker_eos_or_budget(self):
        from ace_music_generation import _policy_graph, _text_sampler

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for score, marker in [(False, [33]), (True, [3, 5, 7])]:
                policy = _text_sampler(34, marker, im_end=31, end_of_text=30, score=score)
                _policy_graph(root, "text", 34, policy)
                model = ReferenceEvaluator(str(root / "text.onnx"))
                sequences = [[7, 3, 4, 7, *marker], [4, 4, 4]]
                if not score:
                    sequences.extend([[3, 31], [30]])
                for sequence in sequences:
                    size = len(sequence) + int(sequence[-1] != 4)
                    history = np.zeros(size, np.int64)
                    for i, target in enumerate(sequence):
                        scores = np.full((1, 1, 34), -100, np.float32)
                        scores[0, 0, target] = 100
                        if score:
                            # Control tokens outrank every valid ABC token.
                            scores[0, 0, 30:] = 200
                        token, history, active, done, accepted = model.run(None, {
                            "logits": scores, "codes": history, "index": np.array([i], np.int64),
                            "draws": np.full(size, 0.5, np.float32),
                        })
                        self.assertEqual(token.tolist(), [[target]])
                        self.assertEqual(history[:i + 1].tolist(), list(sequence[:i + 1]))
                        self.assertEqual(done.tolist(), [i + 1 == len(sequence)])
                        self.assertEqual(active.tolist(), [i + 1 < len(sequence)])
                        self.assertEqual(accepted.tolist(), [1])
            with self.assertRaisesRegex(ValueError, "LM tokenizer"):
                _text_sampler(32, [32], im_end=31, end_of_text=30, score=False)
            with self.assertRaisesRegex(ValueError, "closing marker"):
                _text_sampler(34, [30], im_end=31, end_of_text=30, score=True)
            with self.assertRaisesRegex(ValueError, "LM tokenizer"):
                _text_sampler(34, [3], im_end=31, end_of_text=None, score=True)

    def test_reference_cases_pin_text_order_and_seeds(self):
        import hashlib
        import json
        from unittest.mock import patch
        import benchmark_ace_music as bench

        rows = [{"id": "01", "example_id": "a", "seed": 3},
                {"id": "02", "example_id": "b", "seed": 9}]
        texts = [{"id": "a", "caption": "风", "lyrics": "歌"},
                 {"id": "b", "caption": "Wind", "lyrics": "[Intro]"}]
        cases = [dict(row, caption=t["caption"], lyrics=t["lyrics"]) for row, t in zip(rows, texts, strict=True)]
        digest = hashlib.sha256(json.dumps(
            cases, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()).hexdigest()
        suite = dict(samples=rows, version=2, duration_policy="model", sha256=digest)
        with patch.dict(bench.SUITE_DIGESTS, {2: digest}):
            self.assertEqual(bench.load_cases(suite, texts), cases)
            with self.assertRaisesRegex(ValueError, "Missing example"):
                bench.load_cases(suite, texts[:1])
            with self.assertRaisesRegex(ValueError, "suite-v2"):
                bench.load_cases(dict(suite, version=4), texts)
            with self.assertRaisesRegex(ValueError, "suite v3"):
                bench.load_cases(dict(suite, version=3), texts)
            with patch.dict(bench.SUITE_DIGESTS, {3: digest}):
                self.assertEqual(bench.load_cases(dict(suite, version=3), texts), cases)
            with self.assertRaisesRegex(ValueError, "order"):
                bench.load_cases(dict(suite, samples=rows[::-1]), texts)
            with self.assertRaisesRegex(ValueError, "prompts"):
                bench.load_cases(suite, [texts[0], dict(texts[1], lyrics="modified")])
            with self.assertRaisesRegex(ValueError, "seeds"):
                bench.load_cases(dict(suite, samples=[rows[0], dict(rows[1], seed=10)]), texts)

    def test_component_routes_reach_resident_runner_and_benchmark_report(self):
        import hashlib
        import json
        from unittest.mock import patch
        import benchmark_ace_music as bench
        import run_ace_music_planned as runner

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            routes = root / "trusted routes.json"
            routes.write_text('{"components":{"decoder":{"provider":"test","library":"test.so"}}}')
            suite = root / "suite.json"
            suite.write_text('{"version":3}')
            argv = [str(root), str(suite), str(routes), str(root), "--component-plugins", str(routes)]
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                bench.parse_args(argv + ["--mapped-plugin", "test", "test.so"])
            args = bench.parse_args(argv)
            (root / "lm_tokenizer.json").touch()
            inputs = {"package.solver_evaluations": {"default": 15},
                      "package.sequence_capacity": {"default": 24576}}
            pipeline = {"workflow": {"inputs": inputs, "components": {}},
                        "additional_workflows": dict.fromkeys(
                            ("plan", "abc", "sample_codes", "sample_until_stop", "render_audio"), {})}
            (root / "planned.yaml").write_text(json.dumps({"pipeline": pipeline}))
            with patch.object(bench, "load_cases", return_value=[]), \
                 patch.object(runner, "Tokenizer"), patch.object(runner.subprocess, "Popen") as popen:
                popen.return_value.__enter__.return_value.returncode = 0
                bench.run(args)
            self.assertEqual(popen.call_args.args[0], [
                args.runner, "--variant", "planned", "--component-plugins", routes, root.resolve(), "-",
            ])
            report = json.loads((root / "results.json").read_text())
            self.assertEqual(report["suite_version"], 3)
            self.assertEqual(report["suite_sha256"], bench.SUITE_DIGESTS[3])
            self.assertEqual(report["provider"], "component_plugins")
            self.assertEqual(report["component_plugins"], str(routes.resolve()))
            self.assertEqual(report["component_plugins_sha256"], hashlib.sha256(routes.read_bytes()).hexdigest())

    def test_benchmark_retains_completed_songs_on_failure(self):
        from contextlib import nullcontext
        import json
        from unittest.mock import patch
        import benchmark_ace_music as bench

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "fixture.json"
            data.write_text('{"version":2}')
            args = bench.parse_args([str(root), str(data), str(data), str(root), "--fixed-duration"])
            cases = [dict(id=str(n), caption="piano", lyrics="[Intro]", language=None, seed=n) for n in (1, 2)]
            inputs = {"package.solver_evaluations": {"default": 2},
                      "package.sequence_capacity": {"default": 24576}}

            def package():
                workflow = {"inputs": inputs, "components": {}}
                (root / "planned.yaml").write_text(json.dumps({"pipeline": {"workflow": workflow}}))

            def render(path, caption, lyrics, language, seed, *, frozen_score):
                self.assertIsNone(frozen_score)
                self.assertEqual(path.name, str(seed))
                if seed == 2:
                    raise ValueError("bad second score")
                return {"seed": seed, "generation_seconds": 2, "audio_seconds": 3, "stages_ms": {}}

            with patch.object(bench, "load_cases", return_value=cases), \
                 patch.object(bench, "session", return_value=nullcontext(render)) as opened, \
                 patch.object(bench, "audio_quality", return_value={"silent_100ms_blocks": 0}):
                package()
                with self.assertRaisesRegex(ValueError, "steps 15"):
                    bench.run(args)
                opened.assert_not_called()
                inputs["package.solver_evaluations"]["default"] = 15
                package()
                with self.assertRaisesRegex(ValueError, "second score"):
                    bench.run(args)
                opened.assert_called_once()
            report = json.loads((root / "results.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["timing_scope"], "caption_to_pcm")
            self.assertEqual(len(report["samples"]), 1)
            self.assertEqual(report["samples"][0]["id"], "1")
            self.assertEqual(report["samples"][0]["silent_100ms_blocks"], 0)
            self.assertEqual(report["summary"]["realtime"], 1.5)

    def test_frozen_suite_requires_matching_seeds_and_loads_only_score_inputs(self):
        import json
        import benchmark_ace_music as bench

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = {"id": "01", "seed": 9}
            report = {"suite_sha256": bench.SUITE_DIGESTS[2], "status": "complete",
                      "mode": "until_stop", "samples": [case]}
            (root / "results.json").write_text(json.dumps(report))
            folder = root / "01"
            folder.mkdir()
            (folder / "plan.txt").write_text("plan")
            (folder / "abc.txt").write_text("score")
            (folder / "codes.json").write_text('{"prompt_tokens":[2,3],"inputs":["unused"]}')
            self.assertEqual(bench.frozen_scores(root, [case], bench.SUITE_DIGESTS[2])["01"], {
                "plan": "plan", "abc": "score", "prompt_tokens": [2, 3],
            })
            with self.assertRaisesRegex(ValueError, "seeds"):
                bench.frozen_scores(root, [dict(case, seed=10)], bench.SUITE_DIGESTS[2])
            with self.assertRaisesRegex(ValueError, "same suite"):
                bench.frozen_scores(root, [case], bench.SUITE_DIGESTS[3])
            case["music_prompt_sha256"] = bench.music_prompt_digest([2, 4])
            (root / "results.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Saved prompt"):
                bench.frozen_scores(root, [case], bench.SUITE_DIGESTS[2])

    def test_verification_summary_weights_by_proposals_and_rounds(self):
        from benchmark_ace_music import summarize

        def row(codes, rounds, proposed, accepted):
            return dict(generation_seconds=1, audio_seconds=codes / 25, stages_ms={},
                        tokens={"music": codes}, music_verification=dict(
                            rounds=rounds, proposed=proposed, accepted=accepted))

        # First song ends on a terminal bonus, second exhausts the code budget.
        data = [row(3, 1, 2, 2), row(5, 3, 6, 1)]
        self.assertEqual(summarize(data)["music_verification"], {
            "rounds": 4, "proposed": 8, "accepted": 3,
            "acceptance": 3 / 8, "codes_per_round": 6 / 4,
        })
        one = summarize([row(1, 0, 0, 0)])["music_verification"]
        self.assertIsNone(one["acceptance"])
        self.assertIsNone(one["codes_per_round"])

    def test_reference_clock_uses_model_duration_and_aggregate_pcm_time(self):
        from benchmark_ace_music import parse_args, summarize

        args = ["model", "suite", "examples", "out"]
        self.assertTrue(parse_args(args).until_stop)
        self.assertTrue(parse_args(args + ["--dspark", "--until-stop"]).until_stop)
        self.assertFalse(parse_args(args + ["--fixed-duration"]).until_stop)
        self.assertIsNone(summarize([])["rtf"])
        rows = [
            {"generation_seconds": duration, "wall_seconds": duration + 10, "audio_seconds": audio,
             "tokens": {"music": codes}, "stages_ms": {"codes": {"run": ms}}}
            for duration, audio, codes, ms in [(2, 6, 150, 1000), (6, 4, 100, 3000)]
        ]
        result = summarize(rows)
        self.assertEqual(result["realtime"], 1.25)
        self.assertEqual(result["rtf"], 0.8)
        self.assertAlmostEqual(result["mean_rtf"], 11 / 12)
        self.assertAlmostEqual(result["single_request_realtime"], 12 / 11)
        self.assertAlmostEqual(result["stdev_rtf"], (1.5 - 1 / 3) / np.sqrt(2))
        self.assertAlmostEqual(result["stdev_seconds"], np.sqrt(8))
        self.assertEqual(result["mean_audio_seconds"], 5)
        self.assertAlmostEqual(result["stdev_audio_seconds"], np.sqrt(2))
        self.assertIsNone(summarize(rows[:1])["stdev_rtf"])
        self.assertIsNone(summarize([])["single_request_realtime"])
        self.assertEqual(result["median_seconds"], 4)
        self.assertEqual(result["stages"]["music"]["tok_s"], 62.5)
        rows[0]["stages_ms"] = {"planned": {"run": 1500}}
        self.assertNotIn("music", summarize(rows)["stages"])

    def test_audio_quality_distinguishes_treble_and_silent_blocks(self):
        from benchmark_ace_music import audio_quality
        import wave

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.wav"
            for hz in (1000, 16000, 0):
                tone = np.sin(np.arange(4800) * (2 * np.pi * hz / 48000))
                samples = np.zeros((9600, 2), dtype="<i2")
                samples[:4800] = (tone * 16000).astype("<i2")[:, None]
                with wave.open(str(path), "wb") as file:
                    file.setparams((2, 2, 48000, 0, "NONE", ""))
                    file.writeframes(samples.tobytes())
                if hz == 0:
                    with self.assertRaisesRegex(ValueError, "No measurable audio"):
                        audio_quality(path)
                    continue
                metrics = audio_quality(path)
                self.assertEqual(metrics["silent_100ms_blocks"], 1)
                self.assertAlmostEqual(metrics["energy_fraction_above_12khz"], float(hz > 12000), places=5)

    def test_split_render_uses_local_codes_without_copying_or_accepting_lm_tokens(self):
        from run_ace_music_planned import render_codes

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "codes" / "music_codes.bin"
            path.parent.mkdir()
            manifest = {"music_codes": {"dtype": "int64", "shape": [1, 2]}}
            np.asarray([0, CODE_COUNT - 1], dtype="<i8").tofile(path)
            self.assertEqual(render_codes(root, manifest, 2), {
                "name": "music_codes", "file": "codes/music_codes.bin", "shape": [2], "dtype": "i64",
            })
            for values in ([248077, 248078], [-1, 0], [0, CODE_COUNT], [0]):
                np.asarray(values, dtype="<i8").tofile(path)
                with self.assertRaisesRegex(ValueError, "music codes"):
                    render_codes(root, manifest, 2)

    def test_planned_audio_has_stereo_layout_and_shared_gain(self):
        from run_ace_music_planned import write_audio
        import wave

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "song.wav"
            samples = np.zeros((1, 2, 1920), dtype="<f4")
            manifest = {"audio": {"shape": samples.shape, "dtype": "float32"}}
            for bad in (0.0, np.nan, np.inf):
                samples[0, 0, 0] = bad
                samples.tofile(root / "audio.bin")
                with self.assertRaisesRegex(ValueError, "finite non-silent stereo"):
                    write_audio(root, manifest, 1, path)
            samples[0, :, 0] = [2, -1]
            samples.tofile(root / "audio.bin")
            metrics = write_audio(root, manifest, 1, path)
            self.assertEqual(metrics["samples_over_full_scale"], 1)
            with wave.open(str(path)) as wav:
                self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getnframes()), (2, 48000, 1920))
                self.assertEqual(np.frombuffer(wav.readframes(1), dtype="<i2").tolist(), [32767, -16384])

    def test_until_stop_derives_noise_and_pcm_length_from_returned_codes(self):
        for speculative in (False, True):
            with self.subTest(speculative=speculative):
                self._check_until_stop(speculative)

    def _check_until_stop(self, speculative):
        import io
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import run_ace_music_planned as runner

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            programs = {key: {"inputs": {"package.sequence_capacity": {"default": 32}}}
                        for key in ("plan", "abc", "sample_plan", "sample_abc", "sample_until_stop")}
            programs["sample_until_stop"]["inputs"]["draws"] = {}
            programs["render_audio"] = {"inputs": {"noise": {"contract": {"shape": ["frames", 128]}},
                                                    "prompt_ids": {}, "lyric_ids": {}}}
            workflow = {"inputs": programs["plan"]["inputs"], "outputs": {}}
            if speculative:
                programs["sample_until_stop"]["inputs"].update(accept_draws={}, redraws={})
                workflow["outputs"]["verification_counts"] = {}
            pipeline = {"workflow": workflow, "additional_workflows": programs}
            worker = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("ok\n" * 6))
            tokenizer = SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[1, 2]),
                                        decode=lambda *a, **kw: "<think>duration: 30</think>")
            for stage in ("plan", "abc", "codes", "render"):
                folder = root / stage
                folder.mkdir()
                manifest = {"__timing_ms": {}}
                if stage == "codes":
                    if speculative:
                        manifest["verification_counts"] = {"dtype": "int64", "shape": [2]}
                        np.asarray([2, 4], "<i8").tofile(folder / "verification_counts.bin")
                    manifest["music_codes"] = {"dtype": "int64", "shape": [1, 3]}
                    np.asarray([4, 5, 6], "<i8").tofile(folder / "music_codes.bin")
                elif stage == "render":
                    manifest["audio"] = {"dtype": "float32", "shape": [1, 2, 5760]}
                    np.full((2, 5760), 0.25, "<f4").tofile(folder / "audio.bin")
                else:
                    np.asarray([1], "<i8").tofile(folder / "tokens.row.0.bin")
                (folder / "outputs.json").write_text(json.dumps(manifest))
            with patch.object(runner, "song_inputs", return_value=("prefix", "p", "l", 750)):
                result = runner.generate(worker, tokenizer, tokenizer, pipeline, root, "piano",
                                         "[Instrumental]", None, 42, until_stop=True)
                saved = dict(plan="saved plan", abc="saved score", prompt_tokens=[1, 2])
                replay = runner.generate(worker, tokenizer, tokenizer, pipeline, root, "piano",
                                         "[Instrumental]", None, 42, until_stop=True, frozen_score=saved)
                self.assertEqual(set(replay["stages_ms"]), {"codes", "render"})
                self.assertEqual(replay["music_prompt_sha256"], result["music_prompt_sha256"])
                self.assertEqual((root / "abc.txt").read_text(), "saved score")
                with self.assertRaisesRegex(ValueError, "Music prompt differs"):
                    runner.generate(worker, tokenizer, tokenizer, pipeline, root, "piano",
                                    "[Instrumental]", None, 42, until_stop=True,
                                    frozen_score=dict(saved, prompt_tokens=[1, 3]))
            if speculative:
                self.assertEqual(result["music_verification"]["accepted"], 1)
                for stream in ("accept_draws", "redraws"):
                    self.assertEqual((root / f"planned.{stream}.f32").stat().st_size, 30 * 4)
            self.assertLessEqual(result["generation_seconds"], result["wall_seconds"])
            self.assertEqual(result["music_budget"], 30)
            self.assertEqual(result["condition_frames"], 750)
            self.assertEqual(result["music_end"], "stop")
            self.assertEqual(result["audio_seconds"], 3 / 25)
            self.assertEqual(json.loads((root / "codes.json").read_text())["program"], "sample_until_stop")
            self.assertEqual((root / "planned.noise.f32").stat().st_size, 3 * 128 * 4)

    def test_score_header_controls_both_text_towers(self):
        from run_ace_music_planned import chat_prompt, song_inputs

        chat = chat_prompt("Solo piano", "[Intro]\n[Outro]")
        self.assertIn("# Lyric\n[Instrumental]", chat)
        plan = "<think>\nbpm: 120\ncaption: Gentle trio\nduration: 12\nkeyscale: C major\ntimesignature: 4\n</think>"
        score = "M:3/4\nQ:1/8=180\nK:Bbm\nC D E|\n</abc>"
        prefix, prompt, lyric, frames = song_inputs(chat, plan, score, "Solo piano", "[Intro]")
        for line in ["bpm: 90", "timesignature: 3", "keyscale: B♭ minor", "duration: 30"]:
            self.assertIn(line, prefix)
            self.assertIn(line, prompt)
        self.assertTrue(prefix.endswith("\n<abc>\n" + score + "\n\n"))
        self.assertIn("zxx", lyric)
        self.assertIn("[Intro]", lyric)
        self.assertEqual(frames, 750)
        for bad, error in [("", "Incomplete ABC"), ("Q:1/0=120\n</abc>", "denominator")]:
            with self.assertRaisesRegex(ValueError, error):
                song_inputs(chat, plan, bad, "Solo piano", "[Intro]")
        with self.assertRaisesRegex(ValueError, "duration"):
            song_inputs(chat, "<think>duration: true</think>", score, "Piano", "[Intro]")

    def test_sampled_prefix_recovers_target_mass_with_reordered_sparse_support(self):
        import ace_music_audio_workflow as audio
        from onnx_verify import sampled_prefix

        # q(4, 7) = (3/4, 1/4), p(4, 7, 9) = (1/4, 1/2, 1/4).
        # A grid with three acceptance intervals and two residual intervals
        # integrates this discrete example exactly, without a statistical tolerance.
        def build(op, *args):
            return (sampled_prefix(op, *args),)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio._save_helper(root, "sample", build, {
                "draft": (audio.I, [1]), "q_ids": (audio.I, [2, 2]),
                "q": (audio.F, [2, 2]), "p_ids": (audio.I, [2, 3]),
                "p": (audio.F, [2, 3]), "accept": (audio.F, [2]),
                "redraw": (audio.F, [2]),
            }, {"selected": (audio.I, ["kept"])})
            verify = ReferenceEvaluator(str(root / "sample.onnx"))
            counts = np.zeros(10, np.int64)
            accepted = 0
            for token in [4, 4, 4, 7]:
                for coin in [0., 0.5, 0.875]:
                    for draw in [0., 0.75]:
                        selected, = verify.run(None, {
                            "draft": np.array([token], np.int64),
                            "q_ids": np.array([[7, 4], [0, 0]], np.int64),
                            "q": np.array([[0.25, 0.75], [0, 0]], np.float32),
                            "p_ids": np.array([[4, 7, 9], [3, 8, 1]], np.int64),
                            "p": np.array([[0.25, 0.5, 0.25], [0, 1, 0]], np.float32),
                            "accept": np.array([coin, 0], np.float32),
                            "redraw": np.array([draw, 0], np.float32),
                        })
                        counts[selected[0]] += 1
                        if len(selected) == 2:
                            accepted += 1
                            np.testing.assert_array_equal(selected, [token, 8])
            self.assertEqual(accepted, 12)
            np.testing.assert_array_equal(counts[[4, 7, 9]], [6, 12, 6])

    def test_repetition_powers_round_once_and_exclude_padded_history(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import REPETITION_WINDOW, _repetition_factors

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            width = REPETITION_WINDOW
            audio._save_helper(root, "penalty", lambda op, recent, offsets: (
                _repetition_factors(op, recent, [width + 1, 2], offsets=offsets),
            ), {"recent": (audio.I, [width + 1, width]), "offsets": (audio.I, [width + 1, width])},
                {"factors": (audio.F, [width + 1, 2])})
            counts = np.arange(width + 1, dtype=np.int64)
            offsets = counts[:, None] - np.arange(width, 0, -1, dtype=np.int64)
            factors, = ReferenceEvaluator(str(root / "penalty.onnx")).run(None, {
                "recent": np.ones_like(offsets), "offsets": offsets,
            })
            np.testing.assert_array_equal(factors[:, 0], np.ones(width + 1, np.float32))
            np.testing.assert_array_equal(factors[:, 1], np.array([1.2 ** int(i) for i in counts], np.float32))

    def test_fixed_history_excludes_padding_future_and_expired_tokens(self):
        import ace_music_audio_workflow as audio
        import onnx
        from ace_music_generation import (
            ABC_PENALTY, ABC_WINDOW, REPETITION_PENALTY, REPETITION_WINDOW, _history_factors,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for window, penalty, shift in [(ABC_WINDOW, ABC_PENALTY, 0), (REPETITION_WINDOW, REPETITION_PENALTY, 2)]:
                audio._save_helper(root, "history", lambda op, codes, index: (
                    _history_factors(op, codes, index, 4, window=window, penalty=penalty, shift=shift),
                ), {"codes": audio.IDS, "index": audio.COUNT}, {"factors": (audio.F, [4])})
                model = onnx.load(root / "history.onnx")
                self.assertNotIn("Slice", [n.op_type for n in model.graph.node])
                sampler = ReferenceEvaluator(model)
                for count in (0, 1, window - 1, window, window + 1, 3 * window):
                    codes = np.full(3 * window + 1, -99, np.int64)
                    codes[:count] = 0
                    if count > window:
                        codes[count - window - 1] = 1
                    factors, = sampler.run(None, {"codes": codes, "index": np.array([count], np.int64)})
                    expected = np.ones(4, np.float32)
                    expected[shift] = penalty ** min(count, window)
                    np.testing.assert_array_equal(factors, expected)

    def test_bounded_proposals_preserve_live_draws_history_and_distributions(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import REPETITION_WINDOW, TOP_K, proposal_sampler
        from onnx_verify import proposal_window

        width = 4
        size = REPETITION_WINDOW + width
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def compact(op, codes, index, draws):
                return proposal_window(op, codes, index, draws, history=REPETITION_WINDOW, width=width)

            common = {"codes": audio.IDS, "index": audio.COUNT, "draws": (audio.F, ["frames"])}
            audio._save_helper(root, "compact", compact, common, {
                "tokens": (audio.I, [size]), "cursor": audio.COUNT, "uniforms": (audio.F, [size]),
            })
            audio._save_helper(root, "step", proposal_sampler(17, CODE_COUNT), {
                "logits": (audio.F, [1, 1, CODE_COUNT]), **common,
            }, {
                "token": (audio.I, [1, 1]), "updated": audio.IDS,
                "ids": (audio.I, [TOP_K]), "probabilities": (audio.F, [TOP_K]),
            })
            window = ReferenceEvaluator(str(root / "compact.onnx"))
            step = ReferenceEvaluator(str(root / "step.onnx"))
            rng = np.random.default_rng(93)
            logits = rng.normal(size=(1, 1, CODE_COUNT)).astype("f")
            logits[..., :7] += 5
            for frames, cursor in [(2, 1), (80, 0), (80, 49), (80, 50), (80, 51),
                                   (15000, 12000), (15000, 14998)]:
                codes = rng.integers(0, 7, frames, dtype=np.int64)
                draws = rng.random(frames, dtype=np.float32)
                index = np.array([cursor], np.int64)
                local, offset, uniforms = window.run(None, dict(codes=codes, index=index, draws=draws))
                self.assertEqual(local.shape, (size,))
                self.assertEqual(uniforms.shape, (size,))
                for i in range(min(width, frames - cursor)):
                    def sample(values, pos, stream):
                        return step.run(None, dict(logits=logits, codes=values, index=pos + i, draws=stream))

                    token, codes, ids, probs = sample(codes, index, draws)
                    proposed, local, support, mass = sample(local, offset, uniforms)
                    np.testing.assert_array_equal(token, proposed)
                    np.testing.assert_array_equal(ids, support)
                    np.testing.assert_array_equal(probs, mass)
            for history, width in [(-1, 2), (2, 0), (None, 4)]:
                with self.assertRaisesRegex(ValueError, "history"):
                    proposal_window(None, None, None, None, history=history, width=width)

    def test_draft_reports_the_penalized_truncated_distribution_it_samples(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import TOP_K, proposal_sampler

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio._save_helper(root, "proposal", proposal_sampler(17, CODE_COUNT), {
                "logits": (audio.F, [1, 1, CODE_COUNT]), "codes": audio.IDS,
                "index": audio.COUNT, "draws": (audio.F, ["frames"]),
            }, {
                "token": (audio.I, [1, 1]), "updated": audio.IDS,
                "ids": (audio.I, [TOP_K]), "probabilities": (audio.F, [TOP_K]),
            })
            sampler = ReferenceEvaluator(str(root / "proposal.onnx"))
            logits = np.full((1, 1, CODE_COUNT), -100, np.float32)
            logits[0, 0, 1:4] = [14.4, 10, 6]
            # Two repetitions lower the first logit to 10. The third token
            # is in the top 100 but outside the 95 percent nucleus.
            for draw in (0.1, 0.9):
                token, updated, ids, q = sampler.run(None, {
                    "logits": logits, "codes": np.array([1, 1, 0], np.int64),
                    "index": np.array([2], np.int64), "draws": np.full(3, draw, np.float32),
                })
                np.testing.assert_allclose(q[:2], [0.5, 0.5], atol=1e-6)
                np.testing.assert_array_equal(q[2:], 0)
                self.assertEqual(set(ids[:2]), {1, 2})
                self.assertEqual(token.item(), 17 + ids[int(draw > 0.5)])
                self.assertEqual(updated[-1], token.item() - 17)

    def test_verification_stats_exclude_prefill_and_bonus(self):
        from run_ace_music_planned import verification_stats

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {"verification_counts": {"dtype": "int64", "shape": [2]}}
            path = root / "verification_counts.bin"
            np.array([3, 5], "<i8").tofile(path)
            self.assertEqual(verification_stats(root, manifest, 7), {
                "rounds": 3, "proposed": 5, "accepted": 3, "acceptance": 0.6, "codes_per_round": 2,
            })
            with self.assertRaisesRegex(ValueError, "Inconsistent verification counts"):
                verification_stats(root, manifest, 10)
            np.zeros(2, "<i8").tofile(path)
            self.assertIsNone(verification_stats(root, manifest, 1)["codes_per_round"])
            np.array([1, 0], "<i8").tofile(path)
            self.assertIsNone(verification_stats(root, manifest, 2)["acceptance"])

    def test_speculative_request_draws_match_exported_prefix_and_change_decisions(self):
        from ace_music_generation import _song_inputs, write_verify_policy
        import ace_music_audio_workflow as audio
        from run_ace_music_planned import request_variates

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio._save_helper(root, "condition", _song_inputs(16, 43, speculative=True),
                               {"frames": audio.COUNT}, {
                                   "noise": audio.SONG, "draws": (audio.F, ["frames"]), "empty_codes": audio.IDS,
                                   "accept_draws": (audio.F, ["frames"]), "redraws": (audio.F, ["frames"]),
                               })
            programs = {"sample_planned": {"inputs": {
                "noise": {"contract": {"shape": [8, audio.LATENT_WIDTH]}},
                "accept_draws": {}, "redraws": {},
            }}}
            _, inputs = request_variates(programs, "planned", 42, 8)
            model = ReferenceEvaluator(str(root / "condition.onnx"))
            exported = model.run(list(inputs), {"frames": np.array([8], np.int64)})
            for actual, expected in zip(exported, inputs.values(), strict=True):
                np.testing.assert_array_equal(actual, expected)
            self.assertFalse(np.array_equal(inputs["accept_draws"], inputs["redraws"]))
            _, other = request_variates(programs, "planned", 43, 8)
            self.assertFalse(np.array_equal(inputs["accept_draws"], other["accept_draws"]))
            write_verify_policy(root, 19, request_draws=True)
            verify = ReferenceEvaluator(str(root / "sample_verify_policy.onnx"))
            logits = np.full((1, 2, CODE_COUNT), -100, np.float32)
            logits[:, :, 2:4] = 10
            probs = np.zeros((2, 100), np.float32)
            probs[0, 2] = 1
            for accept, keep in [(0.0, 2), (0.99, 1)]:
                result = verify.run(None, {
                    "logits": logits, "codes": np.zeros(8, np.int64), "index": np.array([1], np.int64),
                    "proposals": np.array([21], np.int64),
                    "proposal_ids": np.tile(np.arange(100, dtype=np.int64), (2, 1)), "proposal_probs": probs,
                    "counts": np.array([2, 3], np.int64),
                    "accept_draws": np.full(8, accept, np.float32), "redraws": inputs["redraws"],
                })
                self.assertEqual(result[3].item(), keep)
                self.assertEqual(result[4].item(), 2 - keep)
                self.assertEqual(result[1][1], 2 if keep == 2 else 3)
                np.testing.assert_array_equal(result[-1], [3, 4])

    def test_stop_after_each_draft_prefix_and_fixed_length_mask(self):
        from ace_music_generation import write_verify_policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dynamic in (False, True):
                write_verify_policy(root, 19, request_draws=True, stops=(3, 8), until_stop=dynamic)
            fixed = ReferenceEvaluator(str(root / "sample_verify_policy.onnx"))
            verify = ReferenceEvaluator(str(root / "stop_verify_policy.onnx"))
            probs = np.zeros((3, 100), np.float32)
            probs[0, 2] = probs[1, 3] = 1
            for prefix in range(3):
                for col, stop in enumerate((3, 8)):
                    logits = np.full((1, 3, CODE_COUNT + 2), -100, np.float32)
                    logits[0, range(3), [4, 5, 6]] = 10
                    logits[0, prefix, col] = 100
                    feeds = {
                        "logits": logits, "codes": np.zeros(6, np.int64), "index": np.array([1], np.int64),
                        "proposals": np.array([21, 22], np.int64),
                        "proposal_ids": np.tile(np.arange(100, dtype=np.int64), (3, 1)), "proposal_probs": probs,
                        "counts": np.array([2, 3], np.int64),
                        "accept_draws": np.full(6, 0.5, np.float32), "redraws": np.full(6, 0.5, np.float32),
                    }
                    result = verify.run(None, feeds)
                    self.assertEqual(result[0].item(), stop)
                    expected = [0] + [2, 3][:prefix] + [col - 2] + [0] * (4 - prefix)
                    np.testing.assert_array_equal(result[1], expected)
                    self.assertEqual([x.item() for x in result[2:7]], [prefix + 2, prefix + 1, 2 - prefix, True, False])
                    np.testing.assert_array_equal(result[-1], [3, 5])
                    masked = fixed.run(None, feeds)
                    np.testing.assert_array_equal(masked[1], [0, 2, 3, 4, 0, 0])
                    self.assertFalse(masked[5].item())

    def test_proposal_support_uses_the_same_negative_terminal_ids_as_verification(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import TOP_K, proposal_sampler

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stops = (3, 8)
            width = CODE_COUNT + len(stops)
            audio._save_helper(root, "draft", proposal_sampler(19, width, stops=stops), {
                "logits": (audio.F, [1, 1, width]), "codes": audio.IDS,
                "index": audio.COUNT, "draws": (audio.F, ["frames"]),
            }, {
                "token": (audio.I, [1, 1]), "updated": audio.IDS,
                "ids": (audio.I, [TOP_K]), "probabilities": (audio.F, [TOP_K]),
            })
            model = ReferenceEvaluator(str(root / "draft.onnx"))
            for col, token in enumerate((*stops, 19)):
                scores = np.full((1, 1, width), -100, np.float32)
                scores[0, 0, col] = 100
                selected, history, support, masses = model.run(None, {
                    "logits": scores, "codes": np.array([0, 1, 0], np.int64),
                    "index": np.array([2], np.int64), "draws": np.full(3, 0.5, np.float32),
                })
                self.assertEqual(selected.item(), token)
                self.assertEqual(history[-1], col - len(stops))
                self.assertEqual(support[0], history[-1])
                self.assertEqual(masses[0], 1)

    def test_drafted_terminal_commits_only_earlier_music_or_takes_correction(self):
        from ace_music_generation import write_verify_policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stops = (3, 8)
            write_verify_policy(root, 19, request_draws=True, stops=stops, until_stop=True)
            verify = ReferenceEvaluator(str(root / "stop_verify_policy.onnx"))
            for where in range(3):
                for col, stop in enumerate(stops):
                    draft = np.array([21, 22, 23], np.int64)
                    draft[where] = stop
                    support = np.tile(np.arange(100, dtype=np.int64), (4, 1))
                    support[where, where + 2] = col - len(stops)
                    q = np.zeros_like(support, dtype=np.float32)
                    q[range(3), [2, 3, 4]] = 1
                    for accept in (True, False):
                        logits = np.full((1, 4, CODE_COUNT + 2), -100, np.float32)
                        logits[0, range(4), [4, 5, 6, 7]] = 10
                        logits[0, where, col if accept else 9] = 100
                        result = verify.run(None, {
                            "logits": logits, "codes": np.zeros(6, np.int64), "index": np.array([1], np.int64),
                            "proposals": draft, "proposal_ids": support, "proposal_probs": q,
                            "counts": np.zeros(2, np.int64), "accept_draws": np.full(6, 0.5, np.float32),
                            "redraws": np.full(6, 0.5, np.float32),
                        })
                        expected = [0] + [2, 3][:where] + [col - 2 if accept else 7] + [0] * (4 - where)
                        np.testing.assert_array_equal(result[1], expected)
                        self.assertEqual(result[0].item(), stop if accept else 26)
                        self.assertEqual([x.item() for x in result[2:7]],
                                         [where + 2, where + 1, 3 - where, accept, not accept])
                        np.testing.assert_array_equal(result[-1], [1, 3])

    def test_verify_repetition_expires_one_code_per_accepted_proposal(self):
        import onnx
        from ace_music_generation import REPETITION_WINDOW, write_verify_policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_verify_policy(root, 19, request_draws=True)
            model = onnx.load(root / "sample_verify_policy.onnx")
            self.assertFalse(any(n.op_type == "Slice" and n.input[0] == "codes" for n in model.graph.node))
            verify = ReferenceEvaluator(model)
            # The first code expires after the first proposal. The new proposal
            # must immediately count toward the second row's repetition penalty.
            start = REPETITION_WINDOW
            codes = np.full(start + 2, 7, np.int64)
            codes[0] = 2
            logits = np.full((1, 2, CODE_COUNT), -100, np.float32)
            logits[0, :, 2:4] = 100
            probs = np.zeros((2, 100), np.float32)
            probs[0, 3] = 1
            result = verify.run(None, {
                "logits": logits, "codes": codes, "index": np.array([start], np.int64),
                "proposals": np.array([22], np.int64),
                "proposal_ids": np.tile(np.arange(100, dtype=np.int64), (2, 1)),
                "proposal_probs": probs, "counts": np.zeros(2, np.int64),
                "accept_draws": np.full(len(codes), 0.5, np.float32),
                "redraws": np.full(len(codes), 0.5, np.float32),
            })
            np.testing.assert_array_equal(result[1][-2:], [3, 2])
            self.assertEqual(result[3].item(), 2)

    def test_point_mass_policy_commits_exactly_the_sequential_sample_prefix(self):
        from ace_music_generation import write_verify_policy

        first = 19
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_policy(root, first, CODE_COUNT)
            write_verify_policy(root, first)
            ordinary = ReferenceEvaluator(str(root / "token_policy.onnx"))
            verify = ReferenceEvaluator(str(root / "verify_policy.onnx"))
            for start, length in ((1, 1), (2, 4), (51, 4)):
                codes = np.zeros(start + length, np.int64)
                codes[:start] = 1
                draws = np.linspace(0.02, 0.97, len(codes), dtype=np.float32)
                scores = np.full((1, length, CODE_COUNT), -100, np.float32)
                for row in range(length):
                    scores[0, row, row + 2] = 20
                prefix = codes.copy()
                expected = []
                for row in range(length):
                    token, prefix, *_ = ordinary.run(None, {
                        "logits": scores[:, row:row + 1], "codes": prefix,
                        "index": np.array([start + row], np.int64), "draws": draws,
                    })
                    expected.append((token.item(), prefix.copy()))
                for keep in range(1, length + 1):
                    draft = np.array([t for t, _ in expected[:-1]], np.int64)
                    if keep < length:
                        draft[keep - 1:] = first + 6
                    probs = np.zeros((length, 100), np.float32)
                    probs[np.arange(length - 1), draft - first] = 1
                    support = np.tile(np.arange(100, dtype=np.int64), (length, 1))
                    result = verify.run(None, {
                        "logits": scores, "codes": codes, "index": np.array([start], np.int64),
                        "proposal_ids": support, "proposal_probs": probs, "proposals": draft,
                    })
                    token, updated, cursor, count, rejected, done, active = result
                    self.assertEqual(active.item(), keep != length)
                    self.assertEqual(token.item(), expected[keep - 1][0])
                    np.testing.assert_array_equal(updated, expected[keep - 1][1])
                    self.assertEqual((cursor.item(), count.item(), rejected.item(), done.item()),
                                     (start + keep, keep, length - keep, keep == length))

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


class PackageTest(FloatWorkflowTest):
    def test_shared_table_counted_once_per_variant(self):
        from ace_music_generation import _unique_weight_bytes

        spans = [
            ("lm.safetensors", 400, 500),
            ("lm.safetensors", 100, 450),
            ("lm.safetensors", 125, 150),
            ("lm.safetensors", 100, 450),
            ("lm.safetensors", 600, 610),
            ("dit.safetensors", 125, 150),
        ]
        self.assertEqual(_unique_weight_bytes(spans), 435)

    def test_partial_reexport_rejects_inconsistent_position_tables(self):
        import onnx
        from ace_music_generation import _bind_lm_contracts

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)

            def stage(name, size):
                model = onnx.ModelProto()
                for table in ("rope_cos_cache", "rope_sin_cache"):
                    model.graph.initializer.add(name=table, dims=[size, 64])
                if name == "lm_prelude":
                    model.graph.initializer.add(
                        name="loop.initial_state", dims=[8192, 64]
                    )
                onnx.save(model, path / f"{name}.onnx")

            stage("lm_prelude", 8192)
            stage("lm_recurrent_block", 8192)
            stage("lm_coda", 2048)
            with self.assertRaisesRegex(ValueError, "incompatible lengths"):
                _bind_lm_contracts(path, {})
            stage("lm_coda", 8192)
            self.assertEqual(_bind_lm_contracts(path, {}), 8192)
            with self.assertRaisesRegex(ValueError, "Missing text_coda"):
                _bind_lm_contracts(path, {}, planning=True)
            stage("text_coda", 2048)
            with self.assertRaisesRegex(ValueError, "incompatible lengths"):
                _bind_lm_contracts(path, {}, planning=True)
            stage("text_coda", 8192)
            self.assertEqual(_bind_lm_contracts(path, {}, planning=True), 8192)
            stage("lm_prelude", 4096)
            stage("lm_recurrent_block", 4096)
            stage("lm_coda", 4096)
            with self.assertRaisesRegex(ValueError, "incompatible lengths"):
                _bind_lm_contracts(path, {})

    def test_long_conditions_are_request_sized_and_preserve_short_prefix(self):
        import ace_music_audio_workflow as audio
        from ace_music_generation import _conditioning
        from prepare_ace_music_v1_flash import conditions

        class ByteTokenizer:
            def encode(self, text, *, add_special_tokens):
                from types import SimpleNamespace

                return SimpleNamespace(ids=[256] if text == "<|im_end|>" else list(text.encode()))

            def get_vocab(self):
                return {chr(i): i for i in range(257)}

            def get_vocab_size(self):
                return 257

            def id_to_token(self, i):
                return chr(i)

        with tempfile.TemporaryDirectory() as directory:
            inputs = {"tokens": (audio.I, [1, "caption"]), "frames": audio.COUNT}
            outputs = {
                "prefix": (audio.I, [1, "sequence"]),
                "prompt": (audio.I, [1, "text"]),
                "lyrics": (audio.I, [1, "lyric"]),
                "noise": audio.SONG,
                "draws": (audio.F, ["frames"]),
                "codes": audio.IDS,
            }
            audio._save_helper(
                Path(directory),
                "condition",
                _conditioning(ByteTokenizer(), 104, "C major", 42, 8192),
                inputs,
                outputs,
            )
            model = ReferenceEvaluator(str(Path(directory) / "condition.onnx"))
            caption = "Warm piano trio"

            def run(n):
                prefix, prompt, lyrics, noise, draws, codes = model.run(
                    None,
                    {
                        "tokens": np.asarray([list(caption.encode())], np.int64),
                        "frames": np.asarray([n], np.int64),
                    },
                )
                for tensor, text in zip(
                    (prefix, prompt, lyrics),
                    conditions(caption, 104, "C major", n / 25),
                    strict=True,
                ):
                    self.assertEqual(bytes(tensor[0].tolist()).decode(), text)
                self.assertEqual(noise.shape, (n, 128))
                self.assertEqual(codes.shape, (n,))
                self.assertEqual(draws.shape, (n,))
                return noise, draws

            short = run(64)
            long = run(4500)
            for a, b in zip(short, long, strict=True):
                np.testing.assert_array_equal(a, b[:64])

            from ace_music_generation import FIELD_SEPARATOR, _speech_processor

            score = "X:1\nK:C\nC D E F|"
            for language, words in [("zh", "[Verse]\n春天"), ("zxx", "[Intro]\n[Outro]")]:
                processor = _speech_processor(8192, ByteTokenizer(), 104, "C major", language, score)
                first, separator, last = processor["segments"]
                self.assertTrue(first["required"] and last["required"])
                self.assertEqual(separator["literal"], FIELD_SEPARATOR)
                self.assertEqual(last["field"], "instructions")
                self.assertIn("<|", last["forbidden"])
                audio._save_helper(
                    Path(directory), "song",
                    _conditioning(ByteTokenizer(), 104, "C major", 42, 8192,
                                  lyrics_language=language, score=score),
                    inputs, outputs,
                )
                song = ReferenceEvaluator(str(Path(directory) / "song.onnx"))
                ids = [*caption.encode(), 256, *words.encode()]
                result = song.run(None, {"tokens": np.asarray([ids], np.int64),
                                         "frames": np.asarray([64], np.int64)})
                expected = conditions(caption, 104, "C major", 64 / 25,
                                      lyrics=words, language=language, score=score)
                for tensor, text in zip(result[:3], expected, strict=True):
                    self.assertEqual(bytes(tensor[0].tolist()).decode(), text)
            with self.assertRaisesRegex(ValueError, "position tables"):
                _speech_processor(64, ByteTokenizer(), 104, "C major", "en", score)

    def publish(
        self, root, first=None, *, chunk=None, buffered=None, hops=1, startup=0, reuse_first=False, cache_encoders=False, protect=False, text_variants=None
    ):
        import yaml
        from ace_music_generation import _publish_variants

        catalogue = (
            Path(__file__).resolve().parents[1]
            / "examples/inference_metadata/catalogue"
        )
        package = yaml.safe_load(
            (catalogue / "27-ace-music-v1-flash-caption-to-audio.yaml").read_text()
        )
        import ace_music_audio_workflow as audio

        audio.audio_helpers(root, codec_chunk=audio.buffered_window({}, buffered))
        for key in set(audio.audio_models()) | {
            "lm_prelude",
            "lm_recurrent_block",
            "lm_coda",
        }:
            import onnx

            weight = onnx.numpy_helper.from_array(np.zeros(256, dtype=np.float32), "weight")
            graph = onnx.helper.make_graph([], key, [], [], initializer=[weight])
            onnx.save(onnx.helper.make_model(graph), root / f"{key}.onnx")
        _publish_variants(
            root,
            package,
            package["pipeline"]["additional_workflows"]["render_audio"],
            {},
            first,
            buffered_chunk_frames=buffered,
            stream_chunk_frames=chunk,
            stream_denoise_hops=hops,
            stream_startup_hops=startup,
            stream_reuse_first_window=reuse_first,
            stream_prevent_clipping=protect,
            text_variants=text_variants,
            cache_encoders=cache_encoders,
        )

    def test_stream_clipping_policy_is_explicit_and_scoped_to_streaming(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for enabled in (False, True):
                self.publish(root, protect=enabled)
                package = json.loads((root / "inference_metadata.yaml").read_text())[
                    "pipeline"
                ]
                stream = json.loads((root / "stream.yaml").read_text())["pipeline"][
                    "workflow"
                ]
                programs = package["additional_workflows"]
                for workflow in [stream, programs["stream_audio"]]:
                    media = workflow["outputs"]["audio"]["media"]
                    self.assertEqual(media.get("prevent_clipping", False), enabled)
                self.assertNotIn(
                    "prevent_clipping",
                    programs["render_audio"]["outputs"]["audio"]["media"],
                )

    def test_stream_prefix_and_tail_are_contiguous(self):
        for first, chunk, expected in [
            (None, None, 96), (None, 112, 80), (None, 64, 48), (None, 33, 33),
            (96, None, 96), (96, 112, 96), (33, 64, 33),
        ]:
            with self.subTest(first=first, chunk=chunk):
                self.check_stream_windows(first, chunk, expected)

    def test_denoise_releases_multiple_codec_hops_after_short_prefix(self):
        import ace_music_audio_workflow as audio

        for first, chunk, hops in [(48, 64, 2), (96, 128, 5), (128, 128, 7)]:
            with self.subTest(first=first, chunk=chunk, hops=hops):
                self.check_stream_windows(first, chunk, first, hops)
        for hops in [0, -1, 8]:
            with self.assertRaisesRegex(ValueError, f"stream-denoise-hops.*got {hops}"):
                audio.stream_geometry({}, None, denoise_hops=hops)

    def test_startup_hops_precede_grouped_denoising(self):
        import ace_music_audio_workflow as audio

        for first, chunk, hops, startup in [(80, 128, 2, 3), (48, 64, 4, 1), (64, 64, 3, 2)]:
            with self.subTest(first=first, chunk=chunk, hops=hops, startup=startup):
                self.check_stream_windows(first, chunk, first, hops, startup)
        for hops, startup in [(1, 2), (2, -1), (2, 2**63)]:
            with self.assertRaisesRegex(ValueError, "stream-startup-hops"):
                audio.stream_geometry({}, None, denoise_hops=hops, startup=startup)

    def test_stream_reuses_first_window_before_switching_both_stages(self):
        import ace_music_audio_workflow as audio

        for first, chunk, hops, startup in [(64, 128, 2, 5), (48, 96, 1, 1), (79, 128, 3, 2)]:
            with self.subTest(first=first, chunk=chunk, hops=hops, startup=startup):
                self.check_stream_windows(first, chunk, first, hops, startup, reuse_first=True)
        for first, startup in [(80, 0), (128, 2)]:
            with self.assertRaisesRegex(ValueError, "stream-reuse-first-window"):
                audio.stream_geometry({}, first, startup=startup, reuse_first=True)

    def check_stream_windows(self, first, chunk, expected, hops=1, startup=0, reuse_first=False):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.publish(root, first, chunk=chunk, hops=hops, startup=startup, reuse_first=reuse_first)
            chunk = chunk or 128
            first = expected
            stride = chunk - 32
            early = first - 32 if reuse_first else stride
            denoise_stride = stride * hops
            stream = json.loads((root / "stream.yaml").read_text())["pipeline"][
                "workflow"
            ]
            package = json.loads((root / "inference_metadata.yaml").read_text())[
                "pipeline"
            ]
            full = package["workflow"]
            resident = package["additional_workflows"][
                full["manifest"]["streaming_program"]
            ]
            self.assertEqual(stream["steps"], resident["steps"])
            self.assertEqual(
                full["steps"][-1]["steps"][0]["component"], "open_codec_window"
            )
            self.assertEqual(
                stream["steps"][-1]["steps"][0]["component"],
                "open_codec_window" if first == chunk == 128 else "stream_open_codec_window",
            )
            for key, component in stream["components"].items():
                self.assertEqual(full["components"][key], component)
            edges = stream["manifest"]["window_edges"]
            self.assertEqual(
                [(e["first"], e["stride"]) for e in edges],
                [(first + 16, denoise_stride), (first, stride)],
            )

            self.assertEqual(
                edges[0].get("startup"),
                {"advances": startup, "stride": early} if startup else None,
            )
            self.assertEqual(
                edges[1].get("startup"),
                {"advances": startup, "stride": early} if reuse_first else None,
            )

            def graph(step):
                name = step["component"]
                return ReferenceEvaluator(
                    str(root / stream["components"][name]["implementation"]["artifact"])
                )

            denoise, codec = stream["steps"][-2:]
            count = graph(stream["steps"][3])
            open_window = graph(denoise["steps"][0])
            open_codec = graph(codec["steps"][0])
            for size in (
                first - 1,
                first,
                first + 1,
                first + stride,
                first + stride + 1,
                first + stride + 16,
                first + stride + 17,
                first + denoise_stride + 16,
                first + denoise_stride + 17,
                first + startup * early,
                first + startup * early + 1,
                first + startup * early + 16,
                first + startup * early + 17,
                first + startup * early + denoise_stride + 16,
                first + startup * early + denoise_stride + 17,
                1,
                95,
                96,
                97,
                112,
                113,
                127,
                128,
                129,
                192,
                193,
                208,
                209,
                4500,
            ):
                with self.subTest(size=size):
                    ids = np.arange(size, dtype=np.int64)
                    song = np.broadcast_to(ids[:, None], (size, 128)).astype(np.float32)
                    _, windows, chunks = count.run(None, {"noise": song})
                    ends = [first + 16]
                    while ends[-1] < size:
                        ends.append(ends[-1] + (early if len(ends) <= startup else denoise_stride))
                    self.assertEqual(windows.item(), len(ends))
                    stable = 0
                    for i in range(windows.item()):
                        codes, _, _, rows, mask, _ = open_window.run(
                            None,
                            {
                                "codes": ids,
                                "noise": song,
                                "song": song,
                                "index": np.array([i], np.int64),
                            },
                        )
                        np.testing.assert_array_equal(codes, rows)
                        self.assertEqual(
                            rows[-1] + 1, min(size, ends[i])
                        )
                        if reuse_first and i <= startup and ends[i] <= size:
                            self.assertEqual(len(rows), first + 16)
                        self.assertEqual(rows[~mask[:, 0]][0], stable)
                        stable = size if rows[-1] + 1 == size else rows[-1] + 1 - 16
                    self.assertEqual(stable, size)
                    played = []
                    for i in range(chunks.item()):
                        latent, start, end = open_codec.run(
                            None, {"song": song, "index": np.array([i], np.int64)}
                        )
                        self.assertEqual(
                            latent[0, -1, 0] + 1,
                            min(size, first + min(i, startup) * early + max(0, i - startup) * stride),
                        )
                        if reuse_first:
                            width = first if i <= startup else chunk
                            self.assertEqual(latent.shape[1], min(size, width))
                        self.assertEqual(start.item() % 1920, 0)
                        self.assertEqual(end.item() % 1920, 0)
                        self.assertTrue(
                            0 <= start.item() < end.item() <= latent.shape[1] * 1920
                        )
                        played.extend(
                            latent[0, start.item() // 1920 : end.item() // 1920, 0]
                        )
                    np.testing.assert_array_equal(played, ids)

    def test_buffered_codec_window_leaves_streaming_schedule_independent(self):
        import ace_music_audio_workflow as audio

        with self.assertRaisesRegex(ValueError, "samples_per_latent"):
            audio.buffered_window({"samples_per_latent": 0}, 256)
        for invalid in (0, 32, 2**63):
            with self.assertRaisesRegex(ValueError, "buffered-chunk-frames"):
                audio.buffered_window({}, invalid)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.publish(root, first=128, buffered=256)
            song = np.zeros((4450, audio.LATENT_WIDTH), np.float32)
            for prefix, frames, calls in [("", 256, 20), ("stream_", 128, 47)]:
                plan = ReferenceEvaluator(str(root / f"{prefix}audio_plan.onnx"))
                self.assertEqual(plan.run(None, {"noise": song})[-1].item(), calls)
                window = ReferenceEvaluator(str(root / f"{prefix}open_codec_window.onnx"))
                latent, _, _ = window.run(None, {"song": song, "index": np.array([0], np.int64)})
                self.assertEqual(latent.shape[1], frames)

    def test_first_window_must_leave_room_for_overlap(self):
        import ace_music_audio_workflow as audio

        for chunk in (0, 32, 129):
            with self.assertRaisesRegex(
                ValueError, f"stream-chunk-frames.*got {chunk}"
            ):
                audio.pipeline_windows({}, None, {}, stream_chunk=chunk)
        with self.assertRaisesRegex(ValueError, "stream-first-frames.*at most 96"):
            audio.pipeline_windows({}, None, {}, 97, stream_chunk=96)
        for first in (0, 32, 129):
            with self.assertRaisesRegex(
                ValueError, f"stream-first-frames.*got {first}"
            ):
                audio.pipeline_windows({}, None, {}, first)

    def test_grouping_only_changes_the_inner_flow_schedule(self):
        import ace_music_audio_workflow as audio

        grouped = audio.audio_workflow(group_denoising=True)
        solver = grouped["steps"][3]["steps"][2]
        self.assertEqual(solver["iteration"].pop("locality_group"), "denoise")
        self.assertEqual(grouped, audio.audio_workflow())

    def test_encoder_cache_only_declared_for_rendering_programs(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.publish(root, cache_encoders=True)
            package = json.loads((root / "inference_metadata.yaml").read_text())[
                "pipeline"
            ]
            workflows = {"generate": package["workflow"]}
            for mode in ("stream", "codes", "continue_codes", "render"):
                workflows[mode] = json.loads((root / f"{mode}.yaml").read_text())[
                    "pipeline"
                ]["workflow"]
            programs = package["additional_workflows"]
            for mode, spec in [*workflows.items(), *programs.items()]:
                with self.subTest(mode=mode):
                    manifest = spec.get("manifest", {})
                    if mode in ("codes", "continue_codes"):
                        self.assertNotIn("exact_cache_components", manifest)
                    else:
                        self.assertEqual(
                            manifest["exact_cache_components"],
                            ["prompt_encoder", "lyrics_encoder"],
                        )

    def test_planning_variants_share_text_coda_without_identity_copies(self):
        import json
        from types import SimpleNamespace
        import onnx

        class Vocabulary:
            def get_vocab_size(self):
                return 32 + CODE_COUNT

            def token_to_id(self, text):
                if text in ("<|im_end|>", "<|endoftext|>"):
                    return 31 if text == "<|im_end|>" else 30
                return 32 + int(text[2:-2])

            def encode(self, text, *, add_special_tokens):
                return SimpleNamespace(ids=[17] if text == "</think>" else [3, 5, 7])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = (Vocabulary(), 42)
            with self.assertRaisesRegex(ValueError, "text_coda.onnx missing"):
                self.publish(root, text_variants=settings)
            logits = onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 1, 32])
            graph = onnx.helper.make_graph([], "text", [], [logits])
            onnx.save(onnx.helper.make_model(graph), root / "text_coda.onnx")
            self.publish(root, text_variants=settings)
            manifest = json.loads((root / "manifest.json").read_text())
            for name in ("plan", "abc", "planned"):
                self.assertIn(name, manifest["components"]["model"]["variants"])
                doc = json.loads((root / f"{name}.yaml").read_text())
                workflow = doc["pipeline"]["workflow"]
                expected = "lm_coda.onnx" if name == "planned" else "text_coda.onnx"
                self.assertEqual(workflow["components"]["lm_coda"]["implementation"]["artifact"], expected)
                self.assertEqual(workflow["state"]["sequence"]["initializer"], "request.input_ids")
                self.assertEqual(workflow["steps"][0]["inputs"], {"frames": "request.max_iterations"})
                self.assertEqual("lyric_ids" in workflow["inputs"], name == "planned")
                self.assertEqual(doc["package"]["tokenizer"]["artifacts"][0]["location"], "lm_tokenizer.json")

            planned = json.loads((root / "planned.yaml").read_text())["pipeline"]
            shared = planned["workflow"]
            from run_ace_music_planned import request_variates

            programs = planned["additional_workflows"]
            expected = ["plan", "abc", "sample_plan", "sample_abc", "sample_planned", "sample_codes", "render_audio"]
            codes, renderer = programs["sample_codes"], programs["render_audio"]
            self.assertEqual(codes["outputs"]["music_codes"]["contract"]["shape"], [1, "frames"])
            self.assertEqual(codes["steps"][:-2] + renderer["steps"], programs["sample_planned"]["steps"])
            self.assertFalse(codes["inputs"].keys() & renderer["inputs"].keys())
            self.assertFalse(codes["state"].keys() & renderer["state"].keys())
            self.assertEqual(shared["manifest"]["resident_programs"], expected)
            self.assertEqual(list(programs), expected)
            for name in ("plan", "abc", "planned"):
                program, values = request_variates(programs, name, 42, 7)
                supplied = programs[program]
                original = shared if name == "planned" else programs[name]
                self.assertEqual(supplied["steps"][1:], original["steps"][1:])
                self.assertEqual(supplied["steps"][0]["component"], "empty_codes")
                self.assertEqual(set(supplied["inputs"]) - set(original["inputs"]), set(values))
                for port in values:
                    self.assertEqual(supplied["inputs"][port]["source"], {"kind": "application", "name": port})
                artifact = shared["components"][original["steps"][0]["component"]]["implementation"]["artifact"]
                frames = {"frames": np.array([7], np.int64)}
                defaults = ReferenceEvaluator(str(root / artifact)).run(None, frames)
                empty, = ReferenceEvaluator(str(root / "empty_codes.onnx")).run(None, frames)
                expected_values = dict(zip(original["steps"][0]["outputs"], defaults, strict=True))
                np.testing.assert_array_equal(empty, expected_values["empty_codes"])
                _, other = request_variates(programs, name, 43, 7)
                for key, data in values.items():
                    np.testing.assert_array_equal(data, expected_values[key])
                    self.assertFalse(np.array_equal(data, other[key]))
            for seed in (-1, 2**64 - 1):
                with self.assertRaisesRegex(ValueError, "seed"):
                    request_variates(programs, "plan", seed, 7)
            with self.assertRaisesRegex(ValueError, "Re-export"):
                request_variates({}, "abc", 42, 7)
            registry = shared["components"]
            self.assertEqual(registry["text_coda"]["implementation"]["artifact"], "text_coda.onnx")
            for name in ("plan", "abc"):
                program = programs[name]
                self.assertNotIn("components", program)
                self.assertEqual(program["steps"][0]["component"], name + "_prefix")
                loop = program["steps"][1]
                calls = [step["component"] for step in loop["steps"] if step["kind"] == "invoke"]
                self.assertEqual(calls, ["lm_prelude", "lm_recurrent_block", "lm_recurrent_block",
                                         "text_coda", name + "_policy"])
                self.assertTrue(set(calls).issubset(registry))
                groups = program["serving"]["state_service"]["groups"]
                for key in ("coda_kv", "coda_ssm", "coda_conv"):
                    self.assertEqual(set(groups[key]["binding"]["port_templates"]), {"text_coda"})

            onnx.save(onnx.helper.make_model(graph), root / "stop_coda.onnx")
            with self.assertRaisesRegex(ValueError, "terminal and music rows"):
                self.publish(root, text_variants=settings)
            logits = onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 1, CODE_COUNT + 2])
            onnx.save(onnx.helper.make_model(onnx.helper.make_graph([], "stop", [], [logits])), root / "stop_coda.onnx")
            self.publish(root, text_variants=settings)
            pipeline = json.loads((root / "planned.yaml").read_text())["pipeline"]
            dynamic = pipeline["additional_workflows"]["sample_until_stop"]
            groups = dynamic["serving"]["state_service"]["groups"]
            for key in ("coda_kv", "coda_ssm", "coda_conv"):
                self.assertEqual(set(groups[key]["binding"]["port_templates"]), {"stop_coda"})
            self.assertEqual(dynamic["steps"][-2]["component"], "finished_row")
            self.assertEqual(dynamic["outputs"]["music_codes"]["contract"]["shape"], [1, "music_length"])
            fixed = pipeline["additional_workflows"]["sample_codes"]
            self.assertEqual(fixed["outputs"]["music_codes"]["contract"]["shape"], [1, "frames"])

    def test_continuation_preserves_explicit_branch_restrictions(self):
        import yaml
        from ace_music_generation import _continuation
        from build_ace_music_package_fixture import DEST

        doc = yaml.safe_load((DEST / "codes.yaml").read_text())
        workflow = doc["pipeline"]["workflow"]
        group = workflow["serving"]["state_service"]["groups"]["prelude_conv"]
        group["recovery"] = {"branch_access": "denied"}
        with tempfile.TemporaryDirectory() as directory:
            result = _continuation(Path(directory), workflow)
        copied = result["serving"]["state_service"]["groups"]["prelude_conv"]
        self.assertEqual(copied["recovery"]["branch_access"], "denied")
        self.assertEqual(group["recovery"]["branch_access"], "denied")

    def test_variants_use_the_same_graphs_and_transfer_code_rows(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.publish(root)
            manifest = json.loads((root / "manifest.json").read_text())
            variants = manifest["components"]["model"]["variants"]
            self.assertEqual(
                list(variants),
                ["generate", "codes", "render", "stream", "continue_codes"],
            )
            workflows = {}
            for name, spec in variants.items():
                self.assertEqual(spec["ep"], "CPUExecutionProvider")
                self.assertEqual(spec["variant_directory"], ".")
                info = spec["executor_info"]["nxrt"]
                doc = json.loads((root / info["inference_metadata"]).read_text())
                count = {
                    "generate": 8,
                    "stream": 8,
                    "codes": 3,
                    "render": 5,
                    "continue_codes": 3,
                }[name]
                self.assertEqual(
                    doc["hardware_requirements"]["weight_memory_mb"], count / 1024
                )
                workflows[name] = doc["pipeline"]["workflow"]
            continuation = workflows["continue_codes"]
            for group in continuation["serving"]["state_service"]["groups"].values():
                self.assertEqual(group["recovery"]["branch_access"], "allowed")
                for templates in group["binding"]["port_templates"].values():
                    for port in templates:
                        self.assertEqual(port["scope"], "session")
                        self.assertEqual(port["release_boundary"], "session")
            for key in ("lm_prelude", "lm_recurrent_block", "lm_coda", "token_policy"):
                self.assertEqual(
                    continuation["components"][key],
                    workflows["codes"]["components"][key],
                )
            draws = np.arange(7, dtype=np.float32) / 7
            rotate = ReferenceEvaluator(str(root / "select_draws.onnx"))
            for offset in (0, 2, -1, 15):
                (selected,) = rotate.run(
                    None, {"draws": draws, "offset": np.array([offset], np.int64)}
                )
                np.testing.assert_array_equal(selected, np.roll(draws, -offset))
            prefix = ReferenceEvaluator(str(root / "score_prefix.onnx"))
            (row,) = prefix.run(
                None,
                {
                    "codes": np.array([1, 0, 3, 0, 0], np.int64),
                    "index": np.array([3], np.int64),
                },
            )
            np.testing.assert_array_equal(row, [[1, 0, 3]])
            full = workflows["generate"]
            stream = workflows["stream"]
            for key, component in stream["components"].items():
                self.assertEqual(full["components"][key], component)
            for name in ("generate", "stream", "codes"):
                self.assertEqual(
                    workflows[name]["manifest"]["prefill_cache_components"],
                    ["lm_prelude", "lm_recurrent_block", "lm_coda"],
                )
            entry = full["manifest"]["streaming_program"]
            programs = json.loads((root / "inference_metadata.yaml").read_text())[
                "pipeline"
            ]["additional_workflows"]
            self.assertEqual(
                set(full["manifest"]["resident_programs"]),
                {"codes", "render", "render_audio"},
            )
            for name in full["manifest"]["resident_programs"]:
                self.assertNotIn("components", programs[name])
                if name in ("codes", "render"):
                    self.assertEqual(programs[name]["steps"], workflows[name]["steps"])
            for name in ("codes", entry):
                self.assertEqual(
                    programs[name]["manifest"]["prefill_cache_components"],
                    full["manifest"]["prefill_cache_components"],
                )
            for name in ("render", "render_audio"):
                self.assertNotIn("prefill_cache_components", programs[name]["manifest"])
            for spec in [*workflows.values(), *programs.values()]:
                self.assertNotIn("exact_cache_components", spec.get("manifest", {}))
            self.assertNotIn("components", programs[entry])
            self.assertEqual(programs[entry]["steps"], stream["steps"])
            self.assertEqual(
                [e["cell"] for e in stream["manifest"]["window_edges"]],
                ["music_codes", "song"],
            )
            self.assertEqual(
                [
                    (edge["first"], edge["stride"])
                    for edge in stream["manifest"]["window_edges"]
                ],
                [(112, 96), (96, 96)],
            )
            self.assertIn("stream_open_codec_window", full["components"])
            self.assertNotIn("lm_coda", workflows["render"]["components"])
            self.assertNotIn("audio_decoder", workflows["codes"]["components"])
            adapter = full["components"]["speech_text_assembly"]
            processor = json.loads(
                (root / adapter["implementation"]["artifact"]).read_text()
            )
            self.assertEqual(processor["segments"], [{"field": "input"}])
            for name, component in full["components"].items():
                if name in {
                    "speech_text_assembly",
                    "stream_audio_plan",
                    "stream_open_denoise_window",
                    "stream_open_codec_window",
                }:
                    for variant in ("codes", "render"):
                        self.assertNotIn(name, workflows[variant]["components"])
                    continue
                consumers = [
                    w["components"][name]
                    for w in (workflows["render"], workflows["codes"])
                    if name in w["components"]
                ]
                self.assertTrue(consumers)
                self.assertTrue(all(c == component for c in consumers))
            codes = np.arange(4500, dtype=np.int64)
            (row,) = ReferenceEvaluator(str(root / "code_row.onnx")).run(
                None, {"codes": codes}
            )
            restored, frames = ReferenceEvaluator(str(root / "unpack_codes.onnx")).run(
                None, {"row": row}
            )
            np.testing.assert_array_equal(restored, codes)
            np.testing.assert_array_equal(frames, [4500])


class PackageFixtureTest(unittest.TestCase):
    def test_native_fixture_tracks_variant_publisher(self):
        import json

        import onnx
        import yaml
        from build_ace_music_package_fixture import DEST, build

        def contents(path):
            if path.suffix == ".textproto":
                # Compare the executable graph, excluding producer annotations.
                return onnx.load(path, format="textproto").graph
            if path.suffix == ".yaml":
                return yaml.safe_load(path.read_text())
            return json.loads(path.read_text())

        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory)
            build(generated)
            self.assertEqual(
                {p.name for p in generated.iterdir()},
                {p.name for p in DEST.iterdir()},
            )
            for path in generated.iterdir():
                with self.subTest(artifact=path.name):
                    self.assertEqual(
                        contents(path),
                        contents(DEST / path.name),
                        "Regenerate with python scripts/build_ace_music_package_fixture.py",
                    )


class DraftGraphTest(FloatWorkflowTest):
    def test_taps_distinguish_repeated_visits(self):
        from ace_music_dspark import target_taps

        spec = {"target_layer_ids": [1, 2, 4, 6, 7], "num_target_layers": 8}
        self.assertEqual(target_taps(spec, [2, 2, 2], 2), [
            ("prelude", 0, "tap.1"), ("recurrent", 0, "tap.0"),
            ("recurrent", 1, "tap.0"), ("coda", 0, "tap.0"), ("coda", 0, "tap.1"),
        ])
        with self.assertRaisesRegex(ValueError, "target visits"):
            target_taps(spec, [2, 2, 2], 1)
        spec["target_layer_ids_by_depth"] = {"1": [0, 1, 3, 4, 5]}
        self.assertEqual(target_taps(spec, [2, 2, 2], 1)[2], ("recurrent", 0, "hidden"))
        for bad in [[1], [1, 2, 3, 4, 6], [1, 2, 3, 4, 4], [False, 1, 2, 3, 4]]:
            spec["target_layer_ids_by_depth"]["1"] = bad
            with self.assertRaisesRegex(ValueError, "target_layer_ids"):
                target_taps(spec, [2, 2, 2], 1)

    def test_speculative_visits_commit_after_decision_with_independent_state(self):
        from unittest.mock import patch
        import ace_music_speculative as spec

        def component(directory, name):
            def ports(inputs, outputs):
                cache = ("float32", [1, 1, "past", 2])
                return spec.audio._component(name, {k: cache for k in inputs}, {k: cache for k in outputs})

            if name.startswith("commit_"):
                return ports(["present_key", "rejected"], ["past_key"])
            fixed = {
                "token_policy": (["logits", "codes", "draws", "index"], ["updated", "token", "accepted_len", "active"]),
                "verify_policy": (["proposals", "proposal_probs", "proposal_ids", "logits"], ["rejected", "accepted_len", "updated", "cursor", "token", "active"]),
                "prefix_positions": (["prefix"], ["positions"]),
                "draft_append": (["positions", "recurrent.1.hidden"], ["key.0"]),
                "draft_propose": (["past.key.0", "anchor"], ["input_ids", "proposals", "proposal_ids", "proposal_probs"]),
                "draft_extend": (["past.key.0", "accepted_len", "recurrent.1.hidden"], ["key.0"]),
            }
            if name in fixed:
                return ports(*fixed[name])
            args, results = {
                "prelude": (["input_ids"], ["hidden", "init_state"]),
                "recurrent_block": (["prelude_write", "state_in"], ["hidden"]),
                "coda": (["hidden"], ["logits"]),
            }[name.split("_", 1)[1]]
            return ports([*args, "past_key"], [*results, "present_key"])

        root = {"inputs": {}, "outputs": {"audio": {}}, "state": {"sequence": {"initializer": "prefix"}}, "components": {}, "steps": [{}, {}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(spec, "_component", component):
            graph = spec.workflow(Path(tmp), root, 2)
        loop = graph["steps"][-1]
        next_values = {item["cell"]: item["next"] for item in loop["carried"]}
        self.assertEqual(len(next_values), len(loop["carried"]))
        for i in range(2):
            key = f"cache.recurrent.{i}.past_key"
            self.assertEqual(graph["state"][key]["initializer"], f"prefill.recurrent.{i}.present_key")
            self.assertEqual(next_values[key], f"commit.recurrent.{i}.past_key")
        available = {"draws", *graph["state"]}
        for step in loop["steps"]:
            self.assertTrue(set(step["inputs"].values()) <= available, step)
            available.update(step["outputs"].values())
        self.assertEqual(loop["steps"][-1]["inputs"]["accepted_len"], "decision.accepted_len")
        self.assertEqual(loop["steps"][-1]["inputs"]["recurrent.1.hidden"], "verify.recurrent.1.hidden")

    def test_parallel_block_matches_dense_reference(self):
        self._check_parallel_block("qwen3", 0)

    def test_offset_norm_block_matches_dense_reference(self):
        self._check_parallel_block("qwen3_5", 1)

    def _check_parallel_block(self, model_type, offset):
        import ace_music_dspark as draft
        import onnx
        import onnx_ir as ir

        cfg = dict(
            hidden_size=4, intermediate_size=5, num_attention_heads=2, num_key_value_heads=1,
            model_type=model_type, head_dim=2, num_hidden_layers=1, block_size=3, mask_token_id=7, markov_rank=2,
            vocab_size=11, rms_norm_eps=1e-6, attention_bias=False, hidden_act="silu",
            rope_parameters={"rope_theta": 10000, "rope_type": "default"},
            layer_types=["full_attention"], markov_head_type="vanilla",
        )
        rng = np.random.default_rng(42)
        layer = "layers.0."
        a = layer + "self_attn."
        m = layer + "mlp."
        weights = {
            "fc": (4, 8), "hidden_norm": (4,), "norm": (4,),
            "embed_tokens": (11, 4), "lm_head": (11, 4),
            "markov_head.markov_w1": (11, 2), "markov_head.markov_w2": (11, 2),
            layer + "input_layernorm": (4,), layer + "post_attention_layernorm": (4,),
            a + "k_proj": (2, 4), a + "v_proj": (2, 4), a + "q_proj": (4, 4),
            a + "o_proj": (4, 4), a + "q_norm": (2,), a + "k_norm": (2,),
            m + "gate_proj": (5, 4), m + "up_proj": (5, 4), m + "down_proj": (4, 5),
        }
        w = {name: rng.normal(0, 0.3, size).astype("f") for name, size in weights.items()}

        def tensor(name, rows):
            x = w[name.removesuffix(".weight")]
            return ir.tensor(x if rows is None else x[rows])

        def norm(x, name):
            return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6) * (w[name] + offset)

        def rotary(x, pos, kind):
            x = norm(x, a + kind + "_norm")
            phase = pos[:, None, :, None]
            other = np.stack([-x[..., 1], x[..., 0]], axis=-1)
            return x * np.cos(phase) + other * np.sin(phase)

        with tempfile.TemporaryDirectory() as directory:
            taps = [("prelude", 0, "tap.0"), ("recurrent", 1, "hidden")]
            def greedy(op, row, codes, index, draws):
                local = op.Reshape(op.ArgMax(row, axis=-1, keepdims=0), [1])
                q = op.Expand([1.0], [1])
                return op.Unsqueeze(op.Add(local, [4]), [0]), op.ScatterElements(codes, index, local), local, q

            draft.export_graphs(directory, cfg, taps, slice(4, 9), 16, tensor, sample=greedy, sample_history=0)

            def run(name, **inputs):
                artifact = "stop_draft_propose" if name == "propose_stop" else f"draft_{name}"
                return ReferenceEvaluator(str(Path(directory) / f"{artifact}.onnx")).run(None, inputs)

            features = rng.normal(size=(2, 2, 8)).astype("f")
            pos = np.array([[0, 1], [2, 3]], np.int64)
            k, v = run("append", positions=pos, **{
                "prelude.0.tap.0": features[..., :4], "recurrent.1.hidden": features[..., 4:]
            })
            h = norm(norm(features @ w["fc"].T, "hidden_norm"), layer + "input_layernorm")
            expected_k = rotary((h @ w[a + "k_proj"].T)[:, None], pos, "k")
            expected_v = (h @ w[a + "v_proj"].T)[:, None]
            np.testing.assert_allclose(k, expected_k, atol=2e-6)
            np.testing.assert_allclose(v, expected_v, atol=2e-6)

            ids = np.array([[2, 7, 7], [3, 7, 7]], np.int64)
            positions = np.array([[2, 3, 4], [4, 5, 6]], np.int64)
            base, = run("block", anchor=ids[:, :1], positions=positions, **{"key.0": k, "value.0": v})
            hidden = norm(w["embed_tokens"][ids], "hidden_norm")
            x = norm(hidden, layer + "input_layernorm")
            q = rotary((x @ w[a + "q_proj"].T).reshape(2, 3, 2, 2).swapaxes(1, 2), positions, "q")
            key = rotary((x[:, :1] @ w[a + "k_proj"].T)[:, None], positions[:, :1], "k")
            value = (x[:, :1] @ w[a + "v_proj"].T)[:, None]
            scores = q @ np.concatenate([expected_k, key], axis=2).swapaxes(-1, -2) / np.sqrt(2)
            probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
            context = probs @ np.concatenate([expected_v, value], axis=2)
            hidden += context.swapaxes(1, 2).reshape(2, 3, 4) @ w[a + "o_proj"].T
            x = norm(hidden, layer + "post_attention_layernorm")
            gate = x @ w[m + "gate_proj"].T
            hidden += (gate / (1 + np.exp(-gate)) * (x @ w[m + "up_proj"].T)) @ w[m + "down_proj"].T
            expected = norm(hidden, "norm") @ w["lm_head"][4:9].T
            np.testing.assert_allclose(base, expected, atol=3e-6)
            previous = ids[:, :1]
            sequence = [previous[0, 0]]
            for i in range(3):
                scores, = run("condition", previous=previous, base=base[:, i:i+1])
                bias = w["markov_head.markov_w1"][previous] @ w["markov_head.markov_w2"][4:9].T
                np.testing.assert_allclose(scores, expected[:, i:i+1] + bias, atol=3e-6)
                previous = scores.argmax(axis=-1) + 4
                sequence.append(previous[0, 0])

            history = {"past.key.0": k[:1], "past.value.0": v[:1]}
            for frames in (2, 3, 5):
                proposed, verify, support, probs = run(
                    "propose", **history, anchor=ids[:1, :1], index=np.array([1], np.int64),
                    codes=np.zeros(frames, np.int64), draws=np.zeros(frames, np.float32),
                )
                np.testing.assert_array_equal(proposed, sequence[1:frames-1])
                np.testing.assert_array_equal(verify, [sequence[:frames-1]])
                np.testing.assert_array_equal(support[:-1, 0], proposed - 4)
                np.testing.assert_array_equal(probs[:-1], 1)
                np.testing.assert_array_equal(probs[-1], 0)

            for count in (1, 2):
                extended = run("extend", accepted_len=np.array([count], np.int64), **history, **{
                    "prelude.0.tap.0": features[:1, :, :4], "recurrent.1.hidden": features[:1, :, 4:]
                })
                delta = run("append", positions=positions[:1, :count], **{
                    "prelude.0.tap.0": features[:1, :count, :4], "recurrent.1.hidden": features[:1, :count, 4:]
                })
                for old, accepted, actual in zip((k, v), delta, extended, strict=True):
                    np.testing.assert_allclose(actual, np.concatenate([old[:1], accepted], axis=2), atol=2e-6)

            for width in (1, 2):
                draft.export_graphs(
                    directory, cfg, taps, slice(4, 9), 16, tensor, sample=greedy, sample_history=0,
                    draft_width=width,
                )
                short, = run("block", anchor=ids[:, :1], positions=positions[:, :width],
                             **{"key.0": k, "value.0": v})
                np.testing.assert_allclose(short, base[:, :width], atol=2e-6)
                proposed, verify, support, probs = run(
                    "propose", **history, anchor=ids[:1, :1], index=np.array([1], np.int64),
                    codes=np.zeros(5, np.int64), draws=np.zeros(5, np.float32),
                )
                np.testing.assert_array_equal(proposed, sequence[1:width + 1])
                np.testing.assert_array_equal(verify, [sequence[:width + 1]])
                np.testing.assert_array_equal(support[:-1, 0], proposed - 4)
                np.testing.assert_array_equal(probs[:, 0], [1] * width + [0])

            def stop_weights(name, rows):
                if name == "lm_head.weight":
                    return ir.tensor(np.zeros_like(w["lm_head"])[rows])
                if name == "markov_head.markov_w1.weight":
                    return ir.tensor(np.ones_like(w["markov_head.markov_w1"]))
                if name == "markov_head.markov_w2.weight":
                    # Control 2 is not a stop. Terminal 3 beats music token 7.
                    value = np.zeros_like(w["markov_head.markov_w2"])
                    value[[2, 3, 7]] = [[30, 30], [20, 20], [10, 10]]
                    return ir.tensor(value[rows])
                return tensor(name, rows)

            def greedy_stop(op, row, codes, index, draws):
                choice = op.Reshape(op.ArgMax(row, axis=-1, keepdims=0), [1])
                token = op.Gather([1, 3, 4, 5, 6, 7, 8], choice)
                local = op.Sub(choice, [2])
                return op.Unsqueeze(token, [0]), op.ScatterElements(codes, index, local), local, op.Expand([1.0], [1])

            draft.export_graphs(
                directory, cfg, taps, slice(4, 9), 16, stop_weights,
                sample=greedy, sample_history=0, stop_rows=(1, 3), stop_sample=greedy_stop,
            )
            shared, = run("features", **history, anchor=ids[:1, :1])
            for head in ("draft_propose", "stop_draft_propose"):
                graph = onnx.load(Path(directory) / f"{head}.onnx", load_external_data=False).graph
                self.assertEqual({v.name for v in graph.input}, {"features", "anchor", "codes", "index", "draws"})
                self.assertFalse(any(w.name.startswith(("layers.", "embed_tokens.")) for w in graph.initializer))
            for enabled, expected_id, local_id in [(False, 7, 3), (True, 3, -1)]:
                proposed, verify, support, probs = run(
                    "propose" if not enabled else "propose_stop", features=shared, anchor=ids[:1, :1],
                    index=np.array([1], np.int64), codes=np.zeros(5, np.int64), draws=np.zeros(5, np.float32),
                )
                np.testing.assert_array_equal(proposed, [expected_id] * 3)
                np.testing.assert_array_equal(verify[0, 1:], proposed)
                np.testing.assert_array_equal(support[:-1, 0], [local_id] * 3)
                np.testing.assert_array_equal(probs[:, 0], [1, 1, 1, 0])

            # Compare compact proposals to the unrestricted scorer with
            # a mask outside the codebook and anchors at both boundaries.
            for stops in ((), (1, 3)):
                baseline = []
                for compact in (False, True):
                    draft.export_graphs(
                        directory, dict(cfg, mask_token_id=10), taps, slice(4, 9), 16, tensor,
                        sample=greedy, sample_history=0, stop_rows=stops,
                        stop_sample=greedy_stop if stops else None, music_only_proposals=compact,
                    )
                    start = (1 if stops else 4) if compact else 0
                    stage = "features" if stops else "propose"
                    graph = ir.load(Path(directory) / f"draft_{stage}.onnx").graph
                    np.testing.assert_array_equal(
                        graph.initializers["embed_tokens.weight"].const_value.numpy(), w["embed_tokens"][start:]
                    )
                    for head in (("draft_propose", "stop_draft_propose") if stops else ("draft_propose",)):
                        graph = ir.load(Path(directory) / f"{head}.onnx").graph
                        end = 9 if compact else 11
                        np.testing.assert_array_equal(
                            graph.initializers["markov_head.markov_w1.weight"].const_value.numpy(),
                            w["markov_head.markov_w1"][start:end],
                        )
                    results = []
                    for token in (4, 8):
                        anchor = np.array([[token]], np.int64)
                        inputs = history
                        if stops:
                            features, = run("features", **history, anchor=anchor)
                            results.append(features)
                            inputs = {"features": features}
                        for head in (("propose", "propose_stop") if stops else ("propose",)):
                            results.extend(run(
                                head, **inputs, anchor=anchor, index=np.array([1], np.int64),
                                codes=np.zeros(5, np.int64), draws=np.zeros(5, np.float32),
                            ))
                    if compact:
                        for got, want in zip(results, baseline, strict=True):
                            np.testing.assert_array_equal(got, want)
                    baseline = results

            angles = np.arange(16, dtype=np.float32)[:, None]
            for dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
                def low_precision(name, rows, dtype=dtype):
                    return ir.tensor(tensor(name, rows).numpy().astype(dtype.numpy()))

                draft.export_graphs(directory, cfg, taps, slice(4, 9), 16, low_precision, sample=greedy, sample_history=0)
                for stage in ("append", "block", "extend", "propose"):
                    graph = ir.load(Path(directory) / f"draft_{stage}.onnx").graph
                    rotations = [n for n in graph if n.op_type == "RotaryEmbedding"]
                    self.assertTrue(rotations, stage)
                    for rotation in rotations:
                        for value, fn in zip(rotation.inputs[1:3], (np.cos, np.sin), strict=True):
                            literal = value.producer()
                            self.assertEqual(literal.op_type, "Constant")
                            table = literal.attributes["value"].as_tensor()
                            self.assertEqual(table.dtype, dtype)
                            np.testing.assert_array_equal(table.numpy(), fn(angles).astype(dtype.numpy()))

            for override, message in (
                ({"model_type": None}, "model_type"),
                ({"model_type": "unknown"}, "model_type"),
                ({"enable_qwen35_gated_q_proj": True}, "ungated"),
                ({"model_type": "qwen3_5", "rope_parameters": {
                    **cfg["rope_parameters"], "partial_rotary_factor": 0.25,
                }}, "full-width"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    draft.export_graphs(directory, {**cfg, **override}, taps, slice(4, 9), 16, tensor)

            for invalid in (0, -1, 4, True):
                with self.assertRaisesRegex(ValueError, "draft width"):
                    draft.export_graphs(directory, cfg, taps, slice(4, 9), 16, tensor, draft_width=invalid)
            with self.assertRaisesRegex(ValueError, "sample_history"):
                draft.export_graphs(directory, cfg, taps, slice(4, 9), 16, tensor, sample=greedy)


class PrefixCommitTest(FloatWorkflowTest):
    def test_recurrent_templates_follow_both_state_ports_per_layer(self):
        import onnx
        from ace_music_generation import _bind_state_precision

        types = onnx.TensorProto

        def port(name, dtype):
            return onnx.helper.make_tensor_value_info(name, dtype, [1, 2, 3])

        dtypes = [types.BFLOAT16, types.FLOAT16, types.BFLOAT16, types.FLOAT]
        graph = onnx.helper.make_graph([], "states",
            [port(f"past.{i}", dt) for i, dt in enumerate(dtypes)],
            [port(f"next.{i}", dt) for i, dt in enumerate(dtypes)])
        template = {"input": "past.{layer}", "output": "next.{layer}",
                    "layers": {"kind": "explicit", "indices": list(range(4))},
                    "contract": {"dtype": "float32", "shape": [1, 2, 3]}}
        ports = {"model": [template]}
        groups = {"memory": {"binding": {"kind": "recurrent", "port_templates": ports}}}
        _bind_state_precision(groups, "model", graph)
        self.assertEqual([(p["contract"]["dtype"], p["layers"]["indices"]) for p in ports["model"]],
                         [("bfloat16", [0, 2]), ("float16", [1]), ("float32", [3])])
        with self.assertRaisesRegex(ValueError, "match the empty seed"):
            _bind_state_precision({"kv": {"binding": {"kind": "full_attention", "port_templates": {"model": [template]}}}},
                                  "model", graph)
        graph.output[0].type.tensor_type.elem_type = types.FLOAT
        with self.assertRaisesRegex(ValueError, r"model.*past\.0.*next\.0"):
            _bind_state_precision(groups, "model", graph)

    def test_batched_rejection_and_next_step_match_sequential_state(self):
        import onnx
        import onnx_ir as ir
        from onnxscript import GraphBuilder
        from onnx_verify import prefix_commit

        graph = ir.Graph([], [], nodes=[], opset_imports={"": 29}, name="hybrid")
        gb = GraphBuilder(graph)

        def port(name, shape):
            return gb.input(name, dtype=ir.DataType.FLOAT, shape=shape)

        x = port("x", [1, "sequence", 2])
        decay = port("decay", [1, "sequence", 1])
        beta = port("beta", [1, "sequence", 1])
        conv = port("conv", [1, 2, 3])
        state = port("state", [1, 1, 2, 2])
        k = port("k", [1, 1, "past", 2])
        v = port("v", [1, 1, "past", 2])
        op = gb.op
        weight = op.Constant(value=ir.tensor(np.arange(8, dtype=np.float32).reshape(2, 1, 4) / 16))
        convolved, history = op.CausalConvWithState(op.Transpose(x, perm=[0, 2, 1]), weight, None, conv,
                                                   _outputs=2)
        y = op.Transpose(convolved, perm=[0, 2, 1])
        hidden, ssm = op.LinearAttention(x, y, x, state, decay, beta, q_num_heads=1, kv_num_heads=1,
                                         update_rule="gated_delta", _outputs=2)
        q = op.Unsqueeze(hidden, [1])
        output, key, value = op.Attention(q, op.Unsqueeze(x, [1]), op.Unsqueeze(y, [1]), None, k, v,
                                          is_causal=1, _outputs=3)
        pairs = [(conv, history), (state, ssm), (k, key), (v, value)]
        for past, present in pairs:
            present.type = past.type
            present.shape = ir.Shape([1, 1, "total", 2]) if past in (k, v) else past.shape
            gb.add_output(present, "next_" + past.name)
        output.type = x.type
        output.shape = ir.Shape([1, 1, "sequence", 2])
        gb.add_output(output, "output")

        def runner(model):
            proto = ir.to_proto(model)
            onnx.checker.check_model(proto, full_check=True)
            reference = ReferenceEvaluator(proto)

            def run(**feeds):
                return dict(zip(reference.output_names, reference.run(None, feeds), strict=True))
            return run

        # Capture an independent one-token oracle before rewriting the verifier.
        decode = runner(ir.Model(graph, ir_version=14))
        commit = prefix_commit(graph, pairs)
        self.assertEqual([value.name for value in graph.outputs], [
            "trace.next_conv", "trace.next_state", "next_k", "next_v", "output",
        ])
        target = runner(ir.Model(graph, ir_version=14))
        select = runner(commit)
        rng = np.random.default_rng(1)
        initial = {p.name: rng.normal(size=[d if isinstance(d, int) else 2 for d in p.shape]).astype(np.float32)
                   for p, _ in pairs}
        data = rng.normal(size=(1, 5, 2)).astype(np.float32)

        def visit(cache, tokens, run=decode):
            shape = (*tokens.shape[:2], 1)
            return run(**cache, x=tokens, decay=np.full(shape, -0.2, np.float32),
                       beta=np.full(shape, 0.7, np.float32))

        block = visit(initial, data[:, :4], target)
        serial = initial
        for keep in range(1, 5):
            step = visit(serial, data[:, keep - 1:keep])
            serial = {p.name: step[o.name] for p, o in pairs}
            committed = select(rejected=np.array([4 - keep], np.int64),
                               **{i.name: block[i.name] for i in commit.graph.inputs if i.name != "rejected"})
            for name in serial:
                np.testing.assert_allclose(committed[name], serial[name], rtol=1e-6, atol=1e-6)
            # Use a replacement token independent of every rejected suffix.
            np.testing.assert_allclose(visit(committed, data[:, 4:])["output"],
                                       visit(serial, data[:, 4:])["output"], rtol=1e-6, atol=1e-6)

    def test_commit_keeps_exact_rows_in_every_cache(self):
        import onnx
        import onnx_ir as ir
        from onnxscript import GraphBuilder
        from onnx_verify import prefix_commit

        graph = ir.Graph([], [], nodes=[], opset_imports={"": 29}, name="verify")
        builder = GraphBuilder(graph)
        pairs = []

        def state(kind, shape, slot, *, swapped=False):
            past = builder.input("past_" + kind, dtype=ir.DataType.FLOAT, shape=shape)
            inputs = [None] * 6
            inputs[0] = builder.input("x_" + kind, dtype=ir.DataType.FLOAT, shape=[2, 3, 4])
            inputs[slot + 3 if kind == "Attention" else 3] = past
            node = ir.node(kind, inputs, num_outputs=slot + 1)
            graph.append(node)
            present = node.outputs[slot]
            present.name = "next_" + kind
            present.type = ir.TensorType(ir.DataType.FLOAT)
            present.shape = ir.Shape(shape)
            pairs.append((inputs[0] if swapped else past, present))

        state("LinearAttention", [2, 1, 2, 3], 1)
        state("CausalConvWithState", [2, 3, 3], 1)
        state("Attention", [2, 1, "total", 2], 2)
        model = ir.serde.serialize_model(prefix_commit(graph, pairs))
        onnx.checker.check_model(model, full_check=True)
        run = ReferenceEvaluator(model)
        trajectory = np.arange(48, dtype=np.float32).reshape(2, 4, 1, 2, 3)
        history = np.arange(42, dtype=np.float32).reshape(2, 3, 7)
        kv = np.arange(40, dtype=np.float32).reshape(2, 1, 10, 2)
        for keep in range(1, 5):
            ssm, conv, cache = run.run(None, {
                "rejected": np.array([4 - keep], dtype=np.int64),
                "trace.next_LinearAttention": trajectory,
                "trace.next_CausalConvWithState": history,
                "next_Attention": kv,
            })
            np.testing.assert_array_equal(ssm, trajectory[:, keep - 1])
            np.testing.assert_array_equal(conv, history[:, :, keep:keep + 3])
            np.testing.assert_array_equal(cache, kv[:, :, :6 + keep])
        state("Attention", [2, 1, "total", 2], 1, swapped=True)
        with self.assertRaisesRegex(ValueError, "attention cache"):
            prefix_commit(graph, pairs[-1:])
