//! Native CPU end-to-end coverage with checked-in ONNX IR 14 / opset 29 fixtures
//! modeled on `ACE-Music/ACE-Music-V1-Flash`:
//! - Looped Qwen3.5 transformer (`lm_prelude` -> shared `lm_recurrent_block` x 2 passes
//!   with exact `orthoinj` boundary injection and independent per-pass hybrid KV / SSM /
//!   causal conv state groups -> `lm_coda`).
//! - Overlapping streaming window trigger (`window_gate` -> `Branch` with zero-copy no-op
//!   false arm -> nested 4-step Flow-Matching `dit_step` loop -> EAR-VAE2 SnakeBeta +
//!   ConvTranspose stereo 48 kHz `audio_decoder` emitting streaming PCM via `mode: append`).
//! - Named audio workflow owning window overlap and PCM publication.

use std::path::{Path, PathBuf};

use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest,
};
use nxrt_model_io::Value;

#[derive(serde::Deserialize)]
struct ReferenceParity {
    tokens: Vec<i64>,
    pcm: Vec<f32>,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(name)
}

fn music_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ace-music")
}

fn native_cpu_config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    }
}

#[test]
fn authored_audio_workflow_preserves_overlap_and_emits_each_sample_once() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&fixture("ace_music_audio"), native_cpu_config())?;

    // Three denoising windows and several codec windows, including an
    // end-aligned one. A second, short invocation must reset the state.
    for frames in [1_281, 7] {
        let mut codes = vec![1; frames];
        if frames > 1_024 {
            codes[512] = 2;
            codes[1_024] = 3;
        }
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("prompt_ids", Value::from_slice_i64(&[1, 2], &[1, 2])?)
                .with_input("lyric_ids", Value::from_slice_i64(&[3], &[1, 1])?)
                .with_input(
                    "music_codes",
                    Value::from_slice_i64(&codes, &[frames as i64])?,
                )
                .with_input(
                    "noise",
                    Value::from_slice_f32(&vec![0.0; frames * 128], &[frames as i64, 128])?,
                );
        let output = engine.run_named_pipeline_outputs(Some("render_audio"), request)?;
        let pcm = output.aggregate("audio").expect("buffered PCM output");
        assert_eq!(pcm.shape(), &[1, 2, (frames * 2) as i64]);
        let samples = pcm.to_vec_f32()?;
        let (left, right) = samples.split_at(frames * 2);
        for (i, (&l, &r)) in left.iter().zip(right).enumerate() {
            let expected = match i / 2 {
                0..752 => -1.5,
                752..1_264 => -2.5,
                _ => -3.5,
            };
            assert!((l - expected).abs() < 1e-5, "left sample {i}: {l}");
            assert!((r + expected).abs() < 1e-5, "right sample {i}: {r}");
        }
    }
    Ok(())
}

type Song = (Vec<i64>, Vec<i64>, Vec<f32>);

fn assert_pcm_replay(actual: &[f32], expected: &[f32]) {
    // Linux x86_64 replays differ by ~1e-9 on this fixture. Keep a much
    // tighter bound than the independent ReferenceEvaluator comparison.
    assert_eq!(actual.len(), expected.len());
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 1e-8, "PCM sample {index}: {a} vs {b}");
    }
}

fn assert_song_replay(actual: &Song, expected: &Song) {
    assert_eq!(actual.0, expected.0);
    assert_eq!(actual.1, expected.1);
    assert_pcm_replay(&actual.2, &expected.2);
}

fn run_song(engine: &mut Engine, max_tokens: usize) -> anyhow::Result<Song> {
    run_conditioned_song(engine, max_tokens, [2, 4, 6, 8])
}

fn run_conditioned_song(
    engine: &mut Engine,
    max_tokens: usize,
    ids: [i64; 4],
) -> anyhow::Result<Song> {
    let mut gen_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 5, 9]));
    gen_req.options.max_new_tokens = max_tokens;
    gen_req.options.stop_on_eos = false;
    gen_req.options.greedy = true;
    let request = PipelineGenerateRequest::new(gen_req)
        .with_input("text_cond_ids", Value::from_slice_i64(&ids, &[1, 4])?)
        .with_input(
            "request.max_iterations",
            Value::from_slice_i64(&[max_tokens as i64], &[1])?,
        );
    let outputs = engine.run_pipeline_outputs(request)?;
    let tokens = outputs
        .aggregate("tokens")
        .or_else(|| outputs.rows("tokens").into_iter().next().map(|(_, v)| v))
        .ok_or_else(|| anyhow::anyhow!("missing streamed 'tokens' output"))?;
    let audio = outputs
        .aggregate("audio")
        .or_else(|| outputs.rows("audio").into_iter().next().map(|(_, v)| v))
        .ok_or_else(|| anyhow::anyhow!("missing streamed 'audio' output"))?;
    Ok((
        tokens.to_vec_i64()?,
        audio.shape().to_vec(),
        audio.to_vec_f32()?,
    ))
}

fn song_fixture() -> anyhow::Result<(tempfile::TempDir, PathBuf, serde_json::Value)> {
    let dir = tempfile::tempdir()?;
    for file in std::fs::read_dir(fixture("ace_music_streaming"))? {
        let file = file?;
        std::fs::copy(file.path(), dir.path().join(file.file_name()))?;
    }
    let path = dir.path().join("inference_metadata.yaml");
    let doc: serde_json::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    Ok((dir, path, doc))
}

#[test]
fn exact_cache_reuses_nonempty_encoder_inputs_across_workers() -> anyhow::Result<()> {
    let (dir, path, mut doc) = song_fixture()?;
    for manifest in [
        serde_json::json!({"exact_cache_components": ["unknown"]}),
        serde_json::json!({"exact_cache_components": ["text_tower"], "prefill_cache_components": ["text_tower"]}),
    ] {
        doc["pipeline"]["workflow"]["manifest"] = manifest;
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        let error = Engine::from_dir(dir.path(), native_cpu_config())
            .err()
            .expect("invalid policy");
        assert!(
            format!("{error:#}").contains("exact_cache_components"),
            "{error:#}"
        );
    }
    doc["pipeline"]["workflow"]["manifest"] =
        serde_json::json!({"exact_cache_components": ["text_tower"]});
    std::fs::write(&path, serde_json::to_vec(&doc)?)?;
    let mut engine = Engine::from_dir(dir.path(), native_cpu_config())?;
    let expected = run_song(&mut engine, 8)?;
    let cold = engine.native_component_run_count().unwrap();
    let mut worker = engine.invocation_worker_factory()?.build_worker()?;
    assert_song_replay(&run_song(&mut worker, 8)?, &expected);
    let warm = worker.native_component_run_count().unwrap();
    assert_eq!(cold - warm, 1);
    let changed = run_conditioned_song(&mut worker, 8, [2, 4, 6, 7])?;
    assert_eq!(worker.native_component_run_count().unwrap() - warm, cold);
    assert_song_replay(
        &run_conditioned_song(&mut engine, 8, [2, 4, 6, 7])?,
        &changed,
    );
    assert_eq!(engine.native_component_run_count().unwrap() - cold, warm);
    Ok(())
}

#[test]
fn prefill_cache_replays_only_empty_history_across_workers() -> anyhow::Result<()> {
    let (dir, path, mut doc) = song_fixture()?;
    let mut declare = |names: &[&str]| -> anyhow::Result<()> {
        doc["pipeline"]["workflow"]["manifest"] =
            serde_json::json!({"prefill_cache_components": names});
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        Ok(())
    };
    declare(&["missing"])?;
    let error = Engine::from_dir(dir.path(), native_cpu_config())
        .err()
        .expect("unknown graph");
    assert!(
        format!("{error:#}").contains("prefill_cache_components"),
        "{error:#}"
    );
    declare(&["lm_prelude", "lm_recurrent_block", "lm_coda"])?;
    let mut engine = Engine::from_dir(dir.path(), native_cpu_config())?;
    let expected = run_song(&mut engine, 8)?;
    let cold = engine.native_component_run_count().unwrap();
    let factory = engine.invocation_worker_factory()?;
    let (actual, warm) = std::thread::spawn(move || -> anyhow::Result<_> {
        let mut worker = factory.build_worker()?;
        Ok((
            run_song(&mut worker, 8)?,
            worker.native_component_run_count().unwrap(),
        ))
    })
    .join()
    .unwrap()?;
    assert_song_replay(&actual, &expected);
    // Prelude, two recurrent calls and coda. Every later token still runs.
    assert_eq!(cold - warm, 4);
    let mut disabled = Engine::from_dir(
        dir.path(),
        EngineConfig {
            pipeline_cache_bytes: 0,
            ..native_cpu_config()
        },
    )?;
    for round in 1..=2 {
        assert_song_replay(&run_song(&mut disabled, 8)?, &expected);
        assert_eq!(disabled.native_component_run_count().unwrap(), cold * round);
    }
    Ok(())
}

#[test]
fn ace_music_v1_flash_opset29_looped_transformer_and_streaming_dit_executes_natively()
-> anyhow::Result<()> {
    let fixture = fixture("ace_music_streaming");
    let parity: ReferenceParity =
        serde_json::from_slice(&std::fs::read(fixture.join("reference_parity.json"))?)?;

    let metadata_path = fixture.join("inference_metadata.yaml");
    let parsed = nxrt_metadata::load_metadata(&metadata_path)?;
    nxrt_metadata::validate_metadata(&parsed)
        .map_err(|errors| anyhow::anyhow!("metadata validation failed: {}", errors.join("; ")))?;

    // Verify all 12 hybrid state_service groups expanded cleanly from port_templates.
    let workflow = &parsed.pipeline.as_ref().expect("pipeline").workflow;
    let serving = workflow.serving.as_ref().expect("serving");
    assert_eq!(serving.state_service.groups.len(), 12);
    assert!(workflow.state.contains_key("recur_pass0_kv.key.0000"));
    assert!(workflow.state.contains_key("recur_pass1_kv.key.0000"));

    let mut engine = Engine::from_dir(&fixture, native_cpu_config())?;

    // 8 LM tokens trigger streaming audio windows at frames 4, 6, and 8
    // -> 3 windows * 16 stereo samples/window = [1, 2, 48] stereo PCM.
    let (tokens_a, audio_shape_a, pcm_a) = run_song(&mut engine, 8)?;
    assert_eq!(tokens_a.len(), 8, "expected 8 generated music tokens");
    assert_eq!(
        tokens_a, parity.tokens,
        "Native opset-29 execution must match ONNX ReferenceEvaluator token-for-token"
    );
    assert_eq!(
        audio_shape_a,
        vec![1, 2, 48],
        "expected 3 streaming stereo audio windows (3 * 16 samples)"
    );
    assert!(
        pcm_a
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
        "stereo PCM samples must be finite and within [-1, 1]"
    );
    assert!(
        pcm_a.iter().any(|s| s.abs() > 1e-4),
        "decoded stereo PCM waveform must be non-trivial"
    );
    assert_eq!(pcm_a.len(), parity.pcm.len());
    let max_pcm_diff = pcm_a
        .iter()
        .zip(&parity.pcm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_pcm_diff < 1e-4,
        "Native stereo PCM diverged from ONNX ReferenceEvaluator (max_abs_diff={max_pcm_diff})"
    );

    // A fresh invocation must reproduce tokens, shape and waveform.
    let (tokens_b, audio_shape_b, pcm_b) = run_song(&mut engine, 8)?;
    assert_eq!(tokens_a, tokens_b);
    assert_eq!(audio_shape_a, audio_shape_b);
    assert_pcm_replay(&pcm_a, &pcm_b);

    // Exercise repeated emits beyond the first few windows.
    let (tokens_32, audio_shape_32, _pcm_32) = run_song(&mut engine, 32)?;
    assert_eq!(tokens_32.len(), 32);
    assert_eq!(audio_shape_32, vec![1, 2, 15 * 16]);
    Ok(())
}

/// Exercise the catalogue workflow with the exported token policy and tiny graphs.
/// No prepared token arrays, noise files or model-specific session calls.
#[test]
fn instrumental_caption_to_wav_from_metadata() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&music_package(), native_cpu_config())?;
    let frames = 8;
    let mut previous = None;
    for _ in 0..2 {
        let caption =
            "Warm jazzy piano, soft brushed drums and a swinging acoustic bass, instrumental";
        let mut req = GenerateRequest::new(GeneratePrompt::Text(caption.into()));
        req.options.max_new_tokens = frames;
        let outputs = engine.run_generation_outputs(req.into())?;
        let wav =
            engine.encode_audio_output(&outputs, "audio", nxrt_engine::AudioOutputFormat::Wav)?;
        let codes = outputs
            .aggregate("tokens")
            .or_else(|| outputs.rows("tokens").first().map(|(_, v)| *v))
            .expect("music tokens")
            .to_vec_i64()?;
        assert_eq!(codes.len(), frames);
        assert!(codes.iter().all(|id| (248077..=280844).contains(id)));
        assert_eq!(
            engine.component_invocations()["token_policy"],
            frames as u64
        );
        assert_eq!((wav.sample_rate_hz, wav.channels), (48000, 2));
        assert_eq!(&wav.bytes[..4], b"RIFF");
        assert_eq!(wav.bytes.len(), 44 + frames * 1920 * 4);
        let pcm = outputs
            .aggregate("audio")
            .expect("stereo samples")
            .to_vec_f32()?;
        assert!(pcm.iter().all(|x| x.is_finite()));
        assert!(pcm.iter().any(|x| x.abs() > 0.001));
        if let Some(expected) = &previous {
            assert_eq!(&codes, expected);
        }
        previous = Some(codes);
    }
    Ok(())
}

/// The split schedule releases the LM before allocating the audio decoder.
/// Bind the returned tensor directly. The renderer derives duration from it.
#[test]
fn music_variants_preserve_code_rows_and_pcm() -> anyhow::Result<()> {
    let dir = music_package();
    let open = |variant: Option<&str>| {
        Engine::from_dir(
            &dir,
            EngineConfig {
                package_variant: variant.map(String::from),
                ..native_cpu_config()
            },
        )
    };
    let request = |frames| {
        let mut request = GenerateRequest::new(GeneratePrompt::Text("Warm piano trio".into()));
        request.options.max_new_tokens = frames;
        PipelineGenerateRequest::new(request)
    };
    // Six stable frames first, two single advances, then double strides. Cross
    // the startup boundaries (22, 28, 34) and flush a partial codec tail.
    let frames = 43;
    let (expected, expected_codes) = {
        let mut default = open(None)?;
        let outputs = default.run_generation_outputs(request(frames))?;
        let pcm = outputs["audio"].to_vec_f32()?;
        let codes = default
            .run_named_generation_outputs("codes", request(frames))?
            .into_tensors()
            .remove("music_codes")
            .expect("resident music codes");
        assert_eq!(codes.shape(), [1, frames as i64]);
        let shared = Value::into_alias_with_shape(codes, &[1, frames as i64])?;
        for _ in 0..2 {
            let row = shared.try_alias_clone().expect("shared code storage")?;
            assert_eq!(row.data_ptr_addr()?, shared.data_ptr_addr()?);
            let cached = default.run_named_generation_outputs(
                "render",
                request(1).with_input("music_codes", row),
            )?;
            assert!(cached["audio"].to_vec_f32()? == pcm);
        }
        (pcm, shared.to_vec_i64()?)
    };
    let codes = {
        let mut lm = open(Some("codes"))?;
        let codes = lm
            .run_generation_outputs(request(frames))?
            .into_tensors()
            .remove("music_codes")
            .expect("missing code row");
        assert_eq!(codes.shape(), [1, frames as i64]);
        assert_eq!(codes.to_vec_i64()?, expected_codes);
        assert!(expected_codes.iter().all(|id| (0..32768).contains(id)));
        assert!(!lm.component_invocations().contains_key("dit_step"));
        codes
    };
    {
        let mut renderer = open(Some("render"))?;
        let outputs =
            renderer.run_generation_outputs(request(1).with_input("music_codes", codes))?;
        assert!(!renderer.component_invocations().contains_key("lm_prelude"));
        assert!(outputs["audio"].to_vec_f32()? == expected);
    }
    let mut stream = open(Some("stream"))?;
    let outputs = stream.run_generation_outputs(request(frames))?;
    assert_eq!(stream.component_invocations()["audio_decoder"], 8);
    assert_eq!(stream.component_invocations()["dit_prepare"], 4);
    assert_eq!(expected.len(), 2 * frames * 1920);
    assert!(outputs["audio"].to_vec_f32()? == expected);
    Ok(())
}

#[test]
fn resident_window_pipeline_matches_serial_render_and_resets() -> anyhow::Result<()> {
    use serde_json::json;
    let dir = tempfile::tempdir()?;
    for file in std::fs::read_dir(fixture("ace_music_audio"))? {
        let file = file?;
        std::fs::copy(file.path(), dir.path().join(file.file_name()))?;
    }
    let path = dir.path().join("inference_metadata.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let pipeline = &mut doc["pipeline"];
    let mut render = pipeline["additional_workflows"]["render_audio"].clone();
    render["inputs"]["extent"] = json!({"role":{"kind":"opaque"},"source":{"kind":"application","name":"extent"},"contract":{"dtype":"int64","shape":[1]}});
    // Both resident programs share the same group, including the window worker.
    render["steps"][3]["steps"][2]["iteration"]["locality_group"] = json!("solver");
    let mut stream = render.clone();
    stream["outputs"]["audio"]["media"]["delivery"] = json!("streaming");
    stream["outputs"]["audio"]["media"]["prevent_clipping"] = json!(true);
    stream["manifest"] = json!({"window_edges":[
        {"cell":"codes","first":768,"stride":512,"hold_back":16,"inputs":["plan.windows","package.run","package.solver_evaluations","plan.initial","text.prompt","text.lyrics","noise"]},
        {"cell":"song","first":128,"stride":96,"hold_back":0,"inputs":["plan.chunks","package.run"]}
    ]});
    // Expose one new row of the pre-filled fixture per producer iteration.
    stream["state"]["codes"] = json!({"contract":{"dtype":"int64","shape":["frames"]},"scope":"invocation","initializer":"music_codes","recurrence":{"kind":"invariant"}});
    stream["steps"][3]["steps"][0]["inputs"]["codes"] = json!("codes");
    stream["steps"].as_array_mut().unwrap().insert(3,json!({
        "kind":"loop","continue_when":"package.run","max_iterations":"extent",
        "carried":[{"cell":"codes","next":"music_codes"}],"steps":[{"kind":"invoke","component":"lyrics_encoder","inputs":{"input_ids":"lyric_ids"},"outputs":{"hidden":"tick"}}]
    }));
    render["components"] = pipeline["workflow"]["components"].take();
    render["manifest"] = json!({"streaming_program":"incremental"});
    pipeline["workflow"] = render;
    pipeline["additional_workflows"] = json!({"incremental":stream});
    for (pointer, group) in [
        ("/pipeline/workflow/steps/3/iteration", "outer"),
        ("/pipeline/workflow/steps/3/steps/2/iteration", " "),
        ("/pipeline/workflow/steps/4/iteration", "emitter"),
    ] {
        let mut invalid = doc.clone();
        invalid.pointer_mut(pointer).unwrap()["locality_group"] = json!(group);
        std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
        let metadata = nxrt_metadata::load_metadata(&path)?;
        let errors = nxrt_metadata::validate_metadata(&metadata).unwrap_err();
        assert!(
            errors.iter().any(|e| e.contains("locality_group")),
            "{errors:?}"
        );
    }
    std::fs::write(&path, serde_json::to_vec(&doc)?)?;
    let mut engine = Engine::from_dir(dir.path(), native_cpu_config())?;
    let factory = engine.invocation_worker_factory()?;
    // All graph sources and named program metadata must already be resident.
    dir.close()?;
    let render = |engine: &mut Engine,
                  n: i64,
                  name: Option<&str>,
                  extent: i64,
                  control: Option<nxrt_engine::GenerationControl>|
     -> anyhow::Result<Vec<f32>> {
        let codes: Vec<i64> = (0..n).map(|i| i / 512 + 1).collect();

        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("extent", Value::from_slice_i64(&[extent], &[1])?)
                .with_input("prompt_ids", Value::from_slice_i64(&[1, 2], &[1, 2])?)
                .with_input("lyric_ids", Value::from_slice_i64(&[3], &[1, 1])?)
                .with_input("music_codes", Value::from_slice_i64(&codes, &[n])?)
                .with_input(
                    "noise",
                    Value::from_slice_f32(&vec![0.; n as usize * 128], &[n, 128])?,
                );
        let req = match control {
            Some(c) => req.with_generation_control(c),
            None => req,
        };
        Ok(engine
            .run_named_pipeline_outputs(name, req)?
            .aggregate("audio")
            .unwrap()
            .to_vec_f32()?)
    };
    let sibling = std::thread::spawn(move || {
        render(
            &mut factory.build_worker()?,
            7,
            Some("incremental"),
            7,
            None,
        )
    });
    let mut short = Vec::new();
    for n in [1281, 7, 769] {
        let mut run = |name, extent, control| render(&mut engine, n, name, extent, control);
        let expected = run(None, n, None)?;
        if n == 7 {
            short = expected.clone();
            let error = run(Some("incremental"), n - 1, None).unwrap_err();
            assert!(
                format!("{error:#}").contains("must have 6 rows"),
                "{error:#}"
            );
        }
        assert_eq!(expected.len(), 4 * n as usize);
        if n == 1281 {
            // Interrupt the producer with the first window already submitted.
            use std::sync::atomic::{AtomicUsize, Ordering};
            let owner = std::thread::current().id();
            let steps = AtomicUsize::new(0);
            let control = nxrt_engine::GenerationControl::new();
            let cancel = control.clone();
            let control = control.with_checkpoint(move |boundary| {
                assert_eq!(std::thread::current().id(), owner);
                if boundary == nxrt_engine::GenerationBoundary::BeforeWorkflowNode
                    && steps.fetch_add(1, Ordering::Relaxed) == 1600
                {
                    cancel.cancel();
                }
                Ok(())
            });
            let error = run(Some("incremental"), n, Some(control)).unwrap_err();
            assert!(error.is::<nxrt_engine::GenerationCancelled>(), "{error:#}");
        }
        assert_eq!(run(Some("incremental"), n, None)?, expected);
        assert!(engine.native_component_run_count().unwrap() > n as u64);
    }
    assert_eq!(sibling.join().unwrap()?, short);
    Ok(())
}

#[test]
fn music_code_checkpoint_resumes_and_forks_at_the_committed_token() -> anyhow::Result<()> {
    let dir = music_package();
    let mut engine = Engine::from_dir(
        &dir,
        EngineConfig {
            package_variant: Some("continue_codes".into()),
            ..native_cpu_config()
        },
    )?;
    let caption = "Warm piano trio";
    let run = |engine: &mut Engine,
               session: &str,
               text: &str,
               total: i64,
               steps: usize,
               offset: i64|
     -> anyhow::Result<Vec<i64>> {
        let mut request = GenerateRequest::new(GeneratePrompt::Text(text.into()));
        request.options.max_new_tokens = steps;
        let input = PipelineGenerateRequest::new(request)
            .with_session_id(session)
            .with_input("total_frames", Value::from_slice_i64(&[total], &[1])?)
            .with_input("draw_offset", Value::from_slice_i64(&[offset], &[1])?);
        let result = engine.run_generation_outputs(input)?;
        let generated = engine.component_invocations()["lm_prelude"];
        assert_eq!(generated, steps.min(total as usize) as u64);
        Ok(result["music_codes"].to_vec_i64()?)
    };
    let total = 32;
    let reference = run(&mut engine, "full", caption, total, 36, 0)?;
    let prefix = run(&mut engine, "original", caption, total, 12, 0)?;
    assert_eq!(prefix, &reference[..12]);
    let checkpoint = engine.checkpoint_workflow_session("original")?;
    for (text, frames) in [("Cool piano trio", total), (caption, total + 1)] {
        let err = run(&mut engine, "original", text, frames, 1, 0).unwrap_err();
        assert!(
            format!("{err:#}").contains("changed since this session began"),
            "{err:#}"
        );
    }
    let resumed = run(&mut engine, "original", caption, total, 20, 0)?;
    assert_eq!(resumed, reference);
    engine.restore_workflow_session_checkpoint("fork", &checkpoint)?;
    let branch = run(&mut engine, "fork", caption, total, 20, 7)?;
    assert_eq!(&branch[..12], prefix);
    assert_ne!(branch, reference);
    engine.restore_workflow_session_checkpoint("original", &checkpoint)?;
    assert_eq!(
        run(&mut engine, "original", caption, total, 20, 0)?,
        reference
    );
    Ok(())
}

#[test]
fn checkpoint_binds_original_workflow_inputs() -> anyhow::Result<()> {
    use serde_json::json;
    let dir = tempfile::tempdir()?;
    for file in std::fs::read_dir(fixture("ace_music_audio"))? {
        let file = file?;
        std::fs::copy(file.path(), dir.path().join(file.file_name()))?;
    }
    let path = dir.path().join("inference_metadata.json");
    let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let pipeline = &mut doc["pipeline"];
    let literals = pipeline["additional_workflows"].take()["render_audio"]["inputs"].take();
    let root = &mut pipeline["workflow"];
    root["inputs"]["run"] = literals["package.run"].clone();
    root["inputs"]["limit"] = literals["package.solver_evaluations"].clone();
    root["inputs"]["limit"]["default"] = json!(1);
    root["state"] = json!({"key":{
        "scope":"session","contract":root["inputs"]["prompt_ids"]["contract"],
        "initializer":"prompt_ids","recurrence":{"kind":"invariant"}
    }});
    let steps = root["steps"].take();
    root["steps"] = json!([{"kind":"loop","continue_when":"run","max_iterations":"limit",
        "carried":[{"cell":"key","next":"prompt_ids"}],"steps":steps}]);
    pipeline["additional_workflows"] = json!({});
    let mut open = |cell: &str| -> anyhow::Result<Engine> {
        doc["pipeline"]["workflow"]["manifest"] = json!({"session_input_cells":[cell]});
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        Engine::from_dir(dir.path(), native_cpu_config())
    };

    let err = open("unknown").err().unwrap();
    assert!(
        format!("{err:#}").contains("session_input_cells"),
        "{err:#}"
    );
    let mut engine = open("key")?;
    let run = |engine: &mut Engine, session: &str, id: i64| -> anyhow::Result<()> {
        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_session_id(session)
                .with_input("prompt_ids", Value::from_slice_i64(&[1, id], &[1, 2])?);
        engine.run_named_pipeline_outputs(None, req)?;
        Ok(())
    };
    run(&mut engine, "a", 2)?;
    let checkpoint = engine.checkpoint_workflow_session("a")?;
    engine.restore_workflow_session_checkpoint("b", &checkpoint)?;
    for session in ["a", "b"] {
        let err = run(&mut engine, session, 3).unwrap_err();
        assert!(
            format!("{err:#}").contains("changed since this session began"),
            "{err:#}"
        );
        run(&mut engine, session, 2)?;
    }
    let err = open("key")?
        .restore_workflow_session_checkpoint("a", &checkpoint)
        .unwrap_err();
    assert!(format!("{err:#}").contains("different plan"), "{err:#}");
    Ok(())
}

#[test]
fn v3_streaming_parity() -> anyhow::Result<()> {
    use nxrt_engine::pipeline::program::{
        Budget, NativeDrivers, ProgramRuntime, RevisionId, RevisionSink, Update,
    };
    use nxrt_metadata::program::{Limits, Mode, Names};
    use nxrt_session::{HostTensorAllocator, Tensor};
    use std::sync::Arc;
    #[derive(Default)]
    struct Windows {
        pending: Vec<Vec<f32>>,
        committed: Vec<Vec<f32>>,
        reject: bool,
        aborts: usize,
    }
    impl RevisionSink for Windows {
        fn begin(&mut self, _: RevisionId) -> anyhow::Result<()> {
            assert!(self.pending.is_empty());
            Ok(())
        }
        fn stage(&mut self, u: Update<'_>) -> anyhow::Result<()> {
            if u.stream == "audio" && u.mode == Mode::Append {
                anyhow::ensure!(
                    !(self.reject && self.pending.len() == 2),
                    "reject last window"
                );
                let t = u.value.unwrap();
                assert_eq!(t.shape, [1, 2, 16]);
                self.pending.push(t.to_vec_f32());
            }
            Ok(())
        }
        fn commit(&mut self, _: RevisionId) {
            self.committed = std::mem::take(&mut self.pending);
        }
        fn abort(&mut self, _: RevisionId) {
            self.pending.clear();
            self.aborts += 1;
        }
    }
    let dir = tempfile::tempdir()?;
    let source = fixture("ace_music_streaming");
    let parity: ReferenceParity =
        serde_json::from_slice(&std::fs::read(source.join("reference_parity.json"))?)?;
    for f in std::fs::read_dir(&source)? {
        let f = f?;
        if f.path().extension().is_some_and(|e| e == "textproto") {
            std::fs::copy(f.path(), dir.path().join(f.file_name()))?;
        }
    }
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/inference_metadata/v3/30-ace-music-streaming.yaml"),
        dir.path().join("inference_metadata.yaml"),
    )?;
    let product = nxrt_model_io::program::Inspection::discover(
        dir.path(),
        Limits::default(),
        &Default::default(),
    )?
    .unwrap()
    .prepare_in(None, &[], 1 << 20, None, &NativeDrivers)?;
    let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))
    .into();
    let mut rt = ProgramRuntime::from_product(
        &product,
        &["main"],
        &resources,
        &Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )?;
    let audio = rt.audio("listen_main")?;
    let mut windows = Windows::default();
    let mut run = |transaction, n, sink: &mut Windows| {
        let args = Names::from([
            (
                "request.input_ids".into(),
                Tensor::from_i64(&[1, 3], &[1, 5, 9])?,
            ),
            (
                "request.text_cond_ids".into(),
                Tensor::from_i64(&[1, 4], &[2, 4, 6, 8])?,
            ),
            (
                "request.max_iterations".into(),
                Tensor::from_i64(&[1], &[n])?,
            ),
        ]);
        rt.run_revising(
            "main",
            args,
            Budget {
                instructions: 1000,
                bytes: 1 << 22,
                events: 32,
            },
            &|| false,
            RevisionId {
                transaction,
                lineage: 1,
            },
            sink,
        )
    };
    let empty = run(1, 0, &mut windows)?;
    assert_eq!(empty.values["audio"].shape, [1, 2, 0]);
    windows.reject = true;
    let Err(e) = run(2, 8, &mut windows) else {
        panic!("sink rejection must abort")
    };
    anyhow::ensure!(format!("{e:#}").contains("reject last window"), "{e:#}");
    assert_eq!(windows.aborts, 1);
    assert!(windows.committed.is_empty());
    windows.reject = false;
    let out = run(3, 8, &mut windows)?;
    assert_eq!(out.values["tokens"].to_vec_i64(), parity.tokens);
    assert_eq!(windows.committed.len(), 3);
    assert_eq!(out.values["audio"].shape, [1, 2, 48]);
    let pcm = out.values["audio"].to_vec_f32();
    assert_eq!(pcm.len(), parity.pcm.len());
    let bytes = windows
        .committed
        .iter()
        .map(|w| audio.encode(2, w, 384))
        .collect::<anyhow::Result<Vec<_>>>()?
        .concat();
    assert_eq!(bytes, audio.encode(2, &pcm, 384)?);
    for (x, y) in pcm.iter().zip(parity.pcm) {
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }
    Ok(())
}
