//! ONNX-owned, self-contained audio conformance.
//!
//! These tests give nxrt its own nested-audio execution and buffered
//! PCM16 WAV audio conformance using only fixtures checked into this
//! repository. They deliberately do not depend on any producer-supplied
//! package (such as a `hierarchical_audio` fixture), so they never skip: the
//! authoritative runtime is exercised regardless of what an external producer
//! chooses to sync into `onnx_genai_workflow_conformance.rs`.
//!
//! The runtime consumes canonical metadata fields generically here. The speech
//! package is driven purely through its declared `prompt_tokens` input and its
//! `audio` output's `media` contract; nothing keys off a model family.

use nxrt_engine::application::text::AudioRender;
use nxrt_engine::{Engine, EngineConfig};
use nxrt_metadata::{WorkflowStep, parse_metadata};
use std::path::PathBuf;

#[path = "common/hermetic_workflows.rs"]
mod hermetic_workflows;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(name)
}

fn contains_nested_loop(steps: &[WorkflowStep], inside_loop: bool) -> bool {
    steps.iter().any(|step| match step {
        WorkflowStep::Loop { setup, steps, .. } => {
            inside_loop || contains_nested_loop(setup, true) || contains_nested_loop(steps, true)
        }
        WorkflowStep::Branch { cases, default, .. } => {
            cases
                .values()
                .any(|case| contains_nested_loop(std::slice::from_ref(case), inside_loop))
                || default.as_ref().is_some_and(|default| {
                    contains_nested_loop(std::slice::from_ref(default.as_ref()), inside_loop)
                })
        }
        _ => false,
    })
}

/// Read a little-endian `u16` from a canonical PCM WAV header offset.
fn header_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

/// Read a little-endian `u32` from a canonical PCM WAV header offset.
fn header_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Drive the same graph through a v3 program with renamed ports and three
/// independently selected encodings. Compare every byte with the packaged render.
fn compare_program_delivery(wav: &[u8], pcm16: &[u8], float: &[u8]) -> anyhow::Result<()> {
    use nxrt_engine::pipeline::program::{Budget, NativeDrivers, ProgramRuntime};
    use nxrt_metadata::program::{Limits, Names};
    use nxrt_session::{HostTensorAllocator, Tensor};
    use std::sync::Arc;

    let root = tempfile::tempdir()?;
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/programs/speech_wav");
    // Relocate every declared resource. Mutate only the copy for negative cases.
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        std::fs::copy(entry.path(), root.path().join(entry.file_name()))?;
    }
    let path = root.path().join("inference_metadata.json");
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let cases = [("download", wav), ("speaker", pcm16), ("edit", float)];
    use nxrt_engine::application::{InspectedModel, text};
    let inspect = || InspectedModel::inspect(root.path(), EngineConfig::default());
    let mut model = inspect()?.prepare_text()?;
    let prompt = "the quick brown fox";
    let ids = model.encode("brown fox", "## the quick")?;
    assert_eq!(ids.to_vec_i64(), [2, 6, 7, 8, 9, 3]);
    assert!(model.encode(&"a".repeat(8193), "").is_err());
    assert!(
        model
            .render_audio(AudioRender::new(prompt, "", "absent", wav.len()))
            .is_err()
    );
    assert!(
        model
            .render_audio(AudioRender::new(prompt, "", "download", wav.len() - 1))
            .is_err()
    );
    for (key, expected) in cases {
        let encoded = model.render_audio(AudioRender::new(
            "brown fox",
            "## the quick",
            key,
            expected.len(),
        ))?;
        assert_eq!(encoded.bytes, expected);
        assert_eq!((encoded.sample_rate_hz, encoded.channels), (24000, 2));
    }
    let mut dynamic = inspect()?
        .resolve(Some("speak"), Some((text::ID, 1)))?
        .prepare_finite()?;
    let input = Tensor::from_raw(
        nxrt_ir::DataType::Uint8,
        vec![prompt.len()],
        prompt.as_bytes(),
    )?;
    let args = [("input", &input)];
    let outputs = ["samples"];
    assert!(dynamic.run(&[args[0], args[0]], &outputs).is_err());
    assert!(dynamic.run(&[("input", &ids)], &outputs).is_err());
    let scores = dynamic.run(&args, &outputs)?;
    let mut config = EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert(text::CONTRACT.into());
    let restricted = || InspectedModel::inspect(root.path(), config.clone());
    assert!(restricted()?.prepare_text().is_err());
    let mut direct = restricted()?.prepare_tensors(Some("render"))?;
    assert_eq!(
        direct.run(&[("prompt", &ids)], &outputs)?[0].as_bytes(),
        scores[0].as_bytes()
    );
    let mut no_audio = EngineConfig::default();
    no_audio
        .disabled_workflow_drivers
        .insert(nxrt_metadata::program::audio::CONTRACT.into());
    let selected = InspectedModel::inspect(root.path(), no_audio)?
        .resolve(Some("speak"), Some((text::ID, 1)))?;
    assert!(
        selected
            .buffered_audio_interface(nxrt_engine::AudioOutputFormat::Wav)
            .is_err()
    );
    let mut text_only = selected.prepare_text()?;
    assert!(text_only.audio("download").is_err());
    assert_eq!(
        text_only.run(prompt, "", &outputs)?[0].as_bytes(),
        scores[0].as_bytes()
    );
    let product = nxrt_model_io::program::Inspection::discover(
        root.path(),
        Limits::default(),
        &Default::default(),
    )?
    .unwrap()
    .prepare_in(None, &[], 1 << 20, None, &NativeDrivers)?;
    let resources = nxrt_session::ExecutionProviderOrder::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::new()?,
    ))
    .into();
    let mut runtime = ProgramRuntime::from_product(
        &product,
        &["render"],
        &resources,
        &Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )?;
    let render = runtime.run(
        "render",
        Names::from([(
            "prompt".into(),
            Tensor::from_i64(&[1, 6], &[2, 6, 7, 8, 9, 3])?,
        )]),
        Budget {
            instructions: 4,
            bytes: 4096,
            events: 1,
        },
        &|| false,
    )?;
    for (key, expected) in cases {
        let delivery = runtime.audio(key)?;
        assert_eq!(delivery.program(), "render");
        let samples = render.values[&delivery.format().output].to_vec_f32();
        assert!(delivery.encode(2, &samples, expected.len() - 1).is_err());
        assert_eq!(
            delivery.encode(2, &samples, expected.len())?,
            expected,
            "{key}"
        );
    }
    // A sibling program must not satisfy or obscure the selected format.
    let mut sibling = doc.clone();
    sibling["programs"]["peer"] = doc["programs"]["render"].clone();
    sibling["interfaces"]["second"] = doc["interfaces"]["download"].clone();
    sibling["interfaces"]["second"]["program"] = "peer".into();
    sibling["interfaces"]["speaker"]["program"] = "peer".into();
    std::fs::write(&path, serde_json::to_vec(&sibling)?)?;
    let selected = inspect()?.resolve(Some("speak"), Some((text::ID, 1)))?;
    assert_eq!(
        selected.buffered_audio_interface(nxrt_engine::AudioOutputFormat::Wav)?,
        "download"
    );
    assert!(
        selected
            .buffered_audio_interface(nxrt_engine::AudioOutputFormat::PcmS16Le)
            .is_err()
    );
    // A working application interface does not register a tensor implementation.
    let mut invalid = doc.clone();
    invalid["components"]["pre"] = serde_json::json!({"host":text::CONTRACT});
    let body = invalid["programs"]["render"]["body"]
        .as_array_mut()
        .unwrap();
    body[0]["invoke"]["inputs"]["prompt_tokens"] = "processed".into();
    body.insert(0,serde_json::json!({"invoke":{"component":"pre","inputs":{"source":"prompt"},"outputs":{"result":"processed"}}}));
    use nxrt_engine::application::{ApplicationModel, Availability, TensorEntry};
    invalid["programs"]["independent"] = doc["programs"]["render"].clone();
    std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
    let discovered = inspect()?;
    let mut peer = 0;
    let mut unavailable = 0;
    let diagnostic = format!("components.pre (host step {})", text::CONTRACT);
    for descriptor in discovered.descriptors() {
        match &descriptor.availability {
            Availability::NeedsPreparation { .. } => {
                assert_eq!(descriptor.entry.as_deref(), Some("independent"));
                peer += 1;
            }
            Availability::Unavailable { reason, .. } => {
                assert!(reason.contains(&diagnostic), "{reason}");
                unavailable += 1;
            }
        }
    }
    assert_eq!((peer, unavailable), (1, 2));
    let mut independent = discovered.prepare_tensors(Some("independent"))?;
    assert_eq!(
        independent.run(&[("prompt", &ids)], &outputs)?[0].as_bytes(),
        scores[0].as_bytes()
    );
    for err in [
        ApplicationModel::open_tensors(
            root.path(),
            EngineConfig::default(),
            TensorEntry::Program("render".into()),
        )
        .err(),
        inspect()?.prepare_text().err(),
        inspect()?.prepare_tensors(Some("render")).err(),
    ] {
        let err = err.expect("application driver admitted as a tensor step");
        let why = format!("{err:#}");
        assert!(why.contains(&diagnostic), "{why}");
    }
    invalid["interfaces"]["speak"]["requirement"] = "required".into();
    std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
    assert!(inspect()?.descriptors().iter().all(|d|matches!(&d.availability,Availability::Unavailable{field,reason} if field=="interfaces.speak" && reason.contains(&diagnostic))));
    std::fs::write(&path, serde_json::to_vec(&doc)?)?;
    std::fs::remove_file(root.path().join("prompt.json"))?;
    let err = inspect()?
        .prepare_text()
        .err()
        .expect("missing text processor");
    assert!(format!("{err:#}").contains("prompt.json"), "{err:#}");
    assert_eq!(
        model
            .render_audio(AudioRender::new(prompt, "", "download", wav.len()))?
            .bytes,
        wav
    );
    Ok(())
}

/// The tiny in-tree speech package executes and its audio output resamples and
/// PCM16-encodes into a valid buffered WAV that honours the declared `media`
/// contract (24 kHz, two channels, 16-bit).
#[test]
fn onnx_owned_speech_workflow_encodes_buffered_pcm16_wav() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&fixture("speech_wav"), EngineConfig::default())?;
    let outputs =
        engine.run_pipeline_outputs(hermetic_workflows::speech_request(&[2, 6, 7, 8, 9, 3], 8)?)?;

    // The pre-adapter audio output is planar [1, channels, samples] float32.
    let audio = &outputs["audio"];
    assert_eq!(audio.shape()[..2], [1, 2]);
    assert!(audio.shape()[2] > 0);
    assert!(audio.to_vec_f32()?.iter().all(|sample| sample.is_finite()));

    // The engine encodes the declared media contract into a canonical WAV.
    let encoded =
        engine.encode_audio_output(&outputs, "audio", nxrt_engine::AudioOutputFormat::Wav)?;
    assert_eq!(encoded.content_type, "audio/wav");
    assert_eq!(encoded.sample_rate_hz, 24000);
    assert_eq!(encoded.channels, 2);

    let wav = &encoded.bytes;
    assert!(wav.len() > 44, "WAV must carry a header plus PCM samples");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(header_u16(wav, 20), 1, "PCM format tag");
    assert_eq!(header_u16(wav, 22), 2, "channel count from media contract");
    assert_eq!(
        header_u32(wav, 24),
        24000,
        "sample rate from media contract"
    );
    assert_eq!(header_u16(wav, 34), 16, "pcm_s16_le is 16-bit");
    // The 48 kHz -> 24 kHz resample halves the 64 emitted samples per channel.
    let data_bytes = header_u32(wav, 40) as usize;
    assert_eq!(
        data_bytes,
        32 * 2 * 2,
        "resampled stereo 16-bit sample bytes"
    );

    let pcm16 =
        engine.encode_audio_output(&outputs, "audio", nxrt_engine::AudioOutputFormat::PcmS16Le)?;
    assert_eq!(pcm16.bytes, wav[44..]);
    assert_eq!(
        pcm16.content_type,
        "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16"
    );
    let float =
        engine.encode_audio_output(&outputs, "audio", nxrt_engine::AudioOutputFormat::PcmF32Le)?;
    assert_eq!(float.bytes.len(), 32 * 2 * 4);
    assert_eq!(
        float.content_type,
        "audio/pcm;rate=24000;channels=2;encoding=float;bits=32"
    );
    compare_program_delivery(wav, &pcm16.bytes, &float.bytes)?;
    let floats: Vec<f32> = float
        .bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let quantized: Vec<i16> = pcm16
        .bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes(b.try_into().unwrap()))
        .collect();
    for (sample, pcm) in floats.iter().zip(&quantized) {
        assert_eq!((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16, *pcm);
    }
    assert!(
        floats
            .iter()
            .zip(&quantized)
            .any(|(sample, pcm)| (*sample - f32::from(*pcm) / 32768.0).abs() > 1e-7),
        "float transport must retain pre-quantization precision"
    );

    // Encoding binds to the exact declared output name, not "the first audio
    // output": an unknown or non-audio name fails closed.
    assert!(
        engine
            .encode_audio_output(&outputs, "waveform", nxrt_engine::AudioOutputFormat::Wav)
            .is_err(),
        "an undeclared output name must not be encoded"
    );
    Ok(())
}

/// The in-tree nested TTS package (nested control flow with a carried,
/// autoregressive frame loop) executes on the authoritative runtime and emits a
/// finite waveform. This owns nested-audio execution conformance without any
/// producer-supplied fixture.
#[test]
fn onnx_owned_nested_audio_workflow_executes_nested_generation() -> anyhow::Result<()> {
    let package = fixture("tts");
    let metadata_source = std::fs::read_to_string(package.join("inference_metadata.yaml"))?;
    let metadata = parse_metadata(&metadata_source, Some("yaml"))?;
    let workflow = &metadata
        .pipeline
        .as_ref()
        .expect("TTS fixture declares a workflow")
        .workflow;
    assert!(
        contains_nested_loop(&workflow.steps, false),
        "the nested-audio package must structurally contain a nested generation loop"
    );

    let mut engine = Engine::from_dir(&package, EngineConfig::default())?;
    let outputs = engine.run_pipeline_outputs(hermetic_workflows::tts_request(&[1, 2], 1)?)?;
    let waveform = &outputs["waveform"];
    assert_eq!(waveform.shape()[..2], [1, 1]);
    let samples = waveform.to_vec_f32()?;
    assert!(!samples.is_empty());
    assert!(samples.iter().all(|sample| sample.is_finite()));
    Ok(())
}

#[test]
fn graph_owned_speech_accepts_text_using_the_packaged_tokenizer() -> anyhow::Result<()> {
    use nxrt_engine::{EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice};
    let mut engine = Engine::from_dir(
        &fixture("speech_wav"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?;
    let text = "the quick brown fox";
    let ids = engine.tokenize(text)?;
    let expected = engine.run_pipeline_outputs(hermetic_workflows::speech_request(&ids, 8)?)?;
    let request = GenerateRequest::new(GeneratePrompt::Text(text.into()));
    let actual = engine.run_generation_outputs(request.into())?;
    assert_eq!(
        actual["audio"].to_vec_f32()?,
        expected["audio"].to_vec_f32()?
    );
    Ok(())
}

#[test]
fn text_workers_share_pinned_assets_and_release_independent_sessions() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, text};
    let source =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/programs/speech_wav");
    let root = tempfile::tempdir()?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        std::fs::copy(entry.path(), root.path().join(entry.file_name()))?;
    }
    let factory = InspectedModel::inspect(root.path(), Default::default())?
        .resolve(None, Some((text::ID, 1)))?
        .text_worker_factory()?;
    let mut first = factory.build_worker()?;
    let before = factory.weight_stats();
    assert!(before.active_sessions > 0);
    root.close()?;
    let expected = first
        .render_audio(AudioRender::new(
            "brown fox",
            "## the quick",
            "download",
            172,
        ))?
        .bytes;
    let actual = std::thread::scope(|scope| {
        scope
            .spawn(|| -> anyhow::Result<_> {
                let mut second = factory.build_worker()?;
                let both = factory.weight_stats();
                assert_eq!(both.active_sessions, 2 * before.active_sessions);
                assert_eq!(both.unique_weights, before.unique_weights);
                assert!(
                    both.deduplicated_hits > before.deduplicated_hits,
                    "{both:?}"
                );
                assert!(
                    second
                        .render_audio(AudioRender::new(
                            "brown fox",
                            "## the quick",
                            "download",
                            171
                        ))
                        .is_err()
                );
                Ok(second
                    .render_audio(AudioRender::new(
                        "brown fox",
                        "## the quick",
                        "download",
                        172,
                    ))?
                    .bytes)
            })
            .join()
            .unwrap()
    })?;
    assert_eq!(expected, actual);
    assert_eq!(
        factory.weight_stats().active_sessions,
        before.active_sessions
    );
    assert_eq!(
        first
            .render_audio(AudioRender::new(
                "brown fox",
                "## the quick",
                "download",
                172
            ))?
            .bytes,
        expected
    );
    drop(first);
    assert_eq!(factory.weight_stats().active_sessions, 0);
    Ok(())
}
