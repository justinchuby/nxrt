use anyhow::Context;
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    GenerationBoundary, GenerationCancelled, GenerationControl, ImportedKvStorage,
    ModelLoadControl, NativeDecodeDevice,
};
use nxrt_model_io::{TokenizationOptions, gguf_source::GgufSourceSelection};
use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{Arc, Mutex},
};

#[test]
#[ignore = "requires the SHA-256-verified original Omni decoder, projector and sidecars"]
fn original_omni_cpu_audio_prepare_project_splice_continue_and_retire() -> anyhow::Result<()> {
    let root = PathBuf::from(
        std::env::var_os("OMNI_AUDIO_ACCEPTANCE_ROOT")
            .context("provide the verified original asset directory")?,
    );
    let decoder = root.join("Qwen2.5-Omni-3B-Q4_K_M.gguf");
    let projector = root.join("mmproj-Qwen2.5-Omni-3B-f16.gguf");
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        context_limit: NonZeroUsize::new(96),
        mmproj: Some(GgufSourceSelection::Discover(projector)),
        ..Default::default()
    };
    config.gguf_import.kv_storage = ImportedKvStorage::Float32;
    config.gguf_import.single_window_audio_max_peak_kv_bytes = NonZeroUsize::new(64 << 20);
    config.gguf_import.hf_config = Some(root.join("config.json"));
    config
        .gguf_import
        .auxiliary_configs
        .insert("audio_processor".into(), root.join("preprocessor.json"));
    let mut cuda = config.clone();
    cuda.native_device = Some(NativeDecodeDevice::Cuda { index: Some(0) });
    let Err(error) =
        Engine::prepare_model_source(&decoder, &cuda, None, ModelLoadControl::uncancelled())
    else {
        anyhow::bail!("explicit CUDA accepted the CPU-only audio worker");
    };
    assert!(format!("{error:#}").contains("requires explicit Native CPU"));
    let prepared =
        Engine::prepare_model_source(&decoder, &config, None, ModelLoadControl::uncancelled())
            .context("prepare original Q4_K_M Omni and F16 audio projector")?;
    assert!(prepared.image_input_contract().is_none());
    let tokenizer = prepared.tokenizer()?;
    let tokenization = TokenizationOptions {
        add_special: false,
        parse_special: true,
    };
    for (spelling, id) in [
        ("<|audio_bos|>", 151647),
        ("<|AUDIO|>", 151646),
        ("<|audio_eos|>", 151648),
    ] {
        assert_eq!(tokenizer.encode_with_options(spelling, tokenization)?, [id]);
        assert!(tokenizer.inner().is_special_token(spelling));
    }
    let mut prompt =
        tokenizer.encode_with_options("<|im_start|>user\n<|audio_bos|>", tokenization)?;
    let insertion = prompt.len();
    prompt.extend(tokenizer.encode_with_options(
        "<|audio_eos|>Describe this sound briefly.<|im_end|>\n<|im_start|>assistant\n",
        tokenization,
    )?);
    assert_eq!((prompt[insertion - 1], prompt[insertion]), (151647, 151648));
    assert!(!prompt.contains(&151646));
    let expected_rows = prompt.len() + 1;
    let request = || GenerateRequest {
        prompt: GeneratePrompt::TokenIds(prompt.clone()),
        options: GenerateOptions {
            max_new_tokens: 2,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    };
    let pcm = (0..641)
        .map(|i| (((i * 37) % 127) as f32 - 63.0) / 128.0)
        .collect::<Vec<_>>();
    let wav = nxrt_preprocess::audio::encode_wav_f32(&pcm, 16000, 1)?;
    let mut engine =
        Engine::from_prepared(prepared, config).context("load actual Native CPU Omni Engine")?;
    let invalid = engine
        .generate_single_window_audio_cpu(request(), &wav, insertion - 1, None)
        .unwrap_err();
    assert!(invalid.to_string().contains("opener"), "{invalid:#}");
    let invalid = engine
        .generate_single_window_audio_cpu(request(), b"not encoded audio", insertion, None)
        .unwrap_err();
    assert!(
        format!("{invalid:#}").contains("decode and preprocess"),
        "{invalid:#}"
    );
    let disconnected = GenerationControl::from_cancellation_probe(|| true);
    let cancelled = engine
        .generate_single_window_audio_cpu(request(), &wav, insertion, Some(disconnected))
        .unwrap_err();
    assert!(cancelled.is::<GenerationCancelled>(), "{cancelled:#}");
    assert_eq!(engine.native_decode_session_mut().unwrap().current_len(), 0);

    let forwards = Arc::new(Mutex::new(Vec::new()));
    let events = forwards.clone();
    let control = GenerationControl::new().with_checkpoint(move |boundary| {
        if matches!(
            boundary,
            GenerationBoundary::BeforeAudioProjection
                | GenerationBoundary::AfterAudioProjection
                | GenerationBoundary::AfterDecoderForward
        ) {
            events.lock().unwrap().push(boundary);
        }
        Ok(())
    });
    let result = engine
        .generate_single_window_audio_cpu(request(), &wav, insertion, Some(control))
        .context("run original accepted encoded audio through the CPU Engine")?;
    assert_eq!(
        result.timings.as_ref().unwrap().prompt_tokens,
        expected_rows
    );
    assert_eq!(result.token_ids.len(), 2);
    assert_eq!(
        (result.prefix_cache_hit_len, result.retained_cache_tokens),
        (0, 0)
    );
    assert_eq!(engine.native_decode_session_mut().unwrap().current_len(), 0);
    let events = forwards.lock().unwrap();
    assert_eq!(
        events.as_slice(),
        [
            GenerationBoundary::BeforeAudioProjection,
            GenerationBoundary::AfterAudioProjection,
            GenerationBoundary::AfterDecoderForward,
            GenerationBoundary::AfterDecoderForward,
        ]
    );
    eprintln!(
        "OMNI_CPU_AUDIO lexical={} insert_at={insertion} observed_audio_rows={} physical_rows={expected_rows} output_ids={:?} finish={:?} boundaries={events:?}",
        prompt.len(),
        result.timings.unwrap().prompt_tokens - prompt.len(),
        result.token_ids,
        result.finish_reason,
    );
    Ok(())
}
