use super::*;

#[test]
fn prepared_single_window_cpu_audio_splices_mask_rows_and_retires_each_turn() -> anyhow::Result<()>
{
    use crate::{GenerationBoundary, GenerationCancelled, GenerationControl, NativeDecodeDevice};
    use nxrt_model_io::{
        ChatMessage, ChatTemplate, TemplateContent, TemplateContentPart, TemplateLimits,
    };
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };
    const TEMPLATE: &str = "{% for part in messages[0].content %}{% if part.type == 'audio' %}c<image>d{% else %}{{ part.text }}{% endif %}{% endfor %}";
    let root = tempfile::tempdir()?;
    let decoder_path = root.path().join("decoder.gguf");
    let projector = root.path().join("mmproj.gguf");
    let processor = root.path().join("preprocessor.json");
    let thinker = root.path().join("config.json");
    let mut fixture = windowed_source::Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    std::fs::write(
        &decoder_path,
        fixture.qwen2vl_container_with_template(Some(&[2, 1, 3, 0]), Some(TEMPLATE)),
    )?;
    std::fs::write(
        &projector,
        windowed_source::qwen2a_audio_projector(fixture.hidden),
    )?;
    std::fs::write(&processor, br#"{"feature_extractor_type":"WhisperFeatureExtractor","sampling_rate":32,"feature_size":1,"n_fft":8,"hop_length":2,"chunk_length":1,"n_samples":32,"nb_max_frames":16,"padding_side":"right","padding_value":0,"dither":0,"return_attention_mask":true}"#)?;
    let config_json = |placeholder| {
        serde_json::json!({"thinker_config":{
            "audio_start_token_id":3,"audio_token_index":placeholder,"audio_end_token_id":4,
            "audio_config":{"num_mel_bins":1,"d_model":4,"encoder_layers":1,
            "encoder_attention_heads":1,"max_source_positions":4,"n_window":4,"output_dim":fixture.hidden}
        }})
    };
    std::fs::write(&thinker, serde_json::to_vec(&config_json(7))?)?;
    let mut policy = config();
    policy.native_device = Some(NativeDecodeDevice::Cpu);
    policy.context_limit = NonZeroUsize::new(32);
    policy.mmproj = Some(GgufSourceSelection::Discover(projector));
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&decoder_path, policy, None, ModelLoadControl::uncancelled())
    };
    let Err(error) = prepare(&policy) else {
        anyhow::bail!("automatic Qwen2A companion admission must stay closed");
    };
    assert!(format!("{error:#}").contains("automatic companion admission"));
    policy.gguf_import.single_window_audio_max_peak_kv_bytes = NonZeroUsize::new(65536);
    policy.gguf_import.hf_config = Some(thinker.clone());
    policy
        .gguf_import
        .auxiliary_configs
        .insert("audio_processor".into(), processor);
    let mut cuda = policy.clone();
    cuda.native_device = Some(NativeDecodeDevice::Cuda { index: Some(0) });
    let Err(error) = prepare(&cuda) else {
        anyhow::bail!("CPU audio policy must not discover or load a CUDA plugin");
    };
    assert!(format!("{error:#}").contains("requires explicit Native CPU"));
    std::fs::write(&thinker, serde_json::to_vec(&config_json(1))?)?;
    let Err(error) = prepare(&policy) else {
        anyhow::bail!("ordinary lexical token must not substitute for the audio placeholder");
    };
    assert!(format!("{error:#}").contains("decoder special tokens"));
    let alias_decoder = root.path().join("decoder-with-normalized-token-alias.gguf");
    let alias = fixture.qwen2vl_container_with_tokenizer(Some(&[2, 1, 3, 0]), None, |document| {
        let vocab = document["model"]["vocab"].as_object_mut().unwrap();
        assert_eq!(vocab.remove("e"), Some(5.into()));
        vocab.insert("A".into(), 5.into());
        document["normalizer"] = serde_json::json!({"type": "Lowercase"});
        document["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": 5, "content": "A", "special": true, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": true
            }));
        let tokenizer = Tokenizer::from_json_bytes(document.to_string().as_bytes(), "audio alias")
            .expect("the embedded tokenizer must admit both spellings");
        assert!(tokenizer.token_id_inventory().contains(1));
        assert!(tokenizer.token_id_inventory().contains(5));
        assert_eq!(tokenizer.inner().id_to_token(1).as_deref(), Some("a"));
        assert_eq!(tokenizer.inner().token_to_id("a"), Some(5));
    });
    std::fs::write(&alias_decoder, alias)?;
    let Err(error) = Engine::prepare_model_source(
        &alias_decoder,
        &policy,
        None,
        ModelLoadControl::uncancelled(),
    ) else {
        anyhow::bail!("special token 5 must not admit ordinary audio placeholder ID 1");
    };
    assert!(
        format!("{error:#}").contains("decoder special tokens"),
        "{error:#}"
    );
    std::fs::write(&thinker, serde_json::to_vec(&config_json(7))?)?;
    let prepared = prepare(&policy)?;
    let limits = TemplateLimits {
        max_output_bytes: NonZeroUsize::new(4096).unwrap(),
        max_operations: NonZeroU64::new(100_000).unwrap(),
    };
    let message = |middle| {
        ChatMessage::user("").with_content_parts(vec![
            TemplateContentPart::Text { text: "a ".into() },
            middle,
            TemplateContentPart::Text { text: " b".into() },
        ])
    };
    let audio = message(TemplateContentPart::Audio {});
    let prepared_prompt =
        prepared.prepare_single_window_audio_chat_prompt(std::slice::from_ref(&audio), limits)?;
    let prompt_ids = prepared_prompt.token_ids().to_vec();
    let insertion = prepared_prompt.insertion;
    assert_eq!((prompt_ids.as_slice(), insertion), (&[1, 3, 4, 2][..], 2));
    let mut literal = audio.clone();
    let TemplateContent::Parts(parts) = &mut literal.content else {
        unreachable!()
    };
    parts.push(TemplateContentPart::Text {
        text: " c<image>d".into(),
    });
    for (messages, message_fragment) in [
        (
            vec![audio.clone(), audio.clone()],
            "exactly one typed audio slot",
        ),
        (
            vec![literal],
            "empty audio control contains reserved audio tokens",
        ),
        (vec![message(TemplateContentPart::Image)], "remove image"),
        (
            vec![audio.clone().with_tool_calls(serde_json::json!([]))],
            "without tools",
        ),
        (
            vec![
                ChatMessage::assistant("").with_content_parts(vec![TemplateContentPart::Audio {}]),
            ],
            "typed audio slot in a user message",
        ),
    ] {
        let error = prepared
            .prepare_single_window_audio_chat_prompt(&messages, limits)
            .err()
            .context("unsupported audio TemplateContent was admitted")?;
        assert!(format!("{error:#}").contains(message_fragment), "{error:#}");
    }
    let imported = prepared.import().unwrap();
    let worker = imported.windowed_audio.as_ref().unwrap();
    let facts = imported
        .metadata
        .package
        .as_ref()
        .unwrap()
        .tokenizer
        .as_ref()
        .unwrap()
        .special_tokens
        .as_ref()
        .unwrap();
    let mut colliding = facts.clone();
    colliding.bos_token_id = Some(3);
    for (template, facts, message_fragment) in [
        (
            TEMPLATE.replace("c<image>d", "e c<image>d"),
            facts,
            "changed tokens outside",
        ),
        (TEMPLATE.replace("c<image>d", ""), facts, "did not emit"),
        (
            TEMPLATE.replace("c<image>d", "c<image>dc<image>d"),
            facts,
            "exactly one contiguous",
        ),
        (
            TEMPLATE.to_owned(),
            &colliding,
            "collides with another decoder tokenizer role",
        ),
    ] {
        let error = worker
            .prepare_chat_prompt(
                &ChatTemplate::from_source(template),
                &imported.tokenizer,
                facts,
                std::slice::from_ref(&audio),
                limits,
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains(message_fragment), "{error:#}");
    }
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let request = || GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(prompt_ids.clone()),
        options: GenerateOptions {
            max_new_tokens: 2,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    };
    let wav = |count| {
        nxrt_preprocess::audio::encode_wav_f32(
            &(0..count)
                .map(|i| (i as f32 * 0.3).sin())
                .collect::<Vec<_>>(),
            32,
            1,
        )
    };
    let clip = wav(9)?;
    let mut probe = request();
    let (rows, turn) = worker.plan(
        &mut probe,
        &clip,
        insertion,
        &prepared.import().unwrap().tokenizer,
        crate::multimodal::windowed_audio::AudioRequestLimits {
            retained_host_bytes: 0,
            host_headroom: u64::MAX,
            reserve_output: false,
        },
    )?;
    assert_eq!(rows, 5);
    let mut bound = crate::PipelineGenerateRequest::new(probe);
    let wrong = nxrt_session::Tensor::zeros(DataType::Float32, vec![2, fixture.hidden])?;
    assert!(
        turn.bind(wrong, &mut bound)
            .unwrap_err()
            .to_string()
            .contains("admitted Float32 output")
    );
    assert!(bound.inputs.is_empty());
    let nonfinite =
        nxrt_session::Tensor::from_f32(&[1, fixture.hidden], &vec![f32::NAN; fixture.hidden])?;
    assert!(
        turn.bind(nonfinite, &mut bound)
            .unwrap_err()
            .to_string()
            .contains("nonfinite")
    );
    assert!(bound.inputs.is_empty());
    let correct = nxrt_session::Tensor::zeros(DataType::Float32, vec![1, fixture.hidden])?;
    turn.bind(correct, &mut bound)?;
    assert_eq!(bound.inputs["audio.positions"].shape(), [3, 1, 5]);
    assert_eq!(
        bound.inputs["audio.positions"].to_vec_i64()?,
        [0, 1, 2, 3, 4].repeat(3)
    );
    assert_eq!(bound.inputs["audio.initial_rotary"].to_vec_i64()?, [5]);
    let baseline = engine
        .workflow
        .native_component_run_count()
        .context("missing native splice runtime")?;
    let assert_empty = |engine: &Engine| {
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        assert!(
            engine
                .native_sessions
                .values()
                .all(|owner| owner.tokens.is_empty())
        );
    };
    for (bad_clip, fragment) in [
        (b"not a WAV".to_vec(), "preprocess"),
        (wav(4)?, "valid mel frames"),
        (wav(17)?, "valid mel frames"),
    ] {
        let error = engine
            .generate_single_window_audio_cpu(request(), &bad_clip, 2, None)
            .unwrap_err();
        assert!(format!("{error:#}").contains(fragment), "{error:#}");
        assert_eq!(engine.workflow.native_component_run_count(), Some(baseline));
        assert_empty(&engine);
    }
    assert!(
        engine
            .generate(request())
            .unwrap_err()
            .to_string()
            .contains("generate_single_window_audio_cpu")
    );
    assert!(
        engine
            .generate_single_window_audio_cpu(request(), &clip, 1, None)
            .unwrap_err()
            .to_string()
            .contains("opener")
    );
    let mut tight = request();
    tight.options.max_context = Some(5);
    assert!(
        engine
            .generate_single_window_audio_cpu(tight, &clip, 2, None)
            .unwrap_err()
            .is::<crate::ContextLimitError>()
    );
    let mut at_loaded_limit = request();
    at_loaded_limit.options.max_context = Some(64);
    let crate::GeneratePrompt::TokenIds(ids) = &mut at_loaded_limit.prompt else {
        unreachable!();
    };
    ids.resize(31, 1);
    assert!(matches!(
        engine
            .generate_single_window_audio_cpu(at_loaded_limit, &clip, 2, None)
            .unwrap_err()
            .downcast_ref::<crate::ContextLimitError>(),
        Some(crate::ContextLimitError::ExceededPrompt {
            maximum: 32,
            prompt_tokens: 32,
        })
    ));
    assert_eq!(engine.workflow.native_component_run_count(), Some(baseline));
    let raw = crate::PipelineGenerateRequest::new(request()).with_input(
        "audio.initial_rotary",
        nxrt_model_io::Value::from_slice_i64(&[5], &[1])?,
    );
    assert!(
        engine
            .generate_with_pipeline_request(raw)
            .unwrap_err()
            .to_string()
            .contains("does not accept application workflow inputs")
    );
    for boundary in [
        GenerationBoundary::BeforeAudioProjection,
        GenerationBoundary::AfterAudioProjection,
        GenerationBoundary::AfterDecoderForward,
    ] {
        let seen = Arc::new(AtomicUsize::new(0));
        let observed = seen.clone();
        let lifecycle = GenerationControl::new();
        let cancel = lifecycle.clone();
        let control = lifecycle.with_checkpoint(move |at| {
            if at == boundary {
                observed.fetch_add(1, Ordering::SeqCst);
                assert!(cancel.cancel());
            }
            Ok(())
        });
        let before = engine.workflow.native_component_run_count();
        let error = engine
            .generate_single_window_audio_cpu(request(), &clip, 2, Some(control))
            .unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<GenerationCancelled>()
                .map(|error| error.boundary),
            Some(boundary),
            "{error:#}"
        );
        assert_eq!(seen.load(Ordering::SeqCst), 1);
        if boundary != GenerationBoundary::AfterDecoderForward {
            assert_eq!(engine.workflow.native_component_run_count(), before);
        }
        assert_empty(&engine);
    }
    let turn = engine.generate_single_window_audio_cpu(request(), &clip, insertion, None)?;
    assert_eq!(turn.timings.as_ref().unwrap().prompt_tokens, 5);
    assert_eq!(turn.token_ids.len(), 2);
    assert_eq!(turn.retained_cache_tokens, 0);
    assert_eq!(turn.prefix_cache_hit_len, 0);
    assert!(engine.workflow.native_component_run_count().unwrap() > baseline);
    assert_empty(&engine);
    let retry = engine.generate_single_window_audio_cpu(request(), &clip, insertion, None)?;
    assert_eq!(retry.token_ids, turn.token_ids);
    assert_eq!(retry.prefix_cache_hit_len, 0);
    assert_empty(&engine);

    let serving = |control| -> anyhow::Result<crate::ServingRequest> {
        let prompt = prepared
            .prepare_single_window_audio_chat_prompt(std::slice::from_ref(&audio), limits)?;
        Ok(crate::ServingRequest {
            request: request(),
            media: Some(crate::GenerationMedia::WindowedCpuAudio {
                prompt: Box::new(prompt),
                encoded: clip.clone(),
                reserve_output: true,
            }),
            control,
            ..request().into()
        })
    };
    let (events, receiver) = tokio::sync::mpsc::channel::<()>(1);
    let receiver = Mutex::new(Some(receiver));
    let control = GenerationControl::from_cancellation_probe(move || events.is_closed())
        .with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterDecoderForward {
                drop(receiver.lock().unwrap().take());
            }
            Ok(())
        });
    let mut admitted = false;
    let mut published = 0;
    let error = engine
        .serve(
            serving(control)?,
            crate::ServingCallbacks {
                admitted: Some(&mut || admitted = true),
                token: Some(&mut |_| {
                    published += 1;
                    Ok(())
                }),
                stream: None,
            },
        )
        .unwrap_err();
    assert!(admitted);
    assert_eq!(
        published, 0,
        "a cancelled buffered turn must not publish a token"
    );
    assert!(error.is::<GenerationCancelled>(), "{error:#}");
    assert_empty(&engine);
    let retry = engine.serve(
        serving(GenerationControl::new())?,
        crate::ServingCallbacks::default(),
    )?;
    assert_eq!(retry.token_ids, turn.token_ids);
    assert_empty(&engine);
    Ok(())
}
