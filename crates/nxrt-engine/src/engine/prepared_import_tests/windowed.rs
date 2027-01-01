use super::*;

#[test]
fn prepared_windowed_cpu_worker_bounds_and_restores_prior_text_owner() -> anyhow::Result<()> {
    use crate::multimodal::windowed_image::{WindowedImageInput, WindowedImageKvLimitExceeded};
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    use nxrt_scheduler::{ByteBudget, Scheduler, SchedulerConfig};
    use std::{
        num::NonZeroUsize,
        sync::atomic::{AtomicUsize, Ordering},
    };
    let root = tempfile::tempdir()?;
    let decoder = root.path().join("decoder.gguf");
    let projector = root.path().join("mmproj.gguf");
    let mut fixture = windowed_source::Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    std::fs::write(&decoder, fixture.qwen2vl_container(Some(&[2, 1, 3, 0])))?;
    std::fs::write(
        &projector,
        windowed_source::windowed_combined_projector(fixture.hidden),
    )?;
    let mut policy = config();
    policy.native_device = Some(crate::NativeDecodeDevice::Cpu);
    policy.mmproj = Some(GgufSourceSelection::Discover(projector));
    policy.context_limit = NonZeroUsize::new(32);
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&decoder, policy, None, ModelLoadControl::uncancelled())
    };
    let Err(error) = prepare(&policy) else {
        panic!("ordinary companion selection must not enable the Qwen2A audio role");
    };
    assert!(format!("{error:#}").contains("automatic companion admission does not yet bind"));
    policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(65536);
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let image_input = || WindowedImageInput {
        encoded: image,
        insert_at: 3,
    };
    let request = |media, max_new_tokens| crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(if media {
            vec![1, 2, 3, 4, 5]
        } else {
            vec![1, 2, 5]
        }),
        options: crate::GenerateOptions {
            max_new_tokens,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
    };
    let prepared = prepare(&policy)?;
    assert!(
        prepared.image_input_contract().is_none(),
        "HTTP structured media must remain unadvertised"
    );
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy.clone())?;
    let spoof = crate::PipelineGenerateRequest::new(request(true, 3)).with_input(
        "image.initial_rotary",
        nxrt_model_io::Value::from_slice_i64(&[i64::MAX], &[1])?,
    );
    let error = engine.generate_with_pipeline_request(spoof).unwrap_err();
    assert!(format!("{error:#}").contains("does not accept application workflow inputs"));
    let spoof = crate::PipelineGenerateRequest::new(request(true, 3)).with_input(
        "image.positions",
        nxrt_model_io::Value::from_slice_i64(&[0; 33], &[3, 1, 11])?,
    );
    let Err(error) = engine.run_pipeline_outputs(spoof) else {
        panic!("raw workflow execution cannot supply a shape-correct false image tape");
    };
    assert!(format!("{error:#}").contains("does not accept application workflow inputs"));
    let prior = engine.generate_windowed_cpu(request(false, 2), None, None)?;
    assert_eq!(prior.timings.as_ref().unwrap().prompt_tokens, 3);
    let owner = engine.native_active_session;
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let assert_restored = |engine: &mut Engine| -> anyhow::Result<()> {
        assert_eq!(engine.native_active_session, owner);
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(restored.len(), baseline.len());
        assert_eq!(restored.host_contents(), baseline.host_contents());
        assert_eq!(restored.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
        assert_eq!(restored.semantic_contents(), baseline.semantic_contents());
        Ok(())
    };
    let truncated = || WindowedImageInput {
        encoded: &image[..image.len() / 2],
        ..image_input()
    };
    let budget = ByteBudget::new(16);
    let scheduler = std::mem::replace(
        &mut engine.scheduler,
        Scheduler::with_byte_budget(
            SchedulerConfig {
                bytes_per_token: Some(2),
                ..Default::default()
            },
            budget.clone(),
        ),
    );
    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        error.chain().any(|cause| matches!(
            cause.downcast_ref::<nxrt_scheduler::SchedulerAdmissionError>(),
            Some(nxrt_scheduler::SchedulerAdmissionError::ByteBudget { .. })
        )),
        "{error:#}"
    );
    assert_eq!(budget.used(), 0);
    engine.scheduler = scheduler;

    let capture_bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_reservation_bytes()?;
    let memory = engine.governor.memory().clone();
    let registry = memory
        .pressure_registry(Tier::Host)
        .context("windowed worker Host pressure registry")?;
    registry.reclaim(u64::MAX)?;
    let available = memory.available(Tier::Host);
    assert!(available >= capture_bytes && capture_bytes > 0);
    let pressure = super::super::super::native_session_snapshot::reserve(
        &memory,
        available - capture_bytes / 2,
    )?;
    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("reserve host memory for atomic decoder prompt replacement"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    drop(pressure);
    assert_restored(&mut engine)?;

    let error = engine
        .generate_windowed_cpu(request(true, 3), Some(truncated()), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("decode admitted image 0"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_restored(&mut engine)?;

    // The same header is admissible, but a disconnected caller must not
    // reach the pixel decode that failed above.
    let chat_prompt = || prepared.prepare_windowed_chat_prompt("a b c<image>d e", "a b e", 29);
    let chat_image = |bytes: &[u8]| chat_prompt()?.bind_image(bytes.to_vec());
    assert_eq!(chat_prompt()?.token_ids(), &[1, 2, 3, 4, 5]);
    let pending = chat_image(truncated().encoded)?;
    assert_eq!(pending.prompt_rows(), 11);
    let disconnected = crate::GenerationControl::from_cancellation_probe(|| true);
    let error = engine
        .generate_prepared_windowed_cpu(
            pending,
            request(true, 3).options,
            Some(disconnected),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::GenerationCancelled>()
            .is_some_and(|cancelled| {
                cancelled.boundary == crate::GenerationBoundary::BeforeImageProjection
            }),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_restored(&mut engine)?;
    let retry = engine.generate_prepared_windowed_cpu(
        chat_image(image)?,
        request(true, 3).options,
        None,
        None,
        None,
    )?;
    assert_eq!(retry.timings.as_ref().unwrap().prompt_tokens, 11);
    assert!(engine.native_active_session.is_none());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    assert_eq!(
        engine
            .generate_windowed_cpu(request(false, 2), None, None)?
            .token_ids,
        prior.token_ids
    );
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&forwards);
    let abort = crate::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::AfterDecoderForward
            && count.fetch_add(1, Ordering::SeqCst) == 2
        {
            anyhow::bail!("abort after the first advanced image rotary carry");
        }
        Ok(())
    });
    let mut delivered = 0;
    let error = engine
        .generate_prepared_windowed_cpu(
            chat_image(image)?,
            request(true, 3).options,
            Some(abort),
            None,
            Some(&mut |_| {
                delivered += 1;
                Ok(())
            }),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("abort after the first advanced image rotary carry"));
    assert_eq!(forwards.load(Ordering::SeqCst), 3);
    assert_eq!(delivered, 0);
    assert_eq!(engine.native_active_session, owner);
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(restored.len(), baseline.len());
    assert_eq!(restored.host_contents(), baseline.host_contents());
    assert_eq!(restored.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
    assert_eq!(restored.semantic_contents(), baseline.semantic_contents());
    let retry = engine.generate_windowed_cpu(request(true, 3), Some(image_input()), None)?;
    let foreign_image = chat_image(image)?;
    let mut fresh = Engine::from_prepared(prepared, policy.clone())?;
    let baseline_image =
        fresh.generate_windowed_cpu(request(true, 3), Some(image_input()), None)?;
    assert_eq!(retry.timings.as_ref().unwrap().prompt_tokens, 11);
    assert_eq!(retry.token_ids, baseline_image.token_ids);
    assert_eq!(retry.retained_cache_tokens, 0);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 13);
    let text = engine.generate_windowed_cpu(request(false, 2), None, None)?;
    assert_eq!(text.token_ids, prior.token_ids);

    // This ceiling covers one 11-row replacement but not that replacement
    // while the prior text owner's actual Host rollback payload is still live.
    policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(11 * 192);
    let prepared = prepare(&policy)?;
    let mut tight = Engine::from_prepared(Arc::clone(&prepared), policy.clone())?;
    let mut no_prior = Engine::from_prepared(prepared, policy)?;
    let error = tight
        .generate_prepared_windowed_cpu(foreign_image, request(true, 1).options, None, None, None)
        .unwrap_err();
    assert!(
        error.to_string().contains("different loaded model"),
        "{error:#}"
    );
    assert_eq!(
        no_prior
            .generate_windowed_cpu(request(true, 1), Some(image_input()), None)?
            .timings
            .as_ref()
            .unwrap()
            .prompt_tokens,
        11
    );
    tight.generate_windowed_cpu(request(false, 2), None, None)?;
    let before = tight.workflow.native_component_run_count().unwrap();
    // The truncated PNG still has a readable header. A pixel decode would
    // fail with a different error, so the byte cap must precede projection.
    let error = tight
        .generate_windowed_cpu(request(true, 1), Some(truncated()), None)
        .unwrap_err();
    assert!(error.is::<WindowedImageKvLimitExceeded>(), "{error:#}");
    let error = format!("{error:#}");
    assert!(
        error.contains("retained Host rollback bytes") && error.contains("2112-byte Host KV limit"),
        "{error}"
    );
    assert_eq!(tight.workflow.native_component_run_count().unwrap(), before);
    assert_eq!(
        tight
            .generate_windowed_cpu(request(false, 1), None, None)?
            .token_ids,
        prior.token_ids[..1]
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and NXRT_KV_MIN_BUCKET=32"]
fn original_windowed_cuda_uses_governed_eager_device_and_retires_each_turn() -> anyhow::Result<()> {
    use crate::multimodal::windowed_image::WindowedImageKvLimitExceeded;
    use std::num::NonZeroUsize;

    assert_eq!(
        std::env::var("NXRT_KV_MIN_BUCKET").ok().as_deref(),
        Some("32"),
        "set NXRT_KV_MIN_BUCKET=32 for this ignored growth test; the normal initial bucket can already hold the image"
    );
    let (policy, decoder, image) = original_windowed_cuda_fixture()?;
    let options = GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&decoder, policy, None, ModelLoadControl::uncancelled())
    };
    let frame = |prepared: &Arc<PreparedModel>, bytes: &[u8]| {
        let image = original_windowed_image_frame(prepared, bytes)?;
        assert_eq!(image.prompt_rows(), 118);
        Ok::<_, anyhow::Error>(image)
    };

    let reference = {
        let mut cpu_policy = policy.clone();
        cpu_policy.native_device = Some(crate::NativeDecodeDevice::Cpu);
        cpu_policy.limits = ResourceLimits::default();
        cpu_policy.gguf_import.windowed_image_max_peak_kv_bytes = NonZeroUsize::new(96 << 20);
        cpu_policy.gguf_import.windowed_cuda_image_max_peak_kv_bytes = None;
        let prepared = prepare(&cpu_policy)?;
        let mut engine = Engine::from_prepared(Arc::clone(&prepared), cpu_policy)?;
        let output = engine.generate_prepared_windowed_cpu(
            frame(&prepared, &image)?,
            options.clone(),
            None,
            None,
            None,
        )?;
        assert_eq!(output.token_ids, [6033, 151645]);
        output.token_ids
    };
    let prepared = prepare(&policy)?;
    assert!(
        !prepared.has_windowed_image_worker(),
        "the public CPU image route must stay closed"
    );
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let native = engine
        .native_session
        .as_ref()
        .context("missing governed CUDA decoder")?;
    assert!(native.commits_on_demand());
    assert!(!native.supports_past_snapshots());
    assert_eq!(
        native.inference_session().device_id(),
        nxrt_ir::DeviceId::cuda(0)
    );
    assert!(
        native
            .inference_session()
            .heterogeneous_placement_report()
            .is_none()
    );
    let before = engine
        .native_cuda_debug_stats()
        .context("missing Device allocation witness")?;
    assert!(!before.graph.enabled);
    let assert_empty = |engine: &Engine| {
        assert!(engine.native_sessions.is_empty());
        assert!(engine.native_active_session.is_none());
        assert!(engine.native_default_session.is_none());
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    };

    let owner = engine.create_session()?;
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, &image)?, options.clone(), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("cannot replace an existing decoder owner"),
        "{error:#}"
    );
    assert!(engine.native_sessions.contains_key(&owner));
    engine.close_session(owner)?;
    assert_empty(&engine);

    let truncated = &image[..image.len() / 2];
    let error = engine
        .generate_prepared_windowed_cuda(
            frame(&prepared, truncated)?,
            GenerateOptions {
                max_new_tokens: 2048,
                ..options.clone()
            },
            None,
        )
        .unwrap_err();
    assert!(error.is::<WindowedImageKvLimitExceeded>(), "{error:#}");
    assert!(error.to_string().contains("Device KV limit"));
    assert_empty(&engine);
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, truncated)?, options.clone(), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("decode admitted image"),
        "{error:#}"
    );
    assert_empty(&engine);
    assert_eq!(
        engine.native_cuda_debug_stats().unwrap().kv_growth_events,
        before.kv_growth_events
    );

    let fault = crate::GenerationControl::new().with_checkpoint(|boundary| {
        anyhow::ensure!(
            boundary != crate::GenerationBoundary::AfterDecoderForward,
            "abort after actual governed CUDA prefill"
        );
        Ok(())
    });
    let error = engine
        .generate_prepared_windowed_cuda(frame(&prepared, &image)?, options.clone(), Some(fault))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("abort after actual governed CUDA prefill"),
        "{error:#}"
    );
    assert_empty(&engine);

    let output =
        engine.generate_prepared_windowed_cuda(frame(&prepared, &image)?, options, None)?;
    assert_eq!(output.timings.as_ref().unwrap().prompt_tokens, 118);
    assert_eq!(output.token_ids, reference);
    assert_eq!(output.retained_cache_tokens, 0);
    assert_empty(&engine);
    let after = engine.native_cuda_debug_stats().unwrap();
    assert_eq!(after.graph.captures, 0);
    assert_eq!(after.graph.replays, 0);
    assert_eq!(after.graph.fallbacks, 0);
    assert_eq!(after.kv_transfers.host_download_bytes, 0);
    assert!(before.max_len < before.hard_max_len, "{before:?}");
    assert!(
        after.kv_growth_events > before.kv_growth_events,
        "{before:?} -> {after:?}"
    );
    eprintln!(
        "governed Omni: physical prefill=118, tokens={:?}, KV capacity {}->{}, growth {}->{}, retained logical rows={}",
        output.token_ids,
        before.max_len,
        after.max_len,
        before.kv_growth_events,
        after.kv_growth_events,
        after.logical_len
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and NXRT_CUDA_KV_MAX_LEN=117"]
fn original_windowed_cuda_checks_loaded_capacity_before_projection() -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (policy, decoder, image) = original_windowed_cuda_fixture()?;
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let before = engine
        .native_cuda_debug_stats()
        .context("missing loaded CUDA capacity")?;
    assert_eq!(
        before.hard_max_len, 117,
        "run with NXRT_CUDA_KV_MAX_LEN=117"
    );
    let reached_projection = Arc::new(AtomicBool::new(false));
    let control = || {
        let reached = Arc::clone(&reached_projection);
        Some(
            crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == crate::GenerationBoundary::BeforeImageProjection {
                    reached.store(true, Ordering::SeqCst);
                }
                Ok(())
            }),
        )
    };
    let options = GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let frame = original_windowed_image_frame(&prepared, &image)?;
    assert_eq!(frame.prompt_rows(), 118);
    let error = engine
        .generate_prepared_windowed_cuda(frame, options.clone(), control())
        .unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<crate::ContextLimitError>(),
            Some(crate::ContextLimitError::ExceededPrompt {
                maximum: 117,
                prompt_tokens: 118
            })
        ),
        "{error:#}"
    );
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));

    let small_png =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let small = || original_windowed_image_frame(&prepared, small_png);
    let owner = engine.create_session()?;
    let error = engine
        .generate_prepared_windowed_cuda(small()?, options.clone(), control())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("cannot replace an existing decoder owner"),
        "{error:#}"
    );
    assert_eq!(engine.native_sessions.len(), 1);
    assert!(engine.native_sessions.contains_key(&owner));
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));
    engine.close_session(owner)?;

    let draft = GenerateOptions {
        speculative_mode: Some(crate::SpeculativeMode::DraftModel),
        temperature: 0.7,
        greedy: false,
        ..options.clone()
    };
    assert!(!draft.selects_greedily());
    let error = engine
        .generate_prepared_windowed_cuda(small()?, draft, control())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("does not support speculation"),
        "{error:#}"
    );
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().as_ref(), Some(&before));
    assert!(!reached_projection.load(Ordering::SeqCst));

    let frame = small()?;
    let rows = frame.prompt_rows();
    assert_eq!(rows, 49);
    let result = engine.generate_prepared_windowed_cuda(
        frame,
        GenerateOptions {
            max_context: Some(rows + 1),
            ..options
        },
        control(),
    )?;
    assert!(reached_projection.load(Ordering::SeqCst));
    assert_eq!(result.timings.as_ref().unwrap().prompt_tokens, rows);
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(result.retained_cache_tokens, 0);
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_cuda_debug_stats().unwrap().logical_len, 0);
    eprintln!(
        "hard CUDA limit 117 refused 118 before projection; healthy {rows}-row retry on same Engine"
    );
    Ok(())
}
