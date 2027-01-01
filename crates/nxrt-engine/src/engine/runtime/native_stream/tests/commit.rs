use super::*;

#[test]
fn native_cold_postcommit_callback_error_keeps_committed_cache_and_checkpoint() -> anyhow::Result<()>
{
    let (root, cycle) = ngram_cycle_fixture()?;
    let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    ));
    let mut engine = ngram_map_engine(root.path(), mode.clone())?;
    let mut reference = ngram_engine(root.path(), false)?;
    let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    let mut generation = request(prompt.clone(), 3, true);
    generation.options.speculative_mode = Some(mode);
    let mut plain = generation.clone();
    plain.options.speculative_mode = Some(SpeculativeMode::None);
    let expected = reference.generate(plain)?;
    let mut delivered = 0;
    let error = engine
        .generate_with_tool_policy_callbacks(
            generation,
            ToolCallPolicy::Disabled,
            None,
            None,
            Some(&mut |_| {
                delivered += 1;
                anyhow::bail!("intentional buffered postcommit callback failure")
            }),
        )
        .expect_err("delivery failure must report an error after the whole buffered turn commits");
    assert!(format!("{error:#}").contains("intentional buffered postcommit callback failure"));
    assert_eq!(delivered, 1);
    let id = engine.native_default_session.unwrap();
    assert_eq!(engine.native_active_session, Some(id));
    let mut history = prompt;
    history.extend_from_slice(&expected.token_ids);
    assert_eq!(engine.native_sessions[&id].tokens.as_ref(), history);
    assert!(engine.native_sessions[&id].poison.is_none());
    let identity = engine.ensure_native_session_dispatchable(id)?;
    assert!(
        engine.native_sessions[&id]
            .ngram_checkpoint
            .as_ref()
            .unwrap()
            .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
            .unwrap()
            .as_mod()
            .is_some()
    );
    assert!(engine.last_speculative_stats().accepted_tokens > 0);
    let mut continuation = request(history, 3, false);
    continuation.options.speculative_mode = Some(SpeculativeMode::None);
    let actual = engine.generate(continuation.clone())?;
    let expected = reference.generate(continuation)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    Ok(())
}

#[test]
fn native_modulo_clone_quota_preflight_preserves_named_and_streamed_physical_state()
-> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    ));
    for (named, streaming, cold) in [
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (false, true, true),
        (true, true, true),
    ] {
        let mut engine = ngram_engine_with_proposer_budget(
            root.path(),
            SpeculativeMode::None,
            &SpeculativeMode::None,
        )?;
        let session = named.then(|| engine.create_session()).transpose()?;
        let mut prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut first = request(prompt.clone(), 3, false);
        first.options.speculative_mode = Some(mode.clone());
        let first = match session {
            Some(id) => engine.generate_in_session(id, first)?,
            None => engine.generate(first)?,
        };
        assert!(engine.last_speculative_stats().accepted_tokens > 0);
        prompt.extend_from_slice(&first.token_ids);
        let id = session.unwrap_or_else(|| engine.native_default_session.unwrap());
        let baseline = engine.native_sessions[&id].tokens.clone();
        let active = engine.native_active_session;
        let statistics = engine.last_speculative_stats();
        let identity = engine.ensure_native_session_dispatchable(id)?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = RecordedBatchSink {
            batches: batches.clone(),
            cancel: None,
            reserve_count: 0,
            fail_at: None,
        };
        let mut refused = request(prompt.clone(), 3, cold);
        refused.options.speculative_mode = Some(mode.clone());
        let error = if streaming {
            engine.generate_committed_batches_with_tool_policy_sink(
                session,
                refused,
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )
        } else {
            engine.generate_in_session(id, refused)
        }
        .expect_err("isolated working table cannot fit beside the committed modulo table");
        let message = format!("{error:#}");
        assert!(
            message.contains("ngram-mod") && message.contains("cannot reserve 16777216 bytes"),
            "named={named} streaming={streaming} cold={cold}: {message}"
        );
        assert!(!message.contains("ONNX_GENAI_BACKEND=ort"), "{message}");
        assert_eq!(
            sink.reserve_count, 0,
            "preflight must precede queue admission"
        );
        assert!(batches.lock().unwrap().is_empty());
        assert_eq!(engine.native_active_session, active);
        assert_eq!(engine.last_speculative_stats(), statistics);
        let state = &engine.native_sessions[&id];
        assert_eq!(state.tokens, baseline);
        assert!(state.poison.is_none());
        assert!(
            state
                .ngram_checkpoint
                .as_ref()
                .unwrap()
                .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                .unwrap()
                .as_mod()
                .is_some(),
            "preflight rejection must retain the committed healthy proposer"
        );
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        let mut plain = request(prompt, 3, false);
        plain.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = ngram_engine(root.path(), false)?.generate(plain.clone())?;
        let actual = match session {
            Some(id) => engine.generate_in_session(id, plain)?,
            None => engine.generate(plain)?,
        };
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
    }
    Ok(())
}

#[test]
fn native_ngram_mod_reset_none_and_zero_maximum_keep_ordinary_selection() -> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let config = crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    );
    let mut engine = ngram_map_engine(root.path(), SpeculativeMode::NgramMod(config))?;
    let session = engine.create_session()?;
    let generation = request(cycle.iter().copied().cycle().take(6).collect(), 3, false);
    engine.generate_in_session(session, generation.clone())?;
    assert!(engine.native_sessions[&session].ngram_checkpoint.is_some());
    engine.reset_session(session)?;
    assert!(engine.native_sessions[&session].ngram_checkpoint.is_none());
    let zero = crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(1024)?,
        crate::NgramModMaximumDraft::new(0)?,
    );
    for mode in [SpeculativeMode::None, SpeculativeMode::NgramMod(zero)] {
        let mut actual_request = generation.clone();
        actual_request.options.speculative_mode = Some(mode);
        let mut plain = actual_request.clone();
        plain.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = ngram_engine(root.path(), false)?.generate(plain)?;
        let actual = engine.generate_in_session(session, actual_request)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
        assert!(engine.native_sessions[&session].ngram_checkpoint.is_none());
    }
    Ok(())
}

#[test]
fn native_ngram_map_explicit_none_and_reset_preserve_ordinary_execution() -> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
        let mut engine = ngram_map_engine(
            root.path(),
            SpeculativeMode::NgramMap(ngram_map_config(kind)?),
        )?;
        let id = engine.create_session()?;
        let generation = request(cycle.iter().copied().cycle().take(6).collect(), 4, false);
        engine.generate_in_session(id, generation.clone())?;
        assert!(engine.native_sessions[&id].ngram_checkpoint.is_some());
        engine.reset_session(id)?;
        assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
        let mut ordinary = generation;
        ordinary.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = ngram_engine(root.path(), false)?.generate(ordinary.clone())?;
        let actual = engine.generate_in_session(id, ordinary)?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
        assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
    }
    Ok(())
}

#[test]
fn versioned_native_tensors_guard_admission_and_stream_publication() -> anyhow::Result<()> {
    use crate::{GenerationMedia, ServingCallbacks, ServingRequest, multimodal};
    let spec = multimodal::load(&conditioned_fixture(), &Default::default())?
        .unwrap()
        .multimodal
        .audio
        .unwrap();
    let mut engine = conditioned_decoder()?;
    let id = engine.create_session()?;
    let turn = |token, sample| -> anyhow::Result<_> {
        let mut turn = ServingRequest::from(request(vec![token], 1, false));
        turn.request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        turn.session_id = Some(id);
        turn.media = Some(GenerationMedia::Tensors(
            multimodal::MultimodalInput::from_samples(
                &spec,
                &[sample; 256],
                8000,
                nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            )?,
        ));
        Ok(turn)
    };
    let start = engine.session_version(id)?;
    let first = engine.serve_at_version(&start, turn(4, 0.)?, Default::default())?;
    let base = engine.session_version(id)?;
    assert_ne!(start, base);
    assert_eq!(engine.session_token_count(id)?, 2);
    let initial = engine
        .native_session
        .as_ref()
        .unwrap()
        .conditioning_identity();
    assert!(initial.is_some());

    let mut sink = RecordedBatchSink {
        batches: Default::default(),
        cancel: None,
        reserve_count: 0,
        fail_at: Some(1),
    };
    let mut admitted = false;
    let stale = engine
        .serve_at_version(
            &start,
            turn(5, 1.)?,
            ServingCallbacks {
                admitted: Some(&mut || admitted = true),
                stream: Some(&mut sink),
                token: None,
            },
        )
        .unwrap_err();
    assert!(stale.is::<crate::SessionVersionConflict>(), "{stale:#}");
    assert!(!admitted);
    assert_eq!(sink.reserve_count, 0);
    let refused = engine
        .serve_at_version(
            &base,
            turn(5, 1.)?,
            ServingCallbacks {
                stream: Some(&mut sink),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(
        format!("{refused:#}").contains("queue refusal"),
        "{refused:#}"
    );
    assert_eq!(engine.session_version(id)?, base);
    assert_eq!(engine.session_token_count(id)?, 2);
    assert!(sink.batches.lock().unwrap().is_empty());
    assert_eq!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .conditioning_identity(),
        initial
    );
    let next = engine.serve_at_version(
        &base,
        turn(5, 1.)?,
        ServingCallbacks {
            stream: Some(&mut sink),
            ..Default::default()
        },
    )?;
    assert_eq!(sink.batches.lock().unwrap().len(), 1);
    assert_ne!(engine.session_version(id)?, base);
    assert_eq!(engine.session_token_count(id)?, 4);
    assert_ne!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .conditioning_identity(),
        initial
    );
    assert_eq!(next.prefix_cache_hit_len, 0);
    // The replacement input conditions the entire logical token history.
    let mut fresh = turn(5, 1.)?;
    fresh.session_id = None;
    fresh.request = request(vec![4, first.token_ids[0], 5], 1, true);
    assert_eq!(
        next.token_ids,
        engine.serve(fresh, Default::default())?.token_ids
    );
    Ok(())
}

#[test]
fn versioned_pipeline_binds_only_the_observed_native_decoder() -> anyhow::Result<()> {
    use crate::PipelineGenerateRequest;
    let mut engine = conditioned_decoder()?;
    let id = engine.create_session()?;
    let base = engine.session_version(id)?;
    let call = || -> anyhow::Result<_> {
        Ok(
            PipelineGenerateRequest::new(request(vec![4], 1, false)).with_input(
                "request.audio_features",
                nxrt_model_io::Value::from_slice_f32(&[0.; 28], &[1, 7, 4])?,
            ),
        )
    };
    for invalid in [
        call()?.with_component_override("decoder", "unrelated"),
        call()?.with_negative_prompt("unused"),
    ] {
        let err = engine
            .generate_with_pipeline_at_version(&base, invalid, Default::default())
            .unwrap_err();
        assert!(err.is::<crate::InvalidNativeSessionPrompt>(), "{err:#}");
        assert_eq!(engine.session_version(id)?, base);
    }
    let expected = engine.generate_with_pipeline_request(call()?)?;
    let result = engine.generate_with_pipeline_at_version(&base, call()?, Default::default())?;
    assert_eq!(result.token_ids, expected.token_ids);
    assert_eq!(engine.session_token_count(id)?, 2);
    let after = engine.session_version(id)?;
    assert_ne!(after, base);
    let invalid = call()?.with_input(
        "unknown",
        nxrt_model_io::Value::from_slice_f32(&[0.], &[1])?,
    );
    let stale = engine
        .generate_with_pipeline_at_version(&base, invalid, Default::default())
        .unwrap_err();
    assert!(stale.is::<crate::SessionVersionConflict>(), "{stale:#}");
    assert_eq!(engine.session_version(id)?, after);
    Ok(())
}

#[test]
fn pipeline_generation_requires_the_exact_live_native_owner() -> anyhow::Result<()> {
    use crate::PipelineGenerateRequest;
    for (streaming, conditioned) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut engine = if conditioned {
            conditioned_decoder()?
        } else {
            engine()?
        };
        let id = engine.create_session()?;
        let closed = engine.create_session()?;
        engine.close_session(closed)?;
        let mut sink = RecordedBatchSink {
            batches: Default::default(),
            cancel: None,
            reserve_count: 0,
            fail_at: None,
        };
        let run = |engine: &mut Engine,
                   name: Option<String>,
                   admitted: &mut bool,
                   sink: &mut RecordedBatchSink| {
            let mut call = PipelineGenerateRequest::new(request(vec![4], 1, false));
            if conditioned {
                call = call.with_input(
                    "request.audio_features",
                    nxrt_model_io::Value::from_slice_f32(&[0.; 28], &[1, 7, 4])?,
                );
            }
            call.session_id = name;
            let mut on_admitted = || *admitted = true;
            if streaming {
                engine.generate_with_pipeline_stream_callbacks(
                    call,
                    Some(&mut on_admitted),
                    None,
                    sink,
                )
            } else {
                engine.generate_with_pipeline_callbacks(call, Some(&mut on_admitted), None)
            }
        };
        let mut admitted = false;
        run(&mut engine, None, &mut admitted, &mut sink)?;
        assert!(admitted);
        let private = engine.native_default_session.unwrap();
        let base = engine.native_session_version(id)?;
        let cached = engine.native_sessions[&private].tokens.to_vec();
        let accesses = engine.native_access_counter;
        let reservations = sink.reserve_count;
        for name in [
            format!("0{id}"),
            format!("+{id}"),
            "raw".into(),
            String::new(),
            closed.to_string(),
            private.to_string(),
            u64::MAX.to_string(),
        ] {
            admitted = false;
            let err = run(&mut engine, Some(name.clone()), &mut admitted, &mut sink)
                .expect_err("an explicit owner must never fall back to anonymous generation");
            let message = format!("{err:#}");
            assert!(
                message.contains(&format!("{name:?}")) && message.contains("create_session"),
                "{message}"
            );
            assert!(!admitted);
            assert_eq!(sink.reserve_count, reservations);
            assert_eq!(engine.native_access_counter, accesses);
            assert_eq!(engine.native_session_version(id)?, base);
            assert_eq!(engine.native_sessions[&private].tokens.as_slice(), cached);
        }
        run(&mut engine, Some(id.to_string()), &mut admitted, &mut sink)?;
        assert!(admitted);
        assert_eq!(engine.session_token_count(id)?, 2);
        assert_ne!(engine.native_session_version(id)?, base);
        assert_eq!(sink.reserve_count > reservations, streaming);
    }
    Ok(())
}
