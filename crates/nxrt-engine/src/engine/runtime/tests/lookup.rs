use super::*;

/// The callback the server passes here emits `DriverEvent::Token`
/// immediately. Both routes must therefore retain all callback payloads
/// until their native turn has committed.
#[test]
fn cold_native_and_prompt_lookup_flush_staged_tokens_once_in_order() -> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut observed = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            observed.push(token.token_id);
            Ok(())
        };

        let result = engine.generate_with_callback(request, Some(&mut callback))?;
        assert_eq!(
            observed, result.token_ids,
            "{route} must flush each committed staged token once and in order"
        );
        assert_eq!(
            observed.len(),
            result.token_ids.len(),
            "{route} must neither omit nor duplicate a staged token"
        );
    }
    Ok(())
}

/// A one-token staging limit injects an error only after the first native
/// token has been selected and buffered. It exercises the same public cold
/// route the server calls, whose callback directly publishes token events.
#[test]
fn cold_native_and_prompt_lookup_abort_after_staging_without_publishing_tokens()
-> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut externally_published = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            externally_published.push(token.token_id);
            Ok(())
        };

        let error = with_native_output_stage_limit_for_test(1, || {
            engine.generate_with_callback(request.clone(), Some(&mut callback))
        })
        .expect_err("{route} must fail when its second staged token exceeds the test limit");
        let message = format!("{error:#}");
        assert!(
            message.contains("output staging exhausted its 1-token admission after buffering 1"),
            "{route} must fail after staging token one, got: {message}"
        );
        assert!(
            externally_published.is_empty(),
            "{route} must not publish a DriverEvent::Token-shaped callback from an aborted turn"
        );
        assert_eq!(
            engine.native_active_session, None,
            "{route} must restore the cold native-session baseline"
        );
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .expect("native engine owns its decode session")
                .current_len(),
            0,
            "{route} must restore the cold native decoder baseline"
        );

        let mut retry_events = Vec::new();
        let mut retry_callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            retry_events.push(token.token_id);
            Ok(())
        };
        let retry = engine.generate_with_callback(request.clone(), Some(&mut retry_callback))?;
        let mut control = tiny_native_cold_engine()?;
        let expected = control.generate(request)?;
        assert_eq!(
            retry.token_ids, expected.token_ids,
            "{route} retry after an aborted staged turn must be deterministic"
        );
        assert_eq!(
            retry_events, retry.token_ids,
            "{route} retry must publish only its committed stream"
        );
    }
    Ok(())
}

#[test]
fn native_poison_is_generation_scoped_and_siblings_keep_dispatching() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let poisoned = engine.create_session()?;
    let sibling = engine.create_session()?;
    let poisoned_identity = engine.ensure_native_session_dispatchable(poisoned)?;
    assert!(poison_native_generation(
        &mut engine.native_sessions,
        poisoned_identity,
        "synthetic rollback failure".to_string(),
    ));

    let request = tiny_native_cold_request(false);
    let sibling_result = engine.generate_in_session(sibling, request.clone())?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let speculative_stats = engine.last_speculative_stats;
    let connector_stats = engine.connector.stats().clone();

    let refusal = engine
        .generate_in_session(poisoned, request.clone())
        .expect_err("the poisoned logical generation must fail closed");
    let refusal = format!("{refusal:#}");
    assert!(
        refusal.contains(&format!(
            "native logical session {poisoned} generation 1 is poisoned"
        )) && refusal.contains("reset the session"),
        "poison refusal must name the exact repair: {refusal}"
    );
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);
    assert_eq!(engine.last_speculative_stats, speculative_stats);
    assert_eq!(engine.connector.stats(), &connector_stats);

    engine.reset_session(poisoned)?;
    let reset = &engine.native_sessions[&poisoned];
    assert_eq!(reset.generation, 2);
    assert!(reset.poison.is_none());
    assert!(reset.tokens.is_empty());
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    let recovered = engine.generate_in_session(poisoned, request)?;
    assert!(!recovered.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(poisoned));

    assert!(
        !poison_native_generation(
            &mut engine.native_sessions,
            poisoned_identity,
            "stale generation".to_string(),
        ),
        "a stale generation must not poison the reset session"
    );
    assert!(engine.native_sessions[&poisoned].poison.is_none());

    engine.close_session(poisoned)?;
    assert!(!engine.native_sessions.contains_key(&poisoned));
    assert!(engine.native_sessions.contains_key(&sibling));
    assert!(engine.close_session(poisoned).is_err());

    for cycle in 0..64 {
        let id = engine.create_session()?;
        let identity = engine.ensure_native_session_dispatchable(id)?;
        assert!(poison_native_generation(
            &mut engine.native_sessions,
            identity,
            format!("cycle {cycle}"),
        ));
        engine.close_session(id)?;
        assert_eq!(
            engine.native_sessions.len(),
            1,
            "poison tombstones must leave with their logical session"
        );
    }
    Ok(())
}

#[test]
fn failed_active_turn_poisons_only_its_logical_generation() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let failed = engine.create_session()?;
    let sibling = engine.create_session()?;
    engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(failed));

    let mut append = tiny_native_cold_request(false);
    let mut prompt = engine.native_sessions[&failed].tokens.as_slice().to_vec();
    prompt.push(0);
    append.prompt = GeneratePrompt::TokenIds(prompt);
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_rewind_after_for_test(0);
    let failure =
        with_native_output_stage_limit_for_test(1, || engine.generate_in_session(failed, append))
            .expect_err("the active turn's rollback must hit the injected rewind failure");
    let failure = format!("{failure:#}");
    assert!(
        failure.contains("injected native decoder rewind failure")
            && failure.contains(&format!(
                "logical session {failed} generation 1 was poisoned and detached"
            )),
        "failed rollback must identify the exact logical generation: {failure}"
    );
    assert_eq!(engine.native_active_session, None);
    assert!(
        engine.native_sessions[&failed]
            .poison
            .as_deref()
            .is_some_and(|reason| reason.contains("injected native decoder rewind failure"))
    );

    let sibling_result = engine.generate_in_session(sibling, tiny_native_cold_request(false))?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let refusal = engine
        .generate_in_session(failed, tiny_native_cold_request(false))
        .expect_err("the poisoned generation must refuse a retry before mutation");
    assert!(format!("{refusal:#}").contains(&format!(
        "native logical session {failed} generation 1 is poisoned"
    )));
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);

    engine.reset_session(failed)?;
    assert_eq!(engine.native_sessions[&failed].generation, 2);
    assert!(engine.native_sessions[&failed].poison.is_none());
    let retry = engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert!(!retry.token_ids.is_empty());
    Ok(())
}

#[test]
fn native_reset_and_close_publish_only_after_physical_retirement() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let session = engine.create_session()?;
    engine.native_default_session = Some(session);
    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(session));

    let before_tokens = engine.native_sessions[&session].tokens.clone();
    let before_generation = engine.native_sessions[&session].generation;
    let before_access = engine.native_sessions[&session].last_access;
    let before_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let reset = engine
        .reset_session(session)
        .expect_err("injected physical reset must abort logical reset");
    assert!(
        format!("{reset:#}").contains("injected native decoder reset failure"),
        "reset error must retain its physical cause: {reset:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation
    );
    assert_eq!(engine.native_sessions[&session].last_access, before_access);
    assert_eq!(engine.native_access_counter, before_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.reset_session(session)?;
    assert!(engine.native_sessions[&session].tokens.is_empty());
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 1
    );
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, Some(session));
    engine.reset_session(session)?;
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 2,
        "repeated reset starts another clean, defined generation"
    );

    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    let before_close_tokens = engine.native_sessions[&session].tokens.clone();
    let before_close_generation = engine.native_sessions[&session].generation;
    let before_close_access = engine.native_sessions[&session].last_access;
    let before_close_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let close = engine
        .close_session(session)
        .expect_err("injected physical retirement must abort logical close");
    assert!(
        format!("{close:#}").contains("injected native decoder reset failure"),
        "close error must retain its physical cause: {close:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_close_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_close_generation
    );
    assert_eq!(
        engine.native_sessions[&session].last_access,
        before_close_access
    );
    assert_eq!(engine.native_access_counter, before_close_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.close_session(session)?;
    assert!(!engine.native_sessions.contains_key(&session));
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, None);
    assert!(engine.close_session(session).is_err());
    Ok(())
}

#[test]
fn generation_cache_prioritized_result_captures_committed_session_state() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            ..Default::default()
        },
    )?;
    let session_id = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    let results = engine.drive_prioritized_requests(vec![PrioritizedGenerateRequest {
        session_id,
        request,
        priority: Priority::Normal,
    }])?;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].result.prefix_cache_hit_len, 0);
    let timing = results[0]
        .result
        .timings
        .context("prioritized decoder timing")?;
    assert_eq!(timing.prompt_tokens, 3);
    assert_eq!(timing.generated_tokens, 2);
    assert!(!timing.prompt_elapsed.is_zero());
    let retained = engine.native_session.as_ref().unwrap().current_len();
    assert!(retained >= 3);
    assert_eq!(results[0].result.retained_cache_tokens, retained);
    engine.close_session(session_id)?;
    Ok(())
}

#[test]
fn prompt_only_progress_reports_actual_work_without_observer_time_or_generated_tokens()
-> anyhow::Result<()> {
    use std::sync::{Arc, Mutex};
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let sink = updates.clone();
            let control = crate::GenerationControl::new().with_prompt_progress(move |progress| {
                sink.lock().unwrap().push(progress);
                // Observer work is not model work and must not enter the
                // accumulated execution time reported by later updates.
                std::thread::sleep(std::time::Duration::from_millis(20));
                Ok(())
            });
            let mut request = prefill_request(&[2, 4, 3]);
            request.cold_start = cold;
            let result = engine.prefill_with_callbacks(request, Some(control), None)?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            let cache = if cold { 0 } else { 3 };
            assert_eq!(result.prefix_cache_hit_len, cache);
            assert_eq!(result.timings.cached_prompt_tokens, cache);
            assert_eq!(result.timings.prompt_tokens, 3 - cache);
            assert_eq!(result.timings.generated_tokens, 0);
            assert_eq!(result.timings.generation_elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[0].processed, cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.prompt_elapsed);
            for progress in updates.iter() {
                assert_eq!(progress.total, 3);
                assert_eq!(progress.cache, cache);
            }
            if cache == 3 {
                assert_eq!(result.timings.prompt_elapsed, std::time::Duration::ZERO);
            } else {
                assert!(!result.timings.prompt_elapsed.is_zero());
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_only_progress_observer_error_or_cancel_never_publishes_provisional_cache()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        for at in [0, 3] {
            for cancel in [false, true] {
                let mut engine = Engine::from_dir(
                    &fixture,
                    EngineConfig {
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let authority = crate::GenerationControl::new();
                let cancellation = authority.clone();
                let control = authority.with_prompt_progress(move |progress| {
                    if progress.processed == at {
                        if cancel {
                            cancellation.cancel();
                        } else {
                            anyhow::bail!("injected prompt-only progress failure");
                        }
                    }
                    Ok(())
                });
                let error = engine
                    .prefill_with_callbacks(prefill_request(&[2, 4, 3]), Some(control), None)
                    .unwrap_err();
                if cancel {
                    assert!(
                        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                        "{error:#}"
                    );
                } else {
                    assert!(format!("{error:#}").contains("injected prompt-only progress failure"));
                }
                assert_eq!(engine.scheduler.running_count(), 0);
                let result = engine.prefill(prefill_request(&[2, 4, 3]))?;
                assert_eq!(
                    result.prefix_cache_hit_len, 0,
                    "failed work must be recomputed at {at}, {cancel}"
                );
                assert_eq!(result.retained_cache_tokens, 3);
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_only_prefill_continuation_matches_fresh_generation() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(
        result,
        PrefillResult {
            timings: result.timings,
            prompt_tokens: 3,
            prefix_cache_hit_len: 0,
            retained_cache_tokens: 3,
        }
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    let generated = engine.generate(request.clone())?;
    assert!(generated.prefix_cache_hit_len > 0);
    assert!(generated.retained_cache_tokens >= prompt.len());
    let mut cold = request.clone();
    cold.options.cold_start = true;
    let cold_result = engine.generate(cold)?;
    assert_eq!(cold_result.prefix_cache_hit_len, 0);
    assert!(cold_result.retained_cache_tokens >= prompt.len());
    assert_eq!(cold_result.token_ids, generated.token_ids);
    assert!(engine.generate(request.clone())?.prefix_cache_hit_len > 0);
    let oracle = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?
    .generate(request)?;
    assert_eq!(generated.token_ids, oracle.token_ids);
    assert_eq!(generated.text, oracle.text);
    Ok(())
}

#[test]
fn prompt_only_prefill_honors_declared_no_prefix_reuse() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let directory = tempfile::tempdir()?;
    for name in ["model.onnx.textproto", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
        .replace("prefix_reusable: true", "prefix_reusable: false");
    std::fs::write(directory.path().join("inference_metadata.yaml"), metadata)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        super::super::super::tests::local_tiered_engine_config(2),
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    assert_eq!(engine.last_connector_stats().stores, 0);
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}

#[test]
fn prompt_only_prefill_resident_hit_requires_no_snapshot_budget() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &source,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    let memory = engine.governor.memory();
    let available =
        nxrt_memory_governor::MemoryAuthority::available(memory, nxrt_memory_api::Tier::Host);
    let _pressure = nxrt_memory_governor::MemoryAuthority::reserve(
        memory,
        nxrt_memory_api::Tier::Host,
        available,
        Holder::DecoderTurnSnapshot.role(),
        Holder::DecoderTurnSnapshot.id(),
    )?;
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(result.prefix_cache_hit_len, prompt.len());
    assert_eq!(result.timings.prompt_tokens, 0);
    assert_eq!(engine.scheduler.running_count(), 0);
    Ok(())
}

#[test]
fn prompt_only_prefill_cold_start_resets_connector_request_counters() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            kv_connector: KvConnectorConfig {
                backend: KvConnectorBackend::LocalTiered(nxrt_kv::LocalTieredConfig {
                    chunk_size: 2,
                    page_size: 2,
                    ..Default::default()
                }),
                chunk_size: 2,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let mut request = prefill_request(&[2, 4, 3, 5]);
    engine.prefill(request.clone())?;
    assert!(engine.last_connector_stats().stores > 0);
    request.cold_start = true;
    engine.prefill(request.clone())?;
    let first_cold = engine.last_connector_stats();
    assert_eq!(first_cold.lookups, 0);
    engine.prefill(request)?;
    assert_eq!(engine.last_connector_stats(), first_cold);
    Ok(())
}

#[test]
fn cancelled_prompt_only_prefill_does_not_publish_connector_prefix() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        super::super::super::tests::local_tiered_engine_config(2),
    )?;
    let prompt = [2, 4, 3];
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let error = engine
        .prefill_with_callbacks(prefill_request(&prompt), Some(control), None)
        .unwrap_err();
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(engine.last_connector_stats().stores, 0);

    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}
