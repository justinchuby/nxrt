use super::*;

#[test]
fn named_stream_callback_cancel_preserves_committed_prefix_and_continuation() -> anyhow::Result<()>
{
    check_named_session_after_first_committed_callback(true)
}

#[test]
fn named_stream_callback_error_preserves_committed_prefix_and_continuation() -> anyhow::Result<()> {
    check_named_session_after_first_committed_callback(false)
}

#[test]
fn native_probability_fork_budget_failure_restores_named_and_cached_state_before_retry()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    for name in [
        "model.onnx.textproto",
        "inference_metadata.yaml",
        "tokenizer.json",
    ] {
        std::fs::copy(fixture.join(name), root.path().join(name))?;
    }
    let path = root.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    tokenizer["decoder"] = serde_json::json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"|"}]});
    std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
    let load = || {
        Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                limits: crate::ResourceLimits {
                    host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
    };
    for named in [false, true] {
        let mut engine = load()?;
        let mut reference = load()?;
        let session = named.then(|| engine.create_session()).transpose()?;
        let reference_session = named.then(|| reference.create_session()).transpose()?;
        let mut prompt = vec![4];
        if let (Some(session), Some(control_session)) = (session, reference_session) {
            let mut warm = request(prompt.clone(), 1, false);
            warm.options.max_constraint_bytes = 4096;
            engine.generate_in_session(session, warm.clone())?;
            reference.generate_in_session(control_session, warm)?;
            prompt = engine.native_sessions[&session].tokens.to_vec();
            prompt.push(5);
        }
        let before = session.map(|id| engine.native_sessions[&id].tokens.clone());
        let physical_before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let mut scored = request(prompt.clone(), 1, false);
        // 4KiB response cap keeps the actual required workspace small.
        scored.options.max_constraint_bytes = 4096;
        scored.options.top_logprobs = Some(2);
        scored.options.logprob_source = crate::config::LogprobSource::Model;
        let expected = match reference_session {
            Some(id) => reference.generate_in_session(id, scored.clone())?,
            None => reference.generate(scored.clone())?,
        };
        let scope = engine.processor_allocation_scope()?;
        let tokenizer = engine.tokenizer.as_ref().unwrap();
        let required = crate::canonical_decode_bound::TokenPrefixBudget::default()
            .extended(tokenizer, expected.token_ids[0], &scope)?
            .fork_bytes(tokenizer)?;
        let free = u64::try_from(
            required
                .checked_sub(1)
                .context("candidate fork must require a nonempty payload grant")?,
        )?;

        let pressure = Arc::new(std::sync::Mutex::new(None));
        let held = pressure.clone();
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterDecoderForward {
                observed.fetch_add(1, Ordering::SeqCst);
                let available = scope
                    .memory_governor()
                    .available(nxrt_memory_api::Tier::Host);
                let bytes = available.checked_sub(free).context(
                    "probability fixture requires room for a real bounded pressure allocation",
                )?;
                *held.lock().unwrap() = Some(scope.allocate::<u8>(
                    usize::try_from(bytes)?,
                    crate::ProcessorAllocationRole::Scratch,
                )?);
            }
            Ok(())
        });
        let mut callbacks = 0;
        let mut callback = |_| {
            callbacks += 1;
            Ok(())
        };
        let error = match session {
            Some(id) => engine.generate_in_session_with_tool_policy_callbacks(
                id,
                scored.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                Some(&mut callback),
            ),
            None => engine.generate_with_tool_policy_callbacks(
                scored.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                Some(&mut callback),
            ),
        }
        .expect_err("a real top decoder fork must be denied before publication under pressure");
        assert!(
            format!("{error:#}").contains("admit contextual probability decoder fork"),
            "{error:#}"
        );
        assert_eq!(forwards.load(Ordering::SeqCst), 1);
        assert_eq!(callbacks, 0);
        if let Some(id) = session {
            assert_eq!(engine.native_sessions[&id].tokens, before.unwrap());
            assert!(engine.native_sessions[&id].poison.is_none());
        } else {
            assert!(
                engine
                    .native_sessions
                    .values()
                    .all(|session| session.tokens.is_empty())
            );
        }
        drop(pressure.lock().unwrap().take());
        let physical_after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(physical_after.len(), physical_before.len());
        assert_eq!(
            physical_after.host_contents(),
            physical_before.host_contents()
        );
        assert_eq!(
            physical_after.cpu_kv_snapshot(),
            physical_before.cpu_kv_snapshot()
        );
        let actual = match session {
            Some(id) => engine.generate_in_session(id, scored.clone())?,
            None => engine.generate(scored.clone())?,
        };
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        assert_eq!(
            actual.logprobs, expected.logprobs,
            "retry must retain exact selected and contextual alternative text"
        );
        same_physical_state(&mut engine, &mut reference)?;
    }
    Ok(())
}

#[test]
fn synchronous_blocks_keep_verified_drafts_and_propagate_delivery_failure() -> anyhow::Result<()> {
    let (root, ids) = ngram_cycle_fixture()?;
    let generate = || request(ids.repeat(2), 6, false);
    let expected = ngram_engine(root.path(), false)?.generate(generate())?;
    let mut engine = ngram_engine(root.path(), true)?;
    let mut tokens = Vec::new();
    let mut widths = Vec::new();
    let output =
        engine.generate_committed_blocks(generate(), DecoderDispatch::Function, &mut |batch| {
            widths.push(batch.len());
            tokens.extend(batch.into_iter().map(|event| event.token_id));
            Ok(())
        })?;
    assert_eq!(tokens, expected.token_ids);
    assert_eq!(output.token_ids, expected.token_ids);
    assert!(widths.iter().any(|&width| width > 1), "{widths:?}");
    assert!(engine.last_speculative_stats().accepted_tokens > 0);

    let mut calls = 0;
    let error = engine
        .generate_committed_blocks(generate(), DecoderDispatch::Function, &mut |_| {
            calls += 1;
            anyhow::bail!("delivery stopped")
        })
        .unwrap_err();
    assert_eq!(calls, 1);
    assert_eq!(error.root_cause().to_string(), "delivery stopped");
    Ok(())
}

#[test]
fn speculative_append_keeps_the_prompt_lazy_across_verified_blocks() -> anyhow::Result<()> {
    use crate::pipeline::{WORKFLOW_BORROWED_IDS, WORKFLOW_PROMPT_IDS};
    let (root, cycle) = ngram_cycle_fixture()?;
    for streaming in [false, true] {
        let mode = SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::Key)?);
        let mut engine = ngram_map_engine(root.path(), mode)?;
        let id = engine.create_session()?;
        let mut history = cycle.repeat(2);
        let seed = engine.generate_in_session(id, request(history.clone(), 3, false))?;
        history.extend_from_slice(&seed.token_ids);
        history.extend(cycle);
        let expected =
            ngram_engine(root.path(), false)?.generate(request(history.clone(), 4, false))?;
        let mut append = request(cycle.to_vec(), 4, false);
        append.options.session_prompt_mode = crate::SessionPromptMode::Append;
        WORKFLOW_BORROWED_IDS.set(0);
        WORKFLOW_PROMPT_IDS.set(0);
        let result = if streaming {
            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sink = RecordedBatchSink {
                batches: batches.clone(),
                cancel: None,
                reserve_count: 0,
                fail_at: None,
            };
            let response = engine.generate_committed_batches_with_tool_policy_sink(
                Some(id),
                append,
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )?;
            let batches = batches.lock().unwrap();
            assert!(batches.iter().any(|batch| batch.len() > 1));
            assert!(
                batches
                    .iter()
                    .flat_map(|batch| batch.events().iter().map(|event| event.token_id))
                    .eq(response.token_ids.iter().copied())
            );
            response
        } else {
            engine.generate_in_session(id, append)?
        };
        let stats = engine.last_speculative_stats();
        assert!(
            stats.accepted_tokens > 0,
            "expected verified drafts, got {stats:?}"
        );
        assert_eq!(result.token_ids, expected.token_ids);
        assert_eq!(WORKFLOW_BORROWED_IDS.get(), history.len());
        assert_eq!(WORKFLOW_PROMPT_IDS.get(), 0);
        history.extend_from_slice(&result.token_ids);
        assert_eq!(engine.native_sessions[&id].tokens.as_slice(), history);
    }
    Ok(())
}

#[test]
fn native_stateful_ngram_public_engine_routes_publish_matching_persistent_history()
-> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    for config in [
        SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::Key)?),
        SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::KeyFourValues)?),
        SpeculativeMode::NgramMod(crate::NgramModConfig::new(
            crate::NgramModMatchWidth::new(1)?,
            crate::NgramModMinimumDraft::new(0)?,
            crate::NgramModMaximumDraft::new(2)?,
        )),
    ] {
        for inherited in [false, true] {
            for named in [false, true] {
                for cold in [false, true] {
                    for stream in [false, true] {
                        let mode = if inherited {
                            config.clone()
                        } else {
                            SpeculativeMode::None
                        };
                        let mut engine =
                            ngram_engine_with_proposer_budget(root.path(), mode.clone(), &config)?;
                        assert_eq!(engine.resolved_speculative_mode(), &mode);
                        let session = named.then(|| engine.create_session()).transpose()?;
                        let mut prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
                        for response in 0..2 {
                            let mut generation = request(prompt.clone(), 4, cold);
                            if !inherited {
                                generation.options.speculative_mode = Some(config.clone());
                            }
                            let mut plain = generation.clone();
                            plain.options.speculative_mode = Some(SpeculativeMode::None);
                            let expected = ngram_engine(root.path(), false)?.generate(plain)?;
                            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
                            let mut sink = RecordedBatchSink {
                                batches: batches.clone(),
                                cancel: None,
                                reserve_count: 0,
                                fail_at: None,
                            };
                            let result = if stream {
                                engine.generate_committed_batches_with_tool_policy_sink(
                                    session,
                                    generation,
                                    ToolCallPolicy::Disabled,
                                    StreamingGenerationControl::new(),
                                    None,
                                    &mut sink,
                                )?
                            } else if let Some(id) = session {
                                engine.generate_in_session(id, generation)?
                            } else {
                                engine.generate(generation)?
                            };
                            assert_eq!(
                                result.token_ids, expected.token_ids,
                                "{config:?} inherited={inherited} named={named} cold={cold} stream={stream} response={response}"
                            );
                            assert_eq!(result.text, expected.text);
                            let stats = engine.last_speculative_stats();
                            assert!(
                                stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
                                "public {config:?} must execute actual verified drafts: {stats:?}"
                            );
                            if stream {
                                let batches = batches.lock().unwrap();
                                assert!(batches.iter().any(|batch| batch.len() > 1));
                                let emitted = batches
                                    .iter()
                                    .flat_map(|batch| {
                                        batch.events().iter().map(|event| event.token_id)
                                    })
                                    .collect::<Vec<_>>();
                                assert_eq!(emitted, result.token_ids.as_ref());
                            }
                            let id =
                                session.unwrap_or_else(|| engine.native_default_session.unwrap());
                            let identity = engine.ensure_native_session_dispatchable(id)?;
                            let state = &engine.native_sessions[&id];
                            let map = state
                                .ngram_checkpoint
                                .as_ref()
                                .expect("the public map path must install a committed checkpoint");
                            assert!(
                                map.matching_checkpoint(
                                    identity,
                                    engine.native_session.as_ref().unwrap()
                                )
                                .is_some()
                            );
                            let mut full = prompt.clone();
                            full.extend_from_slice(&result.token_ids);
                            assert_eq!(state.tokens.as_ref(), full);
                            prompt = full;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn native_ngram_strategy_changes_keep_algorithm_and_physical_history_bound() -> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    ngram_fixture::extend_context(root.path(), 18)?;
    let modulo = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    ));
    let mut engine = ngram_map_engine(root.path(), modulo.clone())?;
    let session = engine.create_session()?;
    let mut prompt = cycle.iter().copied().cycle().take(9).collect::<Vec<_>>();
    for mode in [
        SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::Key)?),
        modulo,
        SpeculativeMode::NgramMap(ngram_map_config(crate::NgramMapKind::KeyFourValues)?),
    ] {
        let mut generation = request(prompt.clone(), 3, false);
        generation.options.speculative_mode = Some(mode.clone());
        let mut plain = generation.clone();
        plain.options.speculative_mode = Some(SpeculativeMode::None);
        let expected = ngram_engine(root.path(), false)?.generate(plain)?;
        let result = engine.generate_in_session(session, generation)?;
        assert_eq!(result.token_ids, expected.token_ids, "{mode:?}");
        assert_eq!(result.text, expected.text);
        let stats = engine.last_speculative_stats();
        assert!(
            stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
            "{mode:?}: {stats:?}"
        );
        let identity = engine.ensure_native_session_dispatchable(session)?;
        let state = &engine.native_sessions[&session];
        let checkpoint = state
            .ngram_checkpoint
            .as_ref()
            .unwrap()
            .matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
            .unwrap();
        assert_eq!(
            checkpoint.as_mod().is_some(),
            matches!(mode, SpeculativeMode::NgramMod(_))
        );
        assert_eq!(
            checkpoint.as_map().is_some(),
            matches!(mode, SpeculativeMode::NgramMap(_))
        );
        prompt.extend_from_slice(&result.token_ids);
        assert_eq!(state.tokens.as_ref(), prompt);
    }
    Ok(())
}

#[test]
fn native_modulo_clone_quota_error_preserves_history_and_plain_retry() -> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let mode = SpeculativeMode::NgramMod(crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    ));
    // Deliberately admit only one table plus normal execution overhead.
    // The second response must refuse its full old+new table peak.
    let mut engine = ngram_engine_with_proposer_budget(
        root.path(),
        SpeculativeMode::None,
        &SpeculativeMode::None,
    )?;
    let mut prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    let mut first = request(prompt.clone(), 3, false);
    first.options.speculative_mode = Some(mode.clone());
    let first = engine.generate(first)?;
    assert!(engine.last_speculative_stats().accepted_tokens > 0);
    prompt.extend_from_slice(&first.token_ids);
    let id = engine.native_default_session.unwrap();
    let baseline = engine.native_sessions[&id].tokens.clone();
    let active = engine.native_active_session;
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let mut refused = request(prompt.clone(), 3, false);
    refused.options.speculative_mode = Some(mode);
    let error = engine
        .generate(refused)
        .expect_err("a second full table cannot fit in 32 MiB");
    let message = format!("{error:#}");
    assert!(
        message.contains("ngram-mod") && message.contains("cannot reserve 16777216 bytes"),
        "{message}"
    );
    assert!(
        !message.contains("ONNX_GENAI_BACKEND=ort"),
        "a Host quota refusal must not recommend an unsupported backend: {message}"
    );
    assert_eq!(engine.native_sessions[&id].tokens, baseline);
    assert_eq!(engine.native_active_session, active);
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.len(), after.len());
    assert_eq!(before.host_contents(), after.host_contents());
    assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
    let mut plain = request(prompt, 3, false);
    plain.options.speculative_mode = Some(SpeculativeMode::None);
    let expected = ngram_engine(root.path(), false)?.generate(plain.clone())?;
    let actual = engine.generate(plain)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(engine.last_speculative_stats(), SpeculativeStats::default());
    Ok(())
}
