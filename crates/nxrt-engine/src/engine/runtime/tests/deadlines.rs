use super::*;

#[test]
fn prediction_time_limit_commits_real_decoder_output_and_preserves_retry_state()
-> anyhow::Result<()> {
    use std::time::Duration;
    let directory = tempfile::tempdir()?;
    drop(native_speculative_per_position_fixture(directory.path())?);
    let tokenizer_path = directory.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("test WordLevel vocabulary")?;
    let original = vocabulary
        .iter()
        .find(|(_, id)| **id == serde_json::json!(1))
        .map(|(token, _)| token.clone())
        .context("fixture target token 1")?;
    vocabulary.remove(&original);
    vocabulary.insert("\n".into(), serde_json::json!(1));
    if tokenizer["model"]["unk_token"] == original {
        tokenizer["model"]["unk_token"] = serde_json::json!("\n");
    }
    if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
        tokens.retain(|token| token["id"] != 1);
    }
    std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
    for (backend, speculative) in [
        (EngineDecodeBackend::Native, false),
        (EngineDecodeBackend::Native, true),
    ] {
        for streaming in [false, true] {
            let mut engine = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut request = tiny_native_cold_request(speculative);
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
            request.options.max_new_tokens = 8;
            request.options.cold_start = true;
            request.options.num_speculative_tokens = speculative.then_some(2);
            request.options.max_prediction_time =
                Some(Duration::from_millis(if speculative { 50 } else { 1 }));
            let delay = Duration::from_millis(if speculative { 60 } else { 10 });
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if matches!(
                    boundary,
                    crate::GenerationBoundary::AfterDecoderForward
                        | crate::GenerationBoundary::BeforeProposer
                ) {
                    std::thread::sleep(delay);
                }
                Ok(())
            });
            let mut events = Vec::new();
            let mut callback = |token| {
                events.push(token);
                Ok(())
            };
            let result = engine.generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                if streaming { Some(&mut callback) } else { None },
            )?;
            assert_eq!(
                result.finish_reason,
                FinishReason::PredictionTimeLimit,
                "{backend:?}, speculative={speculative}"
            );
            assert!(
                result.token_ids.len() >= 2 && result.token_ids.len() < 8,
                "{result:?}"
            );
            assert!(result.text.contains('\n'));
            assert!(result.token_ids.iter().all(|id| *id == 1));
            assert_eq!(engine.scheduler.running_count(), 0);
            if speculative {
                assert!(
                    engine.last_speculative_stats().multi_token_accepts > 0,
                    "{:?}",
                    engine.last_speculative_stats()
                );
            }

            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    result.retained_cache_tokens,
                    engine
                        .native_slot_state()
                        .context("Native slot after timed commit")?
                        .materialized_tokens
                );
            }
            if streaming {
                assert_eq!(
                    events
                        .iter()
                        .map(|token: &crate::GenerateToken| token.token_id)
                        .collect::<Vec<_>>(),
                    result.token_ids
                );
                assert_eq!(
                    events.last().unwrap().finish_reason,
                    Some(FinishReason::PredictionTimeLimit)
                );
            }
            request.options.max_prediction_time = None;
            request.options.max_new_tokens = 2;
            request.options.speculative_mode = None;
            request.options.num_speculative_tokens = None;
            assert_eq!(engine.generate(request)?.token_ids, vec![1, 1]);
        }
    }
    Ok(())
}

#[test]
fn prediction_time_limit_stop_observers_trim_unpublished_speculative_kv_before_commit()
-> anyhow::Result<()> {
    use crate::logits::StopSequence;
    for (stop, fail_repair) in [
        (StopSequence::Tokens(vec![1]), false),
        (StopSequence::Tokens(vec![1]), true),
        (StopSequence::Text("unk".into()), false),
        (StopSequence::Text("unk".into()), true),
    ] {
        let directory = tempfile::tempdir()?;
        let mut engine = native_speculative_per_position_fixture(directory.path())?;
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
        request.options.max_new_tokens = 8;
        request.options.num_speculative_tokens = Some(2);
        request.options.stop_sequences = vec![stop];
        if fail_repair {
            engine
                .native_session
                .as_mut()
                .context("Native decoder")?
                .fail_rewind_after_for_test(2);
        }
        let mut events = Vec::new();
        let result = engine.generate_with_callbacks(
            request.clone(),
            None,
            Some(&mut |token| {
                events.push(token);
                Ok(())
            }),
        );
        if fail_repair {
            let error =
                result.expect_err("the stop-prefix rewind must encounter the injected failure");
            assert!(
                format!("{error:#}").contains("injected native decoder rewind failure"),
                "{error:#}"
            );
            assert!(events.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            let retry = engine.generate(request)?;
            assert_eq!(retry.token_ids, vec![1]);
            assert_eq!(retry.retained_cache_tokens, 5);
        } else {
            let result = result?;
            assert_eq!(result.token_ids, vec![1]);
            assert_eq!(
                result.finish_reason,
                FinishReason::StopSequence { index: 0 }
            );
            assert!(engine.last_speculative_stats().multi_token_accepts > 0);
            assert_eq!(
                result.retained_cache_tokens, 5,
                "five prompt tokens remain materialized while the selected stop token stays pending"
            );
            assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 5);
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].timings, result.timings);
        }
    }
    Ok(())
}

#[test]
fn native_content_dependent_kv_fixture_ignores_text_format_whitespace() -> anyhow::Result<()> {
    let source =
        include_str!("../../../../../../tests/fixtures/tiny-native-engine/model.onnx.textproto");
    let expected = content_dependent_kv_fixture(source)?;
    let lf = source.lines().collect::<Vec<_>>().join("\n");
    for spelling in [
        lf.replace('\n', "\r\n"),
        lf.lines().map(str::trim).collect::<Vec<_>>().join(" "),
    ] {
        assert_eq!(content_dependent_kv_fixture(&spelling)?, expected);
    }
    Ok(())
}

#[test]
fn native_cancelled_prompt_replacement_restores_exact_kv_contents() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let directory = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    // This fixture's KV must depend on token content; its constant logits
    // alone cannot distinguish an overwritten prefix from the old state.
    let graph = content_dependent_kv_fixture(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?;
    std::fs::write(directory.path().join("model.onnx.textproto"), graph)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = tiny_native_cold_request(false);
    request.options.max_new_tokens = 1;
    engine.generate_in_session(session, request.clone())?;
    let cache = || "past_key_values.0.key";
    let baseline = engine
        .native_session
        .as_ref()
        .unwrap()
        .host_present_kv(cache())
        .context("warm KV")?;
    assert_eq!(baseline.0, [0.0]);
    let memory = engine.governor.memory().clone();
    let used = || nxrt_memory_governor::MemoryAuthority::used(&memory, nxrt_memory_api::Tier::Host);
    let before = used();
    let mut append = engine.native_sessions[&session].tokens.to_vec();
    append.push(0);
    let append_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &append,
    )?;
    assert!(matches!(
        &append_turn.baseline,
        NativeTurnBaseline::PreservedPrefix { .. }
    ));
    assert_eq!(used(), before, "an append must not copy the full KV cache");
    append_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    let snapshot_bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .past_snapshot_bytes()?;
    let replacement_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &[1],
    )?;
    assert!(matches!(
        &replacement_turn.baseline,
        NativeTurnBaseline::Complete { .. }
    ));
    anyhow::ensure!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .host_tensor_allocator()?
            .host_payload_funding()
            .is_none(),
        "this legacy snapshot-quota fixture requires the ordinary Native target payload profile; add managed-payload charges explicitly when changing its resource profile"
    );
    let complete_charge = match &replacement_turn.baseline {
        NativeTurnBaseline::Complete { snapshot, _lease } => {
            assert_eq!(
                snapshot.bytes(),
                snapshot_bytes,
                "payload inventory semantics remain unchanged"
            );
            assert!(snapshot.shares_past_with(engine.native_session.as_ref().unwrap()));
            assert_eq!(_lease.bytes(), snapshot_bytes);
            snapshot.snapshot_header_bytes() + _lease.bytes()
        }
        _ => anyhow::bail!("replacement fixture requires a complete rollback boundary"),
    };
    assert_eq!(
        used(),
        before + complete_charge,
        "the undo header and ungoverned payload quota must be the only new charges"
    );

    replacement_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    assert_eq!(
        used(),
        before,
        "resolved turn must release its snapshot reservation"
    );
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    request.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(session, request, control, None, None)
        .expect_err("replacement must cancel before commit");
    assert!(
        error.downcast_ref::<GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .host_present_kv(cache())
            .context("restored KV")?,
        baseline,
        "rewinding length alone cannot restore bytes overwritten by prompt replacement"
    );
    Ok(())
}

#[test]
fn tiered_batch_compressed_state_respects_group_reuse_authority() -> anyhow::Result<()> {
    for reusable in [false, true] {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine_with_batch(directory.path(), reusable, Some(2))?;
        let store = std::sync::Arc::new(engine.governor.open_tiered_prefix_store(
            nxrt_kv::TieredPrefixConfig {
                block_tokens: 3,
                cache_dir: Some(directory.path().join("cache")),
                ..Default::default()
            },
        )?);
        engine.tiered_prefix_store = Some(store.clone());
        let mut req = GenerateRequest::new(GeneratePrompt::TokenIds((1..=7).collect()));
        req.options.max_new_tokens = 2;
        req.options.greedy = true;
        req.options.stop_on_eos = false;
        let mut manager = engine.continuous_batch_manager(2)?;
        let first = crate::batched::finish_batch_request(&mut manager, req.clone())?;
        let retry = crate::batched::finish_batch_request(&mut manager, req)?;
        assert_eq!(first.prefix_cache_hit_len, 0);
        assert_eq!(retry.prefix_cache_hit_len, if reusable { 6 } else { 0 });
        assert_eq!(first.token_ids, retry.token_ids);
        assert_eq!(store.stats().puts, u64::from(reusable));
        if !reusable {
            assert_eq!(store.stats().lookups, 0);
        }
    }
    Ok(())
}

#[test]
fn native_compressed_prompt_replacement_cancellation_restores_complete_state() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), false)?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(4);
    engine.generate_in_session(session, request.clone())?;
    assert_eq!(
        engine.native_recurrent_prefix_stats.stores, 0,
        "complete rollback checkpoints must not override a package's prefix_reusable=false contract"
    );
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&session].tokens.clone();
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 21, 22]);
    request.options.max_new_tokens = 2;
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("compressed replacement must cancel at the semantic commit boundary");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert!(published.is_empty());
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(restored.len(), baseline.len());
    assert_eq!(
        restored.host_contents(),
        baseline.host_contents(),
        "all compressed records, cursors and partial carries must survive cancellation"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .generate_in_session(session, request.clone())?
            .token_ids
            .len(),
        2
    );
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 2);
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 31, 32]);
    assert_eq!(
        engine.generate(request)?.token_ids.len(),
        2,
        "stateless replacement must reset a non-reusable partial prefix, not attempt an invalid record rewind"
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
    Ok(())
}

#[test]
fn native_inplace_prompt_replacement_restores_complete_snapshot() -> anyhow::Result<()> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-scalar-gqa");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let native = engine.native_session.as_mut().unwrap();
    let baseline = native.snapshot_past()?;
    assert!(
        baseline.cpu_kv_snapshot().is_some(),
        "fixture must exercise an in-place backend"
    );
    let materialized = native.current_len();
    assert!(materialized > 0);
    let tokens = engine.native_sessions[&session].tokens.clone();
    let stamp = engine.native_sessions[&session].last_access;
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let mut replacement = request.clone();
    replacement.prompt = GeneratePrompt::TokenIds(vec![1]);
    replacement.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            replacement.clone(),
            control,
            None,
            None,
        )
        .expect_err("cancelled replacement must abort");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        restored.cpu_kv_snapshot(),
        baseline.cpu_kv_snapshot(),
        "cancelled replacement must restore every live in-place KV row"
    );
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        materialized
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    assert_eq!(engine.native_sessions[&session].last_access, stamp);
    assert_eq!(engine.scheduler.running_count(), 0);
    replacement.options.max_new_tokens = 1;
    assert_eq!(
        engine
            .generate_in_session(session, replacement)?
            .token_ids
            .len(),
        1
    );
    // Stateless requests own only a discardable implementation cache, so
    // replacing it must keep working even without conversation snapshots.
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 1);
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    assert_eq!(engine.generate(request)?.token_ids.len(), 1);
    Ok(())
}

#[test]
fn prompt_progress_failure_does_not_publish_a_provisional_semantic_snapshot() -> anyhow::Result<()>
{
    use crate::pipeline::GenerationControl;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    for failure_at in [0, 3, prompt.len()] {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine(directory.path(), true)?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(3);
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            if progress.processed == failure_at {
                anyhow::bail!("injected semantic-prefix progress failure");
            }
            Ok(())
        });
        let error = engine
            .generate_in_session_with_tool_policy_callbacks(
                session,
                request.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                None,
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("injected semantic-prefix progress failure"),
            "{error:#}"
        );
        assert_eq!(engine.session_token_count(session)?, 0);
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
        let key =
            native_semantic_prefix_key(engine.native_session.as_ref().unwrap(), None, &prompt[..3]);
        assert!(
            engine.prefix_cache.lookup(&key).is_none(),
            "an aborted turn must not publish its provisional semantic prefix"
        );
        let retry = engine.generate_in_session(session, request)?;
        assert_eq!(retry.token_ids.len(), 1);
        assert_eq!(retry.prefix_cache_hit_len, 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
        assert!(engine.prefix_cache.lookup(&key).is_some());
        engine.close_session(session)?;
    }
    Ok(())
}
