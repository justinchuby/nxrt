use super::*;

#[test]
fn prompt_progress_distinguishes_new_semantic_prefill_from_reused_snapshot() -> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    use std::sync::{Arc, Mutex};
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    assert!(engine.prefix_reuse_permitted());
    assert!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .has_recurrent_state()
    );
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let mut results = Vec::new();
    for reused in [false, true] {
        let session = engine.create_session()?;
        let updates = Arc::new(Mutex::new(Vec::new()));
        let sink = updates.clone();
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            sink.lock().unwrap().push(progress);
            Ok(())
        });
        let result = engine.generate_in_session_with_tool_policy_callbacks(
            session,
            request.clone(),
            ToolCallPolicy::Disabled,
            Some(control),
            None,
            None,
        )?;
        let updates = updates.lock().unwrap();
        assert_eq!(updates.len(), if reused { 2 } else { 3 });
        assert_eq!(updates[0].processed, if reused { 3 } else { 0 });
        for update in updates.iter() {
            assert_eq!(update.total, 7);
            assert_eq!(update.cache, if reused { 3 } else { 0 });
        }
        assert_eq!(updates.last().unwrap().processed, 7);
        if !reused {
            assert_eq!(updates[1].processed, 3);
            assert!(updates[1].elapsed > std::time::Duration::ZERO);
        }
        assert_eq!(result.prefix_cache_hit_len, if reused { 3 } else { 0 });
        let timing = result.timings.unwrap();
        assert_eq!(timing.cached_prompt_tokens, result.prefix_cache_hit_len);
        assert_eq!(timing.prompt_tokens, if reused { 4 } else { 7 });
        assert_eq!(timing.prompt_elapsed, updates.last().unwrap().elapsed);
        results.push(result.token_ids);
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    assert_eq!(engine.native_recurrent_prefix_stats.hits, 1);
    assert_eq!(
        results[0], results[1],
        "restored record partial-carry state must match its freshly evaluated prefix"
    );
    let mut oracle = compressed_native_engine(directory.path(), true)?;
    request.options.semantic_prefix_len = None;
    assert_eq!(oracle.generate(request)?.token_ids, results[0]);
    Ok(())
}

#[test]
fn native_semantic_prefix_rejects_foreign_state_at_exact_and_shorter_cuts() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut source = compressed_native_engine(directory.path(), true)?;
    let mut destination = compressed_native_engine(directory.path(), true)?;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let source_owner = source.create_session()?;
    let expected = source
        .generate_in_session(source_owner, request.clone())?
        .token_ids;
    let key =
        native_semantic_prefix_key(source.native_session.as_ref().unwrap(), None, &prompt[..3]);
    let (_, foreign) = source.prefix_cache.lookup(&key).unwrap();
    destination
        .prefix_cache
        .insert(destination.governor.memory(), &key, foreign)?;
    let target = destination.create_session()?;
    let error = destination
        .generate_in_session(target, request.clone())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("original physical owner"),
        "{error:#}"
    );
    assert_eq!(destination.session_token_count(target)?, 0);
    assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);

    request.options.semantic_prefix_len = Some(4);
    let error = destination
        .generate_in_session(target, request.clone())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("original physical owner"),
        "{error:#}"
    );
    assert_eq!(destination.session_token_count(target)?, 0);
    assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);
    destination.prefix_cache = RecurrentPrefixes::default();
    let result = destination.generate_in_session(target, request.clone())?;
    assert_eq!(result.prefix_cache_hit_len, 0);
    assert_eq!(result.token_ids, expected);
    let peer = destination.create_session()?;
    let result = destination.generate_in_session(peer, request)?;
    assert_eq!(result.prefix_cache_hit_len, 4);
    assert_eq!(result.token_ids, expected);
    let mut different = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 0, 4, 5, 6, 7]));
    different.options.max_new_tokens = 1;
    different.options.greedy = true;
    different.options.stop_on_eos = false;
    different.options.semantic_prefix_len = Some(4);
    let peer = destination.create_session()?;
    assert_eq!(
        destination
            .generate_in_session(peer, different)?
            .prefix_cache_hit_len,
        0
    );
    assert_eq!(source.session_token_count(source_owner)?, prompt.len() + 1);
    Ok(())
}

#[test]
fn prompt_progress_observes_real_forwards_and_precedes_committed_output() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let forward_seen = Arc::new(AtomicBool::new(false));
            let output_seen = Arc::new(AtomicBool::new(false));
            let seen = forward_seen.clone();
            let observed = updates.clone();
            let forwarded = forward_seen.clone();
            let published = output_seen.clone();
            let control = GenerationControl::new()
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        seen.store(true, Ordering::SeqCst);
                    }
                    Ok(())
                })
                .with_prompt_progress(move |progress| {
                    assert!(!published.load(Ordering::SeqCst));
                    assert_eq!(
                        forwarded.load(Ordering::SeqCst),
                        progress.processed == progress.total
                    );
                    observed.lock().unwrap().push(progress);
                    Ok(())
                });
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut callback = |_: crate::config::GenerateToken| {
                output_seen.store(true, Ordering::SeqCst);
                Ok(())
            };
            let result = engine.generate_with_tool_policy_callbacks(
                request,
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                Some(&mut callback),
            )?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            assert_eq!(updates[0].total, 3);
            assert_eq!(updates[0].cache, result.prefix_cache_hit_len);
            assert_eq!(updates[0].processed, updates[0].cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].total, 3);
            assert_eq!(updates[1].cache, updates[0].cache);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.unwrap().prompt_elapsed);
            assert!(output_seen.load(Ordering::SeqCst));
        }
    }
    Ok(())
}

#[test]
fn prompt_progress_observer_failures_abort_without_publishing_tokens_or_history()
-> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        for fail_after_forward in [false, true] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            let control = GenerationControl::new().with_prompt_progress(move |progress| {
                if (progress.processed == progress.total) == fail_after_forward {
                    anyhow::bail!("injected prompt progress receiver failure");
                }
                Ok(())
            });
            let mut published = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                published.push(token.token_id);
                Ok(())
            };
            let error = engine
                .generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("injected prompt progress receiver failure"),
                "{error:#}"
            );
            assert!(published.is_empty());
            assert_eq!(engine.session_token_count(session)?, 0);
            assert_eq!(engine.scheduler.running_count(), 0);
            assert_eq!(
                engine
                    .generate_in_session(session, request)?
                    .token_ids
                    .len(),
                2
            );
            engine.close_session(session)?;
        }
    }
    Ok(())
}

#[test]
fn generation_timings_survive_commit_only_native_publication() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 3;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut snapshots = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                snapshots.push(token.timings);
                Ok(())
            };
            let result = engine.generate_with_callback(request, Some(&mut callback))?;
            assert_eq!(snapshots.len(), 3);
            assert_eq!(snapshots.last().copied().flatten(), result.timings);
            for (index, sample) in snapshots.into_iter().enumerate() {
                let sample =
                    sample.context("ordinary decoder must preserve measured token timing")?;
                assert_eq!(sample.generated_tokens, index + 1);
                assert_eq!(sample.prompt_tokens + sample.cached_prompt_tokens, 3);
                assert!(!sample.prompt_elapsed.is_zero());
                assert!(!sample.generation_elapsed.is_zero());
                if cold {
                    assert_eq!(sample.cached_prompt_tokens, 0);
                }
            }
            let last = result.timings.unwrap();
            assert_eq!(last.cached_prompt_tokens, result.prefix_cache_hit_len);
        }
    }
    Ok(())
}

#[test]
fn generation_cache_reports_materialized_retention_after_cold_and_warm_turns() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    let mut request = tiny_native_cold_request(false);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 2]);
    request.options.cold_start = true;
    let first = engine.generate(request.clone())?;
    assert_eq!(first.prefix_cache_hit_len, 0);
    assert_eq!(
        first.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    assert!(first.retained_cache_tokens > 0);
    let second = engine.generate(request.clone())?;
    assert_eq!(second.prefix_cache_hit_len, 0);
    assert_eq!(second.token_ids, first.token_ids);
    assert_eq!(second.retained_cache_tokens, first.retained_cache_tokens);
    assert!(engine.native_active_session.is_some());
    request.options.cold_start = false;
    let warm = engine.generate(request)?;
    assert!(warm.prefix_cache_hit_len > 0);
    assert_eq!(warm.token_ids, first.token_ids);
    assert_eq!(
        warm.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    Ok(())
}

#[test]
fn request_cancellation_stops_cold_native_and_prompt_lookup_without_publication()
-> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    for speculative in [false, true] {
        let mut engine = tiny_native_cold_engine()?;
        let mut request = tiny_native_cold_request(speculative);
        request.options.cold_start = true;
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let boundary = if speculative {
            GenerationBoundary::BeforeWorkflowNode
        } else {
            GenerationBoundary::AfterDecoderForward
        };
        let control = authority.with_checkpoint(move |observed| {
            if observed == boundary {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let mut published = Vec::new();
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    published.push(token.token_id);
                    Ok(())
                }),
            )
            .expect_err("cancelled cold generation must abort");
        assert!(
            error.downcast_ref::<GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(published.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let actual = engine.generate(request.clone())?;
        let expected = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "cancelled cold state leaked into retry"
        );
    }
    Ok(())
}

#[test]
fn native_speculative_reporting_supports_sequential_last_only_rows_and_rejects_false_batch_proof()
-> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let mut output = Vec::new();
    let actual = engine.generate_with_callback(
        request.clone(),
        Some(&mut |token| {
            output.push(token.token_id);
            Ok(())
        }),
    )?;
    let mut reference_request = request.clone();
    reference_request.options.speculative_mode = None;
    let expected = tiny_native_cold_engine()?.generate(reference_request)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(output.as_slice(), actual.token_ids.as_ref());
    assert_eq!(actual.retained_cache_tokens, actual.token_ids.len() + 5 - 1);
    assert_eq!(engine.scheduler.running_count(), 0);

    // A deliberately false batched-row declaration must still reject the
    // real one-row graph before publishing any selected token.
    let mut engine = tiny_native_cold_engine()?;
    engine
        .native_session
        .as_mut()
        .context("Native target")?
        .declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
    output.clear();
    let error = engine
        .generate_with_callback(
            request.clone(),
            Some(&mut |token| {
                output.push(token.token_id);
                Ok(())
            }),
        )
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("1 logits row(s) for 2 draft tokens"),
        "{message}"
    );
    assert!(message.contains("num_speculative_tokens=1"), "{message}");
    assert!(output.is_empty());
    assert_eq!(engine.scheduler.running_count(), 0);
    request.options.speculative_mode = None;
    assert_eq!(
        engine.generate(request.clone())?.token_ids,
        tiny_native_cold_engine()?.generate(request)?.token_ids
    );
    Ok(())
}

#[test]
fn native_speculative_reporting_preserves_multi_token_counts_and_commit_only_delivery()
-> anyhow::Result<()> {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let directory = tempfile::tempdir()?;
    let mut engine = native_speculative_per_position_fixture(directory.path())?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let updates = Arc::new(Mutex::new(Vec::new()));
    let published = Arc::new(AtomicBool::new(false));
    let progress = updates.clone();
    let publication = published.clone();
    let control = crate::GenerationControl::new().with_prompt_progress(move |update| {
        assert!(
            !publication.load(Ordering::SeqCst),
            "progress must precede committed output"
        );
        progress.lock().unwrap().push(update);
        Ok(())
    });
    let mut tokens = Vec::new();
    let result = engine.generate_with_control_callbacks(
        request.clone(),
        control,
        None,
        Some(&mut |token| {
            published.store(true, Ordering::SeqCst);
            tokens.push(token);
            Ok(())
        }),
    )?;
    assert!(engine.last_speculative_stats().multi_token_accepts > 0);
    assert_eq!(
        result.token_ids,
        native_speculative_per_position_fixture(directory.path())?
            .generate({
                request.options.speculative_mode = None;
                request
            })?
            .token_ids
    );
    assert_eq!(tokens.len(), 8);
    let updates = updates.lock().unwrap();
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].processed, 0);
    assert_eq!(updates[1].processed, 5);
    for update in updates.iter() {
        assert_eq!(update.total, 5);
        assert_eq!(update.cache, 0);
    }
    let timing = result.timings.context("native speculative final timing")?;
    assert_eq!(timing.prompt_tokens, 5);
    assert_eq!(timing.cached_prompt_tokens, 0);
    assert_eq!(timing.generated_tokens, 8);
    assert_eq!(timing.speculative, Some(engine.last_speculative_stats()));
    assert!(timing.speculative.unwrap().proposed_tokens > 0);
    assert_eq!(timing.prompt_elapsed, updates[1].elapsed);
    assert!(!timing.prompt_elapsed.is_zero());
    assert!(!timing.generation_elapsed.is_zero());
    for (index, token) in tokens.iter().enumerate() {
        let sample = token.timings.context("native speculative token timing")?;
        assert_eq!(sample.generated_tokens, index + 1);
        let stats = sample
            .speculative
            .context("committed speculative counters")?;
        assert!(stats.proposed_tokens >= stats.accepted_tokens);
        assert!(stats.proposed_tokens <= timing.speculative.unwrap().proposed_tokens);
        if index > 0 {
            let previous = tokens[index - 1].timings.unwrap().speculative.unwrap();
            assert!(stats.proposed_tokens >= previous.proposed_tokens);
            assert!(stats.accepted_tokens >= previous.accepted_tokens);
        }
        assert_eq!(sample.prompt_elapsed, timing.prompt_elapsed);
        if index > 0 {
            assert!(
                sample.generation_elapsed >= tokens[index - 1].timings.unwrap().generation_elapsed
            );
        }
    }
    assert_eq!(tokens.last().unwrap().timings, result.timings);
    Ok(())
}

#[test]
fn native_speculative_reporting_failures_and_phase_cancellation_abort_without_output()
-> anyhow::Result<()> {
    for at in [0, 3] {
        for cancel in [false, true] {
            let mut engine = tiny_native_cold_engine()?;
            let mut request = tiny_native_cold_request(true);
            request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
            let authority = crate::GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.with_prompt_progress(move |update| {
                if update.processed == at {
                    if cancel {
                        cancellation.cancel();
                    } else {
                        anyhow::bail!("injected speculative progress failure");
                    }
                }
                Ok(())
            });
            let mut output = Vec::new();
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        output.push(token);
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(output.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            if cancel {
                assert!(
                    error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                    "{error:#}"
                );
            } else {
                assert!(format!("{error:#}").contains("injected speculative progress failure"));
            }
            let retry = engine.generate(request.clone())?;
            let clean = tiny_native_cold_engine()?.generate(request)?;
            assert_eq!(retry.token_ids, clean.token_ids);
            assert_eq!(
                retry.timings.unwrap().speculative,
                clean.timings.unwrap().speculative
            );
        }
    }
    for boundary in [
        crate::GenerationBoundary::AfterProposer,
        crate::GenerationBoundary::AfterVerifier,
    ] {
        let mut engine = tiny_native_cold_engine()?;
        let authority = crate::GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |at| {
            if at == boundary {
                cancellation.cancel();
            }
            Ok(())
        });
        let mut output = Vec::new();
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    output.push(token);
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(output.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let retry = engine.generate(request.clone())?;
        let clean = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(retry.token_ids, clean.token_ids);
        assert_eq!(
            retry.timings.unwrap().speculative,
            clean.timings.unwrap().speculative
        );
    }
    Ok(())
}
