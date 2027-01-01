use super::*;

#[test]
fn metadata_mtp_explicit_none_stream_stays_single_token_and_disables_proposer_execution()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    ngram_fixture::copy_tree(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full"),
        root.path(),
    )?;
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
    // The synthetic target is still independently verified greedily. This
    // authored opt-in exercises automatic loading, not a named-model rule.
    metadata["speculative"]["distribution_preserving"] = serde_yaml::Value::Bool(true);
    std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
    let load = |auto_enable_mtp| {
        Engine::from_dir(
            root.path(),
            EngineConfig {
                native_device: Some(NativeDecodeDevice::Cpu),
                auto_enable_mtp,
                ..Default::default()
            },
        )
    };
    let mut enabled = load(true)?;
    let mut disabled = load(false)?;
    assert!(
        enabled.native_proposer.is_some()
            && matches!(enabled.speculative_mode, SpeculativeMode::Mtp(_)),
        "the control must actually auto-load a declared MTP head"
    );
    assert!(
        disabled.native_proposer.is_none() && disabled.speculative_mode == SpeculativeMode::None,
        "explicit none must disable auto-loading, not merely hide its counters"
    );
    let generation = request(vec![0, 1], 3, false);
    let expected = disabled.generate(generation.clone())?;
    assert_eq!(
        disabled.last_speculative_stats(),
        SpeculativeStats::default()
    );
    enabled.generate(generation.clone())?;
    assert!(
        enabled.last_speculative_stats().verification_steps > 0,
        "positive control must run the real MTP verifier"
    );
    let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut sink = RecordedBatchSink {
        batches: batches.clone(),
        cancel: None,
        reserve_count: 0,
        fail_at: None,
    };
    let mut explicit_none = generation;
    explicit_none.options.speculative_mode = Some(SpeculativeMode::None);
    let actual = enabled.generate_committed_batches_with_tool_policy_sink(
        None,
        explicit_none,
        ToolCallPolicy::Disabled,
        StreamingGenerationControl::new(),
        None,
        &mut sink,
    )?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(
        enabled.last_speculative_stats(),
        SpeculativeStats::default(),
        "explicit none must not execute an automatically loaded MTP proposer"
    );
    let batches = batches.lock().unwrap();
    assert_eq!(
        batches
            .iter()
            .map(crate::CommittedTokenBatch::len)
            .sum::<usize>(),
        actual.token_ids.len()
    );
    assert!(
        batches.iter().all(|batch| batch.len() <= 1),
        "explicit-none streaming retains its single-token durable boundary"
    );
    Ok(())
}

#[test]
fn native_ngram_buffered_and_streamed_final_publications_reach_only_engine_owner_after_success()
-> anyhow::Result<()> {
    use crate::pipeline::{OutputFinality, WorkflowOutputPublication};
    let root = tempfile::tempdir()?;
    let token = ngram_fixture::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
    )?;
    for stream in [false, true] {
        for named in [false, true] {
            let mut engine = ngram_engine(root.path(), true)?;
            assert!(
                matches!(engine.resolved_speculative_mode(), SpeculativeMode::NgramSimple(config) if config.size_n() == 1 && config.size_m() == 2 && config.min_hits() == 7)
            );
            let session = named.then(|| engine.create_session()).transpose()?;
            let generation = request(vec![token; 6], 6, false);
            let result = if stream {
                let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut sink = RecordedBatchSink {
                    batches: batches.clone(),
                    cancel: None,
                    reserve_count: 0,
                    fail_at: None,
                };
                let result = engine.generate_committed_batches_with_tool_policy_sink(
                    session,
                    generation,
                    ToolCallPolicy::Disabled,
                    StreamingGenerationControl::new(),
                    None,
                    &mut sink,
                )?;
                assert!(batches.lock().unwrap().iter().any(|batch| batch.len() > 1));
                result
            } else {
                match session {
                    Some(id) => engine.generate_in_session(id, generation)?,
                    None => engine.generate(generation)?,
                }
            };
            assert_eq!(result.token_ids.as_ref(), vec![token; 6].as_slice());
            assert!(engine.last_speculative_stats().verification_steps > 0);
            let publications = engine.take_committed_workflow_publications();
            assert!(
                !publications.is_empty(),
                "variant response finality must not be stranded in an inaccessible child queue"
            );
            let mut tokens = Vec::new();
            for publication in publications {
                match publication {
                    WorkflowOutputPublication::Materialized {
                        output,
                        payload,
                        finality,
                        ..
                    }
                    | WorkflowOutputPublication::Event {
                        output,
                        payload,
                        finality,
                        ..
                    } => {
                        assert_eq!(
                            finality,
                            OutputFinality::Final,
                            "commit-only outputs must not advertise provisional finality"
                        );
                        if output == nxrt_metadata::decoder_workflow::TOKENS_OUTPUT {
                            tokens.extend(payload.to_vec_i64()?);
                        }
                    }
                    other => anyhow::bail!(
                        "unexpected publication after successful stateless Native response: {other:?}"
                    ),
                }
            }
            assert_eq!(
                tokens,
                vec![i64::from(token); 6],
                "real emitted block payloads must retain all selected IDs in authored order"
            );
            assert!(
                engine.take_committed_workflow_publications().is_empty(),
                "final output ownership transfers once"
            );
        }
    }
    Ok(())
}

#[test]
fn native_ngram_prepared_buffered_output_rejects_unrelated_physical_turn_receipt()
-> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let mut engine = ngram_engine(root.path(), true)?;
    let mut foreign = ngram_engine(root.path(), true)?;
    let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    let own_id = engine.default_native_session()?;
    let foreign_id = foreign.default_native_session()?;
    let turn = NativeDecoderTurnParticipant::admit_reset(
        &mut engine,
        NativeSessionTarget::CachedRequest(own_id),
        &prompt,
    )?;
    let other = NativeDecoderTurnParticipant::admit_reset(
        &mut foreign,
        NativeSessionTarget::CachedRequest(foreign_id),
        &prompt,
    )?;
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let mut options = request(prompt.clone(), 4, true).options;
    let chain = engine.build_governed_processor_chain(
        &mut options,
        false,
        crate::text_execution::TextExecutionDemand::IfProjected,
        &crate::ToolCallPolicy::Disabled,
    )?;
    let runtime = engine
        .workflow
        .iteration_runtime(nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock)?;
    let mut stats = SpeculativeStats::default();
    let staged = crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
        engine.native_session.as_mut().unwrap(),
        crate::NgramSimpleConfig::new(1, 2, 1)?,
        3,
    )
    .generate(
        &prompt,
        &options,
        &chain,
        engine.tokenizer.as_ref().unwrap(),
        runtime,
        &engine.workflow,
        &turn.output_authority,
        &mut stats,
        None,
        None,
    )?;
    assert!(
        stats.multi_token_accepts > 0,
        "the prepared owner must contain actual Native verified output"
    );
    assert!(
        engine.take_committed_workflow_publications().is_empty(),
        "physical commit has not yet authorized final output"
    );
    let history = engine.admit_native_token_history(
        engine.processor_allocation_scope()?,
        &prompt,
        &staged.result().token_ids,
    )?;
    let staged = staged.prepare_history(&history)?;
    let unrelated = other.commit()?;
    let error = staged
        .complete(unrelated)
        .err()
        .expect("a successful foreign physical turn cannot authorize these workflow outputs");
    assert!(
        format!("{error:#}").contains("another physical turn"),
        "{error:#}"
    );
    assert!(engine.take_committed_workflow_publications().is_empty());
    turn.abort(
        &mut engine,
        crate::pipeline::TurnAbortReason::ExecutionFailure,
    )?;
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.len(), after.len());
    assert_eq!(before.host_contents(), after.host_contents());
    assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
    Ok(())
}

#[test]
fn native_ngram_map_buffered_seals_history_before_matching_physical_commit() -> anyhow::Result<()> {
    for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
        let (root, cycle) = ngram_cycle_fixture()?;
        let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut generation = request(prompt.clone(), 4, false);
        let expected = ngram_engine(root.path(), false)?.generate(generation.clone())?;
        let mut engine = ngram_engine(root.path(), false)?;
        let id = engine.default_native_session()?;
        let turn = NativeDecoderTurnParticipant::admit_reset(
            &mut engine,
            NativeSessionTarget::CachedRequest(id),
            &prompt,
        )?;
        let identity = turn.output_authority.logical_identity();
        let chain = engine.build_governed_processor_chain(
            &mut generation.options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &crate::ToolCallPolicy::Disabled,
        )?;
        let initial = engine.admit_native_token_history(
            engine.processor_allocation_scope()?,
            &prompt,
            &[],
        )?;
        let execution = crate::native_speculative::NativeSpeculativeExecution::ngram_map(
            crate::NgramMapConfig::new(
                kind,
                crate::NgramKeyWidth::new(1)?,
                crate::NgramDraftWidth::new(2)?,
                crate::NgramMapMinHits::new(1)?,
            ),
            3,
            chain.allocation_scope().clone(),
            128,
            initial,
            None,
        )?;
        let runtime = engine.workflow.iteration_runtime(
            nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let mut stats = SpeculativeStats::default();
        let pending = crate::native_speculative::NativeSpeculativeDriver::from_execution(
            engine.native_session.as_mut().unwrap(),
            execution,
        )
        .generate(
            &prompt,
            &generation.options,
            &chain,
            engine.tokenizer.as_ref().unwrap(),
            runtime,
            &engine.workflow,
            &turn.output_authority,
            &mut stats,
            None,
            None,
        )?;
        assert!(
            stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
            "{kind:?}: {stats:?}"
        );
        assert!(engine.take_committed_workflow_publications().is_empty());
        let history = engine.admit_native_token_history(
            engine.processor_allocation_scope()?,
            &prompt,
            &pending.result().token_ids,
        )?;
        let pointer = history.as_ptr();
        let prepared =
            NativeBufferedExecution::Speculative(Box::new(pending)).prepare_history(history)?;
        assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
        let (result, history, map) = prepared.complete(turn.commit()?)?;
        assert_eq!(
            history.as_ptr(),
            pointer,
            "reuse the exact admitted history owner"
        );
        let map = map.expect("actual buffered map must return a physically committed checkpoint");
        assert!(
            map.matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                .is_some()
        );
        assert_eq!(result.token_ids, expected.token_ids);
        assert_eq!(result.text, expected.text);
        assert_eq!(&history[prompt.len()..], result.token_ids.as_ref());
        let state = engine.native_sessions.get_mut(&id).unwrap();
        state.tokens = history;
        state.ngram_checkpoint = Some(map);
        assert_eq!(state.tokens.len(), prompt.len() + 4);
    }
    Ok(())
}

#[test]
fn native_ngram_map_buffered_history_refusal_aborts_without_publishing_and_allows_retry()
-> anyhow::Result<()> {
    for (kind, bad) in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues]
        .into_iter()
        .flat_map(|kind| (0..3).map(move |bad| (kind, bad)))
    {
        let (root, cycle) = ngram_cycle_fixture()?;
        let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut generation = request(prompt.clone(), 4, true);
        let mut engine = ngram_engine(root.path(), true)?;
        let id = engine.default_native_session()?;
        let turn = NativeDecoderTurnParticipant::admit_reset(
            &mut engine,
            NativeSessionTarget::CachedRequest(id),
            &prompt,
        )?;
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let chain = engine.build_governed_processor_chain(
            &mut generation.options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &crate::ToolCallPolicy::Disabled,
        )?;
        let runtime = engine.workflow.iteration_runtime(
            nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
        )?;
        let mut stats = SpeculativeStats::default();
        let initial = engine.admit_native_token_history(
            engine.processor_allocation_scope()?,
            &prompt,
            &[],
        )?;
        let execution = crate::native_speculative::NativeSpeculativeExecution::ngram_map(
            crate::NgramMapConfig::new(
                kind,
                crate::NgramKeyWidth::new(1)?,
                crate::NgramDraftWidth::new(2)?,
                crate::NgramMapMinHits::new(1)?,
            ),
            3,
            chain.allocation_scope().clone(),
            128,
            initial,
            None,
        )?;
        let pending = crate::native_speculative::NativeSpeculativeDriver::from_execution(
            engine.native_session.as_mut().unwrap(),
            execution,
        )
        .generate(
            &prompt,
            &generation.options,
            &chain,
            engine.tokenizer.as_ref().unwrap(),
            runtime,
            &engine.workflow,
            &turn.output_authority,
            &mut stats,
            None,
            None,
        )?;
        let mut wrong = pending.result().token_ids.to_vec();
        let mut history_prompt = prompt.clone();
        match bad {
            0 => {
                wrong.pop();
            }
            1 => {
                let index = cycle.iter().position(|id| *id == wrong[0]).unwrap();
                wrong[0] = cycle[(index + 1) % cycle.len()];
            }
            2 => {
                let index = cycle
                    .iter()
                    .position(|id| *id == history_prompt[0])
                    .unwrap();
                history_prompt[0] = cycle[(index + 1) % cycle.len()];
            }
            _ => unreachable!(),
        }
        let history = engine.admit_native_token_history(
            engine.processor_allocation_scope()?,
            &history_prompt,
            &wrong,
        )?;
        let error = pending
            .prepare_history(&history)
            .err()
            .expect("wrong length/suffix must fail before physical commit");
        assert!(
            format!("{error:#}").contains(if bad == 2 {
                "candidate history changed its retained prefix"
            } else {
                "replacement history does not match"
            }),
            "{error:#}"
        );
        assert!(engine.take_committed_workflow_publications().is_empty());
        turn.abort(
            &mut engine,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        let result = engine.generate(generation.clone())?;
        let expected = ngram_engine(root.path(), true)?.generate(generation)?;
        assert_eq!(result.token_ids, expected.token_ids);
    }
    Ok(())
}

#[test]
fn native_ngram_multi_token_eos_stop_and_context_cuts_restore_exact_retained_prefix_and_continue_session()
-> anyhow::Result<()> {
    for mode in ["eos", "stop", "context"] {
        let (root, ids) = ngram_cycle_fixture()?;
        if mode == "context" {
            // GenerateOptions::max_context is a fallback only when the
            // package omits its model bound. Keep the real graph's declared
            // position table so a subsequent uncapped request can continue.
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&path)?)?;
            metadata["model"]
                .as_mapping_mut()
                .context("context fixture requires its declared model metadata")?
                .remove(serde_yaml::Value::String("max_sequence_length".into()));
            std::fs::write(path, serde_yaml::to_string(&metadata)?)?;
        }
        let mut engine = ngram_engine(root.path(), true)?;
        let mut reference = ngram_engine(root.path(), false)?;
        let session = engine.create_session()?;
        let control_session = reference.create_session()?;
        let mut warm = request(vec![ids[0]], 1, false);
        warm.options.speculative_mode = Some(SpeculativeMode::None);
        engine.generate_in_session(session, warm.clone())?;
        reference.generate_in_session(control_session, warm)?;
        let prompt = ids.iter().copied().cycle().take(6).collect::<Vec<_>>();
        let mut generation = request(prompt.clone(), 6, false);
        match mode {
            "eos" => {
                generation.options.stop_on_eos = true;
                generation.options.eos_token_id = Some(ids[1]);
            }
            "stop" => {
                generation.options.stop_sequences =
                    vec![crate::StopSequence::Tokens(vec![ids[0], ids[1]])]
            }
            _ => generation.options.max_context = Some(prompt.len() + 2),
        }
        if mode == "context" {
            assert_eq!(
                engine.effective_max_context(&generation.options),
                Some(prompt.len() + 2)
            );
            assert_eq!(
                reference.effective_max_context(&generation.options),
                Some(prompt.len() + 2)
            );
        }
        let expected = reference.generate_in_session(control_session, generation.clone())?;
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = RecordedBatchSink {
            batches: batches.clone(),
            cancel: None,
            reserve_count: 0,
            fail_at: None,
        };
        let actual = engine.generate_committed_batches_with_tool_policy_sink(
            Some(session),
            generation,
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(actual.token_ids, expected.token_ids, "{mode}");
        assert_eq!(actual.text, expected.text, "{mode}");
        assert_eq!(actual.finish_reason, expected.finish_reason, "{mode}");
        assert_eq!(
            actual.token_ids.as_ref(),
            &ids[..2],
            "a real wider verify must cut before the third accepted candidate or bonus: {mode}"
        );
        let statistics = engine.last_speculative_stats();
        assert!(
            statistics.verification_steps > 0 && statistics.proposed_tokens > 0,
            "{mode}: must execute actual Native speculative verification"
        );
        let batches = batches.lock().unwrap();
        let selected = batches
            .iter()
            .flat_map(|batch| batch.events())
            .map(|event| event.token_id)
            .collect::<Vec<_>>();
        assert_eq!(
            selected,
            ids[..2],
            "no rejected/stop-tail/bonus token can escape: {mode}"
        );
        assert_eq!(batches.iter().filter(|batch| !batch.is_empty()).count(), 1);
        assert_eq!(
            batches
                .iter()
                .find(|batch| !batch.is_empty())
                .unwrap()
                .len(),
            2,
            "must publish an actual multi-token accepted batch: {mode}"
        );
        let mut history = prompt.clone();
        history.extend_from_slice(&ids[..2]);
        assert_eq!(
            engine.native_sessions[&session].tokens.as_ref(),
            history.as_slice()
        );
        assert_eq!(
            reference.native_sessions[&control_session].tokens.as_ref(),
            history.as_slice()
        );
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            history.len() - 1,
            "the final selected token remains pending at the exact retained stop boundary: {mode}"
        );
        let mut oracle = cycle_physical_oracle(root.path(), ids, true, &prompt, 1)?;
        same_physical_state(&mut engine, &mut oracle)?;
        drop(batches);
        history.push(ids[0]);
        let mut continuation = request(history, 1, false);
        continuation.options.speculative_mode = Some(SpeculativeMode::None);
        let actual = engine.generate_in_session(session, continuation.clone())?;
        let expected = reference.generate_in_session(control_session, continuation)?;
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "same named session continuation after {mode}"
        );
        assert_eq!(actual.text, expected.text);
        let past = oracle.native_session.as_ref().unwrap().current_len();
        oracle
            .native_session
            .as_mut()
            .unwrap()
            .decode(&[ids[1], ids[0]], past)?;
        same_physical_state(&mut engine, &mut oracle)?;
    }
    Ok(())
}
