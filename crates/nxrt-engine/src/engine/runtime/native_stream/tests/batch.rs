use super::*;

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn resident_named_batches_keep_fenced_prefix_on_failure_retry_and_close() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let (_directory, mut decoder) =
        crate::native_decode::resident::fixture_decoder_with_registration(
            engine.resources(),
            false,
            "decoder-disposable",
        )?;
    decoder.admit_explicit_fixed_cuda_turns()?;
    engine.native_session = Some(decoder);
    let id = engine.create_session()?;
    let batches = Arc::default();
    let error = resident_batch(
        &mut engine,
        id,
        vec![7],
        2,
        StreamingGenerationControl::new(),
        true,
        &batches,
    )
    .unwrap_err();
    assert!(error.is::<GenerationCancelled>(), "{error:#}");
    assert_eq!(batches.lock().unwrap().len(), 1);
    assert_eq!(engine.session_token_count(id)?, 2);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    let prior = engine
        .resident_decoder_state
        .retirement_probe()
        .context("first batch must commit a resident successor")?;

    let error = engine
        .generate_committed_batches_with_tool_policy_sink(
            Some(id),
            request(vec![7, 1], 1, false),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            &mut RecordedBatchSink {
                batches: batches.clone(),
                cancel: None,
                reserve_count: 0,
                fail_at: None,
            },
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("cannot replace committed tokens"));
    assert_eq!(batches.lock().unwrap().len(), 1);

    let error = resident_batch(
        &mut engine,
        id,
        vec![13],
        1,
        StreamingGenerationControl::new(),
        false,
        &batches,
    )
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("fixture failed after writing disposable state"),
        "{error:#}"
    );
    assert_eq!(batches.lock().unwrap().len(), 1);
    assert_eq!(engine.session_token_count(id)?, 2);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert!(!prior());

    for (input, expected_cursor) in [(9, 3), (11, 5)] {
        let result = resident_batch(
            &mut engine,
            id,
            vec![input],
            1,
            StreamingGenerationControl::new(),
            false,
            &batches,
        )?;
        assert_eq!(result.token_ids, [0]);
        assert_eq!(result.retained_cache_tokens, expected_cursor);
        assert_eq!(engine.session_token_count(id)?, expected_cursor + 1);
    }
    assert!(prior());
    assert_eq!(batches.lock().unwrap().len(), 3);
    let close_owner = engine
        .resident_decoder_state
        .retirement_probe()
        .context("expected committed owner before close")?;
    engine.close_session(id)?;
    assert!(close_owner());
    assert!(engine.session_token_count(id).is_err());
    let fresh = engine.create_session()?;
    let result = resident_batch(
        &mut engine,
        fresh,
        vec![7],
        1,
        StreamingGenerationControl::new(),
        false,
        &batches,
    )?;
    assert_eq!(result.retained_cache_tokens, 1);
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_cuda_resident_named_batches_resume_match_host_and_retire_on_close() -> anyhow::Result<()>
{
    let (_directory, mut cuda, mut host) =
        super::super::super::tests::authored_fixed_resident_engines()?;
    let cuda_id = cuda.create_session()?;
    let host_id = host.create_session()?;
    let cuda_batches = Arc::default();
    let host_batches = Arc::default();
    for prompt in [vec![8], vec![], vec![]] {
        let expected = resident_batch(
            &mut host,
            host_id,
            prompt.clone(),
            1,
            StreamingGenerationControl::new(),
            false,
            &host_batches,
        )?;
        let actual = resident_batch(
            &mut cuda,
            cuda_id,
            prompt,
            1,
            StreamingGenerationControl::new(),
            false,
            &cuda_batches,
        )?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.retained_cache_tokens, expected.retained_cache_tokens);
    }
    assert_eq!(cuda_batches.lock().unwrap().len(), 3);
    let prior_cursor = cuda.native_session.as_ref().unwrap().current_len();
    let before = cuda.session_token_count(cuda_id)?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let probe = cancelled.clone();
    let fences = AtomicUsize::new(0);
    let authority =
        crate::GenerationControl::from_cancellation_probe(move || probe.load(Ordering::Acquire))
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit
                    && fences.fetch_add(1, Ordering::AcqRel) == 1
                {
                    cancelled.store(true, Ordering::Release);
                }
                Ok(())
            })
            .into_streaming()?;
    let error = resident_batch(
        &mut cuda,
        cuda_id,
        vec![],
        2,
        authority,
        false,
        &cuda_batches,
    )
    .unwrap_err();
    assert!(error.is::<GenerationCancelled>(), "{error:#}");
    assert_eq!(cuda_batches.lock().unwrap().len(), 4);
    assert_eq!(cuda.session_token_count(cuda_id)?, before + 1);
    assert_eq!(
        cuda.native_session.as_ref().unwrap().current_len(),
        prior_cursor + 1
    );
    let expected_committed = resident_batch(
        &mut host,
        host_id,
        vec![],
        1,
        StreamingGenerationControl::new(),
        false,
        &host_batches,
    )?;
    {
        let published = cuda_batches.lock().unwrap();
        let committed = &published.last().unwrap().events()[0];
        assert_eq!(committed.token_id, expected_committed.token_ids[0]);
        let expected = expected_committed
            .logprobs
            .as_ref()
            .context("CPU control must score both logits")?;
        assert!(committed.logprob.is_some());
        assert_eq!(committed.logprob.as_ref(), expected.get(0));
    }
    let expected = resident_batch(
        &mut host,
        host_id,
        vec![],
        1,
        StreamingGenerationControl::new(),
        false,
        &host_batches,
    )?;
    let actual = resident_batch(
        &mut cuda,
        cuda_id,
        vec![],
        1,
        StreamingGenerationControl::new(),
        false,
        &cuda_batches,
    )?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert!(actual.logprobs.is_some());
    assert_eq!(actual.logprobs, expected.logprobs);
    let owner = cuda
        .resident_decoder_state
        .retirement_probe()
        .context("expected resident owner before close")?;
    cuda.close_session(cuda_id)?;
    assert!(owner());
    assert!(cuda.session_token_count(cuda_id).is_err());
    Ok(())
}

#[test]
fn native_ngram_batch_cancel_queue_refusal_and_forward_error_preserve_named_and_cached_prefix()
-> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let token = cycle[0];
    for named in [false, true] {
        for mode in ["cancel", "queue", "forward", "verify_cancel"] {
            let mut engine = ngram_engine(root.path(), true)?;
            let mut reference = ngram_engine(root.path(), false)?;
            let session = named.then(|| engine.create_session()).transpose()?;
            let reference_session = named.then(|| reference.create_session()).transpose()?;
            if let (Some(id), Some(reference_id)) = (session, reference_session) {
                let mut warm = request(vec![token], 1, false);
                warm.options.speculative_mode = Some(SpeculativeMode::None);
                engine.generate_in_session(id, warm.clone())?;
                reference.generate_in_session(reference_id, warm)?;
            }
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let verifier_blocks = Arc::new(AtomicUsize::new(0));
            let completed_verifiers = verifier_blocks.clone();
            let fail_forward = mode == "forward";
            let cancel_verifier = mode == "verify_cancel";
            let cancelled = Arc::new(AtomicBool::new(false));
            let probe = cancelled.clone();
            let authority = crate::GenerationControl::from_cancellation_probe(move || {
                probe.load(Ordering::Acquire)
            })
            .with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterDecoderForward {
                    observed.fetch_add(1, Ordering::SeqCst);
                    anyhow::ensure!(
                        !fail_forward || completed_verifiers.load(Ordering::SeqCst) == 0,
                        "intentional second block Native forward fault"
                    );
                }
                if boundary == GenerationBoundary::AfterVerifier {
                    let block = completed_verifiers.fetch_add(1, Ordering::SeqCst) + 1;
                    if cancel_verifier && block == 2 {
                        cancelled.store(true, Ordering::Release);
                    }
                }
                Ok(())
            })
            .into_streaming()?;
            let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut sink = RecordedBatchSink {
                batches: batches.clone(),
                cancel: (mode == "cancel").then(|| authority.clone()),
                reserve_count: 0,
                fail_at: (mode == "queue").then_some(2),
            };
            let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
            let error = engine.generate_committed_batches_with_tool_policy_sink(session, request(prompt.clone(), 6, false), ToolCallPolicy::Disabled, authority, None, &mut sink).expect_err("interrupted second quantum must stop without rolling back its durable first batch");
            match mode {
                "cancel" | "verify_cancel" => assert!(
                    error.downcast_ref::<GenerationCancelled>().is_some(),
                    "{error:#}"
                ),
                "queue" => assert!(
                    format!("{error:#}").contains("batch queue refusal"),
                    "{error:#}"
                ),
                _ => assert!(
                    format!("{error:#}").contains("second block Native forward fault"),
                    "{error:#}"
                ),
            }
            let batches = batches.lock().unwrap();
            assert_eq!(batches.len(), 1, "only one complete durable batch");
            assert!(
                batches[0].len() > 1,
                "must exercise a real verified multi-token block"
            );
            let ids = batches[0]
                .events()
                .iter()
                .map(|event| event.token_id)
                .collect::<Vec<_>>();
            assert_eq!(
                ids,
                vec![cycle[0], cycle[1], cycle[2]],
                "sequential N=1 M=2 emits its guaranteed seed and two actually verified copies; the final selected token stays pending"
            );
            assert!(
                engine.last_speculative_stats().accepted_tokens > 1,
                "single-token callbacks cannot satisfy this test"
            );
            let expected = match reference_session {
                Some(id) => {
                    reference.generate_in_session(id, request(prompt.clone(), ids.len(), false))?
                }
                None => reference.generate(request(prompt.clone(), ids.len(), false))?,
            };
            assert_eq!(ids.as_slice(), expected.token_ids.as_ref());
            let logical = session.map_or_else(
                || {
                    engine
                        .native_sessions
                        .values()
                        .find(|state| !state.tokens.is_empty())
                        .unwrap()
                        .tokens
                        .clone()
                },
                |id| engine.native_sessions[&id].tokens.clone(),
            );
            let mut expected_history = prompt.clone();
            expected_history.extend_from_slice(&ids);
            assert_eq!(logical.as_ref(), expected_history.as_slice());
            let mut oracle = cycle_physical_oracle(root.path(), cycle, named, &prompt, 2)?;
            eprintln!(
                "NGRAM_TRANSACTION_BOUNDARY mode={mode} named={named} cursor={} oracle={}",
                engine.native_session.as_ref().unwrap().current_len(),
                oracle.native_session.as_ref().unwrap().current_len()
            );
            same_physical_state(&mut engine, &mut oracle)?;
            assert!(
                engine.take_committed_workflow_publications().is_empty(),
                "an interrupted response has no final publications"
            );
            drop(batches);
            let mut continuation = expected_history;
            continuation.push(token);
            let mut retry = request(continuation, 1, false);
            retry.options.speculative_mode = Some(SpeculativeMode::None);
            let mut resumed_ids = match &retry.prompt {
                GeneratePrompt::TokenIds(tokens) => tokens.clone(),
                _ => anyhow::bail!("synthetic continuation must retain exact token ids"),
            };
            let actual = match session {
                Some(id) => engine.generate_in_session(id, retry.clone())?,
                None => engine.generate(retry.clone())?,
            };
            assert_eq!(
                actual.prefix_cache_hit_len,
                prompt.len() + ids.len() - 1,
                "explicit None is a warm continuation, not an implicit cold replay: mode={mode} named={named}"
            );
            let control = match reference_session {
                Some(id) => reference.generate_in_session(id, retry)?,
                None => reference.generate(retry)?,
            };
            assert_eq!(actual.token_ids, control.token_ids);
            assert_eq!(actual.text, control.text);
            let past = oracle.native_session.as_ref().unwrap().current_len();
            oracle
                .native_session
                .as_mut()
                .unwrap()
                .decode(&[cycle[2], token], past)?;
            eprintln!(
                "NGRAM_TRANSACTION_BOUNDARY mode={mode} named={named} cursor={} oracle={}",
                engine.native_session.as_ref().unwrap().current_len(),
                oracle.native_session.as_ref().unwrap().current_len()
            );
            same_physical_state(&mut engine, &mut oracle)?;
            resumed_ids.extend_from_slice(&actual.token_ids);
            resumed_ids.push(token);
            let before_resume = engine.native_session.as_ref().unwrap().current_len();
            let resume_request = request(resumed_ids.clone(), 3, false);
            let resumed = match session {
                Some(id) => engine.generate_in_session(id, resume_request.clone())?,
                None => engine.generate(resume_request.clone())?,
            };
            let expected = match reference_session {
                Some(id) => reference.generate_in_session(id, resume_request)?,
                None => reference.generate(resume_request)?,
            };
            assert_eq!(
                resumed.prefix_cache_hit_len, before_resume,
                "re-enabled proposer must continue the real target prefix: mode={mode} named={named}"
            );
            assert!(engine.last_speculative_stats().verification_steps > 0);
            assert_eq!(resumed.token_ids, expected.token_ids);
            assert_eq!(resumed.text, expected.text);
            let native = oracle.native_session.as_mut().unwrap();
            native.decode(&resumed_ids[before_resume..], before_resume)?;
            for &selected in resumed.token_ids.iter().take(resumed.token_ids.len() - 1) {
                native.decode(&[selected], native.current_len())?;
            }
            same_physical_state(&mut engine, &mut oracle)?;
        }
    }
    Ok(())
}

#[test]
fn native_ngram_intermediate_budget_refusal_after_forward_has_no_batch_and_recovers_state()
-> anyhow::Result<()> {
    assert_native_ngram_publication_pressure(SpeculativeMode::NgramSimple(
        crate::NgramSimpleConfig::new(1, 2, 7)?,
    ))
}

#[test]
fn native_ngram_map_intermediate_budget_refusal_restores_state_and_verifies_healthy_retry()
-> anyhow::Result<()> {
    for kind in [crate::NgramMapKind::Key, crate::NgramMapKind::KeyFourValues] {
        assert_native_ngram_publication_pressure(SpeculativeMode::NgramMap(ngram_map_config(
            kind,
        )?))?;
    }
    Ok(())
}

#[test]
fn native_ngram_mod_intermediate_budget_refusal_restores_state_and_verifies_healthy_retry()
-> anyhow::Result<()> {
    assert_native_ngram_publication_pressure(SpeculativeMode::NgramMod(crate::NgramModConfig::new(
        crate::NgramModMatchWidth::new(1)?,
        crate::NgramModMinimumDraft::new(0)?,
        crate::NgramModMaximumDraft::new(2)?,
    )))
}
