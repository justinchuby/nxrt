use super::*;

#[test]
fn tiered_batch_publishes_committed_prefixes_across_slots_and_sessions() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = tiered_batch_fixture(dir.path())?;
    let store = engine.tiered_prefix_store.clone().unwrap();
    let mut manager = engine.continuous_batch_manager(2)?;
    let first = finish_batch_request(&mut manager, tiered_request(7))?;
    assert_eq!(first.prefix_cache_hit_len, 0);
    assert_eq!(store.stats().puts, 1);
    let cached = finish_batch_request(&mut manager, tiered_request(7))?;
    assert_eq!(cached.prefix_cache_hit_len, 6);
    assert_eq!(cached.token_ids, first.token_ids);
    assert_eq!(store.stats().puts, 1);
    let extended = finish_batch_request(&mut manager, tiered_request(10))?;
    assert_eq!(extended.prefix_cache_hit_len, 6);
    assert_eq!(store.stats().puts, 2);
    drop(manager);
    store.flush();
    assert_eq!(store.stats().ssd_blocks, 2);
    let mut reader = tiered_batch_fixture(dir.path())?;
    let id = reader.create_session()?;
    let result = reader.generate_in_session(id, tiered_request(10))?;
    assert_eq!(result.prefix_cache_hit_len, 9);
    assert_eq!(result.token_ids, extended.token_ids);
    assert_eq!(reader.tiered_prefix_cache_stats().unwrap().ssd_hits, 1);
    Ok(())
}

#[test]
fn tiered_batch_scopes_follow_requests_through_priority_and_reload() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = tiered_batch_fixture(dir.path())?;
    let a = crate::PrefixCacheScope::new([0; 32]);
    let b = crate::PrefixCacheScope::new([1; 32]);
    // Two partitions have different saved cuts. The third is empty.
    let source = engine.create_native_session_in_scope(a)?;
    let seven = engine.generate_in_session(source, tiered_request(7))?;
    engine.close_session(source)?;
    let default = engine.create_session()?;
    let four = engine.generate_in_session(default, tiered_request(4))?;
    engine.close_session(default)?;

    let mut manager = engine.continuous_batch_manager(2)?;
    let first = manager.submit_in_scope(tiered_request(10), a, AdmissionOptions::default())?;
    let urgent = manager.submit_in_scope(
        tiered_request(7),
        b,
        AdmissionOptions {
            priority: Priority::High,
            ..Default::default()
        },
    )?;
    let queued = manager.submit(tiered_request(4))?;
    manager.admit_pending();
    assert!(matches!(manager.poll_admissions().as_slice(), [
            ContinuousBatchAdmission::Assigned { handle: u },
            ContinuousBatchAdmission::Assigned { handle: f },
        ] if *u == urgent && *f == first));
    assert_eq!(manager.pending_len(), 1);
    while manager.has_pending_work() {
        manager.step()?;
    }
    manager.drain()?;
    let mut finished = HashMap::new();
    for event in manager.poll() {
        match event {
            ContinuousBatchEvent::Finished { handle, result } => {
                assert!(finished.insert(handle, result).is_none());
            }
            ContinuousBatchEvent::Aborted { error, .. } => anyhow::bail!("{error}"),
            _ => {}
        }
    }
    assert_eq!(finished.len(), 3);
    assert_eq!(finished[&first].prefix_cache_hit_len, 6);
    assert_eq!(finished[&urgent].prefix_cache_hit_len, 0);
    assert_eq!(finished[&queued].prefix_cache_hit_len, 3);
    assert_eq!(finished[&urgent].token_ids, seven.token_ids);
    assert_eq!(finished[&queued].token_ids, four.token_ids);
    drop(manager);
    engine.flush_tiered_prefix_cache();
    drop(engine);

    // The same ten tokens must resume from different committed cuts,
    // even after both the source sessions and physical slots are gone.
    let mut reader = tiered_batch_fixture(dir.path())?;
    for (scope, hit) in [(Some(a), 9), (Some(b), 6), (None, 3)] {
        let id = match scope {
            Some(scope) => reader.create_native_session_in_scope(scope)?,
            None => reader.create_session()?,
        };
        let result = reader.generate_in_session(id, tiered_request(10))?;
        assert_eq!(result.prefix_cache_hit_len, hit);
        assert_eq!(result.token_ids, finished[&first].token_ids);
        reader.close_session(id)?;
    }
    assert_eq!(reader.tiered_prefix_cache_stats().unwrap().ssd_hits, 3);
    Ok(())
}

#[test]
fn tiered_batch_scopes_discard_cancelled_cuts_and_bypass_cold_requests() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = tiered_batch_fixture(dir.path())?;
    let store = engine.tiered_prefix_store.clone().unwrap();
    let mut manager = engine.continuous_batch_manager(2)?;
    let a = crate::PrefixCacheScope::new([2; 32]);
    let b = crate::PrefixCacheScope::new([3; 32]);
    let handle = manager.submit_in_scope(tiered_request(7), a, Default::default())?;
    manager.step()?;
    assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, 6);
    assert!(manager.cancel(handle)?);
    assert!(
        matches!(manager.poll().as_slice(), [ContinuousBatchEvent::Aborted { handle: h, .. }] if *h == handle)
    );
    assert_eq!(store.stats().puts, 0);

    // Reuse the slot for B, then return to A. Neither can see A's
    // cancelled checkpoint. A must also miss B's committed checkpoint.
    let other = manager.submit_in_scope(tiered_request(7), b, Default::default())?;
    let expected = finish_batch_handle(&mut manager, other)?;
    assert_eq!(expected.prefix_cache_hit_len, 0);
    for (cold, hits, puts) in [(false, 0, 2), (true, 0, 2), (false, 6, 2)] {
        let mut req = tiered_request(7);
        req.options.cold_start = cold;
        let retry = manager.submit_in_scope(req, a, Default::default())?;
        let result = finish_batch_handle(&mut manager, retry)?;
        assert_eq!(result.prefix_cache_hit_len, hits);
        assert_eq!(result.token_ids, expected.token_ids);
        assert_eq!(store.stats().puts, puts);
    }
    Ok(())
}

#[test]
fn tiered_batch_drops_provisional_prefix_on_cancel_and_slot_reuse() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = tiered_batch_fixture(dir.path())?;
    let store = engine.tiered_prefix_store.clone().unwrap();
    engine
        .native_session
        .as_mut()
        .unwrap()
        .set_prefill_chunk_size(Some(4));
    let mut manager = engine.continuous_batch_manager(2)?;
    let handle = manager.submit(tiered_request(7))?;
    // Yield at the forward limit first, then stop at the exact cache cut.
    for position in [4, 6] {
        manager.step()?;
        assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, position);
    }
    assert_eq!(store.stats().puts, 0);
    assert!(manager.cancel(handle)?);
    assert!(
        matches!(manager.poll().as_slice(), [ContinuousBatchEvent::Aborted { handle: h, .. }] if *h == handle)
    );
    let mut cold = tiered_request(7);
    cold.options.cold_start = true;
    let expected = finish_batch_request(&mut manager, cold)?;
    assert_eq!(expected.prefix_cache_hit_len, 0);
    store.flush();
    assert_eq!(store.stats().puts, 0);
    assert_eq!(store.stats().ssd_blocks, 0);
    let retry = finish_batch_request(&mut manager, tiered_request(7))?;
    assert_eq!(retry.prefix_cache_hit_len, 0);
    assert_eq!(retry.token_ids, expected.token_ids);
    assert_eq!(store.stats().puts, 1);
    Ok(())
}

#[test]
fn tiered_batch_failed_suffix_discards_only_its_own_checkpoint() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = tiered_batch_fixture(dir.path())?;
    let store = engine.tiered_prefix_store.clone().unwrap();
    let mut manager = engine.continuous_batch_manager(2)?;
    let mut req = tiered_request(7);
    req.prompt = GeneratePrompt::TokenIds(vec![11, 12, 13, 14, 15, 16, u32::MAX]);
    let bad = manager.submit(req.clone())?;
    let good = manager.submit(tiered_request(7))?;
    manager.step()?;
    assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, 6);
    assert_eq!(store.stats().puts, 0);
    while manager.has_pending_work() {
        manager.step()?;
    }
    manager.drain()?;
    let events = manager.poll();
    assert!(
        events.iter().any(|event| matches!(event,
            ContinuousBatchEvent::Aborted { handle, .. } if *handle == bad
        )),
        "{events:?}"
    );
    let expected = events
        .iter()
        .find_map(|event| match event {
            ContinuousBatchEvent::Finished { handle, result } if *handle == good => {
                Some(&result.token_ids)
            }
            _ => None,
        })
        .context("healthy row did not finish")?;
    assert_eq!(store.stats().puts, 1);
    let hit = finish_batch_request(&mut manager, tiered_request(7))?;
    assert_eq!(hit.prefix_cache_hit_len, 6);
    assert_eq!(&hit.token_ids, expected);
    req.prompt = GeneratePrompt::TokenIds((11..=17).collect());
    assert_eq!(
        finish_batch_request(&mut manager, req)?.prefix_cache_hit_len,
        0
    );
    assert_eq!(store.stats().puts, 2);
    Ok(())
}

#[test]
fn native_row_failure_keeps_siblings_and_recycles_the_bad_slot() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let open = |batch| {
        Engine::from_dir(
            &fixture,
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_decode_batch: Some(batch),
                ..Default::default()
            },
        )
    };
    let mut oracle = open(1)?;
    let expected = [1, 2, 3].map(|token| oracle.generate(greedy_req(token)).unwrap().token_ids);
    let mut engine = open(3)?;
    let mut manager = engine.continuous_batch_manager(3)?;
    let first = manager.submit(greedy_req(1))?;
    // The embedding lookup fails during the middle slot's forward.
    let bad = manager.submit(greedy_req(u32::MAX))?;
    let last = manager.submit(greedy_req(3))?;
    manager.step()?;
    let events = manager.poll();
    assert!(
        matches!(events.as_slice(), [ContinuousBatchEvent::Aborted { handle, outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
            reason: crate::pipeline::TurnAbortReason::ExecutionFailure, ..
        }, .. }] if *handle == bad),
        "{events:?}"
    );
    let replacement = manager.submit(greedy_req(2))?;
    let tokens = drive_to_completion(&mut manager);
    manager.drain()?;
    assert!(!tokens.contains_key(&bad.id));
    for (handle, expected) in [first, replacement, last].into_iter().zip(expected) {
        assert_eq!(tokens[&handle.id], expected);
    }
    Ok(())
}

#[test]
fn native_slot_continuous_batch_matches_single_request_greedy_on_tiny_llm() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");

    // Default config (no native_decode_batch) keeps single-sequence capability.
    let mut default_engine = Engine::from_dir(
        &fixture,
        crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .expect("load tiny-llm default native engine");
    assert_eq!(
        default_engine
            .batching_capability()
            .max_concurrent_sequences,
        Some(1)
    );
    let prompts: Vec<Vec<TokenId>> = vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8, 9, 10], vec![2, 4, 6]];
    let make_req = |tokens: &[TokenId]| {
        let mut req = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
        req.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 6,
            stop_on_eos: false,
            ..Default::default()
        };
        req
    };

    let expected: Vec<Vec<TokenId>> = prompts
        .iter()
        .map(|tokens| {
            default_engine
                .generate(make_req(tokens))
                .expect("single-request reference generation")
                .token_ids
                .to_vec()
        })
        .collect();
    assert!(expected.iter().all(|tokens| tokens.len() == 6));
    drop(default_engine);

    let mut engine = Engine::from_dir(
        &fixture,
        crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(3),
            ..Default::default()
        },
    )
    .expect("load tiny-llm multi-slot native engine");
    let capability = engine.batching_capability();
    assert_eq!(
        capability.max_concurrent_sequences(),
        Some(3),
        "{}",
        capability.reason()
    );
    let batched_requests: Vec<GenerateRequest> = prompts.iter().map(|t| make_req(t)).collect();
    let batched = engine
        .run_continuous_batch(batched_requests, 3)
        .expect("native slot continuous batch generation");
    let actual: Vec<Vec<TokenId>> = batched.into_iter().map(|r| r.token_ids.to_vec()).collect();

    assert_eq!(
        actual, expected,
        "multi-slot native continuous batch must produce bit-identical greedy tokens to solo generation"
    );
}

#[test]
fn chunked_prefill_pass_rollover_preserves_live_staged_tokens() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let mut logits_row0 = vec![0.0; vocab];
    logits_row0[2] = 5.0;
    let mut logits_row1 = vec![0.0; vocab];
    logits_row1[3] = 5.0;
    let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 0);
    // Tight metadata_max_context = 8 forces a workflow pass rollover while
    // staggered rows still hold staged tokens.
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        Some(8),
        Some(vocab),
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    let mut req0 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
    req0.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 6,
        ..Default::default()
    };
    let mut req1 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
    req1.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 6,
        ..Default::default()
    };
    let h0 = manager.submit(req0).unwrap();
    let h1 = manager.submit(req1).unwrap();

    let mut finished: HashMap<usize, GenerateResult> = HashMap::new();
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            if let ContinuousBatchEvent::Finished { handle, result } = event {
                finished.insert(handle.id, result);
            }
        }
    }
    manager.drain().unwrap();
    assert!(
        manager.passes >= 2,
        "tight bound must exercise pass rollover"
    );
    assert_eq!(finished[&h0.id].token_ids, vec![2; 6]);
    assert_eq!(finished[&h1.id].token_ids, vec![3; 6]);
}
