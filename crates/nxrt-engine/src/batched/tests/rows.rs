use super::*;

#[test]
fn continuous_batch_probability_source_matches_committed_stream_metadata() {
    for source in [crate::LogprobSource::Model, crate::LogprobSource::Processed] {
        let tokenizer = test_tokenizer();
        let decode = ScriptedBatchDecode::new(vec![vec![0.0; 8]], 8, true);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut request = greedy_req(1);
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(1);
        request.options.preserved_tokens.insert(4);
        request.options.logprob_source = source;
        request
            .options
            .logit_bias
            .insert(4, crate::logits::LogitBias::Add(1000.0));
        manager.submit(request).unwrap();
        let mut events = Vec::new();
        for _ in 0..8 {
            if manager.is_idle() {
                break;
            }
            manager.step().unwrap();
            events.extend(manager.poll());
        }
        let token = events
            .iter()
            .find_map(|event| match event {
                ContinuousBatchEvent::Token { token, .. } => Some(token),
                _ => None,
            })
            .unwrap_or_else(|| panic!("one committed streaming token: {events:?}"));
        let result = events
            .iter()
            .find_map(|event| match event {
                ContinuousBatchEvent::Finished { result, .. } => Some(result),
                _ => None,
            })
            .expect("completed single-token request");
        assert_eq!(
            result.preserved_tokens,
            std::collections::BTreeSet::from([4])
        );
        let probability = token
            .logprob
            .as_ref()
            .expect("stream carries requested distribution");
        assert_eq!(probability.token_id(), 4);
        let reporting = result.logprobs.as_ref().unwrap();
        assert_eq!(reporting.len(), 1);
        assert_eq!(reporting.first(), Some(probability));
        let expected = if source == crate::LogprobSource::Model {
            -(8.0_f32).ln()
        } else {
            0.0
        };
        assert!(
            (probability.logprob() - expected).abs() < 1e-5,
            "{source:?}: {probability:?}"
        );
    }
}

/// A MIXED batch: some rows are device-portable and some genuinely need the
/// full host vocabulary. This is the property #1022 locks in — it fails
/// today (all rows go to the host), fails again under a naive whole-batch
/// fallback, and passes only under per-row routing: exactly the
/// host-required rows pay the `vocab x 4` copy while the device-portable
/// rows copy back only a 4-byte token id.
#[test]
fn mixed_batch_moves_only_host_required_rows() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    let row_logits = vec![
        one_hot(vocab, 1),
        one_hot(vocab, 2),
        one_hot(vocab, 3),
        one_hot(vocab, 4),
    ];
    let decode = ScriptedBatchDecode::new(row_logits, vocab, true);
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        4,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    // Rows 0,1: greedy → device-portable. Row 2: repetition penalty (a
    // history-dependent processor) → host-required. Row 3: top_logprobs →
    // host-required. Submission order fills physical rows 0..3 in order.
    manager.submit(greedy_req(1)).unwrap();
    manager.submit(greedy_req(1)).unwrap();
    let mut penalty = greedy_req(1);
    penalty.options.repetition_penalty = 1.2;
    manager.submit(penalty).unwrap();
    let mut logprobs = greedy_req(1);
    logprobs.options.top_logprobs = Some(2);
    manager.submit(logprobs).unwrap();

    manager.step().unwrap();

    let stats = manager
        .logits_d2h_stats()
        .expect("device-routing manager reports its own D2H accounting");
    let vocab_bytes = vocab as u128 * u128::from(LOGIT_BYTES);
    assert_eq!(stats.rows_host_copied, 2, "only the 2 host rows are copied");
    assert_eq!(
        stats.rows_device_sampled, 2,
        "the 2 greedy rows sample on device"
    );
    assert_eq!(
        stats.bytes,
        2 * vocab_bytes,
        "moved bytes must equal (host-required rows) x vocab x 4"
    );
    assert_ne!(
        stats.bytes,
        4 * vocab_bytes,
        "must NOT copy the whole batch (that is the defect #1022 removes)"
    );
    assert_eq!(stats.token_id_bytes, 2 * u128::from(TOKEN_ID_BYTES));
    assert_eq!(stats.steps, 1);
}

/// An all-host batch keeps paying the full per-row copy — routing does not
/// change behavior when nothing qualifies (the naive whole-batch cost).
#[test]
fn all_host_batch_still_copies_every_row() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    let decode = ScriptedBatchDecode::new(vec![one_hot(vocab, 1), one_hot(vocab, 2)], vocab, true);
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    for _ in 0..2 {
        let mut req = greedy_req(1);
        req.options.repetition_penalty = 1.2; // forces host for every row
        manager.submit(req).unwrap();
    }
    manager.step().unwrap();
    let stats = manager.logits_d2h_stats().unwrap();
    assert_eq!(stats.rows_host_copied, 2);
    assert_eq!(stats.rows_device_sampled, 0);
    assert_eq!(stats.bytes, 2 * vocab as u128 * u128::from(LOGIT_BYTES));
}

#[test]
fn commit_only_defers_token_and_completion_events_until_the_row_finishes() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let mut manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(
            vec![one_hot(vocab, 3)],
            vocab,
            false,
        )),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let mut request = greedy_req(1);
    request.options.max_new_tokens = 3;
    let handle = manager.submit(request).unwrap();

    for generated in 0..3 {
        manager.step().unwrap();
        assert!(
            manager.poll().is_empty(),
            "row {handle:?} leaked a success-shaped event with only {generated} committed \
                 tokens"
        );
        assert!(
            manager.diagnostic().unwrap().committed_output_journal[0].is_empty(),
            "the public output journal advanced before the turn committed"
        );
    }

    manager.step().unwrap();
    let events = manager.poll();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ContinuousBatchEvent::Token { .. }))
            .count(),
        3
    );
    assert!(matches!(
        events.last(),
        Some(ContinuousBatchEvent::Finished {
            handle: finished,
            ..
        }) if *finished == handle
    ));
    assert_eq!(
        manager.diagnostic().unwrap().committed_output_journal[0],
        vec![3, 3, 3]
    );
}

#[test]
fn cancelling_one_row_restores_its_baseline_without_rewinding_its_sibling() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let mut manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(
            vec![one_hot(vocab, 1), one_hot(vocab, 2)],
            vocab,
            false,
        )),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let mut first_request = greedy_req(1);
    first_request.options.max_new_tokens = 3;
    let first = manager.submit(first_request.clone()).unwrap();
    let mut sibling_request = greedy_req(1);
    sibling_request.options.max_new_tokens = 3;
    let sibling = manager.submit(sibling_request).unwrap();

    manager.step().unwrap();
    manager.step().unwrap();
    assert!(manager.poll().is_empty());
    let before_abort = manager.diagnostic().unwrap();
    assert_eq!(before_abort.rows[1].generated_tokens, 1);
    assert_eq!(before_abort.rows[1].resident_tokens, 2);

    assert!(manager.cancel(first).unwrap());
    let abort_events = manager.poll();
    assert!(matches!(
        abort_events.as_slice(),
        [ContinuousBatchEvent::Aborted {
            handle,
            outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
                reason: crate::pipeline::TurnAbortReason::Cancellation,
                ..
            },
            ..
        }] if *handle == first
    ));
    let after_abort = manager.diagnostic().unwrap();
    assert!(after_abort.rows[0].handle.is_none());
    assert_eq!(after_abort.rows[0].resident_tokens, 0);
    assert_eq!(after_abort.rows[1].handle, Some(sibling));
    assert_eq!(after_abort.rows[1].generated_tokens, 1);
    assert_eq!(after_abort.rows[1].resident_tokens, 2);
    assert!(after_abort.committed_output_journal[0].is_empty());

    let retry = manager.submit(first_request).unwrap();
    let mut token_events: HashMap<usize, Vec<TokenId>> = HashMap::new();
    let mut finished = HashMap::new();
    let mut guard = 0;
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Token { handle, token } => {
                    token_events
                        .entry(handle.id)
                        .or_default()
                        .push(token.token_id);
                }
                ContinuousBatchEvent::Finished { handle, result } => {
                    finished.insert(handle.id, result);
                }
                ContinuousBatchEvent::Aborted { error, .. } => {
                    panic!("retry unexpectedly aborted: {error}")
                }
            }
        }
        guard += 1;
        assert!(guard < 100, "runaway retry");
    }
    manager.drain().unwrap();

    assert!(!finished.contains_key(&first.id));
    assert_eq!(token_events[&sibling.id], vec![2, 2, 2]);
    assert_eq!(token_events[&retry.id], vec![1, 1, 1]);
    assert_eq!(finished[&sibling.id].token_ids, vec![2, 2, 2]);
    assert_eq!(finished[&retry.id].token_ids, vec![1, 1, 1]);
}

#[test]
fn a_forward_failure_retracts_staged_output_and_retry_replays_from_admission() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let decode =
        ScriptedBatchDecode::new(vec![one_hot(vocab, 4)], vocab, false).fail_once_on_step(2);
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let mut request = greedy_req(1);
    request.options.max_new_tokens = 2;
    let aborted = manager.submit(request.clone()).unwrap();

    manager.step().unwrap();
    manager.step().unwrap();
    let events = manager.poll();
    assert!(matches!(
        events.as_slice(),
        [ContinuousBatchEvent::Aborted {
            handle,
            outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
                reason: crate::pipeline::TurnAbortReason::ExecutionFailure,
                ..
            },
            error,
        }] if *handle == aborted && error.contains("deliberate batched forward failure")
    ));
    let restored = manager.diagnostic().unwrap();
    assert!(restored.rows[0].handle.is_none());
    assert_eq!(restored.rows[0].resident_tokens, 0);
    assert!(restored.committed_output_journal[0].is_empty());

    let retry = manager.submit(request).unwrap();
    let tokens = drive_to_completion(&mut manager);
    manager.drain().unwrap();
    assert_eq!(tokens[&retry.id], vec![4, 4]);
    assert!(!tokens.contains_key(&aborted.id));
}

/// A slot that retires into an empty queue must still be usable.
///
/// This is the failure the row-liveness rule exists to prevent. The
/// interpreter reads the loop's predicate *before* the body runs and
/// preserves an inactive row's carried state afterwards, so a slot that
/// once published `false` can never come back within the pass. Drive a
/// short row to completion while the queue is empty, submit a second
/// request into the freed slot, and keep stepping: the backfilled request
/// must generate its own tokens, its tokens must reach the *declared* emit
/// (which `finish_pass` checks row by row when the pass ends), and the pass
/// must not end while it is still running.
///
/// The teeth are the `drain()` below and the pass count, not the token
/// counts: the caller's event stream is populated by the *executor*, so a
/// backfilled request's tokens still arrive there even when they never
/// reach the declared emit. Deleting either of those two assertions removes
/// the coverage while leaving a green test, so neither is decoration.
#[test]
fn a_slot_freed_into_an_empty_queue_is_reused_by_a_later_submission() {
    let vocab = 8;
    let tokenizer = test_tokenizer();
    let mut manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(
            vec![one_hot(vocab, 3), one_hot(vocab, 4)],
            vocab,
            false,
        )),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    let mut short = greedy_req(1);
    short.options.max_new_tokens = 2;
    let short = manager.submit(short).unwrap();
    let mut long = greedy_req(1);
    long.options.max_new_tokens = 6;
    let long = manager.submit(long).unwrap();

    let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
    let mut late = None;
    let mut guard = 0;
    while manager.has_pending_work() {
        manager.step().expect("a pass with live work must not fail");
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Token { handle, token } => {
                    tokens.entry(handle.id).or_default().push(token.token_id);
                }
                ContinuousBatchEvent::Finished { handle, .. } if handle == short => {
                    // The queue is empty at this moment, so the freed slot
                    // is exactly the one a per-slot `false` would retire.
                    assert!(manager.pending_len() == 0);
                    let mut request = greedy_req(1);
                    request.options.max_new_tokens = 3;
                    late = Some(manager.submit(request).unwrap());
                }
                ContinuousBatchEvent::Finished { .. } => {}
                ContinuousBatchEvent::Aborted { error, .. } => {
                    panic!("unexpected aborted row: {error}")
                }
            }
        }
        guard += 1;
        assert!(guard < 1000, "runaway decode loop");
    }

    // Ending the pass is what reconciles the declared emit with the
    // executor's commits, row by row. Without it the latch below is
    // invisible: the caller's event stream comes from the executor, so a
    // row whose tokens stopped reaching the *emit* still looks correct.
    manager
        .drain()
        .expect("the declared emit must hold every row's committed tokens");

    let late = late.expect("the short row must have finished");
    // One declared pass. A loop that ended while a row was still generating
    // would restart on the next `step` and produce the right tokens anyway,
    // so the token counts below cannot see it — the pass count can.
    assert_eq!(
        manager.passes, 1,
        "a batch driven to completion runs one declared pass"
    );
    assert_eq!(tokens.get(&short.id).map(Vec::len), Some(2));
    assert_eq!(tokens.get(&long.id).map(Vec::len), Some(6));
    assert_eq!(
        tokens.get(&late.id).map(Vec::len),
        Some(3),
        "the backfilled request must generate its own tokens"
    );
}
