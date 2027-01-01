use super::*;

#[test]
fn independent_row_failure_rolls_back_only_the_affected_slot() {
    check_chunked_failure(RowFault::Forward(2), true, 1);
    check_chunked_failure(RowFault::WrongCursor, true, 3);
    check_chunked_failure(RowFault::Forward(0), true, 3);
    check_chunked_failure(RowFault::Restore, true, 3);
}

#[test]
fn coupled_row_failure_preserves_batch_wide_abort() {
    check_chunked_failure(RowFault::Fused, false, 1);
    check_chunked_failure(RowFault::Forward(0), false, 3);
    check_chunked_failure(RowFault::Restore, false, 3);
}

#[test]
fn batch_admission_expires_waiters_without_touching_live_rows() -> anyhow::Result<()> {
    let tokenizer = test_tokenizer();
    let mut logits = vec![0.0; 8];
    logits[2] = 5.0;
    let backend = ScriptedChunkedDecode::new(vec![logits], 8, 0);
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None)?,
        None,
        Some(8),
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )?;
    let request = || {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
        request.options.greedy = true;
        request.options.max_new_tokens = 1;
        request
    };
    let due = Instant::now() + std::time::Duration::from_secs(3600);
    let urgent = AdmissionOptions {
        priority: Priority::High,
        start_before: Some(due),
    };
    let late = AdmissionOptions {
        start_before: Some(Instant::now()),
        ..urgent
    };
    assert!(
        manager
            .submit_with_admission(request(), late)
            .unwrap_err()
            .is::<AdmissionExpired>()
    );
    let first = manager.submit(request())?;
    let live = manager.submit_with_admission(request(), urgent)?;
    let expired = manager.submit_with_admission(request(), urgent)?;
    let cancelled = manager.submit_with_admission(request(), urgent)?;
    manager.admit_pending();
    assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Assigned { handle }] if *handle == live));
    assert!(manager.cancel_pending(cancelled));
    // All slots busy. The already assigned row may finish after its start deadline.
    manager.admit_with_clock(|| due);
    assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Rejected { handle, error }]
            if *handle == expired && error.is::<AdmissionExpired>()));
    assert_eq!(manager.active_len(), 1);
    assert_eq!(manager.pending_len(), 1);
    assert!(manager.poll().is_empty());
    let later = manager.submit_with_admission(
        request(),
        AdmissionOptions {
            priority: Priority::High,
            start_before: None,
        },
    )?;
    let mut finished = Vec::new();
    while manager.has_pending_work() {
        manager.step()?;
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Finished { handle, result } => {
                    assert_eq!(result.token_ids, [2]);
                    finished.push(handle);
                }
                ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
                ContinuousBatchEvent::Token { handle, .. } => {
                    assert!([live, first, later].contains(&handle))
                }
            }
        }
    }
    manager.drain()?;
    assert_eq!(finished, [live, first, later]);
    assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Assigned { handle: a }, ContinuousBatchAdmission::Assigned { handle: b }]
            if *a == first && *b == later));
    Ok(())
}

#[test]
fn prefill_trace_long_log_progresses_during_short_backfill() {
    let mut prompts = [16; 33];
    prompts[0] = 1536;
    let (baseline, _) = prefill_trace(3, &prompts, 0, false);
    let (finished, rows) = prefill_trace(3, &prompts, 0, true);
    assert!(baseline[0] > *baseline[1..].iter().max().unwrap());
    assert_eq!(rows[0], 1, "a short prompt should still finish first");
    assert!(rows[..6].contains(&0), "long log starved: {rows:?}");
    assert!(
        finished[0] < finished[12],
        "long log must progress before the queue drains"
    );
}

#[test]
fn prefill_trace_four_resumes_share_each_round() {
    let (finished, rows) = prefill_trace(4, &[1792; 4], 256, true);
    assert_eq!(rows, [0, 1, 2, 3].repeat(3));
    assert_eq!(
        finished.iter().max().unwrap() - finished.iter().min().unwrap(),
        3
    );
}

#[test]
fn chunked_prefill_interleaves_with_active_decode_and_backfills() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let mut logits_row0 = vec![0.0; vocab];
    logits_row0[2] = 5.0;
    let mut logits_row1 = vec![0.0; vocab];
    logits_row1[3] = 5.0;
    let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 256);
    let chunks = backend.prefill_chunks.clone();
    let decode_steps = backend.decode_steps.clone();
    let timeline = backend.timeline.clone();
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        Some(vocab),
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    // Row 0: short prompt (16 tokens) generating 4 tokens.
    // Row 1: long prompt (900 tokens; 256 restored from prefix cache, 644 left) generating 2 tokens.
    // Row 2: queued backfill request (20 tokens) generating 2 tokens.
    let mut short_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
    short_req.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 4,
        ..Default::default()
    };
    let mut long_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 900]));
    long_req.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 2,
        ..Default::default()
    };
    let mut backfill_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 20]));
    backfill_req.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 2,
        ..Default::default()
    };

    let h0 = manager.submit(short_req).unwrap();
    let h1 = manager.submit(long_req).unwrap();
    let h2 = manager.submit(backfill_req).unwrap();

    let mut finished: HashMap<usize, GenerateResult> = HashMap::new();
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Finished { handle, result } => {
                    finished.insert(handle.id, result);
                }
                ContinuousBatchEvent::Aborted { error, .. } => {
                    panic!("unexpected abort: {error}");
                }
                ContinuousBatchEvent::Token { .. } => {}
            }
        }
    }
    manager.drain().unwrap();

    let events = timeline.borrow();
    let first_row0_decode = events
        .iter()
        .position(|e| e == "decode:[0]")
        .expect("row 0 must advance through interleaved decode");
    let row1_prefill_done = events
        .iter()
        .position(|e| e.starts_with("prefill:row=1:") && e.ends_with(":done=true"))
        .expect("row 1 must complete chunked prefill");
    assert!(
        first_row0_decode < row1_prefill_done,
        "short request must decode before long request finishes chunked prefill: {events:?}"
    );
    assert_eq!(finished[&h0.id].token_ids, vec![2, 2, 2, 2]);
    assert_eq!(finished[&h1.id].token_ids, vec![3, 3]);
    assert_eq!(
        finished[&h1.id].prefix_cache_hit_len, 256,
        "restored tiered prefix length must be propagated to row result"
    );
    assert_eq!(finished[&h2.id].token_ids, vec![2, 2]);

    let recorded_chunks = chunks.borrow();
    let row1_chunks: Vec<usize> = recorded_chunks
        .iter()
        .filter(|&&(row, _, _)| row == 1)
        .map(|&(_, len, _)| len)
        .collect();
    assert_eq!(
        row1_chunks.iter().sum::<usize>(),
        900 - 256,
        "remaining prompt tokens after prefix restore must sum exactly"
    );
    assert!(
        row1_chunks.iter().all(|&len| len <= 512),
        "prefill chunks must respect DecodeRepayPacer bounds: {row1_chunks:?}"
    );
    assert!(
        !decode_steps.borrow().is_empty(),
        "active decode rows must advance through step_select"
    );
}

#[test]
fn chunked_prefill_cancellation_rolls_back_atomically() {
    let tokenizer = test_tokenizer();
    let vocab = 8;
    let mut logits_row0 = vec![0.0; vocab];
    logits_row0[2] = 5.0;
    let mut logits_row1 = vec![0.0; vocab];
    logits_row1[3] = 5.0;
    let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 0);
    let restored = backend.restored_rows.clone();
    let mut manager = ContinuousBatchManager::new(
        Box::new(backend),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        Some(vocab),
        2,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    let mut req0 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 1200]));
    req0.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 3,
        ..Default::default()
    };
    let mut req1 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
    req1.options = GenerateOptions {
        greedy: true,
        max_new_tokens: 3,
        ..Default::default()
    };
    let h0 = manager.submit(req0).unwrap();
    let h1 = manager.submit(req1).unwrap();

    // Advance one step so row 0 has partially prefilled (512 / 1200 tokens), then cancel row 0.
    manager.step().unwrap();
    assert!(manager.cancel(h0).unwrap());

    let mut aborted_h0 = false;
    let mut finished_h1 = None;
    for event in manager.poll() {
        match event {
            ContinuousBatchEvent::Aborted { handle, .. } if handle == h0 => {
                aborted_h0 = true;
            }
            ContinuousBatchEvent::Finished { handle, result } if handle == h1 => {
                finished_h1 = Some(result);
            }
            _ => {}
        }
    }
    while manager.has_pending_work() {
        manager.step().unwrap();
        for event in manager.poll() {
            if let ContinuousBatchEvent::Finished { handle, result } = event
                && handle == h1
            {
                finished_h1 = Some(result);
            }
        }
    }
    manager.drain().unwrap();

    assert!(aborted_h0, "cancelled mid-prefill row must emit Aborted");
    assert!(
        restored.borrow().contains(&0),
        "cancelled mid-prefill row must restore its snapshot baseline"
    );
    assert_eq!(
        finished_h1
            .expect("sibling row must finish cleanly")
            .token_ids,
        vec![3, 3, 3]
    );
}
