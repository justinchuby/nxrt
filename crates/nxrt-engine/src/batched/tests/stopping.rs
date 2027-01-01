use super::*;

#[test]
fn prediction_time_limit_finishes_a_continuous_row_and_releases_it_for_reuse() -> anyhow::Result<()>
{
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm/tokenizer.json");
    let mut definition: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let vocab = definition["model"]["vocab"].as_object_mut().unwrap();
    vocab.retain(|_, id| *id != 5);
    vocab.insert("\n".into(), serde_json::json!(5));
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&definition)?)?;
    let tokenizer = Tokenizer::from_file(path)?;
    let mut manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(vec![one_hot(8, 5)], 8, false)),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None)?,
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )?;
    let mut request = greedy_req(1);
    request.options.max_prediction_time = Some(std::time::Duration::from_millis(1));
    manager.submit(request)?;
    let mut tokens = Vec::new();
    let mut result = None;
    let mut waited = false;
    for _ in 0..20 {
        if !manager.has_pending_work() {
            break;
        }
        manager.step()?;
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Token { token, .. } => tokens.push(token.token_id),
                ContinuousBatchEvent::Finished {
                    result: finished, ..
                } => result = Some(finished),
                _ => {}
            }
        }
        // Public events are commit-only. Wait after the first provisional
        // row token, before the row's terminal transaction publishes them.
        if !waited
            && manager
                .rows
                .iter()
                .flatten()
                .any(|row| !row.state.generated_tokens.is_empty())
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited = true;
        }
    }
    assert!(!manager.has_pending_work());
    assert_eq!(tokens, vec![5, 5]);
    assert_eq!(
        result.unwrap().finish_reason,
        FinishReason::PredictionTimeLimit
    );
    manager.submit(greedy_req(1))?;
    assert_eq!(
        drive_to_completion(&mut manager)
            .values()
            .cloned()
            .collect::<Vec<_>>(),
        vec![vec![5; 6]]
    );
    Ok(())
}

/// A continuous-batch row stops on a declared end token that is not the
/// first.
///
/// Scripted logits isolate stop policy from the fixture weights.
/// The unreachable id is declared *first*: a manager that kept only `ids[0]`
/// would never stop and would run to the budget.
#[test]
fn a_continuous_row_stops_on_a_non_first_declared_end_token() {
    let vocab = 8;
    let tokenizer = test_tokenizer();
    let stop = 3u32;
    let unreachable = 7u32;

    let mut manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(
            vec![one_hot(vocab, 3)],
            vocab,
            false,
        )),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(vec![unreachable, stop], None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();

    let mut request = greedy_req(16);
    request.options.stop_on_eos = true;
    manager.submit(request).unwrap();
    let tokens = drive_to_completion(&mut manager);

    assert_eq!(
        tokens.values().cloned().collect::<Vec<_>>(),
        vec![vec![stop]],
        "the row must end at the declared end token rather than at the budget"
    );
}

/// Device-routed rows must produce the SAME token stream as the pure-host
/// path for the same RNG draw — both greedy (argmax) and seeded categorical
/// rows, alongside a host-required repetition-penalty row that is never
/// device-routed in either configuration.
#[test]
fn device_routing_matches_host_token_stream() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    // Row 0: greedy. Row 1: seeded categorical (device-portable, empty
    // chain). Row 2: repetition penalty (host-required in both configs).
    let build_requests = || {
        let mut greedy = greedy_req(1);
        greedy.options.seed = Some(7);
        let categorical = GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![1]),
            options: GenerateOptions {
                greedy: false,
                temperature: 1.0,
                seed: Some(7),
                stop_on_eos: false,
                max_new_tokens: 6,
                ..Default::default()
            },
        };
        let mut penalty = greedy_req(1);
        penalty.options.repetition_penalty = 1.3;
        penalty.options.seed = Some(7);
        vec![greedy, categorical, penalty]
    };
    let logits = || {
        vec![
            one_hot(vocab, 3),
            vec![1.0, 2.0, 0.5, 3.0, 2.5, 0.1, 1.5, 0.2],
            one_hot(vocab, 5),
        ]
    };

    let mut device_manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(logits(), vocab, true)),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        3,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let mut host_manager = ContinuousBatchManager::new(
        Box::new(ScriptedBatchDecode::new(logits(), vocab, false)),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        3,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    for req in build_requests() {
        device_manager.submit(req).unwrap();
    }
    for req in build_requests() {
        host_manager.submit(req).unwrap();
    }

    let device_tokens = drive_to_completion(&mut device_manager);
    let host_tokens = drive_to_completion(&mut host_manager);

    assert_eq!(
        device_tokens, host_tokens,
        "per-row device routing must not change the token stream vs the host path"
    );
    // The device run must have actually routed the two portable rows on the
    // device (otherwise this would trivially pass by taking the host path).
    let stats = device_manager.logits_d2h_stats().unwrap();
    assert!(
        stats.rows_device_sampled > 0,
        "expected device sampling to occur; got {stats:?}"
    );
    assert!(host_manager.logits_d2h_stats().is_none() || !host_manager.used_device_routing);
}

/// The whole point of the counter: a batch of three concurrent requests must
/// report forwards that carried three rows, not three forwards of one row.
#[test]
fn concurrent_rows_are_reported_as_co_decoded_in_one_forward() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    let decode = ScriptedBatchDecode::new(
        vec![one_hot(vocab, 1), one_hot(vocab, 2), one_hot(vocab, 3)],
        vocab,
        false,
    );
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        3,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    for _ in 0..3 {
        manager.submit(capped_greedy_req(1, 4)).unwrap();
    }

    let tokens = drive_recording_rows(&mut manager, |_| {});
    let occupancy = manager.occupancy();

    assert_eq!(occupancy.max_batch, 3);
    assert_eq!(
        occupancy.max_rows_in_step, 3,
        "three concurrent requests must share a forward"
    );
    assert!(
        occupancy.mean_rows_per_step().unwrap() > 1.0,
        "mean rows per forward proves the batch was not serialized: {occupancy:?}"
    );
    assert_eq!(occupancy.peak_utilization(), 1.0);
    // Each row's scripted logits are one-hot on a different token, so
    // identical streams would mean the demux crossed rows.
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens[&0], vec![1; 4]);
    assert_eq!(tokens[&1], vec![2; 4]);
    assert_eq!(tokens[&2], vec![3; 4]);
}

/// One request on an eight-row manager must report occupancy 1, so the
/// counter cannot be mistaken for "the configured maximum".
#[test]
fn a_lone_request_reports_occupancy_of_one() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    let decode = ScriptedBatchDecode::new(vec![one_hot(vocab, 1); 8], vocab, false);
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        8,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    manager.submit(capped_greedy_req(1, 3)).unwrap();

    drive_recording_rows(&mut manager, |_| {});
    let occupancy = manager.occupancy();

    assert_eq!(occupancy.max_rows_in_step, 1);
    assert_eq!(occupancy.mean_rows_per_step(), Some(1.0));
    assert_eq!(occupancy.peak_utilization(), 0.125);
}

/// Ragged rows: when a short row retires early the remaining forwards carry
/// fewer rows, so the mean lands strictly between the peak and 1.
#[test]
fn ragged_rows_shrink_the_batch_as_they_retire() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    let decode = ScriptedBatchDecode::new(
        vec![one_hot(vocab, 1), one_hot(vocab, 2), one_hot(vocab, 3)],
        vocab,
        false,
    );
    let mut manager = ContinuousBatchManager::new(
        Box::new(decode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        3,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    manager.submit(capped_greedy_req(1, 1)).unwrap();
    manager.submit(capped_greedy_req(1, 2)).unwrap();
    manager.submit(capped_greedy_req(1, 9)).unwrap();

    let tokens = drive_recording_rows(&mut manager, |_| {});
    let occupancy = manager.occupancy();

    assert_eq!(tokens[&0].len(), 1, "row 0 stops after its own budget");
    assert_eq!(tokens[&1].len(), 2);
    assert_eq!(tokens[&2].len(), 9);
    assert_eq!(tokens[&2], vec![3; 9], "the long row keeps its own token");
    assert_eq!(occupancy.max_rows_in_step, 3);
    let mean = occupancy.mean_rows_per_step().unwrap();
    assert!(
        mean > 1.0 && mean < 3.0,
        "a ragged batch decodes fewer rows once short rows retire: {occupancy:?}"
    );
}

/// A request queued behind a full batch must be admitted into the slot a
/// retired row frees, and must then receive *that physical row's* tokens.
#[test]
fn a_queued_request_reuses_the_slot_a_retired_row_freed() {
    let tokenizer = test_tokenizer();
    let vocab = 8usize;
    // Physical row 0 emits token 1, row 1 emits token 2.
    let decode = ScriptedBatchDecode::new(vec![one_hot(vocab, 1), one_hot(vocab, 2)], vocab, false);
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
    let short = manager.submit(capped_greedy_req(1, 1)).unwrap();
    let long = manager.submit(capped_greedy_req(1, 6)).unwrap();
    // Third request cannot be assigned: both physical rows are taken.
    let late = manager.submit(capped_greedy_req(1, 2)).unwrap();
    manager.admit_pending();
    assert_eq!(manager.active_len(), 2);
    assert_eq!(manager.pending_len(), 1, "the third request must wait");

    let mut admitted_late_while_long_ran = false;
    let tokens = drive_recording_rows(&mut manager, |manager| {
        if manager.pending_len() == 0 && manager.active_len() == 2 {
            admitted_late_while_long_ran = true;
        }
    });
    let occupancy = manager.occupancy();

    assert!(
        admitted_late_while_long_ran,
        "the queued request must enter the freed slot while the long row still decodes"
    );
    assert_eq!(tokens[&short.id], vec![1]);
    assert_eq!(tokens[&long.id], vec![2; 6]);
    assert_eq!(
        tokens[&late.id],
        vec![1; 2],
        "the late request must take over physical row 0 and read its logits"
    );
    assert_eq!(occupancy.max_rows_in_step, 2);
    assert!(occupancy.mean_rows_per_step().unwrap() > 1.0);
}

/// Before any forward there is nothing honest to report.
#[test]
fn occupancy_is_empty_before_the_first_forward() {
    let tokenizer = test_tokenizer();
    let manager = ContinuousBatchManager::new(
        Box::new(AcceptAssignDecode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let occupancy = manager.occupancy();
    assert_eq!(occupancy.steps, 0);
    assert_eq!(occupancy.mean_rows_per_step(), None);
    assert_eq!(occupancy.peak_utilization(), 0.0);
    assert_eq!(occupancy.max_batch, 1);
}
