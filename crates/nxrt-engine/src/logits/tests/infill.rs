use super::*;

#[test]
fn infill_identity_tracks_masked_eos_through_dynamic_temperature() {
    let contract = infill_fixture(&[b"a", b"b", b"", b"d"], vec![2], 2);
    let make = |top_k| {
        let mut chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
            1024 * 1024 * 1024,
        ));
        chain.begin_optional_stages();
        if top_k {
            chain.add(Box::new(TopKProcessor { top_k: 2 }));
        } else {
            chain.add(Box::new(TopNSigmaProcessor { n: 0.01 }));
        }
        chain.add(Box::new(InfillProcessor {
            contract: contract.clone(),
        }));
        chain.add(Box::new(TemperatureProcessor {
            temperature: 1.0,
            dynamic: Some(crate::DynamicTemperatureConfig {
                range: 0.5,
                exponent: 1.0,
            }),
        }));
        chain
    };
    let original = vec![3.0, 3.0, 0.0, -100.0];
    let mut truncated = original.clone();
    make(true)
        .process(&mut truncated, &ProcessorContext::default())
        .unwrap();
    assert_eq!(truncated[..2], [2.0, 2.0]);
    let mut masked = original;
    make(false)
        .process(&mut masked, &ProcessorContext::default())
        .unwrap();
    let expected = 3.0 / (0.5 + 2.0_f32.ln() / 3.0_f32.ln());
    assert!((masked[0] - expected).abs() < 1e-5, "{masked:?}");
}

#[test]
fn infill_merges_large_duplicate_byte_pieces_with_stable_id_ties() {
    let mut pieces = vec![b"a".to_vec(); 4096];
    pieces.push(Vec::new());
    let contract = std::sync::Arc::new(
        InfillContract::from_pieces(0..pieces.len() as u32, pieces, vec![4096], 4096).unwrap(),
    );
    let mut logits = vec![0.0; 4097];
    logits[4096] = -100.0;
    let mut candidates = SamplingCandidates::new(&logits, &test_scope()).unwrap();
    InfillProcessor { contract }
        .process_with_candidates_for_test(
            &mut logits,
            &ProcessorContext::default(),
            &mut candidates,
        )
        .unwrap();
    assert_eq!(candidates.indices(), [0, 4096]);
    assert_eq!(logits[0], 0.0);
    assert_eq!(logits[4096], -100.0);
}

#[test]
fn adaptive_p_feedback_uses_original_selected_probability_and_restores_branches() {
    let processor = AdaptivePProcessor::new(crate::AdaptivePConfig {
        target: 0.6,
        decay: 0.0,
    })
    .unwrap();
    let original = vec![0.8_f32.ln(), 0.2_f32.ln(), f32::NEG_INFINITY];
    let mut context = ProcessorContext::default();
    let mut first = original.clone();
    processor.process_for_test(&mut first, &context).unwrap();
    assert!((first[0] - 2.3333333).abs() < 1e-5);
    assert!((first[1] - -2.6190476).abs() < 1e-5);
    assert!(first[0] > first[1]);
    assert_eq!(first[2], f32::NEG_INFINITY);
    processor.on_selected(0, &context, &test_scope()).unwrap();
    context.generated_tokens = &[0];
    let mut second = original.clone();
    processor.process_for_test(&mut second, &context).unwrap();
    assert!(
        second[1] > second[0],
        "accepted original probability 0.8 adapts target to 0.4"
    );
    assert!((processor.state.lock().unwrap().stats.weighted_sum - 0.8).abs() < 1e-6);
    processor.on_selected(1, &context, &test_scope()).unwrap();
    // Discard the staged second token and retry the identical accepted prefix.
    let mut retried = original.clone();
    processor.process_for_test(&mut retried, &context).unwrap();
    assert_eq!(retried, second);
    processor.on_selected(0, &context, &test_scope()).unwrap();
    context.generated_tokens = &[0, 0];
    let mut next = original.clone();
    processor.process_for_test(&mut next, &context).unwrap();
    assert_eq!(
        next, second,
        "discarded probability 0.2 must not leak into EMA"
    );
    // Rewind all choices: the request's initial target is restored.
    context.generated_tokens = &[];
    let mut reset = original;
    processor.process_for_test(&mut reset, &context).unwrap();
    assert_eq!(reset, first);
}

#[test]
fn adaptive_p_decay_keeps_the_initialized_weighted_prior() {
    let processor = AdaptivePProcessor::new(crate::AdaptivePConfig {
        target: 0.5,
        decay: 0.9,
    })
    .unwrap();
    let context = ProcessorContext::default();
    let mut logits = [0.8_f32.ln(), 0.2_f32.ln()];
    processor.process_for_test(&mut logits, &context).unwrap();
    assert!((logits[0] - logits[1]).abs() < 1e-5);
    processor.on_selected(0, &context, &test_scope()).unwrap();
    let state = processor.state.lock().unwrap();
    assert!((state.stats.weighted_sum - 5.3).abs() < 1e-5);
    assert!((state.stats.total_weight - 10.0).abs() < 1e-5);
    drop(state);
    let mut context = context;
    context.generated_tokens = &[0];
    let mut logits = [0.8_f32.ln(), 0.2_f32.ln()];
    processor.process_for_test(&mut logits, &context).unwrap();
    assert!((logits[0] - -0.7619048).abs() < 1e-4);
    assert!((logits[1] - 0.7368421).abs() < 1e-4);
}

#[test]
fn adaptive_p_rejects_missing_feedback_and_unusable_distributions() {
    let processor = AdaptivePProcessor::new(crate::AdaptivePConfig {
        target: 0.5,
        decay: 0.9,
    })
    .unwrap();
    let mut logits = vec![0.0, 1.0];
    let error = processor
        .process_for_test(&mut logits, &context(&[], &[0]))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("without selection feedback") && error.contains("restart"),
        "{error}"
    );
    let empty = ProcessorContext::default();
    processor.process_for_test(&mut [0.0, 1.0], &empty).unwrap();
    processor.on_selected(0, &empty, &test_scope()).unwrap();
    let accepted = context(&[], &[0]);
    processor
        .process_for_test(&mut [0.0, 1.0], &accepted)
        .unwrap();
    let changed = context(&[], &[1]);
    let error = processor
        .on_selected(1, &changed, &test_scope())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("history changed") && error.contains("restart"),
        "{error}"
    );
    let error = processor
        .process_for_test(&mut [f32::NEG_INFINITY], &ProcessorContext::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("normalize") && error.contains("finite unmasked"),
        "{error}"
    );
}

#[test]
fn poisoned_sampler_errors_reach_selection_before_sampling() {
    struct NeverSample;
    impl crate::Sampler for NeverSample {
        fn sample(
            &mut self,
            _: &[f32],
            _: &ProcessorContext,
            _scope: &crate::ProcessorAllocationScope,
        ) -> TokenId {
            panic!("error must stop terminal selection")
        }
        fn name(&self) -> &str {
            "must_not_run"
        }
    }
    let processor = MirostatProcessor::new(5.0, 0.1, MirostatVersion::V2);
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = processor.state.lock().unwrap();
        panic!("inject poisoned request state");
    }));
    assert!(poisoned.is_err());
    let mut chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    chain.add(Box::new(processor));
    let error = crate::processors::select_next_token_with_sampler(
        &mut [0.0, 1.0],
        &ProcessorContext::default(),
        &chain,
        &mut NeverSample,
    )
    .unwrap_err();
    let error = format!("{error:#}");
    assert!(
        error.contains("mirostat_v2") && error.contains("poisoned") && error.contains("restart"),
        "{error}"
    );
}

#[test]
fn repetition_penalty_applies_once_per_seen_token() {
    let processor = PenaltiesProcessor {
        repetition_penalty: 2.0,
        window: None,
        ..Default::default()
    };
    let mut logits = vec![4.0, -4.0, 8.0];
    processor
        .process_for_test(&mut logits, &context(&[0, 0], &[1, 1]))
        .unwrap();
    assert_eq!(logits, vec![2.0, -8.0, 8.0]);
}

#[test]
fn repetition_penalty_window_limits_to_recent_tokens() {
    // Combined stream is prompt [0,1] ++ generated [2,3]; a window of 2 keeps
    // only the last two tokens (2 and 3), leaving 0 and 1 untouched.
    let processor = PenaltiesProcessor {
        repetition_penalty: 2.0,
        window: Some(2),
        ..Default::default()
    };
    let mut logits = vec![4.0, 4.0, 4.0, -4.0];
    processor
        .process_for_test(&mut logits, &context(&[0, 1], &[2, 3]))
        .unwrap();
    assert_eq!(logits, vec![4.0, 4.0, 2.0, -8.0]);
}

#[test]
fn repetition_penalty_window_zero_penalizes_nothing() {
    let processor = PenaltiesProcessor {
        repetition_penalty: 2.0,
        window: Some(0),
        ..Default::default()
    };
    let mut logits = vec![4.0, 4.0];
    processor
        .process_for_test(&mut logits, &context(&[0], &[1]))
        .unwrap();
    assert_eq!(logits, vec![4.0, 4.0]);
}

#[test]
fn repetition_penalty_disabled_is_identity() {
    let processor = PenaltiesProcessor {
        repetition_penalty: 1.0,
        window: None,
        ..Default::default()
    };
    let mut logits = vec![4.0, -4.0, 8.0];
    let original = logits.clone();
    processor
        .process_for_test(&mut logits, &context(&[0, 1], &[2]))
        .unwrap();
    assert_eq!(logits, original);
}

#[test]
fn frequency_penalty_counts_prompt_and_generated_tokens() {
    let processor = PenaltiesProcessor {
        frequency_penalty: 0.5,
        ..Default::default()
    };
    let mut logits = vec![4.0, 4.0, 4.0];
    processor
        .process_for_test(&mut logits, &context(&[0, 0], &[0, 1, 1]))
        .unwrap();
    assert_eq!(logits, vec![2.5, 3.0, 4.0]);
}

#[test]
fn presence_penalty_applies_once_per_prompt_or_generated_token() {
    let processor = PenaltiesProcessor {
        presence_penalty: 0.75,
        ..Default::default()
    };
    let mut logits = vec![4.0, 4.0, 4.0];
    processor
        .process_for_test(&mut logits, &context(&[0], &[1, 1, 2]))
        .unwrap();
    assert_eq!(logits, vec![3.25, 3.25, 3.25]);
}

#[test]
fn penalties_share_one_window_across_prompt_generated_and_all_coefficients() {
    let context = context(&[0, 1, 0], &[2, 0]);
    let mut processor = PenaltiesProcessor {
        repetition_penalty: 2.0,
        frequency_penalty: 0.5,
        presence_penalty: 1.0,
        window: Some(3),
    };
    let original = vec![8.0, -4.0, 4.0, 8.0];
    let mut logits = original.clone();
    processor.process_for_test(&mut logits, &context).unwrap();
    assert_eq!(logits, vec![2.0, -4.0, 0.5, 8.0]);
    processor.window = None;
    let mut logits = original.clone();
    processor.process_for_test(&mut logits, &context).unwrap();
    assert_eq!(logits, vec![1.5, -9.5, 0.5, 8.0]);
    processor.window = Some(0);
    let mut logits = original.clone();
    processor.process_for_test(&mut logits, &context).unwrap();
    assert_eq!(logits, original);
    processor.window = Some(3);
    processor.repetition_penalty = 0.5;
    processor.frequency_penalty = -0.5;
    processor.presence_penalty = -1.0;
    let mut logits = original;
    processor.process_for_test(&mut logits, &context).unwrap();
    assert_eq!(logits, vec![18.0, -4.0, 9.5, 8.0]);
}

#[test]
fn penalties_subtract_frequency_and_presence_as_one_expression() {
    let processor = PenaltiesProcessor {
        frequency_penalty: 1e20,
        presence_penalty: 1.0,
        ..Default::default()
    };
    let mut logits = vec![1e20];
    processor
        .process_for_test(&mut logits, &context(&[0], &[]))
        .unwrap();
    assert_eq!(logits, [0.0]);
    assert_ne!((1e20_f32 - 1e20_f32) - 1.0, logits[0]);
}

#[test]
fn top_k_masks_tokens_below_threshold() {
    let processor = TopKProcessor { top_k: 2 };
    let mut logits = vec![0.0, 5.0, 1.0, 4.0];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits, vec![f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY, 4.0]);
}

#[test]
fn top_k_keeps_exactly_k_ties_in_both_selection_algorithms() {
    for len in [8, 1024] {
        for k in [1, 3, 256, 257, 512] {
            if k >= len {
                continue;
            }
            let mut logits = vec![2.0; len];
            logits[0] = f32::NAN;
            logits[len - 1] = 3.0;
            let mut expected = logits.clone();
            full_sort_top_k(&mut expected, k);
            TopKProcessor { top_k: k }
                .process_for_test(&mut logits, &ProcessorContext::default())
                .unwrap();
            assert_eq!(logits, expected, "len={len} k={k}");
            assert_eq!(logits.iter().filter(|value| value.is_finite()).count(), k);
            assert!(logits[len - 1].is_finite());
            for p in [0.5, 1.0] {
                let mut sequential = expected.clone();
                TopPProcessor { top_p: p }
                    .process_for_test(&mut sequential, &ProcessorContext::default())
                    .unwrap();
                let mut fused = vec![2.0; len];
                fused[0] = f32::NAN;
                fused[len - 1] = 3.0;
                TopKTopPProcessor { top_k: k, top_p: p }
                    .process_for_test(&mut fused, &ProcessorContext::default())
                    .unwrap();
                assert_eq!(fused, sequential, "len={len} k={k} p={p}");
            }
        }
    }
    for row in [
        vec![-0.0, 0.0, -0.0],
        vec![f32::INFINITY, f32::INFINITY, 1.0],
    ] {
        let mut actual = row.clone();
        TopKProcessor { top_k: 1 }
            .process_for_test(&mut actual, &ProcessorContext::default())
            .unwrap();
        assert_eq!(actual[0].to_bits(), row[0].to_bits());
        assert_eq!(actual[1..], [f32::NEG_INFINITY, f32::NEG_INFINITY]);
    }
}

#[test]
fn top_k_selection_threshold_matches_full_sort_on_large_vocab() {
    let logits = deterministic_logits(10_000);
    for top_k in [1, 2, 20, 128, 1_024, 9_999] {
        let expected = full_sort_top_k_threshold(&logits, top_k);
        let processor = TopKProcessor { top_k };
        let mut workspace = processor
            .prepare(logits.len(), &ProcessorContext::default(), &test_scope())
            .unwrap();
        let actual = top_k_boundary(&logits, top_k, &mut workspace)
            .unwrap()
            .map(|boundary| boundary.threshold);
        assert_eq!(actual, expected, "top_k={top_k}");

        let mut expected_logits = logits.clone();
        let mut actual_logits = logits.clone();
        full_sort_top_k(&mut expected_logits, top_k);
        TopKProcessor { top_k }
            .process_for_test(&mut actual_logits, &ProcessorContext::default())
            .unwrap();
        assert_eq!(actual_logits, expected_logits, "top_k={top_k}");
    }
}

#[test]
fn top_p_keeps_minimal_nucleus_and_at_least_one_token() {
    let processor = TopPProcessor { top_p: 0.6 };
    let mut logits = vec![3.0, 2.0, 1.0];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[0].is_finite());
    assert_eq!(logits[1], f32::NEG_INFINITY);
    assert_eq!(logits[2], f32::NEG_INFINITY);
}

#[test]
fn top_p_fast_path_keeps_same_nucleus_as_full_sort() {
    let logits = deterministic_logits(10_000);
    for top_p in [0.0, 0.25, 0.6, 0.95, 0.999] {
        let mut expected = logits.clone();
        let mut actual = logits.clone();
        full_sort_top_p(&mut expected, top_p);
        TopPProcessor { top_p }
            .process_for_test(&mut actual, &ProcessorContext::default())
            .unwrap();
        assert_eq!(actual, expected, "top_p={top_p}");
    }
}

/// The fused processor must be indistinguishable from the two it replaces.
///
/// This is the whole safety argument for the fusion: it is a performance
/// change only if the surviving token set is identical for every input,
/// including the awkward ones (ties at the top-k threshold, NaN, `-inf`,
/// k larger than the vocabulary, cutoffs at the extremes).
#[test]
fn the_fused_top_k_top_p_matches_running_the_two_processors_in_sequence() {
    let mut state = 0x5EED_1234_ABCD_0001_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };

    for case in 0..200 {
        let len = match case % 4 {
            0 => 16 + (next() * 40.0) as usize,
            1 => 128,
            _ => 400 + (next() * 2000.0) as usize,
        };
        let mut logits: Vec<f32> = (0..len).map(|_| (next() as f32) * 30.0 - 15.0).collect();

        // Deliberately introduce ties, NaN and -inf: the fused path handles
        // exclusion itself instead of inheriting it from TopKProcessor, so
        // these are exactly where the two could drift apart.
        if case % 3 == 0 && len > 8 {
            let tied = logits[1];
            logits[2] = tied;
            logits[3] = tied;
        }
        if case % 5 == 0 && len > 6 {
            logits[4] = f32::NAN;
            logits[5] = f32::NEG_INFINITY;
        }

        for &top_k in &[1usize, 8, 40, 512] {
            for &top_p in &[0.1f32, 0.9, 0.999] {
                let mut sequential = logits.clone();
                TopKProcessor { top_k }
                    .process_for_test(&mut sequential, &ProcessorContext::default())
                    .unwrap();
                TopPProcessor { top_p }
                    .process_for_test(&mut sequential, &ProcessorContext::default())
                    .unwrap();

                let mut fused = logits.clone();
                TopKTopPProcessor { top_k, top_p }
                    .process_for_test(&mut fused, &ProcessorContext::default())
                    .unwrap();

                // Compare surviving sets rather than raw bits: both paths
                // leave excluded entries as -inf and survivors untouched,
                // so the surviving index set is the observable behaviour.
                let sequential_kept: Vec<usize> = sequential
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| value.is_finite())
                    .map(|(index, _)| index)
                    .collect();
                let fused_kept: Vec<usize> = fused
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| value.is_finite())
                    .map(|(index, _)| index)
                    .collect();

                assert_eq!(
                    fused_kept, sequential_kept,
                    "fused diverged: case={case} len={len} top_k={top_k} top_p={top_p}"
                );
            }
        }
    }
}
