use super::*;

/// Nonzero normalization consumes only the admitted value/index slices;
/// no temporary candidate or zero-index allocation is required.
#[test]
fn the_softmax_helper_reserves_once_and_does_not_allocate_an_empty_zero_list() {
    let logits: Vec<f32> = (0..4096).map(|i| (i % 97) as f32 * 0.1 - 4.0).collect();
    let scope = test_scope();
    let mut weights = scope
        .allocate::<f32>(logits.len(), ProcessorAllocationRole::Scratch)
        .unwrap();
    let mut indices = scope
        .allocate::<usize>(logits.len(), ProcessorAllocationRole::Scratch)
        .unwrap();
    let pointers = (weights.as_ptr(), indices.as_ptr());
    let length =
        nonzero_softmax_probabilities(&logits, weights.as_mut_slice(), indices.as_mut_slice())
            .expect("finite distribution");
    assert_eq!(length, logits.len());
    assert_eq!((weights.as_ptr(), indices.as_ptr()), pointers);
    assert_eq!(weights.len(), logits.len());
    assert_eq!(indices.len(), logits.len());
    let total: f32 = weights.iter().sum();
    assert!((total - 1.0).abs() < 1e-4, "{total}");
}

#[test]
fn the_softmax_helper_reports_nan_and_neg_infinity_correctly() {
    let logits = [1.0, f32::NAN, 2.0, f32::NEG_INFINITY, 0.5];
    let scope = test_scope();
    let mut weights = scope
        .allocate::<f32>(logits.len(), ProcessorAllocationRole::Scratch)
        .unwrap();
    let mut indices = scope
        .allocate::<usize>(logits.len(), ProcessorAllocationRole::Scratch)
        .unwrap();
    let length =
        nonzero_softmax_probabilities(&logits, weights.as_mut_slice(), indices.as_mut_slice())
            .expect("finite candidates");
    assert_eq!(&indices.as_slice()[..length], &[0, 2, 4]);
    assert_eq!(weights[1], 0.0);
    assert_eq!(weights[3], 0.0);
    let total: f32 = weights.iter().sum();
    assert!((total - 1.0).abs() < 1e-5, "{total}");
}

/// across many distributions, not just the one this file happens to build.
///
/// Both paths sum the same probabilities in different orders, and
/// floating-point addition is not associative, so the boundary is where
/// they can disagree. A single fixed distribution does not exercise that:
/// an earlier version of this test passed on `deterministic_logits` while
/// the two paths differed by one token on roughly 0.2% of random inputs,
/// which changed the sampled token for a narrow band of RNG values.
///
/// The oracle is written out locally in `f64` rather than calling
/// `sorted_top_p_keep_count`, deliberately. Sharing that helper would make
/// the reference degrade in lockstep with the implementation: narrowing
/// both accumulators back to `f32` would then still pass, which is exactly
/// the regression this test exists to catch. Verified by mutation.
///
/// Sweeps the cutoffs where the disagreement concentrated (0.95-0.999) and
/// straddles the 64-element threshold between the sorted and partitioned
/// paths.
#[test]
fn top_p_nucleus_matches_a_strict_descending_sum_across_random_distributions() {
    /// Independent oracle: sort descending, accumulate in f64, stop at the
    /// first index whose running total reaches the cutoff.
    fn descending_nucleus(probabilities: &[(usize, f32)], cutoff: f64) -> usize {
        let mut sorted = probabilities.to_vec();
        sorted.sort_unstable_by(reference_compare_probabilities);
        let mut cumulative = 0.0_f64;
        for (offset, &(_, probability)) in sorted.iter().enumerate() {
            cumulative += f64::from(probability);
            if cumulative >= cutoff {
                return offset + 1;
            }
        }
        sorted.len()
    }

    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };

    // 400 cases weighted towards the sizes where the recursion runs.
    // Mutation-verified: narrowing the accumulators back to f32 makes this
    // fail by case 44, so this is comfortably enough to catch a regression
    // while staying fast. An earlier draft used a quarter as many cases
    // spread over more size buckets and passed even when mutated, which
    // would have shipped a test that could not fail.
    for case in 0..400 {
        let len = match case % 5 {
            0 => 8 + (next() * 50.0) as usize,
            1 => 64,
            _ => 500 + (next() * 3500.0) as usize,
        };
        let raw: Vec<f32> = (0..len).map(|_| (next() as f32) * 40.0 - 20.0).collect();
        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw.iter().map(|&l| (l - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let probabilities: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(index, &e)| (index, e / total))
            .collect();

        for cutoff in [0.1_f32, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999] {
            let expected = descending_nucleus(&probabilities, f64::from(cutoff));

            let candidate = probabilities.clone();
            let values: Vec<_> = candidate.iter().map(|entry| entry.1).collect();
            let mut indices: Vec<_> = (0..values.len()).collect();
            let actual = top_p_keep_count(&mut indices, &values, None, cutoff);

            assert_eq!(
                actual, expected,
                "nucleus boundary diverged: len={len} cutoff={cutoff} \
                     (case {case}); the partitioned sum must agree exactly with \
                     a strict descending sum"
            );
        }
    }
}

/// The kept nucleus must actually reach the cutoff, and be minimal.
///
/// Equivalence to the reference is not enough on its own: if both paths
/// were wrong in the same direction this would still pass. This pins the
/// property the nucleus is defined by.
#[test]
fn the_kept_nucleus_is_the_smallest_prefix_reaching_the_cutoff() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };

    for _ in 0..200 {
        let len = 65 + (next() * 1000.0) as usize;
        let raw: Vec<f32> = (0..len).map(|_| (next() as f32) * 30.0 - 15.0).collect();
        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = raw.iter().map(|&l| (l - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let probabilities: Vec<(usize, f32)> = exps
            .iter()
            .enumerate()
            .map(|(index, &e)| (index, e / total))
            .collect();

        for cutoff in [0.5_f32, 0.9, 0.99] {
            let candidate = probabilities.clone();
            let values: Vec<_> = candidate.iter().map(|entry| entry.1).collect();
            let mut indices: Vec<_> = (0..values.len()).collect();
            let keep = top_p_keep_count(&mut indices, &values, None, cutoff);

            let mut descending = probabilities.clone();
            descending.sort_unstable_by(reference_compare_probabilities);
            let mass_at: Vec<f64> = descending
                .iter()
                .scan(0.0_f64, |acc, &(_, p)| {
                    *acc += f64::from(p);
                    Some(*acc)
                })
                .collect();

            assert!(
                mass_at[keep - 1] >= f64::from(cutoff),
                "kept {keep} of {len} but mass {} < cutoff {cutoff}",
                mass_at[keep - 1]
            );
            if keep > 1 {
                assert!(
                    mass_at[keep - 2] < f64::from(cutoff),
                    "kept {keep} of {len} but {} tokens already reached the cutoff",
                    keep - 1
                );
            }
        }
    }
}

#[test]
fn fixed_seed_sampling_matches_full_sort_top_k_top_p_chain() {
    let logits = deterministic_logits(10_000);
    let mut expected = logits.clone();
    let mut actual = logits.clone();

    full_sort_top_k(&mut expected, 20);
    full_sort_top_p(&mut expected, 0.95);
    TopKProcessor { top_k: 20 }
        .process_for_test(&mut actual, &ProcessorContext::default())
        .unwrap();
    TopPProcessor { top_p: 0.95 }
        .process_for_test(&mut actual, &ProcessorContext::default())
        .unwrap();

    assert_eq!(actual, expected);
    assert_eq!(
        sample_categorical(&actual, 0.424_242),
        sample_categorical(&expected, 0.424_242)
    );
}

#[test]
fn min_p_masks_relative_to_top_token_probability() {
    let processor = MinPProcessor { min_p: 0.5 };
    let mut logits = vec![0.0, -0.5, -1.0];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[0].is_finite());
    assert!(logits[1].is_finite());
    assert_eq!(logits[2], f32::NEG_INFINITY);
}

#[test]
fn top_a_uses_squared_top_probability_threshold_inclusively() {
    let processor = TopAProcessor { top_a: 0.5 };
    let mut logits = vec![0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[0].is_finite());
    assert!(logits[1].is_finite());
    assert_eq!(logits[2], f32::NEG_INFINITY);

    let mut boundary = vec![0.5_f32.ln(), 0.25_f32.ln(), 0.25_f32.ln()];
    TopAProcessor { top_a: 1.0 }
        .process_for_test(&mut boundary, &ProcessorContext::default())
        .unwrap();
    assert!(boundary.iter().all(|logit| logit.is_finite()));
}

#[test]
fn top_a_disabled_equal_and_single_token_distributions_are_safe() {
    let original = vec![0.0, 0.0, 0.0];
    let mut disabled = original.clone();
    TopAProcessor { top_a: 0.0 }
        .process_for_test(&mut disabled, &ProcessorContext::default())
        .unwrap();
    assert_eq!(disabled, original);

    let mut equal = vec![0.0, 0.0, 0.0, 0.0];
    TopAProcessor { top_a: 1.0 }
        .process_for_test(&mut equal, &ProcessorContext::default())
        .unwrap();
    assert!(equal.iter().all(|logit| logit.is_finite()));

    let mut single = vec![4.0];
    TopAProcessor { top_a: 1.0 }
        .process_for_test(&mut single, &ProcessorContext::default())
        .unwrap();
    assert_eq!(single, vec![4.0]);
}

#[test]
fn typical_p_keeps_tokens_nearest_entropy_until_mass_is_reached() {
    // For [0.5, 0.3, 0.2], token 1 is most typical, followed by 0, then 2.
    let processor = TypicalPProcessor { typical_p: 0.6 };
    let mut logits = vec![0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[0].is_finite());
    assert!(logits[1].is_finite());
    assert_eq!(logits[2], f32::NEG_INFINITY);
}

#[test]
fn typical_p_handles_noop_equal_and_single_token_distributions() {
    let original = vec![1.0, 0.0];
    let mut disabled = original.clone();
    TypicalPProcessor { typical_p: 1.0 }
        .process_for_test(&mut disabled, &ProcessorContext::default())
        .unwrap();
    assert_eq!(disabled, original);

    let mut equal = vec![0.0; 4];
    TypicalPProcessor { typical_p: 0.5 }
        .process_for_test(&mut equal, &ProcessorContext::default())
        .unwrap();
    assert!(equal[0].is_finite());
    assert!(equal[1].is_finite());
    assert_eq!(equal[2], f32::NEG_INFINITY);
    assert_eq!(equal[3], f32::NEG_INFINITY);

    let mut single = vec![0.0];
    TypicalPProcessor { typical_p: 0.1 }
        .process_for_test(&mut single, &ProcessorContext::default())
        .unwrap();
    assert_eq!(single, vec![0.0]);
}

#[test]
fn mirostat_v1_estimates_zipf_slope_and_keeps_expected_top_k() {
    // p(rank) proportional to rank^-2 gives slope=2. With mu=2 and n=4,
    // k=round(sqrt(4 / (1 - 4^-1)))=2.
    let processor = MirostatProcessor::new(1.0, 0.1, MirostatVersion::V1);
    let mut logits = vec![0.0, -(4.0_f32).ln(), -(9.0_f32).ln(), -(16.0_f32).ln()];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[0].is_finite());
    assert!(logits[1].is_finite());
    assert_eq!(logits[2], f32::NEG_INFINITY);
    assert_eq!(logits[3], f32::NEG_INFINITY);
}

#[test]
fn mirostat_v2_state_persists_and_surprise_converges_toward_tau() {
    let processor = MirostatProcessor::new(2.0, 0.5, MirostatVersion::V2);
    let probabilities = [0.5_f32, 0.25, 0.125, 0.0625, 0.0625];
    let base_logits: Vec<_> = probabilities
        .iter()
        .map(|probability| probability.ln())
        .collect();
    let mut generated_tokens = Vec::new();
    let mut observed_surprises = Vec::new();
    let mut mu_by_step = Vec::new();

    for _ in 0..5 {
        let mut logits = base_logits.clone();
        processor
            .process_for_test(
                &mut logits,
                &ProcessorContext {
                    generated_tokens: &generated_tokens,
                    ..Default::default()
                },
            )
            .unwrap();
        mu_by_step.push(processor.current_mu());

        let selected = logits
            .iter()
            .rposition(|logit| logit.is_finite())
            .expect("Mirostat must retain a sampleable token");
        observed_surprises.push(-probabilities[selected].log2());
        generated_tokens.push(selected as TokenId);
    }

    assert_eq!(observed_surprises, vec![4.0, 3.0, 2.0, 2.0, 2.0]);
    assert!((mu_by_step[0] - 4.0).abs() < f32::EPSILON);
    assert!((mu_by_step[1] - 3.0).abs() < f32::EPSILON);
    assert!((mu_by_step[2] - 2.5).abs() < f32::EPSILON);
    assert!(
        mu_by_step.windows(2).all(|pair| pair[1] <= pair[0]),
        "surprise above tau must lower mu across decode steps"
    );
    assert_eq!(&mu_by_step[2..], &[2.5, 2.5, 2.5]);
}

#[test]
fn mirostat_feedback_moves_mu_in_both_directions() {
    let processor = MirostatProcessor::new(0.5, 0.25, MirostatVersion::V2);
    let mut first = vec![0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
    processor
        .process_for_test(&mut first, &ProcessorContext::default())
        .unwrap();

    let initial_mu = processor.current_mu();
    let mut second = vec![0.9_f32.ln(), 0.1_f32.ln()];
    processor
        .process_for_test(
            &mut second,
            &ProcessorContext {
                generated_tokens: &[1],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        processor.current_mu() < initial_mu,
        "a token more surprising than tau must lower mu"
    );

    let lowered_mu = processor.current_mu();
    let mut third = vec![0.9_f32.ln(), 0.1_f32.ln()];
    processor
        .process_for_test(
            &mut third,
            &ProcessorContext {
                generated_tokens: &[1, 0],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        processor.current_mu() > lowered_mu,
        "a token less surprising than tau must raise mu"
    );
}

#[test]
fn mirostat_single_token_distribution_remains_sampleable() {
    for version in [MirostatVersion::V1, MirostatVersion::V2] {
        let processor = MirostatProcessor::new(5.0, 0.1, version);
        let mut logits = vec![3.0];
        processor
            .process_for_test(&mut logits, &ProcessorContext::default())
            .unwrap();
        assert_eq!(logits, vec![3.0]);
    }
}

#[test]
fn dry_penalizes_only_continuations_of_repeated_suffixes() {
    let processor = DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![],
        window: None,
    };
    let mut logits = vec![0.0; 5];
    processor
        .process_for_test(&mut logits, &context(&[1, 2, 3], &[1, 2]))
        .unwrap();
    assert_eq!(logits[3], -2.0);
    assert_eq!(logits[0], 0.0);
    assert_eq!(logits[1], 0.0);
    assert_eq!(logits[2], 0.0);
    assert_eq!(logits[4], 0.0);
}

#[test]
fn dry_empty_and_short_contexts_are_noops() {
    let processor = DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![],
        window: None,
    };
    let original = vec![1.0; 5];

    let mut empty = original.clone();
    processor
        .process_for_test(&mut empty, &ProcessorContext::default())
        .unwrap();
    assert_eq!(empty, original);

    let mut short = original.clone();
    processor
        .process_for_test(&mut short, &context(&[1], &[2]))
        .unwrap();
    assert_eq!(short, original);
}
