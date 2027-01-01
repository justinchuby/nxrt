use super::*;

#[test]
fn widen_rotary_prefix_bounds_widen_to_row_prefix() {
    // A cache far larger than the addressed prefix: only the first `rows`
    // rows may be widened, and trailing rows (poisoned with NaN) must never
    // be touched. `half_dim = 3` is not a multiple of 8, exercising the
    // F16C scalar tail in the widen path.
    let half_dim = 3usize;
    let cache_rows = 40usize;
    let rows = 4usize;
    let mut data = vec![0.0f32; cache_rows * half_dim];
    for (i, slot) in data.iter_mut().enumerate() {
        *slot = (i as f32) * 0.25 - 3.0;
    }

    for slot in data.iter_mut().skip(rows * half_dim) {
        *slot = f32::NAN;
    }
    let cache = Owned::f16(&[cache_rows, half_dim], &data);
    let prefix = super::super::widen_rotary_prefix("test", &cache.view(), rows, half_dim).unwrap();
    assert_eq!(prefix.len(), rows * half_dim);
    for k in 0..rows * half_dim {
        let expected = half::f16::from_f32(data[k]).to_f32();
        assert_eq!(prefix[k], expected, "prefix element {k}");
    }
    assert!(
        prefix.iter().all(|v| v.is_finite()),
        "poisoned tail rows leaked into the widened prefix"
    );
}

#[test]
fn widen_rotary_prefix_bounds_bf16_to_row_prefix() {
    let half_dim = 3usize;
    let cache_rows = 40usize;
    let rows = 4usize;
    let mut data = vec![0.0f32; cache_rows * half_dim];
    for (i, slot) in data.iter_mut().enumerate() {
        *slot = (i as f32) * 0.25 - 3.0;
    }
    for slot in data.iter_mut().skip(rows * half_dim) {
        *slot = f32::NAN;
    }
    let cache = Owned::bf16(&[cache_rows, half_dim], &data);
    let prefix = super::super::widen_rotary_prefix("test", &cache.view(), rows, half_dim).unwrap();
    assert_eq!(prefix.len(), rows * half_dim);
    for k in 0..rows * half_dim {
        let expected = half::bf16::from_f32(data[k]).to_f32();
        assert_eq!(prefix[k], expected, "prefix element {k}");
    }
    assert!(
        prefix.iter().all(|v| v.is_finite()),
        "poisoned tail rows leaked into the widened prefix"
    );
}

#[test]
fn rotary_oversized_cache_only_reads_addressed_prefix() {
    // Identical setup to `rotary_explicit_position_ids_apply_to_query_and_key`
    // but with a 4096-row rotary cache whose rows past the max addressed
    // position (4) are NaN. The prefix-bounded widen must ignore them and
    // reproduce the exact-size cache result bit-for-bit (parity lock for the
    // widen-placement optimization).
    let q = vec![
        1., 2., 2., -1., -1., 3., 4., 2., 3., -2., 1., 4., -3., 1., 2., 5.,
    ];
    let k = vec![2., 1., -1., 3., 4., -2., 2., 5.];
    let v = vec![1., 2., 10., 20., 3., 4., 30., 40.];
    let angles = [0.0_f32, 0.2, 0.7, 1.1, 1.6];
    let cos: Vec<f32> = angles.iter().map(|angle| angle.cos()).collect();
    let sin: Vec<f32> = angles.iter().map(|angle| angle.sin()).collect();
    let positions = [2_usize, 4];
    let q_rot = reference_rope_bsh(&q, 2, 4, &positions, &cos, &sin);
    let k_rot_bsh = reference_rope_bsh(&k, 2, 2, &positions, &cos, &sin);
    let k_rot_bnsh = bsh_to_bnsh(&k_rot_bsh, 2, 2);
    let v_bnsh = bsh_to_bnsh(&v, 2, 2);
    let big_rows = 4096usize;
    let mut cos_big = vec![f32::NAN; big_rows];
    let mut sin_big = vec![f32::NAN; big_rows];
    cos_big[..cos.len()].copy_from_slice(&cos);
    sin_big[..sin.len()].copy_from_slice(&sin);
    let mut out = Owned::zeros_f32(&[1, 2, 8]);
    let mut present_k = Owned::zeros_f32(&[1, 2, 2, 2]);
    gqa_kernel(&[("do_rotary", Attribute::Int(1))])
        .execute(
            &[
                Owned::f32(&[1, 2, 8], &q).view(),
                Owned::f32(&[1, 2, 4], &k).view(),
                Owned::f32(&[1, 2, 4], &v).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[1]).view(),
                Owned::i32(&[], &[2]).view(),
                Owned::f32(&[big_rows, 1], &cos_big).view(),
                Owned::f32(&[big_rows, 1], &sin_big).view(),
                Owned::i64(&[1, 2], &[2, 4]).view(),
            ],
            &mut [out.view_mut(), present_k.view_mut()],
        )
        .unwrap();
    close(&present_k.to_f32(), &k_rot_bnsh);
    close(
        &out.to_f32(),
        &reference(&q_rot, &k_rot_bnsh, &v_bnsh, 2, 2, 0),
    );
}

#[test]
fn local_window_masks_older_cache_tokens() {
    let q = [0.0; 8];
    let past_k = [0.0; 8];
    let past_v = [1., 1., 2., 2., 10., 10., 20., 20.];
    let cur_k = [0.0; 4];
    let cur_v = [9., 9., 90., 90.];
    let mut out = Owned::zeros_f32(&[1, 1, 8]);
    gqa_kernel(&[("local_window_size", Attribute::Int(1))])
        .execute(
            &[
                Owned::f32(&[1, 1, 8], &q).view(),
                Owned::f32(&[1, 1, 4], &cur_k).view(),
                Owned::f32(&[1, 1, 4], &cur_v).view(),
                Owned::f32(&[1, 2, 2, 2], &past_k).view(),
                Owned::f32(&[1, 2, 2, 2], &past_v).view(),
                Owned::i32(&[1], &[2]).view(),
                Owned::i32(&[], &[3]).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    close(&out.to_f32(), &[9., 9., 9., 9., 90., 90., 90., 90.]);
}

#[test]
fn softcap_matches_independent_score_transform() {
    let q = [
        2., 0., 2., 0., 2., 0., 2., 0., 2., 0., 2., 0., 2., 0., 2., 0.,
    ];
    let k = [1., 0., 1., 0., 4., 0., 4., 0.];
    let v = [1., 0., 10., 0., 3., 0., 30., 0.];
    let mut out = Owned::zeros_f32(&[1, 2, 8]);
    gqa_kernel(&[("softcap", Attribute::Float(1.5))])
        .execute(
            &[
                Owned::f32(&[1, 2, 8], &q).view(),
                Owned::f32(&[1, 2, 4], &k).view(),
                Owned::f32(&[1, 2, 4], &v).view(),
                absent(),
                absent(),
                Owned::i32(&[1], &[1]).view(),
                Owned::i32(&[], &[2]).view(),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
    let s0 = 1.5 * ((2.0 / 2.0_f32.sqrt()) / 1.5_f32).tanh();
    let s1 = 1.5 * ((8.0 / 2.0_f32.sqrt()) / 1.5_f32).tanh();
    let p1 = (s1 - s0).exp() / (1.0 + (s1 - s0).exp());
    let expected_second = 1.0 * (1.0 - p1) + 3.0 * p1;
    let expected = [
        1.,
        0.,
        1.,
        0.,
        10.,
        0.,
        10.,
        0.,
        expected_second,
        0.,
        expected_second,
        0.,
        expected_second * 10.0,
        0.,
        expected_second * 10.0,
        0.,
    ];
    close(&out.to_f32(), &expected);
}

#[test]
fn explicit_zero_scale_matches_default_scale() {
    let q = [
        1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.,
    ];
    let k = [0., 0., 0., 0., 4., 0., 4., 0.];
    let v = [1., 0., 1., 0., 9., 0., 9., 0.];
    let run = |attrs: &[(&str, Attribute)]| {
        let mut out = Owned::zeros_f32(&[1, 2, 8]);
        gqa_kernel(attrs)
            .execute(
                &[
                    Owned::f32(&[1, 2, 8], &q).view(),
                    Owned::f32(&[1, 2, 4], &k).view(),
                    Owned::f32(&[1, 2, 4], &v).view(),
                    absent(),
                    absent(),
                    Owned::i32(&[1], &[1]).view(),
                    Owned::i32(&[], &[2]).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        out.to_f32()
    };
    let default = run(&[]);
    let zero = run(&[("scale", Attribute::Float(0.0))]);
    close(&zero, &default);
    assert!(zero[8] > 8.0, "zero scale produced uniform attention");
}

// ── New tests covering the vectorized decode hot path ──────────────────

/// Verifies realistic-width M=1 decode against a scalar full-attention
/// implementation. The pseudo-random mixed-scale inputs are non-periodic
/// over the fixture and produce cancellation in the 128-element dot products.
///
/// The tolerance covers both dot-product reordering and hundreds of fused
/// probability-weighted value accumulations. It validates the runtime
/// dispatch path, including the scalar fallback on hosts without AVX2+FMA.
#[test]
fn gqa_decode_long_context_matches_reference() {
    const PAST_SEQUENCE_LENGTH: usize = 255;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const HEAD_WIDTH: usize = 128;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x1234))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x5678))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x9abc))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xdef0))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0x2468))
        .collect();

    let mut full_key = vec![0.0f32; KEY_VALUE_HEAD_COUNT * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH];
    let mut full_value = vec![0.0f32; KEY_VALUE_HEAD_COUNT * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH];
    for head_index in 0..KEY_VALUE_HEAD_COUNT {
        let past_base = head_index * PAST_SEQUENCE_LENGTH * HEAD_WIDTH;
        let full_base = head_index * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH;
        full_key[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_key[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        full_value[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_value[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        for dimension_index in 0..HEAD_WIDTH {
            full_key[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_key[head_index * HEAD_WIDTH + dimension_index];
            full_value[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_value[head_index * HEAD_WIDTH + dimension_index];
        }
    }

    let expected = reference_with_geometry(
        &query,
        &full_key,
        &full_value,
        1,
        TOTAL_SEQUENCE_LENGTH,
        PAST_SEQUENCE_LENGTH,
        QUERY_HEAD_COUNT,
        KEY_VALUE_HEAD_COUNT,
        HEAD_WIDTH,
        None,
    );

    let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
    let mut present_key =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
    let mut present_value =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
    gqa_kernel(&[])
        .execute(
            &[
                Owned::f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_value).view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                    &past_key,
                )
                .view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                    &past_value,
                )
                .view(),
                Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
                Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
            ],
            &mut [
                output.view_mut(),
                present_key.view_mut(),
                present_value.view_mut(),
            ],
        )
        .unwrap();

    for (index, (actual, expected)) in output.to_f32().iter().zip(&expected).enumerate() {
        let tolerance = 2.0e-5 + 2.0e-5 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "attention output {index}: actual {actual}, expected {expected}, difference {}, tolerance {tolerance}",
            (actual - expected).abs()
        );
    }
}

/// `head_sink` (an always-attended, zero-value "sink" logit per query head)
/// must fold into the softmax denominator only -- never into the weighted
/// value sum -- on the plain per-row decode path (`compute_row` ->
/// `sdpa_decode_row`). Verified against an independent scalar reference
/// that models the sink the same way (see `reference_with_geometry`).
#[test]
fn head_sink_row_path_matches_independent_reference() {
    const PAST_SEQUENCE_LENGTH: usize = 5;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const HEAD_WIDTH: usize = 16;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xa001))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xa002))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xa003))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xa004))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xa005))
        .collect();
    // Deliberately not-all-equal and not-tiny so a dropped or mis-scaled
    // sink term would move the (non-trivial) denominator enough to fail
    // the tolerance below.
    let head_sink: Vec<f32> = vec![1.25, -0.5, 3.0, 0.0];

    let mut full_key = vec![0.0f32; KEY_VALUE_HEAD_COUNT * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH];
    let mut full_value = full_key.clone();
    for head_index in 0..KEY_VALUE_HEAD_COUNT {
        let past_base = head_index * PAST_SEQUENCE_LENGTH * HEAD_WIDTH;
        let full_base = head_index * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH;
        full_key[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_key[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        full_value[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_value[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        for dimension_index in 0..HEAD_WIDTH {
            full_key[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_key[head_index * HEAD_WIDTH + dimension_index];
            full_value[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_value[head_index * HEAD_WIDTH + dimension_index];
        }
    }

    let expected = reference_with_geometry(
        &query,
        &full_key,
        &full_value,
        1,
        TOTAL_SEQUENCE_LENGTH,
        PAST_SEQUENCE_LENGTH,
        QUERY_HEAD_COUNT,
        KEY_VALUE_HEAD_COUNT,
        HEAD_WIDTH,
        Some(&head_sink),
    );
    // Sanity: dropping the sink must actually change the answer, otherwise
    // this test would pass vacuously regardless of whether the sink is
    // wired through.
    let without_sink = reference_with_geometry(
        &query,
        &full_key,
        &full_value,
        1,
        TOTAL_SEQUENCE_LENGTH,
        PAST_SEQUENCE_LENGTH,
        QUERY_HEAD_COUNT,
        KEY_VALUE_HEAD_COUNT,
        HEAD_WIDTH,
        None,
    );
    assert_ne!(
        expected, without_sink,
        "fixture's head_sink values have no effect on the reference -- test would be vacuous"
    );

    let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
    let mut present_key =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
    let mut present_value =
        Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
    gqa_kernel_with_heads(QUERY_HEAD_COUNT as i64, KEY_VALUE_HEAD_COUNT as i64, &[])
        .execute(
            &[
                Owned::f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key).view(),
                Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_value).view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                    &past_key,
                )
                .view(),
                Owned::f32(
                    &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                    &past_value,
                )
                .view(),
                Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
                Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
                absent(),
                absent(),
                absent(),
                absent(),
                Owned::f32(&[QUERY_HEAD_COUNT], &head_sink).view(),
            ],
            &mut [
                output.view_mut(),
                present_key.view_mut(),
                present_value.view_mut(),
            ],
        )
        .unwrap();

    for (index, (actual, expected)) in output.to_f32().iter().zip(&expected).enumerate() {
        let tolerance = 1.0e-5 + 1.0e-5 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "attention output {index}: actual {actual}, expected {expected}, difference {}, tolerance {tolerance}",
            (actual - expected).abs()
        );
    }
}

/// The same `head_sink` semantics on the flash-decoding split-KV path
/// (`sdpa_decode_partial` + `combine_decode_partials` plus the synthetic
/// phantom chunk injected at the call site) must match both the plain
/// per-row path and the independent scalar reference.
#[test]
fn head_sink_split_path_matches_row_path_and_reference() {
    // Long enough to clear `SPLIT_MIN_KV` (1536) and wide enough that
    // `total_sequence_length / SPLIT_MIN_CHUNK` leaves headroom for
    // `cores_per_head` to select `split_count > 1`.
    const PAST_SEQUENCE_LENGTH: usize = 4_095;
    const TOTAL_SEQUENCE_LENGTH: usize = PAST_SEQUENCE_LENGTH + 1;
    const QUERY_HEAD_COUNT: usize = 4;
    const KEY_VALUE_HEAD_COUNT: usize = 2;
    const HEAD_WIDTH: usize = 32;
    // `attention_rows == QUERY_HEAD_COUNT == 4`; an 8-worker pool leaves 2
    // idle cores per head, opening the split gate.
    const SPLIT_WORKERS: usize = 8;
    const ROW_WORKERS: usize = 1;

    let query: Vec<f32> = (0..QUERY_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xb001))
        .collect();
    let current_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xb002))
        .collect();
    let current_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xb003))
        .collect();
    let past_key: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xb004))
        .collect();
    let past_value: Vec<f32> = (0..KEY_VALUE_HEAD_COUNT * PAST_SEQUENCE_LENGTH * HEAD_WIDTH)
        .map(|index| mixed_scale_value(index, 0xb005))
        .collect();
    let head_sink: Vec<f32> = vec![2.0, -1.0, 0.5, 4.0];

    let run = |workers: usize| -> (Vec<f32>, usize) {
        let mut output = Owned::zeros_f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH]);
        let mut present_key =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        let mut present_value =
            Owned::zeros_f32(&[1, KEY_VALUE_HEAD_COUNT, TOTAL_SEQUENCE_LENGTH, HEAD_WIDTH]);
        let before = attention_split_count();
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("test decode pool")
            .install(|| {
                gqa_kernel_with_heads(QUERY_HEAD_COUNT as i64, KEY_VALUE_HEAD_COUNT as i64, &[])
                    .execute(
                        &[
                            Owned::f32(&[1, 1, QUERY_HEAD_COUNT * HEAD_WIDTH], &query).view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_key)
                                .view(),
                            Owned::f32(&[1, 1, KEY_VALUE_HEAD_COUNT * HEAD_WIDTH], &current_value)
                                .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_key,
                            )
                            .view(),
                            Owned::f32(
                                &[1, KEY_VALUE_HEAD_COUNT, PAST_SEQUENCE_LENGTH, HEAD_WIDTH],
                                &past_value,
                            )
                            .view(),
                            Owned::i32(&[1], &[PAST_SEQUENCE_LENGTH as i32]).view(),
                            Owned::i32(&[], &[TOTAL_SEQUENCE_LENGTH as i32]).view(),
                            absent(),
                            absent(),
                            absent(),
                            absent(),
                            Owned::f32(&[QUERY_HEAD_COUNT], &head_sink).view(),
                        ],
                        &mut [
                            output.view_mut(),
                            present_key.view_mut(),
                            present_value.view_mut(),
                        ],
                    )
                    .unwrap();
            });
        (output.to_f32(), attention_split_count() - before)
    };

    let (split_output, split_count_delta) = run(SPLIT_WORKERS);
    assert!(
        split_count_delta > 0,
        "split-KV path was never reached -- this test would be vacuous"
    );
    let (row_output, row_split_delta) = run(ROW_WORKERS);
    assert_eq!(
        row_split_delta, 0,
        "control run unexpectedly took the split-KV path too"
    );

    let mut full_key = vec![0.0f32; KEY_VALUE_HEAD_COUNT * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH];
    let mut full_value = full_key.clone();
    for head_index in 0..KEY_VALUE_HEAD_COUNT {
        let past_base = head_index * PAST_SEQUENCE_LENGTH * HEAD_WIDTH;
        let full_base = head_index * TOTAL_SEQUENCE_LENGTH * HEAD_WIDTH;
        full_key[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_key[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        full_value[full_base..full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]
            .copy_from_slice(&past_value[past_base..past_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH]);
        for dimension_index in 0..HEAD_WIDTH {
            full_key[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_key[head_index * HEAD_WIDTH + dimension_index];
            full_value[full_base + PAST_SEQUENCE_LENGTH * HEAD_WIDTH + dimension_index] =
                current_value[head_index * HEAD_WIDTH + dimension_index];
        }
    }
    let expected = reference_with_geometry(
        &query,
        &full_key,
        &full_value,
        1,
        TOTAL_SEQUENCE_LENGTH,
        PAST_SEQUENCE_LENGTH,
        QUERY_HEAD_COUNT,
        KEY_VALUE_HEAD_COUNT,
        HEAD_WIDTH,
        Some(&head_sink),
    );

    for (index, ((split, row), expected)) in split_output
        .iter()
        .zip(&row_output)
        .zip(&expected)
        .enumerate()
    {
        let tolerance = 2.0e-4 + 2.0e-4 * expected.abs();
        assert!(
            (split - row).abs() <= tolerance,
            "split vs row output {index}: split {split}, row {row}, difference {}, tolerance {tolerance}",
            (split - row).abs()
        );
        assert!(
            (split - expected).abs() <= tolerance,
            "split output {index}: actual {split}, expected {expected}, difference {}, tolerance {tolerance}",
            (split - expected).abs()
        );
    }
}
