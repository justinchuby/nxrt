use super::*;

#[test]
fn masked_suffix_requires_finite_products_and_values() {
    let mut t = SdpaTensors {
        q: &[1.],
        k: &[2., 0.],
        v: &[3., 0.],
        batch: 1,
        num_heads: 1,
        num_kv_heads: 1,
        q_seq: 1,
        kv_seq: 2,
        head_size: 1,
        v_head_size: 1,
    };
    assert!(finite_attention_products(&t, 0.5));
    assert!(!finite_attention_products(&t, f32::NAN));
    assert!(!finite_attention_products(&t, f32::MAX));
    t.v = &[3., f32::NEG_INFINITY];
    assert!(!finite_attention_products(&t, 1.));
    t.v = &[3., 0.];
    t.k = &[2., f32::NAN];
    assert!(!finite_attention_products(&t, 1.));
    t.k = &[2., 0.];
    t.q = &[f32::MAX];
    assert!(!finite_attention_products(&t, 0.25));
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
#[test]
fn accelerate_trims_both_products_without_shifting_grouped_cache_heads() {
    struct Prefix(usize);
    impl AttnBias for Prefix {
        fn at(&self, _: usize, _: usize, i: usize, j: usize) -> f32 {
            if i == 0 || j == 1 || j >= 3 {
                f32::NEG_INFINITY
            } else {
                0.
            }
        }
        fn key_prefix(&self, _: usize, _: std::ops::Range<usize>) -> usize {
            3
        }
        fn add_row(&self, b: usize, h: usize, i: usize, row: &mut [f32]) {
            assert_eq!(row.len(), self.0);
            for (j, x) in row.iter_mut().enumerate() {
                *x += self.at(b, h, i, j);
            }
        }
    }
    let q = [0.25; 2 * 4 * 2 * 3];
    let k = std::array::from_fn::<_, { 2 * 2 * 7 * 3 }, _>(|i| (i % 11) as f32);
    let v = std::array::from_fn::<_, { 2 * 2 * 7 * 2 }, _>(|i| i as f32);
    let mut t = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 2,
        num_heads: 4,
        num_kv_heads: 2,
        q_seq: 2,
        kv_seq: 7,
        head_size: 3,
        v_head_size: 2,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.5),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let mut actual = [0.; 32];
    let mut expected = [0.; 32];
    sdpa_f32_scalar(&t, &cfg, &Prefix(7), &NoMask, &mut expected, None);
    sdpa_f32_accelerate(
        &t,
        &cfg,
        &Prefix(3),
        &NoMask,
        DenseOutput::Initialized(&mut actual),
    );
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-5, "{a} vs {e}");
    }
    // Poison the fresh destination and guard both ends. The trimmed
    // score matrix and output have different row widths.
    let mut fresh = [std::mem::MaybeUninit::new(f32::NAN); 34];
    sdpa_f32_into(
        &t,
        &cfg,
        &Prefix(3),
        &NoMask,
        DenseOutput::Fresh(&mut fresh[1..33]),
        None,
    );
    // SAFETY: all slots started initialized, including the guards.
    let written = unsafe { fresh.assume_init_ref() };
    assert!(written[0].is_nan() && written[33].is_nan());
    assert_eq!(&written[1..33], &actual);

    // A single query must retain the original decode path.
    t.q_seq = 1;
    t.q = &q[..24];
    sdpa_f32_accelerate(
        &t,
        &cfg,
        &Prefix(7),
        &NoMask,
        DenseOutput::Initialized(&mut actual[..16]),
    );
    t.q_seq = 2;
    t.q = &q;
    let mut nonfinite = v;
    nonfinite[12] = f32::NAN;
    t.v = &nonfinite;
    sdpa_f32_accelerate(
        &t,
        &cfg,
        &Prefix(7),
        &NoMask,
        DenseOutput::Initialized(&mut actual),
    );
    assert!(actual[2].is_nan());
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
#[test]
fn accelerate_preserves_global_query_offsets_across_masked_blocks() {
    struct Staircase(Option<usize>);
    impl AttnBias for Staircase {
        fn at(&self, _: usize, _: usize, i: usize, j: usize) -> f32 {
            if j <= i && !j.is_multiple_of(5) {
                0.
            } else {
                f32::NEG_INFINITY
            }
        }
        fn key_prefix(&self, _: usize, queries: std::ops::Range<usize>) -> usize {
            queries.end
        }
        fn add_row(&self, b: usize, h: usize, i: usize, row: &mut [f32]) {
            assert_eq!(row.len(), self.0.unwrap_or(((i / 64 + 1) * 64).min(387)));
            for (j, x) in row.iter_mut().enumerate() {
                *x += self.at(b, h, i, j);
            }
        }
    }
    let q = std::array::from_fn::<_, { 4 * 387 * 2 }, _>(|i| (i % 31) as f32 / 31.);
    let k = std::array::from_fn::<_, { 2 * 401 * 2 }, _>(|i| (i % 17) as f32 / 17.);
    let v = std::array::from_fn::<_, { 2 * 401 * 3 }, _>(|i| (i % 23) as f32 / 23.);
    let mut t = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 1,
        num_heads: 4,
        num_kv_heads: 2,
        q_seq: 387,
        kv_seq: 401,
        head_size: 2,
        v_head_size: 3,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.5),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let mut expected = [0.; 4 * 387 * 3];
    sdpa_f32_scalar(&t, &cfg, &Staircase(None), &NoMask, &mut expected, None);
    let mut out = [std::mem::MaybeUninit::new(f32::NAN); 4 * 387 * 3];
    sdpa_f32_into(
        &t,
        &cfg,
        &Staircase(None),
        &NoMask,
        DenseOutput::Fresh(&mut out),
        None,
    );
    // SAFETY: the entire destination starts initialized with NaNs.
    for (&a, e) in unsafe { out.assume_init_ref() }.iter().zip(expected) {
        assert!((a - e).abs() < 1e-5, "{a} vs {e}");
    }

    // Interleaved head columns must advance by the entire hidden width,
    // including across the final partial query block.
    out.fill(std::mem::MaybeUninit::new(f32::NAN));
    assert!(try_sdpa_bshd(&t, &cfg, &Staircase(None), &mut out));
    // SAFETY: the entire destination starts initialized with NaNs.
    let packed = unsafe { out.assume_init_ref() };
    for (i, token) in packed.chunks_exact(4 * 3).enumerate() {
        for (head, slot) in token.chunks_exact(3).enumerate() {
            let start = (head * 387 + i) * 3;
            for (&a, &e) in slot.iter().zip(&expected[start..start + 3]) {
                assert!((a - e).abs() < 1e-5, "{a} vs {e}");
            }
        }
    }

    // Masked NaNs in the cache must still reach the context.
    let mut nonfinite = v;
    nonfinite[400 * 3] = f32::NAN;
    t.v = &nonfinite;
    sdpa_f32(
        &t,
        &cfg,
        &Staircase(Some(401)),
        &NoMask,
        &mut expected,
        None,
    );
    assert!(expected[0].is_nan());

    // The small prompt saves too few scores to amortize extra GEMMs.
    t.v = &v;
    t.q_seq = 150;
    t.q = &q[..4 * 150 * 2];
    sdpa_f32(
        &t,
        &cfg,
        &Staircase(Some(150)),
        &NoMask,
        &mut expected[..4 * 150 * 3],
        None,
    );
}

#[test]
fn dense_attention_overwrites_fresh_tiles_at_zero_scale_and_with_capture() {
    let t = SdpaTensors {
        q: &[1.; 12],
        k: &[2.; 6],
        v: &[2., 3., 4., 5., 6., 7.],
        batch: 1,
        num_heads: 2,
        num_kv_heads: 1,
        q_seq: 3,
        kv_seq: 3,
        head_size: 2,
        v_head_size: 2,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    for capture in [false, true] {
        let mut scores = [f32::NAN; 18];
        let qk = capture.then_some(QkCapture {
            scores: &mut scores,
            stage: QkCaptureStage::PostSoftmax,
        });
        let mut fresh = [std::mem::MaybeUninit::uninit(); 12];
        sdpa_f32_into(
            &t,
            &cfg,
            &NoBias,
            &NoMask,
            DenseOutput::Fresh(&mut fresh),
            qk,
        );
        // SAFETY: every head writes all three two-channel output rows.
        for row in unsafe { fresh.assume_init_ref() }.chunks_exact(2) {
            assert!((row[0] - 4.).abs() < 1e-6 && (row[1] - 5.).abs() < 1e-6);
        }
        if capture {
            assert!(scores.iter().all(|&p| (p - 1. / 3.).abs() < 1e-6));
        }
    }
}

#[test]
fn masked_softmax_matches_full_row_reduction() {
    const OFF: f32 = f32::NEG_INFINITY;
    for exp in [SoftmaxExp::F32, SoftmaxExp::F64Intermediate] {
        for prefix in [
            &[][..],
            &[OFF, OFF],
            &[0.0, -0.0, -13.5, OFF, 2.0, -1.0, f32::MIN],
            &[OFF, f32::NAN],
            &[0.5, f32::NAN, -1.0],
            &[f32::INFINITY, OFF, 1.0],
            &[0., OFF, 1., 2., 3., 4., 5., 6., 8.],
            &[1., 2., OFF, 0., f32::NAN, 0., 8., 2., 3.],
            &[f32::NAN; 16],
            &[f32::NAN; 39],
            &[0.5; 65],
            &[
                0., OFF, 1., -1., 10., OFF, 4., 2., 3., 5., 6., 7., OFF, 1., 0., 10., 0., OFF, 1.,
                -1., 11., OFF, 4., 2., 3., 5., 6., 7., OFF, 1., 0., 10., -4.,
            ],
        ] {
            for tail in [0, 1, 3, 7, 8, 9, 16, 513] {
                let mut row = prefix.to_vec();
                row.resize(row.len() + tail, OFF);
                let max = row.iter().copied().fold(OFF, f32::max);
                let weights: Vec<_> = row.iter().map(|&x| exp.exp(x - max)).collect();
                let inv = 1.0 / weights.iter().sum::<f32>();
                softmax_in_place(&mut row, exp);
                for (actual, weight) in row.into_iter().zip(weights) {
                    let expected = if max == OFF { 0.0 } else { weight * inv };
                    assert!(
                        (expected.is_nan() && actual.is_nan())
                            || actual.to_bits() == expected.to_bits(),
                        "{prefix:?} + {tail} masked, {exp:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}

/// `sdpa_decode_group` must be a pure loop-nesting inversion of
/// `sdpa_decode_row`: same operations, same order, per query head. Anything
/// less would silently change decode logits, so this asserts on raw bits
/// (not a tolerance) across a group of 7 heads with softcap, a non-trivial
/// window, and `head_size != v_head_size`.
#[test]
fn group_decode_matches_row_decode_bitwise() {
    for &(group, kv_seq, dh, dv, lo, hi) in &[
        (7usize, 37usize, 64usize, 64usize, 0usize, 30usize),
        (2, 23, 133, 17, 5, 21),
        (4, 64, 128, 128, 0, 64),
        (8, 9, 48, 48, 3, 9),
        // Degenerate: empty window and a single-element window.
        (3, 11, 32, 32, 4, 4),
        (3, 11, 32, 32, 4, 5),
        // Windows longer than one KV tile (`group_kv_tile`), including a
        // ragged final tile and asymmetric K/V head sizes (so the QK and
        // P·V passes tile at different widths).
        (5, 600, 64, 64, 0, 600),
        (2, 700, 32, 128, 13, 691),
    ] {
        let scale = 1.0 / (dh as f32).sqrt();
        for softcap in [None, Some(7.5f32)] {
            let q: Vec<f32> = (0..group * dh)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) / 37.0)
                .collect();
            let k: Vec<f32> = (0..kv_seq * dh)
                .map(|i| ((i * 29 % 211) as f32 - 105.0) / 61.0)
                .collect();
            let v: Vec<f32> = (0..kv_seq * dv)
                .map(|i| ((i * 43 % 157) as f32 - 78.0) / 53.0)
                .collect();

            let mut expected = vec![f32::NAN; group * dv];
            for g in 0..group {
                sdpa_decode_row(
                    &q[g * dh..(g + 1) * dh],
                    &k,
                    &v,
                    kv_seq,
                    lo,
                    hi,
                    scale,
                    softcap,
                    SoftmaxExp::F64Intermediate,
                    None,
                    &mut expected[g * dv..(g + 1) * dv],
                );
            }

            let mut actual = vec![f32::NAN; group * dv];
            let mut scores = Vec::new();
            sdpa_decode_group(
                &q,
                &k,
                &v,
                kv_seq,
                group,
                dh,
                dv,
                lo,
                hi,
                scale,
                softcap,
                SoftmaxExp::F64Intermediate,
                None,
                &mut actual,
                &mut scores,
            );

            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "group={group} kv_seq={kv_seq} dh={dh} dv={dv} window={lo}..{hi} softcap={softcap:?}"
            );
        }
    }
}

/// The caller-owned `scores` scratch is reused across calls with different
/// window lengths and group widths; a stale tail must never leak into a
/// later result.
#[test]
fn group_decode_reuses_scratch_without_leaking_state() {
    let (kv_seq, dh, dv) = (48usize, 32usize, 32usize);
    let scale = 1.0 / (dh as f32).sqrt();
    let k: Vec<f32> = (0..kv_seq * dh)
        .map(|i| ((i * 29 % 211) as f32 - 105.0) / 61.0)
        .collect();
    let v: Vec<f32> = (0..kv_seq * dv)
        .map(|i| ((i * 43 % 157) as f32 - 78.0) / 53.0)
        .collect();
    let mut scores = Vec::new();
    // A long, wide call first so the scratch is oversized for the next one.
    for &(group, lo, hi) in &[(8usize, 0usize, 48usize), (2, 10, 20), (4, 0, 7)] {
        let q: Vec<f32> = (0..group * dh)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) / 37.0)
            .collect();
        let mut fresh_scratch = Vec::new();
        let mut reused = vec![f32::NAN; group * dv];
        let mut fresh = vec![f32::NAN; group * dv];
        sdpa_decode_group(
            &q,
            &k,
            &v,
            kv_seq,
            group,
            dh,
            dv,
            lo,
            hi,
            scale,
            None,
            SoftmaxExp::F64Intermediate,
            None,
            &mut reused,
            &mut scores,
        );
        sdpa_decode_group(
            &q,
            &k,
            &v,
            kv_seq,
            group,
            dh,
            dv,
            lo,
            hi,
            scale,
            None,
            SoftmaxExp::F64Intermediate,
            None,
            &mut fresh,
            &mut fresh_scratch,
        );
        assert_eq!(
            reused.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            fresh.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "group={group} window={lo}..{hi}"
        );
    }
}

#[test]
fn decode_row_f64_intermediate_is_bit_exact_with_gqa_reference() {
    let (kv_seq, dh, dv) = (23usize, 133usize, 17usize);
    let (lo, hi) = (5usize, 21usize);
    let scale = 1.0 / (dh as f32).sqrt();
    let softcap = 7.5f32;
    let q: Vec<f32> = (0..dh)
        .map(|i| ((i * 17 % 101) as f32 - 50.0) / 37.0)
        .collect();
    let k: Vec<f32> = (0..kv_seq * dh)
        .map(|i| ((i * 29 % 211) as f32 - 105.0) / 61.0)
        .collect();
    let v: Vec<f32> = (0..kv_seq * dv)
        .map(|i| ((i * 43 % 157) as f32 - 78.0) / 53.0)
        .collect();

    // The pre-consolidation GQA decode loop, retained here as the bit oracle.
    let mut scores = vec![0.0f32; hi - lo];
    for (i, ks) in (lo..hi).enumerate() {
        let k_base = ks * dh;
        let mut score = dot_f32(&q, &k[k_base..k_base + dh]);
        score *= scale;
        score = softcap * (score / softcap).tanh();
        scores[i] = score;
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for score in &mut scores {
        *score = ((*score - max) as f64).exp() as f32;
        sum += *score;
    }
    if sum > 0.0 {
        for score in &mut scores {
            *score /= sum;
        }
    }
    let mut expected = vec![0.0f32; dv];
    for (i, ks) in (lo..hi).enumerate() {
        let probability = scores[i];
        if probability == 0.0 {
            continue;
        }
        axpy_f32(&mut expected, probability, &v[ks * dv..(ks + 1) * dv]);
    }

    let mut actual = vec![f32::NAN; dv];
    sdpa_decode_row(
        &q,
        &k,
        &v,
        kv_seq,
        lo,
        hi,
        scale,
        Some(softcap),
        SoftmaxExp::F64Intermediate,
        None,
        &mut actual,
    );
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}
