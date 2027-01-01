use super::*;

/// Split-KV (flash-decoding) parity: [`sdpa_decode_partial`] +
/// [`combine_decode_partials`] over many `(kv_len, split_count, head_size)`
/// combinations must reproduce the sequential [`sdpa_decode_row`] reference to
/// a tight max-abs-error bar. It is deliberately *not* bit-exact: the split
/// reorders the float additions and adds the online rescale multiplies, so a
/// small drift is expected. The bound is set to `1e-6`; the f64 intermediates
/// keep every observed case far under it. Edge cases covered: `P = 1`,
/// `P > kv_len` (empty chunks), sliding window `lo > 0`, `kv_len` not
/// divisible by `P`, and a fully-masked/empty window.
#[test]
fn split_decode_matches_sequential_reference_within_tolerance() {
    const TOLERANCE: f32 = 1e-6;

    fn run_case(kv_seq: usize, dh: usize, dv: usize, lo: usize, hi: usize, split_count: usize) {
        let scale = 1.0 / (dh.max(1) as f32).sqrt();
        let softcap = Some(6.25f32);
        let q: Vec<f32> = (0..dh)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 29.0)
            .collect();
        let k: Vec<f32> = (0..kv_seq * dh)
            .map(|i| ((i * 31 % 199) as f32 - 99.0) / 57.0)
            .collect();
        let v: Vec<f32> = (0..kv_seq * dv)
            .map(|i| ((i * 37 % 173) as f32 - 86.0) / 47.0)
            .collect();

        let mut reference = vec![f32::NAN; dv];
        sdpa_decode_row(
            &q,
            &k,
            &v,
            kv_seq,
            lo,
            hi,
            scale,
            softcap,
            SoftmaxExp::F64Intermediate,
            None,
            &mut reference,
        );

        // Split `[lo, hi)` into `split_count` contiguous chunks the same way
        // the GQA scheduler does, compute each chunk's partial, then combine.
        let length = hi - lo;
        let base = length / split_count;
        let remainder = length % split_count;
        let mut partials = Vec::with_capacity(split_count);
        let mut partial_outputs = vec![0.0f64; split_count * dv];
        for chunk in 0..split_count {
            let chunk_lo = lo + chunk * base + chunk.min(remainder);
            let chunk_hi = chunk_lo + base + usize::from(chunk < remainder);
            let slot = &mut partial_outputs[chunk * dv..(chunk + 1) * dv];
            partials.push(sdpa_decode_partial(
                &q, &k, &v, kv_seq, chunk_lo, chunk_hi, scale, softcap, slot,
            ));
        }
        let mut combined = vec![f32::NAN; dv];
        combine_decode_partials(&partials, &partial_outputs, dv, &mut combined);

        let mut max_abs_error = 0.0f32;
        for (&reference_value, &combined_value) in reference.iter().zip(&combined) {
            max_abs_error = max_abs_error.max((reference_value - combined_value).abs());
        }
        assert!(
            max_abs_error <= TOLERANCE,
            "kv_seq={kv_seq} dh={dh} dv={dv} lo={lo} hi={hi} split_count={split_count}: \
                 max abs error {max_abs_error} exceeds {TOLERANCE}"
        );
    }

    // Full window, exact and non-divisible splits, several head sizes.
    for &(dh, dv) in &[(64usize, 64usize), (128, 128), (96, 40), (133, 17)] {
        for &kv_seq in &[1usize, 2, 7, 64, 200, 1024] {
            for &split_count in &[1usize, 2, 3, 4, 8, 16] {
                run_case(kv_seq, dh, dv, 0, kv_seq, split_count);
            }
        }
    }
    // Sliding window (lo > 0), including kv_len not divisible by P.
    run_case(200, 128, 128, 37, 200, 4);
    run_case(200, 128, 128, 37, 200, 7);
    run_case(1024, 96, 40, 511, 1024, 5);
    // P greater than the window length -> trailing chunks are empty.
    run_case(5, 64, 64, 0, 5, 8);
    run_case(5, 64, 64, 2, 5, 16);
    // Fully-masked / empty window -> all chunks empty, output must be zero.
    run_case(16, 64, 64, 8, 8, 4);
}

#[test]
fn postdot_matches_reference() {
    let (s, dh, dv) = (3usize, 4usize, 2usize);
    let q: Vec<f32> = (0..s * dh).map(|x| (x as f32) * 0.1 - 0.5).collect();
    let k: Vec<f32> = (0..s * dh).map(|x| (x as f32) * 0.05).collect();
    let v: Vec<f32> = (0..s * dv).map(|x| (x as f32) * 0.2).collect();
    let scale = 1.0 / (dh as f32).sqrt();
    let t = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 1,
        num_heads: 1,
        num_kv_heads: 1,
        q_seq: s,
        kv_seq: s,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(scale),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::MIN,
    };
    let mut y = vec![0.0f32; s * dv];
    sdpa_f32_scalar(&t, &cfg, &NoBias, &NoMask, &mut y, None);
    let want = reference(&q, &k, &v, s, dh, dv, scale);
    for (a, b) in y.iter().zip(want.iter()) {
        assert!((a - b).abs() < 1e-6, "got {y:?} want {want:?}");
    }
}

#[test]
fn causal_masks_future_keys() {
    // With causal masking and past_seq=0, query 0 must attend only key 0.
    let (s, dh, dv) = (2usize, 2usize, 2usize);
    let q = vec![1.0f32, 0.0, 0.0, 1.0];
    let k = vec![1.0f32, 0.0, 0.0, 1.0];
    let v = vec![10.0f32, 20.0, 30.0, 40.0];
    let t = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 1,
        num_heads: 1,
        num_kv_heads: 1,
        q_seq: s,
        kv_seq: s,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0),
        softcap: None,
        causal: true,
        past_seq: 0,
        causal_fill: f32::MIN,
    };
    let mut y = vec![0.0f32; s * dv];
    sdpa_f32_scalar(&t, &cfg, &NoBias, &NoMask, &mut y, None);
    // Query 0 attends only key 0 → exactly V row 0.
    assert!((y[0] - 10.0).abs() < 1e-6 && (y[1] - 20.0).abs() < 1e-6);
}

#[test]
fn gqa_head_sharing_reads_grouped_kv() {
    // 2 query heads, 1 kv head: both query heads must read the same kv head.
    let (s, dh, dv) = (1usize, 2usize, 2usize);
    let q = vec![1.0f32, 0.0, /*h1*/ 0.0, 1.0];
    let k = vec![1.0f32, 1.0]; // single kv head, single key
    let v = vec![5.0f32, 7.0];
    let t = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 1,
        num_heads: 2,
        num_kv_heads: 1,
        q_seq: s,
        kv_seq: s,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::MIN,
    };
    let mut y = vec![0.0f32; 2 * s * dv];
    sdpa_f32_scalar(&t, &cfg, &NoBias, &NoMask, &mut y, None);
    // Single key → softmax is 1.0 → both heads output V row 0.
    for h in 0..2 {
        assert!((y[h * dv] - 5.0).abs() < 1e-6 && (y[h * dv + 1] - 7.0).abs() < 1e-6);
    }
}

#[test]
fn splitsqrt_scale_equivalent_to_postdot_for_moderate_values() {
    // √scale-on-operands and scale-on-dot agree closely for moderate mags.
    let (s, dh, dv) = (2usize, 3usize, 2usize);
    let q: Vec<f32> = (0..s * dh).map(|x| (x as f32) * 0.3).collect();
    let k: Vec<f32> = (0..s * dh).map(|x| (x as f32) * 0.2 - 0.1).collect();
    let v: Vec<f32> = (0..s * dv).map(|x| (x as f32) * 0.5).collect();
    let scale = 1.0 / (dh as f32).sqrt();
    let base = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch: 1,
        num_heads: 1,
        num_kv_heads: 1,
        q_seq: s,
        kv_seq: s,
        head_size: dh,
        v_head_size: dv,
    };
    let mut y_post = vec![0.0f32; s * dv];
    sdpa_f32_scalar(
        &base,
        &SdpaConfig {
            scale: ScaleMode::PostDot(scale),
            softcap: None,
            causal: false,
            past_seq: 0,
            causal_fill: f32::MIN,
        },
        &NoBias,
        &NoMask,
        &mut y_post,
        None,
    );
    let mut y_split = vec![0.0f32; s * dv];
    sdpa_f32_scalar(
        &base,
        &SdpaConfig {
            scale: ScaleMode::SplitSqrt(scale),
            softcap: None,
            causal: false,
            past_seq: 0,
            causal_fill: f32::MIN,
        },
        &NoBias,
        &NoMask,
        &mut y_split,
        None,
    );
    for (a, b) in y_post.iter().zip(y_split.iter()) {
        assert!((a - b).abs() < 1e-5, "post {y_post:?} split {y_split:?}");
    }
}

/// The SIMD SDPA path must agree with the scalar oracle (and with an f64
/// reference) across GQA / causal / softcap / bias / mask / fully-masked
/// cases. Runs on aarch64 *and* x86, since both dispatch to `sdpa_f32_simd`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_simd_matches_scalar_and_f64_reference_on_decode_shapes() {
    struct Case {
        name: &'static str,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        q_seq: usize,
        kv_seq: usize,
        head_size: usize,
        v_head_size: usize,
        magnitude: f32,
        cfg: SdpaConfig,
        use_bias: bool,
        use_mask: bool,
        fully_masked_query: Option<usize>,
    }

    let cases = [
        Case {
            name: "qwen-style-decode-gqa",
            batch: 1,
            num_heads: 14,
            num_kv_heads: 2,
            q_seq: 1,
            kv_seq: 257,
            head_size: 64,
            v_head_size: 64,
            magnitude: 0.75,
            cfg: SdpaConfig {
                scale: ScaleMode::PostDot(1.0 / 8.0),
                softcap: None,
                causal: false,
                past_seq: 256,
                causal_fill: f32::MIN,
            },
            use_bias: false,
            use_mask: false,
            fully_masked_query: None,
        },
        Case {
            name: "odd-dh-dv-tail-masked",
            batch: 1,
            num_heads: 8,
            num_kv_heads: 2,
            q_seq: 3,
            kv_seq: 129,
            head_size: 133,
            v_head_size: 65,
            magnitude: 0.5,
            cfg: SdpaConfig {
                scale: ScaleMode::SplitSqrt(1.0 / 133.0_f32.sqrt()),
                softcap: Some(7.5),
                causal: true,
                past_seq: 126,
                causal_fill: f32::NEG_INFINITY,
            },
            use_bias: true,
            use_mask: true,
            fully_masked_query: Some(2),
        },
        Case {
            name: "large-score-softmax-stability",
            batch: 1,
            num_heads: 4,
            num_kv_heads: 1,
            q_seq: 2,
            kv_seq: 33,
            head_size: 65,
            v_head_size: 17,
            magnitude: 48.0,
            cfg: SdpaConfig {
                scale: ScaleMode::PostDot(1.0),
                softcap: None,
                causal: false,
                past_seq: 0,
                causal_fill: f32::NEG_INFINITY,
            },
            use_bias: true,
            use_mask: true,
            fully_masked_query: None,
        },
    ];

    for case in cases {
        let q_len = case.batch * case.num_heads * case.q_seq * case.head_size;
        let k_len = case.batch * case.num_kv_heads * case.kv_seq * case.head_size;
        let v_len = case.batch * case.num_kv_heads * case.kv_seq * case.v_head_size;
        let y_len = case.batch * case.num_heads * case.q_seq * case.v_head_size;
        let q = deterministic_values(q_len, 0x1000 + q_len as u64, case.magnitude);
        let k = deterministic_values(k_len, 0x2000 + k_len as u64, case.magnitude);
        let v = deterministic_values(v_len, 0x3000 + v_len as u64, 0.75);
        let tensors = SdpaTensors {
            q: &q,
            k: &k,
            v: &v,
            batch: case.batch,
            num_heads: case.num_heads,
            num_kv_heads: case.num_kv_heads,
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
            head_size: case.head_size,
            v_head_size: case.v_head_size,
        };
        let bias = PatternBias {
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
        };
        let mask = PatternMask {
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
            fully_masked_query: case.fully_masked_query,
        };
        let bias_ref: &dyn AttnBias = if case.use_bias { &bias } else { &NoBias };
        let mask_ref: &dyn KeyMask = if case.use_mask { &mask } else { &NoMask };
        let mut scalar = vec![f32::NAN; y_len];
        let mut simd = vec![f32::NAN; y_len];
        sdpa_f32_scalar(&tensors, &case.cfg, bias_ref, mask_ref, &mut scalar, None);
        sdpa_f32_simd(&tensors, &case.cfg, bias_ref, mask_ref, &mut simd);
        let f64_ref = sdpa_f64_reference(&tensors, &case.cfg, bias_ref, mask_ref);

        let mut max_scalar_abs = 0.0f32;
        let mut max_f64_abs = 0.0f32;
        let mut max_scalar_rel = 0.0f32;
        for ((&got, &scalar), &f64_value) in simd.iter().zip(&scalar).zip(&f64_ref) {
            assert!(got.is_finite(), "{} produced non-finite output", case.name);
            let scalar_abs = (got - scalar).abs();
            let f64_abs = (got - f64_value).abs();
            max_scalar_abs = max_scalar_abs.max(scalar_abs);
            max_f64_abs = max_f64_abs.max(f64_abs);
            max_scalar_rel = max_scalar_rel.max(scalar_abs / scalar.abs().max(1e-4));
        }
        // The SIMD path reduces through independent accumulators while the
        // scalar reference is a single sequential chain, so exact parity is
        // not expected. The
        // bound is still tight enough to catch dropped tail lanes, missing
        // max subtraction, and accumulator corruption; guard-break probes
        // for those fail.
        assert!(
            max_scalar_abs <= 5e-4 && max_scalar_rel <= 2e-3,
            "{}: simd vs scalar max_abs={max_scalar_abs:e} max_rel={max_scalar_rel:e}",
            case.name
        );
        assert!(
            max_f64_abs <= 1e-3,
            "{}: simd vs f64 max_abs={max_f64_abs:e}",
            case.name
        );
    }
}
