use super::*;

/// The scalar tail and the 8-lane body must agree, or a tensor's results
/// would depend on its length modulo 8. `map_ps` routes the tail through
/// the same kernel via a masked load/store, so this asserts bit equality
/// rather than a tolerance.
#[test]
fn erf_tail_lanes_match_the_vector_body() {
    if !vector_path_available() {
        return;
    }
    let full: Vec<f32> = (0..SIMD_MIN_LEN + 8)
        .map(|i| -4.0 + 8.0 * (i as f32) / 39.0)
        .collect();
    let mut want = vec![0.0f32; full.len()];
    erf_f32_slice(&full, &mut want);
    for len in SIMD_MIN_LEN..full.len() {
        let mut got = vec![0.0f32; len];
        erf_f32_slice(&full[..len], &mut got);
        assert_eq!(got, want[..len], "erf length {len} disagrees with the body");
    }
}

/// `sqrt` is not an approximation: the AVX2 body, the scalar tail and a
/// plain `f32::sqrt` must agree **bit for bit** on every input, including
/// the ones where a "fast" reciprocal-sqrt implementation would not. Every
/// length in `0..=64` is covered so the 8-wide body and the masked tail are
/// both exercised at every offset, and lengths below `SIMD_MIN_LEN` prove
/// the scalar dispatch arm agrees too. Negative inputs are interleaved so
/// the NaN-producing lanes run through the vector body as well, not only
/// through `sqrt_special_values`.
#[test]
fn sqrt_is_bit_identical_to_scalar_at_every_length() {
    let base: Vec<f32> = (0..64)
        .map(|i| {
            // A spread that includes exact squares, non-squares, subnormals
            // and values whose sqrt is not representable.
            let v = match i % 8 {
                0 => i as f32,
                1 => 1.0 / (i as f32 + 1.0),
                2 => (i as f32) * 1e-30,
                3 => (i as f32) * 1e30,
                4 => f32::from_bits(i as u32 + 1), // subnormals
                5 => (i * i) as f32,
                6 => 2.0f32.powi(i - 32),
                _ => (i as f32) + 0.5,
            };
            // Every third lane is negative, so the vector body has to
            // produce NaN in arbitrary lane positions.
            if i % 3 == 1 { -v } else { v }
        })
        .collect();
    for len in 0..=64usize {
        let x = &base[..len];
        let mut got = vec![0.0f32; len];
        sqrt_f32_slice(x, &mut got);
        for (i, (&g, &v)) in got.iter().zip(x).enumerate() {
            assert_eq!(
                g.to_bits(),
                v.sqrt().to_bits(),
                "sqrt mismatch at len={len} index={i} input={v:e}"
            );
        }
    }
}

#[test]
fn log_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, std::f32::consts::E, 0.5]);
    let mut o = vec![0.0f32; x.len()];
    log_f32_slice(&x, &mut o);
    assert!(o[PAD].is_nan(), "log(-Inf) is NaN");
    assert_eq!(o[PAD + 1], f32::NEG_INFINITY, "log(-0) is -Inf");
    assert_eq!(o[PAD + 2], f32::NEG_INFINITY, "log(+0) is -Inf");
    assert_eq!(o[PAD + 3], f32::INFINITY, "log(+Inf) is +Inf");
    assert!(o[PAD + 4].is_nan(), "log(NaN)");
    assert!(o[PAD + 5].is_nan(), "log(-MAX) is NaN");
    assert!(log_err(o[PAD + 6], f32::MAX.ln()) <= LOG_BOUND);
    assert!(o[PAD + 7].is_nan(), "log(-1e30) is NaN");
    assert!(log_err(o[PAD + 8], 1e30f32.ln()) <= LOG_BOUND);
    assert_eq!(o[x.len() - 3], 0.0, "log(1) is exactly 0");
    assert!(log_err(o[x.len() - 2], 1.0) <= LOG_BOUND, "log(e) is 1");
    assert!(log_err(o[x.len() - 1], 0.5f32.ln()) <= LOG_BOUND);
}

/// The vector path must not flush subnormals: it scales them into the
/// normal range instead, so the whole subnormal decade stays accurate.
#[test]
fn log_handles_subnormals() {
    let mut x = vec![0.0f32; PAD];
    x.extend_from_slice(&[
        f32::from_bits(1),
        f32::from_bits(2),
        f32::from_bits(0x0000_0f00),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
    ]);
    let mut o = vec![0.0f32; x.len()];
    log_f32_slice(&x, &mut o);
    for (&xi, &got) in x[PAD..].iter().zip(&o[PAD..]) {
        let want = xi.ln();
        assert!(
            got.is_finite(),
            "log({xi:e}) returned {got}, so a subnormal was flushed"
        );
        let e = log_err(got, want);
        assert!(e <= LOG_BOUND, "log({xi:e}): {got} vs {want}, err {e:e}");
    }
}

#[test]
fn log_dense_sweep_matches_scalar() {
    let x = log_sweep_inputs();
    let mut o = vec![0.0f32; x.len()];

    #[cfg(target_arch = "x86_64")]
    let simd_exercised = if vector_path_available() {
        // SAFETY: guarded by the runtime AVX2+FMA detection above. Calling
        // the kernel directly keeps this a SIMD-vs-scalar test even if the
        // public dispatch policy changes.
        unsafe { log_avx2(&x, &mut o) };
        true
    } else {
        log_f32_slice(&x, &mut o);
        !cfg!(miri)
    };
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    let simd_exercised = if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by the runtime NEON detection above.
        unsafe { four::log(&x, &mut o) };
        true
    } else {
        log_f32_slice(&x, &mut o);
        false
    };
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri)))))]
    let simd_exercised = {
        log_f32_slice(&x, &mut o);
        cfg!(all(target_arch = "x86", target_feature = "sse2", not(miri)))
    };

    let (checked, worst) = check_log_sweep(&x, &o);
    assert_eq!(checked, x.len(), "sweep did not exercise every sample");
    assert!(checked > 0, "sweep did not exercise anything");
    if simd_exercised {
        assert!(
            worst > 0.0,
            "SIMD sweep unexpectedly matched scalar at every sample"
        );
    } else {
        // Portable targets dispatch Log to the exact scalar
        // implementation, so zero error is expected rather than evidence
        // that the sweep accepted no samples.
        assert_eq!(worst, 0.0);
    }
}

/// Keep the shared sweep suitable
/// for a four-lane NEON implementation and verify that independently on
/// hosts where the ARM dispatch cannot be executed.
#[test]
fn log_sweep_generates_full_arm_vector_batches() {
    const ARM_F32_LANES: usize = 4;
    let x = log_sweep_inputs();
    let full_batches = x.as_chunks::<ARM_F32_LANES>().0;
    let covered = full_batches.len() * ARM_F32_LANES;

    assert!(covered > 0, "ARM sweep did not generate a full SIMD batch");
    assert!(
        x[..covered].iter().all(|v| v.is_finite() && *v > 0.0),
        "ARM sweep generated values outside log's scalar/SIMD domain"
    );
    assert!(
        x[..covered].iter().any(|v| *v < 1.0) && x[..covered].iter().any(|v| *v > 1.0),
        "ARM sweep did not cover both signs of the log result"
    );
    for batch in x[..covered].as_chunks::<ARM_F32_LANES>().0 {
        for &value in batch {
            assert!(
                value.ln().is_finite(),
                "ARM sweep produced an unusable sample"
            );
        }
    }
}

/// The four activations that moved off the generic scalar path together.
///
/// Each one is checked at every special value *and* through the scalar
/// branch, because a slice shorter than `SIMD_MIN_LEN` (or any host
/// without AVX2) reaches a different function than the one the vector
/// tests exercise, and the two must not be distinguishable.
#[test]
fn leaky_relu_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    leaky_relu_f32_slice(&x, &mut o, 0.125);
    assert_eq!(o[PAD], f32::NEG_INFINITY, "leaky(-Inf)");
    assert_eq!(o[PAD + 1].to_bits(), 0x8000_0000, "leaky(-0) stays -0");
    assert_eq!(o[PAD + 2].to_bits(), 0, "leaky(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "leaky(+Inf)");
    assert!(o[PAD + 4].is_nan(), "leaky(NaN)");
    assert_eq!(o[PAD + 5], -f32::MAX * 0.125, "leaky(-MAX)");
    assert_eq!(o[PAD + 6], f32::MAX, "leaky(MAX)");
    assert_eq!(o[x.len() - 1], 0.25, "leaky(0.25)");
    assert_eq!(o[x.len() - 2], -0.125, "leaky(-1)");
}

#[test]
fn hard_sigmoid_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    hard_sigmoid_f32_slice(&x, &mut o, 0.2, 0.5);
    assert_eq!(o[PAD], 0.0, "hard_sigmoid(-Inf) clamps to 0");
    assert_eq!(o[PAD + 1], 0.5, "hard_sigmoid(-0) = beta");
    assert_eq!(o[PAD + 2], 0.5, "hard_sigmoid(+0) = beta");
    assert_eq!(o[PAD + 3], 1.0, "hard_sigmoid(+Inf) clamps to 1");
    // `minps`/`maxps` return their *second* operand when either is
    // unordered, so a NaN here means the constants are on the correct side
    // of both clamps. Written the other way round this is 0.
    assert!(o[PAD + 4].is_nan(), "hard_sigmoid(NaN) stays NaN");
    assert_eq!(o[PAD + 5], 0.0, "hard_sigmoid(-MAX)");
    assert_eq!(o[PAD + 6], 1.0, "hard_sigmoid(MAX)");
    for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
        let want = hard_sigmoid_scalar(xi, 0.2, 0.5);
        assert!((got - want).abs() <= 1e-7, "hard_sigmoid({xi}) = {got}");
    }

    // Cancellation case where FMA vs separate mul+add flips 0.0 to 1.0:
    // scalar and vector paths must agree on both sides of SIMD_MIN_LEN.
    let alpha = 100_000_024.0f32;
    let beta = -150_000_032.0f32;
    let short = [1.5f32; 4];
    let long = [1.5f32; SIMD_MIN_LEN + 5];
    let mut out_short = [0.0f32; 4];
    let mut out_long = [0.0f32; SIMD_MIN_LEN + 5];
    hard_sigmoid_f32_slice(&short, &mut out_short, alpha, beta);
    hard_sigmoid_f32_slice(&long, &mut out_long, alpha, beta);
    let want = hard_sigmoid_scalar(1.5, alpha, beta);
    assert_eq!(out_short[0].to_bits(), want.to_bits());
    assert!(out_long.iter().all(|&v| v.to_bits() == want.to_bits()));
}

#[test]
fn thresholded_relu_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    thresholded_relu_f32_slice(&x, &mut o, 0.5);
    assert_eq!(o[PAD], 0.0, "thresholded(-Inf)");
    assert_eq!(o[PAD + 1], 0.0, "thresholded(-0)");
    assert_eq!(o[PAD + 2], 0.0, "thresholded(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "thresholded(+Inf)");
    // The output is decided by an ordered compare, which NaN loses: 0 is
    // the right answer here, not a lost NaN.
    assert_eq!(o[PAD + 4], 0.0, "thresholded(NaN) is 0, by the compare");
    assert_eq!(o[PAD + 5], 0.0, "thresholded(-MAX)");
    assert_eq!(o[PAD + 6], f32::MAX, "thresholded(MAX)");
    assert_eq!(o[x.len() - 3], 1.0, "thresholded(1) > alpha passes");
    assert_eq!(o[x.len() - 1], 0.0, "thresholded(0.25) < alpha clears");
}

#[test]
fn selu_special_values() {
    const A: f32 = 1.673_263_2;
    const G: f32 = 1.050_701;
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    selu_f32_slice(&x, &mut o, A, G);
    assert_eq!(o[PAD], -G * A, "selu(-Inf) saturates at -gamma*alpha");
    // Both zeros take the exponential branch, where `exp(x) - 1` erases the
    // sign -- and ORT's kernel does the same. Pinned in both directions so
    // a future rewrite cannot quietly reintroduce `exp_m1`'s `-0`.
    assert_eq!(o[PAD + 1].to_bits(), 0, "selu(-0) is +0, as in ORT");
    assert_eq!(o[PAD + 2].to_bits(), 0, "selu(+0)");
    assert_eq!(
        selu_scalar(-0.0, A, G).to_bits(),
        0,
        "scalar selu(-0) is +0"
    );
    assert_eq!(o[PAD + 3], f32::INFINITY, "selu(+Inf)");
    assert!(o[PAD + 4].is_nan(), "selu(NaN)");
    assert_eq!(o[PAD + 5], -G * A, "selu(-MAX) saturates");
    assert_eq!(o[PAD + 6], f32::MAX * G, "selu(MAX)");
    // `+Inf` and `MAX` cannot tell the two branches apart -- `alpha > 1`, so
    // the exponential branch overflows to `+Inf` there too. `1e30` can:
    // the identity branch is finite, the exponential branch is not.
    assert_eq!(o[PAD + 7], -G * A, "selu(-1e30) saturates");
    assert_eq!(o[PAD + 8], 1e30 * G, "selu(1e30) takes the identity branch");
    for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
        let want = selu_scalar(xi, A, G);
        let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
        assert!(e <= 4e-7, "selu({xi}) = {got}, want {want}");
    }
}

/// Scalar branch versus vector branch, bit for bit, for all four.
#[test]
fn scalar_paths_agree_with_the_vector_paths() {
    let specials = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        -1.0,
        1.0,
        -90.0,
        0.25,
    ];
    assert!(
        specials.len() < SIMD_MIN_LEN,
        "the short slice must be short enough to take the scalar path"
    );
    let mut long_in = vec![0.0f32; PAD];
    long_in.extend_from_slice(&specials);

    let compare = |name: &str, run: &dyn Fn(&[f32], &mut [f32])| {
        let mut short_out = vec![0.0f32; specials.len()];
        run(&specials, &mut short_out);
        let mut long_out = vec![0.0f32; long_in.len()];
        run(&long_in, &mut long_out);
        for (i, &x) in specials.iter().enumerate() {
            let scalar = short_out[i];
            let vector = long_out[PAD + i];
            assert_eq!(
                scalar.is_nan(),
                vector.is_nan(),
                "{name}({x}): scalar {scalar}, vector {vector}"
            );
            if !scalar.is_nan() {
                assert_eq!(
                    scalar.to_bits(),
                    vector.to_bits(),
                    "{name}({x}): scalar {scalar}, vector {vector}"
                );
            }
        }
    };

    for alpha in [0.01f32, 0.125, 1.0, 2.5] {
        compare("leaky_relu", &|i, o| leaky_relu_f32_slice(i, o, alpha));
        compare("thresholded_relu", &|i, o| {
            thresholded_relu_f32_slice(i, o, alpha)
        });
        let mut selu = vec![0.0; long_in.len()];
        selu_f32_slice(&long_in, &mut selu, alpha, 1.050_701);
        for (&x, &got) in specials.iter().zip(&selu[PAD..]) {
            let expected = selu_scalar(x, alpha, 1.050_701);
            assert!(got.is_nan() && expected.is_nan() || got.to_bits() == expected.to_bits());
        }
        for beta in [0.0f32, 0.5, 1.0] {
            compare("hard_sigmoid", &|i, o| {
                hard_sigmoid_f32_slice(i, o, alpha, beta)
            });
        }
    }
}

#[test]
fn dense_sweeps_match_the_scalars() {
    let x = grid(-90.0, 90.0, 20_003, &[]);
    let mut o = vec![0.0f32; x.len()];

    for alpha in [0.01f32, 0.125, 1.0, 2.5] {
        leaky_relu_f32_slice(&x, &mut o, alpha);
        for (&xi, &got) in x.iter().zip(&o) {
            assert_eq!(
                got.to_bits(),
                leaky_relu_scalar(xi, alpha).to_bits(),
                "leaky_relu({xi}, {alpha}) is exact, so it must be bit-identical"
            );
        }

        thresholded_relu_f32_slice(&x, &mut o, alpha);
        for (&xi, &got) in x.iter().zip(&o) {
            assert_eq!(
                got.to_bits(),
                thresholded_relu_scalar(xi, alpha).to_bits(),
                "thresholded_relu({xi}, {alpha}) is exact"
            );
        }

        hard_sigmoid_f32_slice(&x, &mut o, alpha, 0.5);
        for (&xi, &got) in x.iter().zip(&o) {
            let want = hard_sigmoid_scalar(xi, alpha, 0.5);
            // FMA in the vector path against a rounded multiply-then-add in
            // the scalar one: equal to within one rounding of the product,
            // not bit-identical.
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= 1e-7,
                "hard_sigmoid({xi}, {alpha}) = {got}, want {want}"
            );
        }

        selu_f32_slice(&x, &mut o, alpha, 1.050_701);
        for (&xi, &got) in x.iter().zip(&o) {
            let want = selu_scalar(xi, alpha, 1.050_701);
            let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
            assert!(
                e <= 4e-7 * f64::from(alpha).max(1.0),
                "selu({xi}, {alpha}) = {got}, want {want}"
            );
        }
    }
}
