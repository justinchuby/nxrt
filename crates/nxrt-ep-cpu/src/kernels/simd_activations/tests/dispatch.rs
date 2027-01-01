use super::*;

#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
#[test]
fn baseline_dispatch_covers_every_activation_including_partial_rows() {
    // A fresh thread keeps this override local even on AVX2 CI hosts.
    std::thread::spawn(|| {
        FORCE_BASELINE.set(true);
        type Kernel = fn(&[f32], &mut [f32]);
        let full: &[Kernel] = &[
            tanh_f32_slice,
            sigmoid_f32_slice,
            exp_f32_slice,
            erf_f32_slice,
            erf_gelu_f32_slice,
            tanh_gelu_f32_slice,
            log_f32_slice,
            mish_f32_slice,
            softplus_f32_slice,
            sin_f32_slice,
            cos_f32_slice,
            |x, y| selu_f32_slice(x, y, 1.67, 1.05),
            |x, y| elu_f32_slice(x, y, 0.5),
            |x, y| celu_f32_slice(x, y, -2.),
            |x, y| quick_gelu_f32_slice(x, y, 1.7),
            |x, y| swish_f32_slice(x, y, -0.5),
            |x, y| erf_gelu_bias_f32_slice(x, &[0.25; 7], 7, y),
            |x, y| tanh_gelu_bias_f32_slice(x, &[0.25; 7], 7, y),
        ];
        let exact: &[Kernel] = &[
            sqrt_f32_slice,
            neg_f32_slice,
            abs_f32_slice,
            reciprocal_f32_slice,
            floor_f32_slice,
            ceil_f32_slice,
            round_ties_even_f32_slice,
            sign_f32_slice,
            softsign_f32_slice,
            |x, y| leaky_relu_f32_slice(x, y, 0.25),
            hard_swish_f32_slice,
            |x, y| hard_sigmoid_f32_slice(x, y, 0.2, 0.5),
            |x, y| thresholded_relu_f32_slice(x, y, 1.0),
        ];
        for (padded, ops) in [(true, full), (false, exact)] {
            for (id, kernel) in ops.iter().enumerate() {
                for n in [1, 3, 4, 17, 66, 67] {
                    BASELINE_LANES.set(0);
                    let mut dst = [-123.0; 69];
                    kernel(&[0.5; 67][..n], &mut dst[1..=n]);
                    assert_eq!(
                        BASELINE_LANES.get(),
                        if padded { n } else { n / 4 * 4 },
                        "padded={padded} op={id} n={n}"
                    );
                    assert_eq!((dst[0], dst[n + 1]), (-123., -123.));
                    assert!(dst[1..=n].iter().all(|v| v.is_finite() && *v != -123.));
                }
            }
        }
    })
    .join()
    .unwrap();
}

#[test]
fn swish_preserves_unpinned_limits_and_negative_tail() {
    let x = [
        f32::NEG_INFINITY,
        -2e38,
        -0.,
        0.,
        0.25,
        2.,
        f32::INFINITY,
        f32::NAN,
        -4.,
    ];
    let mut y = [0.; 9];
    for a in [-1., 0., 1e-37, 1.] {
        swish_f32_slice(&x, &mut y, a);
        for (&v, &out) in x.iter().zip(&y) {
            let z = f64::from(a * v);
            let expected = v * (1. / (1. + (-z).exp())) as f32;
            if expected.is_nan() {
                assert!(out.is_nan());
            } else if expected == 0. || !expected.is_finite() {
                assert_eq!(out.to_bits(), expected.to_bits());
            } else {
                assert!(
                    (out - expected).abs() <= expected.abs() * 2e-6,
                    "{a} {v} {out} {expected}"
                );
            }
        }
    }
}

#[cfg(not(any(miri, feature = "scalar-fallback")))]
#[test]
#[should_panic(expected = "activation missed SIMD")]
fn reject_whole_scalar_vector() {
    for tail in 0..4 {
        super::super::check_scalar_tail(tail);
    }
    super::super::check_scalar_tail(4);
}

#[test]
fn tanh_dense_sweep_matches_f64_reference() {
    let extra = [
        -9.0,
        9.0,
        (-9.0f32).next_down(),
        9.0f32.next_up(),
        (-9.0f32).next_up(),
        9.0f32.next_down(),
        1e-3,
        -1e-3,
    ];
    let x = grid(-14.0, 14.0, 400_003, &extra);
    let mut out = vec![0.0f32; x.len()];
    tanh_f32_slice(&x, &mut out);
    let worst = check(&x, &out, tanh_ref, TANH_BOUND, "tanh");
    eprintln!("tanh worst scaled error: {worst:e}");
}

#[test]
fn sigmoid_dense_sweep_matches_f64_reference() {
    let extra = [
        -18.0,
        18.0,
        (-18.0f32).next_down(),
        18.0f32.next_up(),
        (-18.0f32).next_up(),
        18.0f32.next_down(),
    ];
    let x = grid(-26.0, 26.0, 400_003, &extra);
    let mut out = vec![0.0f32; x.len()];
    sigmoid_f32_slice(&x, &mut out);
    let worst = check(&x, &out, sigmoid_ref, SIGMOID_BOUND, "sigmoid");
    eprintln!("sigmoid worst scaled error: {worst:e}");
}

#[test]
fn tanh_gelu_dense_sweep_matches_f64_reference() {
    let x = grid(-25.0, 25.0, 400_003, &[]);
    let mut out = vec![0.0f32; x.len()];
    tanh_gelu_f32_slice(&x, &mut out);
    let worst = check(&x, &out, tanh_gelu_ref, GELU_BOUND, "tanh_gelu");
    eprintln!("tanh_gelu worst scaled error: {worst:e}");
}

#[test]
fn quick_gelu_dense_sweep_matches_f64_reference() {
    for alpha in [1.0f32, 1.702, 0.5, -1.0, 2.0] {
        let x = grid(-25.0, 25.0, 200_003, &[]);
        let mut out = vec![0.0f32; x.len()];
        quick_gelu_f32_slice(&x, &mut out, alpha);
        // The sigmoid argument is `alpha * x`, so the error scales with
        // `|x|` only after accounting for the extra `alpha` factor.
        let bound = GELU_BOUND * f64::from(alpha.abs()).max(1.0);
        let worst = check(&x, &out, |v| quick_gelu_ref(v, alpha), bound, "quick_gelu");
        eprintln!("quick_gelu(alpha={alpha}) worst scaled error: {worst:e}");
    }
}

#[test]
fn erf_dense_sweep_matches_f64_reference() {
    // Both sides of the 0.921875 branch split, both sides of the 3.925
    // saturation clamp, and the near-zero region where the small
    // polynomial's leading term dominates.
    let extra = [
        0.921875,
        -0.921875,
        0.921875f32.next_up(),
        0.921875f32.next_down(),
        (-0.921875f32).next_up(),
        (-0.921875f32).next_down(),
        3.925,
        -3.925,
        3.925f32.next_up(),
        3.925f32.next_down(),
        1e-7,
        -1e-7,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ];
    let x = grid(-6.0, 6.0, 400_003, &extra);
    let mut out = vec![0.0f32; x.len()];
    erf_f32_slice(&x, &mut out);
    let worst = check(&x, &out, erf_ref, ERF_BOUND, "erf");
    eprintln!("erf worst scaled error: {worst:e}");
}

/// The interesting band is `|x| <= 1`, where `erf` is steep and the small
/// polynomial runs; sample it far more densely than the wide sweep can.
/// `erf`'s two on-path polynomials are evaluated by Estrin's scheme, which
/// reassociates them, so the guard that the reassociation did not cost
/// accuracy has to be tighter than `ERF_BOUND` — that bound carries five
/// times the slack the kernel actually uses, so a reassociation four times
/// worse would still pass it.
///
/// Both the Horner and the Estrin evaluation reach a worst scaled error of
/// exactly `2^-24` over this sweep, i.e. half an ulp, which is the best a
/// correctly-rounded `f32` result can do. Pinning the *worst* case here
/// means a regrouping that widens it fails, instead of being absorbed by
/// `ERF_BOUND`. (Individual points do move: Estrin differs from Horner by
/// one ulp at some two thousand of these inputs. It is the envelope that
/// must not grow.)
///
/// Calls `erf_avx2` rather than `erf_f32_slice` on purpose. The slice entry
/// point dispatches to the scalar `libm` path when AVX2 is missing, which
/// would exercise an implementation with no Estrin at all. Naming the kernel
/// means the assertion is about the code the doc comment describes.
#[test]
#[cfg(target_arch = "x86_64")]
fn erf_reassociation_costs_no_accuracy() {
    if !vector_path_available() {
        return;
    }
    let x = grid(-6.0, 6.0, 400_003, &[]);
    let mut out = vec![0.0f32; x.len()];
    // SAFETY: guarded by the runtime AVX2+FMA detection above.
    unsafe { erf_avx2(&x, &mut out) };
    check(&x, &out, erf_ref, 5.97e-8, "erf reassociation");
}

#[test]
fn erf_dense_sweep_near_origin() {
    let x = grid(-1.5, 1.5, 400_003, &[]);
    let mut out = vec![0.0f32; x.len()];
    erf_f32_slice(&x, &mut out);
    let worst = check(&x, &out, erf_ref, ERF_BOUND, "erf near origin");
    eprintln!("erf near-origin worst scaled error: {worst:e}");
}

#[test]
fn erf_gelu_dense_sweep_matches_f64_reference() {
    let x = grid(-25.0, 25.0, 400_003, &[]);
    let mut out = vec![0.0f32; x.len()];
    erf_gelu_f32_slice(&x, &mut out);
    let worst = check(&x, &out, erf_gelu_ref, ERF_GELU_BOUND, "erf_gelu");
    eprintln!("erf_gelu worst scaled error: {worst:e}");
}

/// `erf` saturates to exactly `±1` in `f32` well before the `3.925` clamp,
/// so the clamp must not be observable: every input past it has to return
/// exactly `±1.0`, not `1.0 - epsilon`.
#[test]
fn erf_saturates_to_exactly_one_past_the_clamp() {
    let mut x: Vec<f32> = vec![0.0; PAD];
    x.extend([
        3.925,
        3.93,
        4.0,
        5.0,
        10.0,
        1e10,
        f32::MAX,
        f32::INFINITY,
        -3.925,
        -3.93,
        -4.0,
        -5.0,
        -10.0,
        -1e10,
        f32::MIN,
        f32::NEG_INFINITY,
    ]);
    let mut out = vec![0.0f32; x.len()];
    erf_f32_slice(&x, &mut out);
    for (&v, &r) in x[PAD..].iter().zip(&out[PAD..]) {
        let want = if v > 0.0 { 1.0f32 } else { -1.0f32 };
        assert_eq!(
            r, want,
            "erf({v}) = {r}, expected exactly {want} (saturation is not exact)"
        );
    }
}
