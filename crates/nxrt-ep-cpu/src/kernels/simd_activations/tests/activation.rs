use super::*;

#[test]
fn elu_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    elu_f32_slice(&x, &mut o, 1.0);
    // exp(-Inf) - 1 = -1, so Elu saturates at -alpha rather than diverging.
    assert_eq!(o[PAD], -1.0, "elu(-Inf)");
    // `x < 0` is false at -0, so -0 is passed through with its sign intact.
    // This is where Elu and Celu part company: Celu's formula ends in an
    // addition that destroys the sign, Elu's is a select that keeps it.
    assert_eq!(o[PAD + 1].to_bits(), 0x8000_0000, "elu(-0) stays -0");
    assert_eq!(
        elu_scalar(-0.0, 1.0).to_bits(),
        0x8000_0000,
        "scalar elu(-0)"
    );
    assert_eq!(o[PAD + 2].to_bits(), 0, "elu(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "elu(+Inf)");
    // NaN answers false to an ordered `<`, so it takes the identity lane.
    assert!(o[PAD + 4].is_nan(), "elu(NaN)");
    assert_eq!(o[PAD + 5], -1.0, "elu(-MAX) saturates to -alpha");
    assert_eq!(o[PAD + 6], f32::MAX, "elu(MAX)");
    assert_eq!(o[PAD + 7], -1.0, "elu(-1e30)");
    assert_eq!(o[PAD + 8], 1e30, "elu(1e30)");
    for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
        let want = elu_scalar(xi, 1.0);
        assert!(
            (f64::from(got) - f64::from(want)).abs() <= 4e-7,
            "elu({xi}) = {got}, want {want}"
        );
    }
}

// Exercise the fallback directly even on hosts that vectorize short slices.
#[test]
fn elu_scalar_path_agrees_with_the_vector_path() {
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
    for alpha in [0.25f32, 1.0, 2.0, 7.5] {
        let short_out = specials.map(|x| elu_scalar(x, alpha));

        let mut long = vec![0.0f32; PAD];
        long.extend_from_slice(&specials);
        let mut long_out = vec![0.0f32; long.len()];
        elu_f32_slice(&long, &mut long_out, alpha);

        for (i, &x) in specials.iter().enumerate() {
            let scalar = short_out[i];
            let vector = long_out[PAD + i];
            assert_eq!(
                scalar.is_nan(),
                vector.is_nan(),
                "elu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
            );
            if !scalar.is_nan() {
                assert_eq!(
                    scalar.to_bits(),
                    vector.to_bits(),
                    "elu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                );
            }
        }
    }
}

#[test]
fn elu_matches_scalar_across_alphas() {
    let x = grid(-90.0, 90.0, 20_003, &[]);
    let mut o = vec![0.0f32; x.len()];
    for alpha in [0.25f32, 0.5, 1.0, 2.0, 7.5] {
        elu_f32_slice(&x, &mut o, alpha);
        for (&xi, &got) in x.iter().zip(&o) {
            let want = elu_scalar(xi, alpha);
            let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
            // As in Celu, alpha multiplies exp's rounding error directly.
            let bound = 4e-7 * f64::from(alpha).max(1.0);
            assert!(e <= bound, "elu({xi}, alpha={alpha}) = {got}, want {want}");
        }
    }
}

#[test]
fn celu_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.25]);
    let mut o = vec![0.0f32; x.len()];
    celu_f32_slice(&x, &mut o, 1.0);
    // Celu(-Inf) = 0 + min(0, 1*(exp(-Inf)-1)) = -1.
    assert_eq!(o[PAD], -1.0, "celu(-Inf)");
    // Celu(x) = max(0, x) + min(0, alpha * (exp(x / alpha) - 1)). At x = -0
    // both terms are zero, and IEEE-754 round-to-nearest addition of two
    // zeros yields -0 only when *both* are -0. Here the right-hand term is
    // exp(-0) - 1 = +0, so the sign is destroyed by the formula itself --
    // for the scalar reference and for ORT exactly as for us. Pin both.
    assert_eq!(o[PAD + 1].to_bits(), 0, "celu(-0) is +0");
    assert_eq!(celu_scalar(-0.0, 1.0).to_bits(), 0, "scalar celu(-0) is +0");
    assert_eq!(o[PAD + 2], 0.0, "celu(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "celu(+Inf)");
    assert!(o[PAD + 4].is_nan(), "celu(NaN)");
    assert_eq!(o[PAD + 5], -1.0, "celu(-MAX) saturates to -alpha");
    assert_eq!(o[PAD + 6], f32::MAX, "celu(MAX)");
    for (&xi, &got) in x[x.len() - 3..].iter().zip(&o[x.len() - 3..]) {
        let want = celu_scalar(xi, 1.0);
        assert!(
            (f64::from(got) - f64::from(want)).abs() <= 4e-7,
            "celu({xi}) = {got}, want {want}"
        );
    }
}

// Exercise the fallback directly even on hosts that vectorize short slices.
#[test]
fn celu_negative_alpha_returns_positive_zero_in_every_lane() {
    let x = [-0.0, 0.0, f32::NAN].repeat(11);
    let mut out = vec![1.0; x.len()];
    celu_f32_slice(&x, &mut out, -2.0);
    for (&input, &value) in x.iter().zip(&out) {
        for y in [value, celu_scalar(input, -2.0)] {
            if input.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(y.to_bits(), 0);
            }
        }
    }
}

#[test]
fn celu_scalar_path_agrees_with_the_vector_path() {
    let specials = [
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        0.0,
        -1.0,
        1.0,
        -30.0,
        0.25,
    ];
    for alpha in [0.25f32, 1.0, 2.0, 7.5] {
        let short_out = specials.map(|x| celu_scalar(x, alpha));

        let mut long = vec![0.0f32; PAD];
        long.extend_from_slice(&specials);
        let mut long_out = vec![0.0f32; long.len()];
        celu_f32_slice(&long, &mut long_out, alpha);

        for (i, &x) in specials.iter().enumerate() {
            let scalar = short_out[i];
            let vector = long_out[PAD + i];
            assert_eq!(
                scalar.is_nan(),
                vector.is_nan(),
                "celu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
            );
            if !scalar.is_nan() {
                assert_eq!(
                    scalar.to_bits(),
                    vector.to_bits(),
                    "celu({x}, alpha={alpha}): scalar {scalar}, vector {vector}"
                );
            }
        }
    }
}

#[test]
fn celu_matches_scalar_across_alphas() {
    let x = grid(-30.0, 30.0, 20_003, &[]);
    let mut o = vec![0.0f32; x.len()];
    for alpha in [0.25f32, 0.5, 1.0, 2.0, 7.5] {
        celu_f32_slice(&x, &mut o, alpha);
        for (&xi, &got) in x.iter().zip(&o) {
            let want = celu_scalar(xi, alpha);
            let e = (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0);
            // The negative half is alpha * (exp(u) - 1), so alpha directly
            // multiplies the rounding error of exp: at alpha = 7.5 a
            // half-ulp slip in exp shows up as ~7.5 half-ulps here. The
            // bound therefore has to scale with alpha rather than pretend
            // the amplification is not real.
            let bound = 4e-7 * f64::from(alpha).max(1.0);
            assert!(
                e <= bound,
                "celu({xi}, alpha={alpha}) = {got}, want {want}, err {e:e}"
            );
        }
    }
}

#[test]
fn mish_special_values() {
    let mut x = special_inputs();
    x.extend_from_slice(&[1.0, -1.0, 0.0]);
    let mut o = vec![0.0f32; x.len()];
    mish_f32_slice(&x, &mut o);
    // softplus(-Inf) = 0, tanh(0) = 0, so x*0 with x = -Inf is NaN --
    // which is what the scalar reference produces too.
    assert_eq!(
        o[PAD].is_nan(),
        mish_scalar(f32::NEG_INFINITY).is_nan(),
        "mish(-Inf) must agree with the scalar reference"
    );
    assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "mish(-0) is -0");
    assert_eq!(o[PAD + 2], 0.0, "mish(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "mish(+Inf)");
    assert!(o[PAD + 4].is_nan(), "mish(NaN)");
    assert_eq!(o[PAD + 6], f32::MAX, "mish(MAX) = MAX");
}

#[test]
fn mish_dense_sweep_matches_scalar() {
    let x = grid(-30.0, 30.0, 200_003, &[]);
    let mut o = vec![0.0f32; x.len()];
    mish_f32_slice(&x, &mut o);
    for (&xi, &got) in x.iter().zip(&o) {
        let want = mish_scalar(xi);
        let e = (f64::from(got) - f64::from(want)).abs() / f64::from(xi).abs().max(1.0);
        assert!(e <= 6e-7, "mish({xi}) = {got}, want {want}, err {e:e}");
    }
}

#[test]
fn sqrt_special_values() {
    let mut x = special_inputs();
    // `special_inputs` is signed-symmetric, which is what matters for
    // `sqrt`: every negative input must produce NaN.
    x.push(1.0);
    x.push(4.0);
    let mut o = vec![0.0f32; x.len()];
    sqrt_f32_slice(&x, &mut o);
    assert!(o[PAD].is_nan(), "sqrt(-Inf) is NaN");
    assert_eq!(
        o[PAD + 1].to_bits(),
        (-0.0f32).to_bits(),
        "sqrt(-0) is -0, not NaN"
    );
    assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "sqrt(+0) is +0");
    assert_eq!(o[PAD + 3], f32::INFINITY, "sqrt(+Inf)");
    assert!(o[PAD + 4].is_nan(), "sqrt(NaN)");
    assert!(o[PAD + 5].is_nan(), "sqrt(-MAX) is NaN");
    assert_eq!(o[PAD + 6], f32::MAX.sqrt());
    assert!(o[PAD + 7].is_nan(), "sqrt(-1e30) is NaN");
    assert_eq!(o[PAD + 8], 1e30f32.sqrt());
    assert_eq!(o[x.len() - 2], 1.0);
    assert_eq!(o[x.len() - 1], 2.0);
}

/// A NaN input must come back as a NaN with its payload and sign intact —
/// the same contract the transcendental kernels above hold.
#[test]
fn sqrt_preserves_nan_payload() {
    let mut x = vec![1.0f32; PAD];
    x.push(f32::from_bits(0x7FC0_1234));
    x.push(f32::from_bits(0xFFC0_1234));
    let mut o = vec![0.0f32; x.len()];
    sqrt_f32_slice(&x, &mut o);
    assert_eq!(o[PAD].to_bits(), 0x7FC0_1234);
    assert_eq!(o[PAD + 1].to_bits(), 0xFFC0_1234);
}

/// `y = sqrt(y)` is a legal graph, and ORT hands us the same buffer for
/// both. `write_mapped`'s disjointness check has to reject the direct-write
/// arm there, exactly as it does for `Tanh` — this pins that it does for the
/// new `Sqrt` caller too, and that the narrowing (non-f32 output) arm agrees.
#[test]
fn sqrt_write_mapped_agrees_between_direct_and_aliased_outputs() {
    let n = 257; // not a multiple of 8, so the masked tail runs too
    let src: Vec<f32> = (0..n).map(|i| i as f32 * 0.37).collect();

    let mut expected = vec![0.0f32; n];
    sqrt_f32_slice(&src, &mut expected);

    let mut disjoint = Owned::f32(&[n], &vec![0.0f32; n]);
    write_mapped!("Sqrt", &mut disjoint.view_mut(), &src, sqrt_f32_slice).unwrap();
    assert_eq!(disjoint.to_f32(), expected);

    let mut aliased = src.clone();
    {
        let pointer = aliased.as_mut_ptr();
        // SAFETY: `pointer` addresses all `n` initialized elements. The
        // macro finishes reading this slice before publishing the result.
        let borrowed = unsafe { std::slice::from_raw_parts(pointer, n) };
        let shape = [n];
        let strides = [1];
        let mut view = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(pointer.cast()),
            nxrt_ir::DataType::Float32,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        write_mapped!("Sqrt", &mut view, borrowed, sqrt_f32_slice).unwrap();
    }
    assert_eq!(aliased, expected);

    let mut narrowed = Owned::f16(&[n], &vec![0.0f32; n]);
    write_mapped!("Sqrt", &mut narrowed.view_mut(), &src, sqrt_f32_slice).unwrap();
    let got = narrowed.to_u16_bits();
    for (g, e) in got.iter().zip(&expected) {
        assert_eq!(*g, half::f16::from_f32(*e).to_bits());
    }
}

#[test]
fn tanh_special_values() {
    let x = special_inputs();
    let mut o = vec![0.0f32; x.len()];
    tanh_f32_slice(&x, &mut o);
    assert_eq!(o[PAD], -1.0, "tanh(-Inf)");
    assert_eq!(
        o[PAD + 1].to_bits(),
        (-0.0f32).to_bits(),
        "tanh(-0) keeps sign"
    );
    assert_eq!(
        o[PAD + 2].to_bits(),
        0.0f32.to_bits(),
        "tanh(+0) keeps sign"
    );
    assert_eq!(o[PAD + 3], 1.0, "tanh(+Inf)");
    assert!(o[PAD + 4].is_nan(), "tanh(NaN)");
    assert_eq!(o[PAD + 5], -1.0);
    assert_eq!(o[PAD + 6], 1.0);
    assert_eq!(o[PAD + 7], -1.0);
    assert_eq!(o[PAD + 8], 1.0);
}

#[test]
fn sigmoid_special_values() {
    let x = special_inputs();
    let mut o = vec![0.0f32; x.len()];
    sigmoid_f32_slice(&x, &mut o);
    assert_eq!(o[PAD].to_bits(), 0.0f32.to_bits(), "sigmoid(-Inf) = +0");
    assert_eq!(o[PAD + 1], 0.5, "sigmoid(-0)");
    assert_eq!(o[PAD + 2], 0.5, "sigmoid(+0)");
    assert_eq!(o[PAD + 3], 1.0, "sigmoid(+Inf)");
    assert!(o[PAD + 4].is_nan(), "sigmoid(NaN)");
    assert_eq!(o[PAD + 5], 0.0);
    assert_eq!(o[PAD + 6], 1.0);
    assert_eq!(o[PAD + 7], 0.0);
    assert_eq!(o[PAD + 8], 1.0);
}

#[test]
fn gelu_special_values() {
    let x = special_inputs();
    let mut o = vec![0.0f32; x.len()];

    tanh_gelu_f32_slice(&x, &mut o);
    assert_eq!(o[PAD], 0.0, "tanh_gelu(-Inf) is pinned to the limit 0");
    assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "tanh_gelu(-0)");
    assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "tanh_gelu(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "tanh_gelu(+Inf)");
    assert!(o[PAD + 4].is_nan(), "tanh_gelu(NaN)");
    assert_eq!(o[PAD + 5], 0.0, "tanh_gelu(-MAX)");
    assert_eq!(o[PAD + 6], f32::MAX, "tanh_gelu(MAX)");
    assert_eq!(o[PAD + 7], 0.0);
    assert_eq!(o[PAD + 8], 1e30);

    quick_gelu_f32_slice(&x, &mut o, 1.702);
    assert_eq!(o[PAD], 0.0, "quick_gelu(-Inf)");
    assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "quick_gelu(-0)");
    assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "quick_gelu(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "quick_gelu(+Inf)");
    assert!(o[PAD + 4].is_nan(), "quick_gelu(NaN)");
    assert_eq!(o[PAD + 5], 0.0, "quick_gelu(-MAX)");
    assert_eq!(o[PAD + 6], f32::MAX);
    assert_eq!(o[PAD + 7], 0.0);
    assert_eq!(o[PAD + 8], 1e30);
}

#[test]
fn erf_special_values() {
    let x = special_inputs();
    let mut o = vec![0.0f32; x.len()];
    erf_f32_slice(&x, &mut o);
    assert_eq!(o[PAD], -1.0, "erf(-Inf)");
    assert_eq!(
        o[PAD + 1].to_bits(),
        (-0.0f32).to_bits(),
        "erf(-0) keeps sign"
    );
    assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "erf(+0) keeps sign");
    assert_eq!(o[PAD + 3], 1.0, "erf(+Inf)");
    assert!(o[PAD + 4].is_nan(), "erf(NaN)");
    assert_eq!(o[PAD + 5], -1.0, "erf(-MAX)");
    assert_eq!(o[PAD + 6], 1.0, "erf(MAX)");
    assert_eq!(o[PAD + 7], -1.0);
    assert_eq!(o[PAD + 8], 1.0);
}

#[test]
fn erf_gelu_special_values() {
    let x = special_inputs();
    let mut o = vec![0.0f32; x.len()];
    erf_gelu_f32_slice(&x, &mut o);
    assert_eq!(o[PAD], 0.0, "erf_gelu(-Inf) is pinned to the limit 0");
    assert_eq!(o[PAD + 1].to_bits(), (-0.0f32).to_bits(), "erf_gelu(-0)");
    assert_eq!(o[PAD + 2].to_bits(), 0.0f32.to_bits(), "erf_gelu(+0)");
    assert_eq!(o[PAD + 3], f32::INFINITY, "erf_gelu(+Inf)");
    assert!(o[PAD + 4].is_nan(), "erf_gelu(NaN)");
    assert_eq!(o[PAD + 5], 0.0, "erf_gelu(-MAX)");
    assert_eq!(o[PAD + 6], f32::MAX, "erf_gelu(MAX)");
    assert_eq!(o[PAD + 7], 0.0);
    assert_eq!(o[PAD + 8], 1e30);
}

/// `erf` is odd. The sign is applied by an `or` at the very end of the
/// kernel rather than being carried through the polynomial, so exact
/// antisymmetry is a property worth pinning: any lane where it fails means
/// the sign mask leaked into the arithmetic.
#[test]
fn erf_is_exactly_odd() {
    let pos: Vec<f32> = (0..4096)
        .map(|i| 1e-4 + 6.0 * (i as f32) / 4095.0)
        .collect();
    let neg: Vec<f32> = pos.iter().map(|v| -v).collect();
    let mut po = vec![0.0f32; pos.len()];
    let mut no = vec![0.0f32; neg.len()];
    erf_f32_slice(&pos, &mut po);
    erf_f32_slice(&neg, &mut no);
    for ((p, n), x) in po.iter().zip(&no).zip(&pos) {
        assert_eq!(*n, -*p, "erf({x}) and erf(-{x}) are not antisymmetric");
    }
}

/// A `NaN` anywhere in a vector must not perturb its neighbours: the
/// polynomial is branch-free, but `blendv` masks and `min`/`max` operand
/// order both have to be right for this to hold.
#[test]
fn nan_does_not_contaminate_neighbouring_lanes() {
    let mut x: Vec<f32> = (0..SIMD_MIN_LEN + 8)
        .map(|i| (i as f32 - 16.0) * 0.5)
        .collect();
    let clean = x.clone();
    for poison in [3usize, 8, SIMD_MIN_LEN, SIMD_MIN_LEN + 5] {
        x.copy_from_slice(&clean);
        x[poison] = f32::NAN;
        let mut a = vec![0.0f32; x.len()];
        let mut b = vec![0.0f32; x.len()];
        tanh_f32_slice(&x, &mut a);
        tanh_f32_slice(&clean, &mut b);
        for i in 0..x.len() {
            if i == poison {
                assert!(a[i].is_nan(), "poison lane {i} lost its NaN");
            } else {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "lane {i} perturbed by NaN at {poison}"
                );
            }
        }
    }
}

// ---- lengths, tails, aliasing ------------------------------------------

/// Every length from 0 up to four vectors past the dispatch threshold, so
/// the masked tail is exercised at all eight residues and the short
/// (scalar) path is compared against the same reference.
#[test]
fn all_lengths_match_reference() {
    let base: Vec<f32> = (0..SIMD_MIN_LEN + 40)
        .map(|i| (i as f32 - 30.0) * 0.37)
        .collect();
    for len in 0..base.len() {
        let x = &base[..len];
        let mut o = vec![0.0f32; len];

        tanh_f32_slice(x, &mut o);
        check(x, &o, tanh_ref, TANH_BOUND, &format!("tanh len={len}"));
        sigmoid_f32_slice(x, &mut o);
        check(
            x,
            &o,
            sigmoid_ref,
            SIGMOID_BOUND,
            &format!("sigmoid len={len}"),
        );
        tanh_gelu_f32_slice(x, &mut o);
        check(x, &o, tanh_gelu_ref, GELU_BOUND, &format!("gelu len={len}"));
        quick_gelu_f32_slice(x, &mut o, 1.702);
        check(
            x,
            &o,
            |v| quick_gelu_ref(v, 1.702),
            GELU_BOUND * 1.702,
            &format!("quick len={len}"),
        );
    }
}

/// The masked tail must not write past the requested length.
#[test]
fn masked_tail_does_not_overwrite_neighbours() {
    const GUARD: u32 = 0xDEAD_BEEF;
    for len in SIMD_MIN_LEN..SIMD_MIN_LEN + 16 {
        let x: Vec<f32> = (0..len).map(|i| i as f32 * 0.1 - 3.0).collect();
        let mut out = vec![f32::from_bits(GUARD); len + 16];
        tanh_f32_slice(&x, &mut out[..len]);
        for (i, &v) in out[len..].iter().enumerate() {
            assert_eq!(v.to_bits(), GUARD, "len {len} clobbered slot +{i}");
        }
    }
}

/// Misaligned inputs and outputs (the kernels use unaligned loads/stores).
#[test]
fn unaligned_slices_match_aligned() {
    let backing: Vec<f32> = (0..SIMD_MIN_LEN + 32)
        .map(|i| (i as f32 - 20.0) * 0.31)
        .collect();
    let n = SIMD_MIN_LEN + 8;
    let mut aligned = vec![0.0f32; n];
    tanh_f32_slice(&backing[..n], &mut aligned);
    for off in 1..8 {
        let mut out = vec![0.0f32; n + off];
        tanh_f32_slice(&backing[..n], &mut out[off..][..n]);
        for i in 0..n {
            assert_eq!(
                out[off + i].to_bits(),
                aligned[i].to_bits(),
                "offset {off} lane {i}"
            );
        }
    }
}

// ---- documented deviations ---------------------------------------------

/// Monotonicity.
///
/// Both functions are non-decreasing in exact arithmetic. In the interior
/// of their range — where the derivative is large relative to the output
/// resolution — the vector kernels reproduce that exactly. Near the
/// asymptotes they do not, for two reasons that are both inherited from
/// MLAS/Eigen and are present in ORT as well:
///
/// * `sigmoid` is evaluated as `p/q + 0.5`. In the far negative tail that
///   sum cancels, so the result is quantised to multiples of
///   `ulp(0.5) = 6e-8` and can step backwards by a few of those.
/// * `tanh`'s `p/q` rounds to exactly `±1` slightly before the `±9`
///   saturation point, so a one-ulp backwards step can occur there.
///
/// Both deviations are bounded by the documented absolute error, which is
/// itself two orders of magnitude inside the ONNX conformance tolerance
/// (`atol = 1e-5`). This test pins that: strict monotonicity where the
/// output is informative, bounded regression everywhere else.
#[test]
fn monotonicity_within_documented_slack() {
    /// Region where the output is far enough from its asymptotes that
    /// strict monotonicity is required.
    fn informative(v: f32, lo: f32, hi: f32) -> bool {
        let span = hi - lo;
        v > lo + span * 1e-2 && v < hi - span * 1e-2
    }
    fn check_pair(name: &str, x: f32, prev: f32, cur: f32, lo: f32, hi: f32, slack: f64) {
        if informative(prev, lo, hi) {
            assert!(cur >= prev, "{name} not monotone at {x}: {cur} < {prev}");
        } else {
            assert!(
                f64::from(cur) >= f64::from(prev) - slack,
                "{name} regressed beyond the documented bound at {x}: {cur} < {prev}"
            );
        }
        assert!(
            (lo..=hi).contains(&cur),
            "{name}({x}) = {cur} escaped [{lo}, {hi}]"
        );
    }

    let x: Vec<f32> = (0..60_001).map(|i| -30.0 + i as f32 * 0.001).collect();
    let mut t = vec![0.0f32; x.len()];
    let mut s = vec![0.0f32; x.len()];
    tanh_f32_slice(&x, &mut t);
    sigmoid_f32_slice(&x, &mut s);
    for i in 1..x.len() {
        check_pair("tanh", x[i], t[i - 1], t[i], -1.0, 1.0, 2.0 * TANH_BOUND);
        check_pair(
            "sigmoid",
            x[i],
            s[i - 1],
            s[i],
            0.0,
            1.0,
            2.0 * SIGMOID_BOUND,
        );
    }
}
