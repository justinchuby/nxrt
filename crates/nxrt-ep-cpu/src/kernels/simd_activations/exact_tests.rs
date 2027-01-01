use super::*;

/// Every value a `f32` kernel can be asked about that is interesting to a
/// sign-bit mask, a division, or a rounding mode.
fn adversarial() -> Vec<f32> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_1234),
        8_388_608.0,
        -8_388_608.0,
        16_777_216.0,
    ];
    let mut state = 0x1234_5678u32;
    for _ in 0..4096 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let f = f32::from_bits(state);
        if f.is_finite() {
            v.push(f);
        }
        v.push((state as i32 as f32) / 1024.0);
    }
    v
}

/// Bit-compare a vector kernel against its scalar reference over the
/// adversarial set, at every length from 0 to `4 * SIMD_MIN_LEN` so the
/// masked tail, the scalar-fallback seam and the aligned body are all hit.
fn assert_bit_exact(name: &str, vector: impl Fn(&[f32], &mut [f32]), scalar: impl Fn(f32) -> f32) {
    let values = adversarial();
    for len in 0..=(4 * SIMD_MIN_LEN) {
        for start in [0usize, 1, 7, 13] {
            if start + len > values.len() {
                continue;
            }
            let x = &values[start..start + len];
            let mut got = vec![0.0f32; len];
            vector(x, &mut got);
            for (i, (&g, &v)) in got.iter().zip(x).enumerate() {
                let want = scalar(v);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "{name}: len={len} start={start} i={i} x={v:e} ({:#010x}): \
                         got {g:e} ({:#010x}), want {want:e} ({:#010x})",
                    v.to_bits(),
                    g.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
    // And once over the whole set, which is far longer than any threshold.
    let mut got = vec![0.0f32; values.len()];
    vector(&values, &mut got);
    for (i, (&g, &v)) in got.iter().zip(&values).enumerate() {
        assert_eq!(
            g.to_bits(),
            scalar(v).to_bits(),
            "{name}: full sweep i={i} x={v:e}"
        );
    }
}

#[test]
fn neg_is_bit_exact() {
    assert_bit_exact("neg", neg_f32_slice, |v| -v);
}

#[test]
fn abs_is_bit_exact() {
    assert_bit_exact("abs", abs_f32_slice, f32::abs);
}

#[test]
fn reciprocal_is_bit_exact() {
    assert_bit_exact("reciprocal", reciprocal_f32_slice, |v| 1.0 / v);
}

#[test]
fn floor_is_bit_exact() {
    assert_bit_exact("floor", floor_f32_slice, f32::floor);
}

#[test]
fn ceil_is_bit_exact() {
    assert_bit_exact("ceil", ceil_f32_slice, f32::ceil);
}

#[test]
fn round_is_bit_exact_and_ties_to_even() {
    assert_bit_exact(
        "round_ties_even",
        round_ties_even_f32_slice,
        f32::round_ties_even,
    );
    // The property that separates ONNX `Round` from `f32::round`: halves
    // go to the even neighbour, not away from zero. Long enough to be on
    // the vector path.
    let x: Vec<f32> = std::iter::repeat_n([-2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5], 16)
        .flatten()
        .collect();
    let mut got = vec![0.0f32; x.len()];
    round_ties_even_f32_slice(&x, &mut got);
    for chunk in got.chunks(6) {
        assert_eq!(chunk, &[-2.0, -2.0, -0.0, 0.0, 2.0, 2.0]);
    }
}

#[test]
fn sign_is_bit_exact_and_keeps_nan_payloads() {
    assert_bit_exact("sign", sign_f32_slice, sign_scalar);
    // Explicit: a NaN lane must come back as the *same* NaN, and both
    // zeros must come back as `+0.0`, on the vector path.
    let nan = f32::from_bits(0x7fc0_1234);
    let neg_nan = f32::from_bits(0xffc0_1234);
    let x: Vec<f32> = std::iter::repeat_n([nan, neg_nan, -0.0, 3.0, -3.0], 16)
        .flatten()
        .collect();
    let mut got = vec![0.0f32; x.len()];
    sign_f32_slice(&x, &mut got);
    for chunk in got.chunks(5) {
        // Matches ORT 1.28.0: the NaN comes back with its payload *and*
        // sign bit intact, not canonicalised.
        assert_eq!(chunk[0].to_bits(), nan.to_bits());
        assert_eq!(chunk[1].to_bits(), neg_nan.to_bits());
        assert_eq!(chunk[2].to_bits(), 0.0f32.to_bits());
        assert_eq!(chunk[3], 1.0);
        assert_eq!(chunk[4], -1.0);
    }
}

#[test]
fn softsign_is_bit_exact() {
    assert_bit_exact("softsign", softsign_f32_slice, softsign_scalar);
}

/// Check the exceptional-value contract of the exact kernels.
/// Signalling NaN is the one input class where the scalar and AVX2 paths
/// are **not** bit-identical, so it is deliberately excluded from
/// [`adversarial`] and pinned here instead.
///
/// The divergence is structural: `_mm256_round_ps`, `_mm256_div_ps` and
/// the FMA in `softsign` are IEEE arithmetic and quiet a signalling NaN,
/// while Rust's `f32::ceil`/`floor`/`round_ties_even` return the operand
/// untouched. Neither is wrong -- ONNX does not specify NaN payload
/// propagation -- and ORT is itself inconsistent across exactly the same
/// split. Measured against ORT 1.28.0 CPU with input `0x7f801234`:
///
/// | op | ORT | our scalar | our AVX2 |
/// |----|-----|------------|----------|
/// | `Ceil`       | quiets   | preserves | quiets    |
/// | `Floor`      | quiets   | preserves | quiets    |
/// | `Reciprocal` | quiets   | quiets    | quiets    |
/// | `Softsign`   | quiets   | quiets    | quiets    |
/// | `Round`      | preserves| preserves | quiets    |
/// | `Sign`       | preserves| preserves | preserves |
/// | `Neg`        | preserves| preserves | preserves |
/// | `Abs`        | preserves| preserves | preserves |
///
/// So on the vector path this EP matches ORT everywhere except `Round`,
/// and on the scalar path it matches everywhere except `Ceil`/`Floor`.
/// Closing the gap would need a per-element payload check that would cost
/// the entire measured win, for an input class that does not occur in
/// inference. This test exists so the behaviour cannot drift unnoticed.
#[test]
fn signalling_nan_behaviour_is_pinned() {
    const SNAN: u32 = 0x7f80_1234;
    const QUIETED: u32 = 0x7fc0_1234;
    let input = vec![f32::from_bits(SNAN); SIMD_MIN_LEN * 2];

    // Sign-bit-only kernels never touch the payload, on either path.
    for (name, kernel) in [
        ("sign", sign_f32_slice as fn(&[f32], &mut [f32])),
        ("neg", neg_f32_slice),
        ("abs", abs_f32_slice),
    ] {
        let mut out = vec![0.0; input.len()];
        kernel(&input, &mut out);
        assert_eq!(
            out[0].to_bits() & 0x7fff_ffff,
            SNAN,
            "{name} must leave a signalling NaN payload untouched",
        );
    }

    // Arithmetic kernels quiet it. Asserting this pins the behaviour that
    // `adversarial` cannot cover.
    for (name, kernel) in [
        ("ceil", ceil_f32_slice as fn(&[f32], &mut [f32])),
        ("floor", floor_f32_slice),
        ("round_ties_even", round_ties_even_f32_slice),
        ("reciprocal", reciprocal_f32_slice),
        ("softsign", softsign_f32_slice),
    ] {
        let mut out = vec![0.0; input.len()];
        kernel(&input, &mut out);
        assert!(
            out[0].is_nan(),
            "{name} of a signalling NaN must still be NaN",
        );
        if vector_path_available() {
            assert_eq!(
                out[0].to_bits(),
                QUIETED,
                "{name} on the vector path is expected to quiet a signalling NaN",
            );
        }
    }
}

#[test]
fn exact_kernels_have_no_length_seam() {
    let values = adversarial();
    type ExactKernel = fn(&[f32], &mut [f32]);
    let kernels: [(&str, ExactKernel); 8] = [
        ("neg", neg_f32_slice),
        ("abs", abs_f32_slice),
        ("reciprocal", reciprocal_f32_slice),
        ("floor", floor_f32_slice),
        ("ceil", ceil_f32_slice),
        ("round", round_ties_even_f32_slice),
        ("sign", sign_f32_slice),
        ("softsign", softsign_f32_slice),
    ];
    for (name, k) in kernels {
        // Below the threshold (scalar) and far above it (vector).
        let short = &values[..SIMD_MIN_LEN - 1];
        let mut got_short = vec![0.0f32; short.len()];
        k(short, &mut got_short);

        let long = &values[..SIMD_MIN_LEN * 8];
        let mut got_long = vec![0.0f32; long.len()];
        k(long, &mut got_long);

        for i in 0..short.len() {
            assert_eq!(
                got_short[i].to_bits(),
                got_long[i].to_bits(),
                "{name}: element {i} (x={:e}) differs between a {}-element and a \
                     {}-element tensor — the exact group must have no length seam",
                short[i],
                short.len(),
                long.len()
            );
        }
    }
}
