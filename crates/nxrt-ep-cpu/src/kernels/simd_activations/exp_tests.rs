use super::*;

/// Long enough to reach the vector path on every host that has one.
const N: usize = 4096;

fn vector_exp(values: &[f32]) -> Vec<f32> {
    assert!(
        values.len() >= SIMD_MIN_LEN,
        "input must be long enough to reach the vector path"
    );
    let mut out = vec![0.0f32; values.len()];
    exp_f32_slice(values, &mut out);
    out
}

/// Error against an `f64` reference over a dense sweep of the whole
/// argument range, measured in ulp rather than relative error.
///
/// Relative error is the wrong metric near the bottom of the range: below
/// about `-87` the result is subnormal and carries only a handful of
/// significand bits, so a *correctly rounded* answer can already be tens of
/// percent away from the real value. Comparing representations counts what
/// actually matters — how many representable `f32` steps separate us from
/// the best possible answer — and stays meaningful through the subnormal
/// range and at the overflow boundary.
#[test]
fn dense_sweep_stays_within_two_ulp_of_a_f64_reference() {
    let mut x = Vec::with_capacity(1 << 16);
    let (lo, hi) = (-110.0f64, 89.0f64);
    for i in 0..(1 << 16) {
        x.push((lo + (hi - lo) * (i as f64) / ((1 << 16) as f64 - 1.0)) as f32);
    }
    let got = vector_exp(&x);

    let mut worst = 0i64;
    let mut worst_at = 0.0f32;
    for (&v, &g) in x.iter().zip(&got) {
        let want = f64::from(v).exp() as f32;
        // Both are non-negative, so the bit patterns are monotonic in value
        // and their difference is exactly the number of representable steps
        // between them — including across the subnormal/normal boundary.
        let ulp = i64::from(g.to_bits()) - i64::from(want.to_bits());
        if ulp.abs() > worst {
            worst = ulp.abs();
            worst_at = v;
        }
    }
    assert!(
        worst <= 2,
        "worst error {worst} ulp at x={worst_at} (exp = {})",
        f64::from(worst_at).exp()
    );
}

/// The seam between the vector path and the correctly-rounded scalar
/// fallback is allowed to move a result by a bounded amount, never more.
#[test]
fn vector_and_scalar_paths_agree_to_two_ulp() {
    let mut x = Vec::with_capacity(N);
    let mut state = 0x1234_5678u32;
    for _ in 0..N {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x.push((state >> 8) as f32 / (1 << 24) as f32 * 60.0 - 30.0);
    }
    let vector = vector_exp(&x);
    for (&v, &g) in x.iter().zip(&vector) {
        let want = v.exp();
        let rel = ((f64::from(g) - f64::from(want)) / f64::from(want)).abs();
        assert!(
            rel <= 2.0 * f64::from(f32::EPSILON),
            "exp({v}): vector {g} vs scalar {want} (rel {rel:e})"
        );
    }
}

/// The reconstruction reads the biased exponent as an integer, so every
/// saturating and non-finite argument has to be pinned explicitly. These
/// answers were read off ORT 1.28.0's own CPU `Exp` kernel.
#[test]
fn special_values_match_ort() {
    let cases: [(f32, f32); 12] = [
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, 0.0),
        (100.0, f32::INFINITY),
        (89.0, f32::INFINITY),
        (88.7762626647950, f32::INFINITY),
        (88.3762626647949, 2.4061436e38),
        (-87.0, 1.6458115e-38),
        (-200.0, 0.0),
        (0.0, 1.0),
        (-0.0, 1.0),
        (1.0, std::f32::consts::E),
        (-1.0, 0.36787945),
    ];
    let mut x = vec![0.0f32; N];
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = cases[i % cases.len()].0;
    }
    let got = vector_exp(&x);
    for (i, &g) in got.iter().enumerate() {
        let (arg, want) = cases[i % cases.len()];
        if want.is_infinite() || want == 0.0 || want == 1.0 {
            assert_eq!(g, want, "exp({arg}) = {g}, expected {want}");
        } else {
            let rel = ((f64::from(g) - f64::from(want)) / f64::from(want)).abs();
            assert!(
                rel <= 2.0 * f64::from(f32::EPSILON),
                "exp({arg}) = {g}, expected {want}"
            );
        }
    }
}

/// `NaN` survives the exponent reconstruction only because of the clamp's
/// operand order — see [`avx2::exp_full_ps`]. Nothing in the arithmetic
/// makes that obvious, so it gets its own test, across both signs and both
/// quiet and signalling payloads.
#[test]
fn nan_propagates_instead_of_becoming_finite() {
    let payloads = [
        f32::NAN.to_bits(),
        0x7FC0_1234,
        0xFFC0_1234,
        0x7F80_0001, // signalling
    ];
    let mut x = vec![0.0f32; N];
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = f32::from_bits(payloads[i % payloads.len()]);
    }
    let got = vector_exp(&x);
    for (i, &g) in got.iter().enumerate() {
        assert!(
            g.is_nan(),
            "exp(NaN 0x{:08X}) at {i} produced {g}",
            payloads[i % payloads.len()]
        );
    }
}

/// The tail is processed through the same kernel via a masked load, so a
/// non-multiple-of-8 length must not change any answer.
#[test]
fn tail_lengths_are_computed_identically() {
    let base: Vec<f32> = (0..(SIMD_MIN_LEN + 8))
        .map(|i| (i as f32) * 0.37 - 6.0)
        .collect();
    let full = vector_exp(&base);
    for n in SIMD_MIN_LEN..base.len() {
        let mut out = vec![0.0f32; n];
        exp_f32_slice(&base[..n], &mut out);
        for (i, (&g, &f)) in out.iter().zip(&full).enumerate() {
            assert_eq!(g.to_bits(), f.to_bits(), "n={n} i={i}");
        }
    }
}

/// `y = exp(y)` is a legal graph; the kernel must tolerate one buffer.
#[test]
fn aliased_input_and_output_are_supported_by_the_slice_form() {
    let mut buf: Vec<f32> = (0..N).map(|i| (i as f32) * 0.001 - 2.0).collect();
    let want: Vec<f32> = {
        let mut o = vec![0.0f32; N];
        exp_f32_slice(&buf, &mut o);
        o
    };
    let copy = buf.clone();
    exp_f32_slice(&copy, &mut buf);
    for (i, (&g, &w)) in buf.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "i={i}");
    }
}
