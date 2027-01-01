use super::*;

// ---- f64 references, rounded once to f32 --------------------------------

pub(super) fn tanh_ref(x: f32) -> f32 {
    f64::from(x).tanh() as f32
}

pub(super) fn sigmoid_ref(x: f32) -> f32 {
    let x = f64::from(x);
    if x >= 0.0 {
        (1.0 / (1.0 + (-x).exp())) as f32
    } else {
        let e = x.exp();
        (e / (1.0 + e)) as f32
    }
}

fn tanh_gelu_ref(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    let inner = f64::from(GELU_B) * (xf + f64::from(GELU_C) * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

fn quick_gelu_ref(x: f32, alpha: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    let z = f64::from(alpha) * xf;
    let s = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    };
    (xf * s) as f32
}

pub(super) fn erf_ref(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    libm::erf(f64::from(x)) as f32
}

pub(super) fn erf_gelu_ref(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + libm::erf(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// Error normalised by the documented contract: absolute error scaled by
/// `max(1, |x|)`. `tanh`/`sigmoid` are bounded in magnitude so the scale is
/// 1; the GELU forms multiply by `x`, so their error scales with `|x|`.
pub(super) fn scaled_err(got: f32, want: f32, x: f32) -> f64 {
    if (got.is_nan() && want.is_nan()) || got == want {
        return 0.0;
    }
    (f64::from(got) - f64::from(want)).abs() / f64::from(x).abs().max(1.0)
}

fn grid(lo: f32, hi: f32, n: usize, extra: &[f32]) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| lo + (hi - lo) * (i as f32) / (n as f32 - 1.0))
        .collect();
    v.extend_from_slice(extra);
    v
}

fn check(
    values: &[f32],
    got: &[f32],
    reference: impl Fn(f32) -> f32,
    bound: f64,
    name: &str,
) -> f64 {
    let mut worst = 0.0f64;
    let mut worst_at = 0.0f32;
    for (&x, &g) in values.iter().zip(got) {
        let e = scaled_err(g, reference(x), x);
        if e > worst {
            worst = e;
            worst_at = x;
        }
    }
    assert!(
        worst <= bound,
        "{name}: worst scaled error {worst:e} at x={worst_at:e} exceeds {bound:e}"
    );
    worst
}

// ---- accuracy sweeps ----------------------------------------------------

/// Documented bound: `|err| <= 4e-7 * max(1, |x|)`.
pub(super) const TANH_BOUND: f64 = 4e-7;
/// Documented bound: `|err| <= 2e-7` (output is in `[0, 1]`).
pub(super) const SIGMOID_BOUND: f64 = 2e-7;
/// Documented bound: `|err| <= 4e-7 * max(1, |x|)`.
const GELU_BOUND: f64 = 4e-7;

fn check_chunk_lengths(activate: impl Fn(&[f32], &mut [f32], usize)) {
    let input: Vec<_> = (-64..=64).map(|i| i as f32 / 13.0).collect();
    for width in [1, 2, 3, 4, 7, 8, 17, 31, 32, 33] {
        let mut whole = vec![0.0; input.len()];
        activate(&input, &mut whole, width);
        let mut split = vec![f32::NAN; input.len()];
        for (x, y) in input.chunks(width).zip(split.chunks_mut(width)) {
            activate(x, y, width);
        }
        for (i, (a, b)) in whole.iter().zip(split).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "width {width}, index {i}");
        }
    }
}

mod independent_of_chunk_length {
    use super::*;

    macro_rules! check {
        ($name:ident, $kernel:expr) => {
            #[test]
            fn $name() {
                let kernel: fn(&[f32], &mut [f32]) = $kernel;
                check_chunk_lengths(|x, y, _| kernel(x, y));
            }
        };
    }

    check!(sigmoid, sigmoid_f32_slice);
    check!(softplus, softplus_f32_slice);
    check!(tanh, tanh_f32_slice);
    check!(exp, exp_f32_slice);
    check!(erf, erf_f32_slice);
    check!(erf_gelu, erf_gelu_f32_slice);
    check!(tanh_gelu, tanh_gelu_f32_slice);
    check!(log, |x, y| log_f32_slice(
        &x.iter().map(|v| v.abs() + 0.01).collect::<Vec<_>>(),
        y
    ));
    check!(mish, mish_f32_slice);
    check!(sin, sin_f32_slice);
    check!(cos, cos_f32_slice);
    check!(sqrt, |x, y| sqrt_f32_slice(
        &x.iter().map(|v| v.abs() + 0.01).collect::<Vec<_>>(),
        y
    ));
    check!(abs, abs_f32_slice);
    check!(neg, neg_f32_slice);
    check!(reciprocal, reciprocal_f32_slice);
    check!(floor, floor_f32_slice);
    check!(ceil, ceil_f32_slice);
    check!(round_ties_even, round_ties_even_f32_slice);
    check!(sign, sign_f32_slice);
    check!(softsign, softsign_f32_slice);
    check!(swish, |x, y| swish_f32_slice(x, y, 1.0));
    check!(leaky_relu, |x, y| leaky_relu_f32_slice(x, y, 0.01));
    check!(hard_sigmoid, |x, y| hard_sigmoid_f32_slice(x, y, 0.2, 0.5));
    check!(thresholded_relu, |x, y| thresholded_relu_f32_slice(
        x, y, 0.25
    ));
    check!(selu, |x, y| selu_f32_slice(x, y, 1.6732632, 1.050701));
    check!(elu, |x, y| elu_f32_slice(x, y, 1.5));
    check!(celu, |x, y| celu_f32_slice(x, y, 1.25));
    check!(quick_gelu, |x, y| quick_gelu_f32_slice(x, y, 1.702));
    #[test]
    fn bias_gelu_rows() {
        check_bias_rows(erf_gelu_bias_f32_slice);
    }

    #[test]
    fn bias_fast_gelu_rows() {
        check_bias_rows(tanh_gelu_bias_f32_slice);
    }

    fn check_bias_rows(activate: fn(&[f32], &[f32], usize, &mut [f32])) {
        let bias = std::array::from_fn::<_, 33, _>(|i| (i + 1) as f32 / 8.0);
        check_chunk_lengths(|x, y, width| activate(x, &bias[..width], width, y));
    }
}

/// Documented bound: `|err| <= 3e-7` (output is in `[-1, 1]`). MLAS's own
/// reference calls this polynomial "faithfully rounded", i.e. within one
/// ulp of the correctly-rounded `f32` result; one ulp just below `1.0` is
/// `5.96e-8`, so `3e-7` is a ~5x margin that still fails loudly if a
/// coefficient is mistyped.
pub(super) const ERF_BOUND: f64 = 3e-7;
/// Documented bound: `|err| <= 4e-7 * max(1, |x|)`, as for tanh GELU.
pub(super) const ERF_GELU_BOUND: f64 = 4e-7;

// ---- special values -----------------------------------------------------

/// Index of the first special value; the preceding lanes exist purely to
/// push the slice over `SIMD_MIN_LEN` so the vector path is taken.
const PAD: usize = SIMD_MIN_LEN;

fn special_inputs() -> Vec<f32> {
    std::iter::repeat_n(0.0f32, PAD)
        .chain([
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::INFINITY,
            f32::NAN,
            -f32::MAX,
            f32::MAX,
            -1e30,
            1e30,
        ])
        .collect()
}

/// `log`'s error is relative to the *result*, not the input: `ln(1e-38)`
/// is `-87.3`, where one ulp is `7.6e-6` and the shared `scaled_err`
/// (which divides by `max(|x|,1)`) would call that a huge error. Divide by
/// the reference magnitude instead, flooring at 1 so the region around
/// `x = 1` — where `ln` legitimately passes through zero — stays an
/// absolute test.
fn log_err(got: f32, want: f32) -> f64 {
    if (got.is_nan() && want.is_nan()) || got == want {
        return 0.0;
    }
    (f64::from(got) - f64::from(want)).abs() / f64::from(want).abs().max(1.0)
}

const LOG_BOUND: f64 = 2e-7;

fn log_sweep_inputs() -> Vec<f32> {
    // Spread over the whole positive exponent range, not just [0,1]: the
    // exponent reconstruction is the part most likely to be wrong.
    let mut values: Vec<f32> = (0..200_003)
        .map(|i| {
            let t = i as f32 / 200_002.0;
            (t * 176.0 - 88.0).exp2()
        })
        .collect();
    values.extend(grid(1e-6, 20.0, 100_003, &[]));
    values.extend(grid(0.9, 1.1, 50_003, &[]));
    values
}

fn check_log_sweep(values: &[f32], got: &[f32]) -> (usize, f64) {
    let mut checked = 0;
    let mut worst = 0.0f64;
    for (&xi, &got) in values.iter().zip(got) {
        let want = xi.ln();
        let e = log_err(got, want);
        checked += 1;
        worst = worst.max(e);
        assert!(e <= LOG_BOUND, "log({xi:e}) = {got}, want {want}");
    }
    (checked, worst)
}

// ── direct-write plumbing ─────────────────────────────────────────────

use crate::kernels::testutil::Owned;

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == b {
        return 0;
    }
    let to_ordered = |v: f32| -> i64 {
        let bits = v.to_bits();
        if (bits & 0x8000_0000) != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            i64::from(bits)
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}

mod activation;
mod bias;
mod dispatch;
mod unary;
mod underflow;
