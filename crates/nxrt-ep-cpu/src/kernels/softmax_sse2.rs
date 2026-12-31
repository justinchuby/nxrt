//! Baseline x86 row reductions. Keep the shifted exponentials in registers
//! for LogSoftmax and ReduceLogSumExp, and store them once for Softmax.
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::super::simd_activations::exp_sse2;

/// # Safety
/// src must contain d initialized floats. If present, dst must be writable
/// for d floats and identical to src or completely disjoint.
#[inline]
#[target_feature(enable = "sse2")]
pub(super) unsafe fn sum_exp(src: *const f32, dst: Option<*mut f32>, d: usize, max: f32) -> f64 {
    let end = d & !3;
    let shift = _mm_set1_ps(max);
    let mut lo = _mm_setzero_pd();
    let mut hi = lo;
    // SAFETY: every full load/store is below end. The current input is
    // loaded before a possible in-place store. SSE2 is enabled here.
    unsafe {
        for i in (0..end).step_by(4) {
            let v = exp_sse2(_mm_sub_ps(_mm_loadu_ps(src.add(i)), shift));
            if let Some(out) = dst {
                _mm_storeu_ps(out.add(i), v);
            }
            lo = _mm_add_pd(lo, _mm_cvtps_pd(v));
            hi = _mm_add_pd(hi, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
        }
        let pair = _mm_add_pd(lo, hi);
        let mut sum = _mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair));
        for i in end..d {
            let e = (*src.add(i) - max).exp();
            if let Some(out) = dst {
                out.add(i).write(e);
            }
            sum += f64::from(e);
        }
        sum
    }
}

/// # Safety
/// src and dst must cover d readable and writable floats respectively,
/// and either coincide or be disjoint. No destination initialization is required.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn row<const LOG: bool>(src: *const f32, dst: *mut f32, d: usize) {
    let end = d & !3;
    // SAFETY: full vectors end at end, scalar tails stop at d. In the
    // ordinary case sum_exp initializes all of dst before normalization.
    // In the log case the first write occurs after both passes over src.
    unsafe {
        let mut vmax = _mm_set1_ps(f32::NEG_INFINITY);
        for i in (0..end).step_by(4) {
            // Put the running maximum second to ignore unordered inputs.
            // NaNs still propagate through the exponential sum.
            vmax = _mm_max_ps(_mm_loadu_ps(src.add(i)), vmax);
        }
        vmax = _mm_max_ps(vmax, _mm_movehl_ps(vmax, vmax));
        let mut max = _mm_cvtss_f32(_mm_max_ss(vmax, _mm_shuffle_ps::<0x55>(vmax, vmax)));
        for i in end..d {
            max = max.max(*src.add(i));
        }
        let total = sum_exp(src, (!LOG).then_some(dst), d, max);
        let factor = if LOG {
            total.ln() as f32
        } else {
            total.recip() as f32
        };
        let read = if LOG { src } else { dst.cast_const() };
        let scale = _mm_set1_ps(factor);
        let shift = _mm_set1_ps(max);
        for i in (0..end).step_by(4) {
            let v = _mm_loadu_ps(read.add(i));
            let out = if LOG {
                _mm_sub_ps(_mm_sub_ps(v, shift), scale)
            } else {
                _mm_mul_ps(v, scale)
            };
            _mm_storeu_ps(dst.add(i), out);
        }
        for i in end..d {
            let x = *read.add(i);
            dst.add(i)
                .write(if LOG { (x - max) - factor } else { x * factor });
        }
    }
}

#[test]
fn baseline_rows_cover_tails_and_nonfinite_inputs() {
    if !std::arch::is_x86_feature_detected!("sse2") {
        return;
    }
    let masked = [7., 6.75, -97., f32::NEG_INFINITY, 5.];
    // SAFETY: SSE2 is available, all five inputs are initialized and no
    // output is requested. This is the ReduceLogSumExp entry point.
    let sum = unsafe { sum_exp(masked.as_ptr(), None, masked.len(), 7.) };
    assert!((sum - (1. + (-0.25_f64).exp() + (-2_f64).exp())).abs() < 1e-7);
    for n in [4, 5, 6, 7, 8, 15, 16, 513, 65537] {
        let mut x: Vec<f32> = (0..n).map(|i| -((i % 121) as f32)).collect();
        x[n - 1] = 0.;
        for log in [false, true] {
            let mut out = vec![1234.; n + 2];
            let mut same = x.clone();
            let run = |src, dst| {
                // SAFETY: both callers have n floats with identical or
                // disjoint storage. The feature check covers both kernels.
                unsafe {
                    if log {
                        row::<true>(src, dst, n)
                    } else {
                        row::<false>(src, dst, n)
                    }
                }
            };
            run(x.as_ptr(), out[1..].as_mut_ptr());
            let ptr = same.as_mut_ptr();
            run(ptr.cast_const(), ptr);
            assert_eq!((out[0], out[n + 1]), (1234., 1234.));
            let total: f64 = x.iter().map(|&v| f64::from(v).exp()).sum();
            for ((&a, &b), &v) in out[1..].iter().zip(&same).zip(&x) {
                assert_eq!(a.to_bits(), b.to_bits());
                let want = if log {
                    f64::from(v) - total.ln()
                } else {
                    f64::from(v).exp() / total
                };
                assert!(
                    (f64::from(a) - want).abs() <= 2e-6 * want.abs() + 2e-45,
                    "n={n} log={log} x={v} got {a}, expected {want}"
                );
            }
            for special in [f32::NAN, f32::INFINITY] {
                for pos in [0, n - 1] {
                    let mut row = x.clone();
                    row[pos] = special;
                    let ptr = row.as_mut_ptr();
                    run(ptr.cast_const(), ptr);
                    assert!(row.iter().all(|v| v.is_nan()));
                }
            }
        }
    }
}
