use super::*;

const OPS: [BinOp; 6] = [
    BinOp::Sub,
    BinOp::Mul,
    BinOp::Div,
    BinOp::Min,
    BinOp::Max,
    BinOp::Sum,
];

/// Deterministic xorshift so the sweep is reproducible in CI.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// f32 values chosen to stress every part of the 16-bit round trip.
fn adversarial_f32(count: usize) -> Vec<f32> {
    let mut v = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001), // signalling NaN
        f32::from_bits(0xff80_0001), // negative signalling NaN
        65504.0,                     // f16::MAX
        -65504.0,
        65520.0,                     // rounds to f16 infinity
        6.097e-5,                    // f16 smallest normal
        f32::from_bits(0x3380_0000), // 2^-24: f16 smallest subnormal
        f32::from_bits(0x3300_0000), // 2^-25: an exact tie to zero
        f32::from_bits(0x33c0_0000), // 1.5 * 2^-24: an exact tie away from zero
        3.4028235e38,
        -3.4028235e38,
        1.1754944e-38, // f32 smallest normal
        1e-45,         // f32 subnormal
    ];
    let mut rng = Rng(0x9e37_79b9);
    while v.len() < count {
        // Mostly in-range magnitudes so the arithmetic itself is meaningful,
        // with a slice of raw bit patterns for the pathological tail.
        let r = rng.next();
        v.push(if r.is_multiple_of(8) {
            f32::from_bits(rng.next())
        } else {
            ((r as f64 / u32::MAX as f64) as f32 - 0.5) * 128.0
        });
    }
    v.truncate(count);
    v
}

/// Bit-exact reference: exactly what `binary_contiguous_typed` /
/// `broadcast_loops` compute element by element.
fn reference<T: NumericElem<Acc = f32>>(op: BinOp, lhs: &[T], rhs: &[T], n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let a = lhs[i % lhs.len()].to_acc();
            let b = rhs[i % rhs.len()].to_acc();
            T::from_acc(op.apply(a, b))
        })
        .map(|t| {
            // `T` is a `repr(transparent)` newtype over `u16`.
            let mut bits = 0u16;
            // SAFETY: `size_of::<T>() == size_of::<u16>()`, asserted below.
            unsafe {
                std::ptr::copy_nonoverlapping(std::ptr::from_ref(&t).cast::<u16>(), &mut bits, 1)
            };
            bits
        })
        .collect()
}

fn bits_of<T>(v: &[T]) -> &[u16] {
    assert_eq!(std::mem::size_of::<T>(), 2);
    // SAFETY: caller only passes `half::f16`/`half::bf16`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u16>(), v.len()) }
}

fn check<T: NumericElem<Acc = f32> + Copy>(label: &str, lhs: &[T], rhs: &[T], n: usize) {
    for op in OPS {
        let want = reference::<T>(op, lhs, rhs, n);
        let mut got = vec![T::from_acc(0.0); n];
        assert!(
            try_half_binary::<T>(op, lhs, rhs, &mut got),
            "{label}: staged 16-bit path declined {}",
            op.name()
        );
        let got_bits = bits_of(&got);
        for i in 0..n {
            let (a, b) = (lhs[i % lhs.len()].to_acc(), rhs[i % rhs.len()].to_acc());
            if (a.is_nan() && b.is_nan()) || (cfg!(miri) && (a.is_nan() || b.is_nan())) {
                // Which NaN payload survives is not fixed: see
                // `nan_payload_choice_only_differs_when_both_operands_are_nan`
                // (and Miri intentionally varies NaN sign/payload on FP arithmetic).
                assert!(
                    got[i].to_acc().is_nan(),
                    "{label}: {} lost NaN at i={i}",
                    op.name()
                );
                continue;
            }
            assert_eq!(
                got_bits[i],
                want[i],
                "{label}: {} diverged at i={i} (n={n}, |lhs|={}, |rhs|={}): \
                     lhs={:#06x} rhs={:#06x} got={:#06x} want={:#06x}",
                op.name(),
                lhs.len(),
                rhs.len(),
                bits_of(lhs)[i % lhs.len()],
                bits_of(rhs)[i % rhs.len()],
                got_bits[i],
                want[i]
            );
        }
    }
}

/// Lengths that straddle `HALF_STAGE_CHUNK` in both directions, plus repeat
/// blocks that do not divide the chunk so `HalfSide::stage`'s wrap-around
/// is exercised on a boundary rather than only at offset 0.
const LENS: [usize; 9] = [1, 2, 7, 1023, 1024, 1025, 2048, 3000, 4097];
const REPEATS: [usize; 6] = [1, 3, 7, 512, 1000, 1024];

#[test]
fn f16_staged_binary_matches_the_scalar_path_bitwise() {
    if !HalfKind::F16.available() {
        return;
    }
    for n in LENS {
        let src = adversarial_f32(n * 2);
        let a: Vec<half::f16> = src[..n].iter().map(|&f| half::f16::from_f32(f)).collect();
        let b: Vec<half::f16> = src[n..].iter().map(|&f| half::f16::from_f32(f)).collect();
        check("f16 same-shape", &a, &b, n);
        check("f16 scalar rhs", &a, &b[..1], n);
        check("f16 scalar lhs", &a[..1], &b, n);
        for r in REPEATS {
            if r > n {
                continue;
            }
            check("f16 suffix rhs", &a, &b[..r], n);
            check("f16 suffix lhs", &a[..r], &b, n);
        }
        // Both operands repeat: the modulo arm of `broadcast_loops`.
        if n >= 7 {
            check("f16 both repeat", &a[..7], &b[..3], n);
        }
    }
}

#[test]
fn bf16_staged_binary_matches_the_scalar_path_bitwise() {
    if !HalfKind::Bf16.available() {
        return;
    }
    for n in LENS {
        let src = adversarial_f32(n * 2);
        let a: Vec<half::bf16> = src[..n].iter().map(|&f| half::bf16::from_f32(f)).collect();
        let b: Vec<half::bf16> = src[n..].iter().map(|&f| half::bf16::from_f32(f)).collect();
        check("bf16 same-shape", &a, &b, n);
        check("bf16 scalar rhs", &a, &b[..1], n);
        check("bf16 scalar lhs", &a[..1], &b, n);
        for r in REPEATS {
            if r > n {
                continue;
            }
            check("bf16 suffix rhs", &a, &b[..r], n);
        }
        if n >= 7 {
            check("bf16 both repeat", &a[..7], &b[..3], n);
        }
    }
}

/// Every bf16 bit pattern on the left against a fixed adversarial right
/// operand — including signalling NaNs, which is what pins
/// `widen_quieting` rather than the raw shift widen.
#[test]
fn bf16_exhaustive_left_operand_matches_the_scalar_path() {
    if !HalfKind::Bf16.available() {
        return;
    }
    let a: Vec<half::bf16> = (0..=u16::MAX).map(half::bf16::from_bits).collect();
    let n = a.len();
    let src = adversarial_f32(n);
    let b: Vec<half::bf16> = src.iter().map(|&f| half::bf16::from_f32(f)).collect();
    check("bf16 exhaustive", &a, &b, n);
    check("bf16 exhaustive scalar rhs", &a, &b[..1], n);
}

/// Same sweep for f16.
#[test]
fn f16_exhaustive_left_operand_matches_the_scalar_path() {
    if !HalfKind::F16.available() {
        return;
    }
    let a: Vec<half::f16> = (0..=u16::MAX).map(half::f16::from_bits).collect();
    let n = a.len();
    let src = adversarial_f32(n);
    let b: Vec<half::f16> = src.iter().map(|&f| half::f16::from_f32(f)).collect();
    check("f16 exhaustive", &a, &b, n);
    check("f16 exhaustive scalar rhs", &a, &b[..1], n);
}

/// Non-16-bit dtypes must not be diverted, and the output must be left
/// untouched when the path declines.
#[test]
fn wider_dtypes_are_declined_untouched() {
    let a = [1.0f32, 2.0, 3.0];
    let b = [4.0f32, 5.0, 6.0];
    let mut out = [f32::NAN; 3];
    assert!(!try_half_binary::<f32>(BinOp::Mul, &a, &b, &mut out));
    assert!(out.iter().all(|v| v.is_nan()));

    let a = [1.0f64, 2.0];
    let b = [4.0f64, 5.0];
    let mut out = [f64::NAN; 2];
    assert!(!try_half_binary::<f64>(BinOp::Mul, &a, &b, &mut out));
    assert!(out.iter().all(|v| v.is_nan()));
}

/// A zero-length operand against a non-empty output is declined rather than
/// dividing by zero in the repeat modulo.
#[test]
fn empty_operand_against_non_empty_output_is_declined() {
    let a: [half::f16; 0] = [];
    let b = [half::f16::ONE];
    let mut out = [half::f16::ZERO; 4];
    assert!(!try_half_binary::<half::f16>(BinOp::Mul, &a, &b, &mut out));
    // Empty output is fine either way; it must not panic.
    let mut empty: [half::f16; 0] = [];
    let _ = try_half_binary::<half::f16>(BinOp::Mul, &a, &a, &mut empty);
}

/// End-to-end through the kernel, so the staged path is proven reachable
/// from `BinaryKernel`/`AddKernel` and not just callable in isolation.
#[test]
fn kernel_level_f16_broadcast_matches_the_reference() {
    if !HalfKind::F16.available() {
        return;
    }
    use crate::kernels::testutil::Owned;
    let n = 4096usize;
    let src = adversarial_f32(n);
    let a = Owned::f16(&[n], &src);
    let k = Owned::f16(&[], &[0.75]);
    let a_h: Vec<half::f16> = src.iter().map(|&f| half::f16::from_f32(f)).collect();
    let k_h = [half::f16::from_f32(0.75)];

    for op in [BinOp::Mul, BinOp::Sub, BinOp::Div] {
        let kernel = BinaryKernel { op, flops: None };
        let mut out = Owned::zeros(DataType::Float16, &[n]);
        kernel
            .execute(&[a.view(), k.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_u16_bits(),
            reference::<half::f16>(op, &a_h, &k_h, n),
            "{} f16 scalar broadcast diverged end to end",
            op.name()
        );
    }
}

/// The one place the staged path is *not* bit-identical to a naive scalar
/// loop, pinned rather than papered over.
///
/// Vectorising a commutative fold lets the compiler pick either operand
/// order, and x86 multiply/add returns the **first** NaN operand quieted, so
/// when *both* operands are NaN the surviving payload can be the right one
/// instead of the left one. IEEE-754 and ONNX both leave NaN payload
/// propagation unspecified, and the already-merged `f32` dense loop has
/// exactly the same property, so this is shared behaviour of the dense
/// paths, not something the 16-bit staging introduces.
///
/// The test asserts the two halves of that claim: (1) for `f16` the
/// divergence happens **only** when both operands are NaN, for the two
/// commutative ops, and the result is always still NaN; (2) the `f32` dense
/// path already commutes NaN operands the same way.
#[test]
fn nan_payload_choice_only_differs_when_both_operands_are_nan() {
    if !HalfKind::F16.available() {
        return;
    }
    let lhs: Vec<half::f16> = (0..=u16::MAX).map(half::f16::from_bits).collect();
    let mut rng = Rng(0x1234_5678);
    let rhs: Vec<half::f16> = (0..=u16::MAX)
        .map(|_| half::f16::from_bits((rng.next() >> 8) as u16))
        .collect();
    let n = lhs.len();
    for op in OPS {
        let mut got = vec![half::f16::ZERO; n];
        assert!(try_half_binary::<half::f16>(op, &lhs, &rhs, &mut got));
        let want = reference::<half::f16>(op, &lhs, &rhs, n);
        let mut both_nan_diffs = 0;
        for i in 0..n {
            if got[i].to_bits() == want[i] {
                continue;
            }
            assert!(
                lhs[i].is_nan() && rhs[i].is_nan(),
                "{} diverged at i={i} without two NaN operands: lhs={:#06x} rhs={:#06x}",
                op.name(),
                lhs[i].to_bits(),
                rhs[i].to_bits()
            );
            assert!(
                got[i].is_nan(),
                "{} turned NaN op NaN into a number",
                op.name()
            );
            both_nan_diffs += 1;
        }
        // Only the commutative folds can be reassociated this way.
        if !matches!(op, BinOp::Mul | BinOp::Sum) {
            assert_eq!(
                both_nan_diffs,
                0,
                "{} is not commutative and must be bit-exact everywhere",
                op.name()
            );
        }
    }
}

/// Half of the claim above: the `f32` dense path, which is already on
/// `main`, is subject to exactly the same NaN-payload freedom. Which
/// payload survives depends on whether the loop was vectorised (it is in
/// release, is not in debug), so the assertion is the *contract* — the
/// result is a NaN carrying one of the two operand payloads, quieted —
/// rather than a specific bit pattern.
#[test]
fn f32_dense_path_propagates_one_of_the_two_nan_payloads() {
    use crate::kernels::testutil::Owned;
    let x = f32::from_bits(0xffc0_0003);
    let y = f32::from_bits(0xff80_0007);
    let a = Owned::f32(&[8], &[x; 8]);
    let b = Owned::f32(&[8], &[y; 8]);
    let mut out = Owned::zeros_f32(&[8]);
    BinaryKernel {
        op: BinOp::Mul,
        flops: None,
    }
    .execute(&[a.view(), b.view()], &mut [out.view_mut()])
    .unwrap();
    for got in out.to_f32() {
        assert!(got.is_nan(), "f32 dense Mul turned NaN * NaN into a number");
        let bits = got.to_bits();
        // Quieted x, or quieted y.
        assert!(
            bits == x.to_bits() | 0x0040_0000 || bits == y.to_bits() | 0x0040_0000,
            "f32 dense Mul invented a NaN payload: {bits:#010x}"
        );
    }
}

/// Row-broadcast staging (`[R, C] op [R, 1]` and `[R, 1] op [R, C]`)
/// must match the scalar `NumericElem` reference bit-for-bit across
/// chunk boundaries for both `f16` and `bf16`.
#[test]
fn half_row_broadcast_matches_reference_across_chunk_boundaries() {
    let rows = 5usize;
    for inner in [1usize, 7, 16, HALF_STAGE_CHUNK - 1, HALF_STAGE_CHUNK + 19] {
        let n = rows * inner;
        let full_src = adversarial_f32(n);
        let row_src = adversarial_f32(rows + 3)[3..].to_vec();

        if HalfKind::F16.available() {
            let full_h: Vec<half::f16> = full_src.iter().map(|&f| half::f16::from_f32(f)).collect();
            let row_h: Vec<half::f16> = row_src.iter().map(|&f| half::f16::from_f32(f)).collect();
            for lhs_is_row in [false, true] {
                for op in OPS {
                    let mut got = vec![half::f16::ZERO; n];
                    let (lhs, rhs) = if lhs_is_row {
                        (row_h.as_slice(), full_h.as_slice())
                    } else {
                        (full_h.as_slice(), row_h.as_slice())
                    };
                    assert!(try_half_row_broadcast(
                        op, lhs, rhs, &mut got, rows, inner, lhs_is_row
                    ));
                    for (r, &row_val) in row_h.iter().enumerate() {
                        let s = row_val.to_acc();
                        for c in 0..inner {
                            let i = r * inner + c;
                            let v = full_h[i].to_acc();
                            let (a, b) = if lhs_is_row { (s, v) } else { (v, s) };
                            if (a.is_nan() && b.is_nan())
                                || (cfg!(miri) && (a.is_nan() || b.is_nan()))
                            {
                                assert!(got[i].is_nan());
                            } else {
                                let want = half::f16::from_f32(op.apply(a, b)).to_bits();
                                assert_eq!(
                                    got[i].to_bits(),
                                    want,
                                    "f16 row broadcast {} (lhs_is_row={lhs_is_row}, inner={inner}) mismatch at ({r},{c})",
                                    op.name()
                                );
                            }
                        }
                    }
                }
            }
        }

        if HalfKind::Bf16.available() {
            let full_b: Vec<half::bf16> =
                full_src.iter().map(|&f| half::bf16::from_f32(f)).collect();
            let row_b: Vec<half::bf16> = row_src.iter().map(|&f| half::bf16::from_f32(f)).collect();
            for lhs_is_row in [false, true] {
                for op in OPS {
                    let mut got = vec![half::bf16::ZERO; n];
                    let (lhs, rhs) = if lhs_is_row {
                        (row_b.as_slice(), full_b.as_slice())
                    } else {
                        (full_b.as_slice(), row_b.as_slice())
                    };
                    assert!(try_half_row_broadcast(
                        op, lhs, rhs, &mut got, rows, inner, lhs_is_row
                    ));
                    for (r, &row_val) in row_b.iter().enumerate() {
                        let s = row_val.to_acc();
                        for c in 0..inner {
                            let i = r * inner + c;
                            let v = full_b[i].to_acc();
                            let (a, b) = if lhs_is_row { (s, v) } else { (v, s) };
                            if (a.is_nan() && b.is_nan())
                                || (cfg!(miri) && (a.is_nan() || b.is_nan()))
                            {
                                assert!(got[i].is_nan());
                            } else {
                                let want = half::bf16::from_f32(op.apply(a, b)).to_bits();
                                assert_eq!(
                                    got[i].to_bits(),
                                    want,
                                    "bf16 row broadcast {} (lhs_is_row={lhs_is_row}, inner={inner}) mismatch at ({r},{c})",
                                    op.name()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
