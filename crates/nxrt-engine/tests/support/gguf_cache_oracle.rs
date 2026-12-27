//! Scalar reference comparisons for GGUF decoder outputs.
use half::f16;
use nxrt_ir::DataType;

pub fn near(actual: &[f32], expected: &[f32], label: &str) {
    compare(actual, expected, label, DataType::Float32);
}

pub fn compare(actual: &[f32], expected: &[f32], label: &str, storage: DataType) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            matches_scalar(a, e, storage),
            "{label}[{i}] actual={a} scalar={e} storage={storage:?}"
        );
    }
}

fn matches_scalar(a: f32, e: f32, storage: DataType) -> bool {
    if !a.is_finite() || !e.is_finite() {
        return false;
    }
    if (a - e).abs() <= 0.0001 * (1.0 + e.abs()) {
        return true;
    }
    // Scalar and vector reductions can straddle a half rounding midpoint.
    // Only stored FP16 values may differ by one adjacent representation.
    if storage != DataType::Float16 || a.is_sign_negative() != e.is_sign_negative() {
        return false;
    }
    let (x, y) = (f16::from_f32(a), f16::from_f32(e));
    x.to_f32() == a && y.to_f32() == e && x.to_bits().abs_diff(y.to_bits()) == 1
}

#[test]
fn adjacent_half_rounding_is_specific_to_stored_half_values() {
    let a = f16::from_bits(0x3001).to_f32();
    let e = f16::from_bits(0x3002).to_f32();
    assert!(matches_scalar(a, e, DataType::Float16));
    assert!(matches_scalar(-a, -e, DataType::Float16));
    assert!(!matches_scalar(a, e, DataType::Float32));
    assert!(!matches_scalar(a, e, DataType::BFloat16));
    assert!(!matches_scalar(0.125, e, DataType::Float16));
    assert!(!matches_scalar(a + f32::EPSILON, e, DataType::Float16));
    assert!(!matches_scalar(f32::INFINITY, e, DataType::Float16));
}
