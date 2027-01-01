use super::*;

#[test]
fn bf16_native_skip_rmsnorm_is_byte_exact_with_bf16_gamma() {
    assert_bf16_skip_byte_exact(true, [DataType::Float32; 2]);
}

#[test]
fn bf16_native_skip_rmsnorm_is_byte_exact_with_f32_gamma() {
    assert_bf16_skip_byte_exact(false, [DataType::Float32; 2]);
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable gpu-tests on a CUDA runner"
)]
fn bf16_native_skip_mixed_stat_widths_preserve_byte_exact_activations() {
    for stats in [
        [DataType::BFloat16, DataType::Float32],
        [DataType::Float32, DataType::BFloat16],
    ] {
        assert_bf16_skip_byte_exact(true, stats);
    }
}
