//! Internal device-portable logits sampling operator (`pkg.nxrt._private::SampleLogits`).
//!
//! Contract:
//! - Input 0 (`logits`): contiguous `Float32` tensor with shape `[vocab]`, `[1, vocab]`,
//!   or `[1, 1, vocab]` (`vocab >= 1`).
//! - Input 1 (`params`): contiguous `Float32` tensor with shape `[7]`:
//!   `[temperature, top_k as f32, top_p, min_p, greedy_flag (0.0 or 1.0), rng_value, temperature_last_flag (0.0 or 1.0)]`.
//!   When `temperature_last_flag != 0.0`, stages run in `llama.cpp` / `SamplerSequence::DEFAULT`
//!   order (`TopK -> TopP -> MinP -> Temperature`); otherwise `Temperature -> TopK -> TopP -> MinP`.
//! - Output 0 (`result`): contiguous `Int32` tensor with shape `[2]`:
//!   `[selected_token_id, non_finite_flag (0 or 1)]`.
//!
//! Any execution provider (Metal, CUDA, CPU, WebGPU) may claim this operator
//! through the standard kernel/graph-partition registry without custom C ABI
//! extensions.

/// Internal operator name under [`crate::RUNTIME_DOMAIN`].
pub const OP: &str = "SampleLogits";

/// Number of `f32` parameter elements in input 1 (`params`).
pub const PARAMS_LEN: usize = 7;

/// Number of `i32` output elements in output 0 (`result`: `[token_id, non_finite]`).
pub const RESULT_LEN: usize = 2;

/// Maximum `top_k` handled directly by the fast single-pass device sampler.
pub const MAX_FAST_TOP_K: usize = 64;

/// Typed input to the portable `SampleLogits` operator. The caller supplies
/// the random draw and resolves any history-dependent policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceSampleParams {
    /// Softmax temperature. `<= 0.0` or `1.0` means "no scaling".
    pub temperature: f32,
    /// Keep only the `top_k` highest-probability tokens. `0` disables.
    pub top_k: usize,
    /// Nucleus threshold in `(0, 1]`. `>= 1.0` disables.
    pub top_p: f32,
    /// Minimum probability relative to the max (`min_p * p_max`). `<= 0.0` disables.
    pub min_p: f32,
    /// Select the argmax token (ignore every filter and the RNG).
    pub greedy: bool,
    /// Uniform draw in `[0, 1)` used for the categorical pick when `!greedy`.
    pub rng_value: f32,
    /// When true, apply `TopK -> TopP -> MinP -> Temperature` (`llama.cpp` /
    /// `SamplerSequence::DEFAULT` order); when false, apply
    /// `Temperature -> TopK -> TopP -> MinP`.
    pub temperature_last: bool,
}

impl DeviceSampleParams {
    /// Pure greedy selection: argmax, no filters, no RNG.
    pub fn greedy() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            greedy: true,
            rng_value: 0.0,
            temperature_last: false,
        }
    }
}

impl DeviceSampleParams {
    /// Encode the fields in operator input order without applying sampling policy.
    pub fn encode(self) -> [f32; PARAMS_LEN] {
        encode_params(
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.greedy,
            self.rng_value,
            self.temperature_last,
        )
    }
}

/// Encode canonical sampling parameters into the fixed `[7]` `f32` tensor payload.
#[inline]
pub fn encode_params(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    greedy: bool,
    rng_value: f32,
    temperature_last: bool,
) -> [f32; PARAMS_LEN] {
    [
        temperature,
        top_k as f32,
        top_p,
        min_p,
        if greedy { 1.0 } else { 0.0 },
        rng_value,
        if temperature_last { 1.0 } else { 0.0 },
    ]
}

/// Extract the vocabulary extent from a single-row logits shape (`[V]`, `[1, V]`,
/// or `[1, 1, V]`), returning `None` for empty or multi-row shapes.
#[inline]
pub fn single_row_vocab(shape: &[usize]) -> Option<usize> {
    match *shape {
        [v] | [1, v] | [1, 1, v] if v > 0 => Some(v),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parameters_preserve_payload_order_and_flags() {
        assert_eq!(
            DeviceSampleParams::greedy().encode(),
            [1., 0., 1., 0., 1., 0., 0.]
        );
        let params = DeviceSampleParams {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.9,
            min_p: 0.1,
            greedy: false,
            rng_value: 0.4,
            temperature_last: true,
        };
        assert_eq!(params.encode(), [0.8, 32., 0.9, 0.1, 0., 0.4, 1.]);
    }
}
