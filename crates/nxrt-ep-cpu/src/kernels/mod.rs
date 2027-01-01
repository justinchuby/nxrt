//! CPU kernels for the native provider and the external ORT bridge.
//!
//! Native ONNX candidates are converted before dispatch. Kernel selection
//! uses operator semantics, tensor layout and runtime CPU capabilities.
//! The ORT bridge exposes a separate versioned registry.
//!
//! ## Strided inputs
//!
//! Kernels accept non-contiguous inputs by reading through
//! [`to_dense_f32`]/[`to_dense_i64`], which materialize a view (applying its
//! strides and byte offset) into a dense row-major buffer using the shared EP
//! tensor accessors.

use nxrt_ep_api::kernel::check_arity;
use nxrt_ep_api::tensor::host::{
    checked_dense_byte_len, contiguous_f32_slice, elem_size, to_dense_bytes, to_dense_f32,
    to_dense_i64, write_dense_bytes, write_dense_f32,
};
use nxrt_ep_api::{EpError, OpKey, OpRegistry, Result, TensorMut, TensorView};
use nxrt_ir::opset26::{BIT_CAST_TYPES, CUM_PROD_TYPES};
use nxrt_ir::{DataType, try_resolve_axis};

use crate::strided::numel;

// ─── Kernel registry entry derivation ────────────────────────────────────────

/// Descriptor of one registered op for the plugin kernel-registry advertisement.
/// Derived from the real `OpRegistry` registration calls — not hand-maintained.
#[derive(Clone, Debug)]
pub struct CpuOpDescriptor {
    pub op_type: String,
    pub domain: String,
    pub since_version: u64,
    pub end_version: u64,
    /// Supported element types for the "T" type-constraint. Derived from the
    /// kernel's actual dtype dispatch — fail closed (f32-only) when unknown.
    pub supported_dtypes: &'static [DataType],
    /// Whether this kernel can execute through the fixed-width raw tensor ABI.
    ///
    /// Managed host-string kernels remain in the native registry but must not
    /// become ORT plugin `KernelRegistryEntry`s: that ABI has no string payload
    /// representation.
    pub supports_raw_tensor_abi: bool,
}

// ── Dtype categories ─────────────────────────────────────────────────────────
//
// Derived from actual kernel dispatch macros/implementations:
// - `dispatch_arith!` → ARITH_DTYPES (f32,f16,bf16,f64,i8..u64)
// - `dispatch_float!` → FLOAT_DTYPES (f32,f16,bf16,f64)
// - byte-movers (Identity,Reshape,etc.) → ALL_DTYPES
// - f32-only kernels → F32_ONLY
// - comparison/logical → handled per-op

/// All dtypes the CPU EP can physically handle (byte-mover ops).
static ALL_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
    DataType::Bool,
];

/// Signed arithmetic types supported by `Neg`.
static SIGNED_ARITH_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
];

/// Dtypes supported by `dispatch_arith!` (arithmetic ops).
static ARITH_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

/// Dtypes supported by `dispatch_float!` (transcendental/accumulate ops).
static FLOAT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
];

/// Fail-closed default: only f32.
static F32_ONLY: &[DataType] = &[DataType::Float32];

/// Every dtype used by a recovered block projection.
///
/// This op is block-quantized, so it is *inherently* mixed-dtype: `A`, `scales`,
/// the optional `bias` and `Y` are float, `B` and the optional `zero_points` are
/// packed `uint8`, and the optional `g_idx` is `int32`. The plugin's node filter
/// (`node_passes_dtype_filter`) requires **every** input and output dtype of a
/// node to appear in this list, so declaring the float set alone silently
/// excluded the op from every claim: an int4 decode graph ran on ORT's CPU
/// kernels even when this EP was the selected one.
///
/// The float members are exactly what `require_float_compute_dtype` accepts for
/// `A`/`scales`/`Y` in `matmul_nbits::MatMulNBitsKernel::execute`, and the
/// integer members are exactly the `require_dtype` calls beside them, so this
/// list is derived from the kernel rather than widened to make a test pass.
static MATMUL_NBITS_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Uint8,
    DataType::Int32,
];

/// The float dtypes `require_float_compute_dtype` accepts.
///
/// Also what the MLAS-backed `Conv` accepts. Those kernels compute in f32 and
/// widen or narrow around it, so they cover f16 and bf16 but genuinely cannot
/// do f64 -- `ConvKernel::execute` rejects it outright. Distinct from
/// [`FLOAT_DTYPES`], which includes `Float64`.
///
/// Advertising `FLOAT_DTYPES` for such an op is an over-claim rather than a
/// harmless one: the plugin turns this list into the `KernelRegistryEntry`
/// dtype filter, so an f64 `Conv` would clear capability, get compiled, and
/// then fail at `Run` instead of being reported unsupported up front.
static FLOAT_COMPUTE_DTYPES: &[DataType] =
    &[DataType::Float32, DataType::Float16, DataType::BFloat16];

/// Union of native CPU Einsum dtypes across schema revisions.
///
/// The plugin registry can advertise only one static union. The provider's
/// schema-aware claim gate remains authoritative: BFloat16 is accepted only by
/// Einsum-28, while all other members are legal from Einsum-12 onward.
static EINSUM_DTYPES: &[DataType] = ARITH_DTYPES;

/// The two quantized storage dtypes `QLinearMatMul` operands may use.
static QUANTIZED_STORAGE_DTYPES: &[DataType] = &[DataType::Uint8, DataType::Int8];

static U8_ONLY: &[DataType] = &[DataType::Uint8];

static I32_ONLY: &[DataType] = &[DataType::Int32];
static I64_ONLY: &[DataType] = &[DataType::Int64];

/// Integer index/length inputs, matching `to_dense_i64`'s acceptance set.
static INDEX_DTYPES: &[DataType] = &[DataType::Int64, DataType::Int32];

/// DFT storage floats plus integer transform-length/axis controls. Per-slot
/// constraints prevent integer signals or outputs from entering the float kernel.
static DFT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];

/// STFT edges mix f32-compute signal/output tensors with integer scalar inputs.
static STFT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int32,
    DataType::Int64,
];

/// NonMaxSuppression mixes f32 geometry/thresholds with i64 limits/output.
static NMS_DTYPES: &[DataType] = &[DataType::Float32, DataType::Int64];
static STRING_ONLY: &[DataType] = &[DataType::String];
static STRING_BOOL_DTYPES: &[DataType] = &[DataType::String, DataType::Bool];
static STRING_I64_DTYPES: &[DataType] = &[DataType::String, DataType::Int64];
/// Exact dtype union for `pkg.nxrt._private::DsaIndexSelect` edges.
///
/// Inputs 0..=2 accept the three compute floats, input 3 is f32, and the sole
/// output is int64. Per-slot constraints below keep the input union from
/// widening the kernel contract.
static DSA_INDEX_SELECT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int64,
];

/// Per-input-slot dtype constraints for a mixed-dtype op.
///
/// `supported_dtypes_for_op` returns the *union* of the dtypes on an op's
/// edges, and the node filter tests membership in that union. For a uniform op
/// that is exact, but for a block-quantized op it is strictly weaker than the
/// kernel's own rule: `MatMulNBits`'s union contains both `float16` and
/// `uint8`, so a node with `float16` `zero_points` — which the ONNX contrib
/// spec permits, and which ORT's own kernel accepts — passes the union test
/// and is claimed, and then fails inside `execute` where the only outcome is a
/// run-time error.
///
/// These lists restore the missing precision. A slot listed here is checked
/// against its own set instead of the union; absent slots and slots not listed
/// keep the union rule. They must stay in step with the `require_dtype` calls
/// in the corresponding kernel's `execute`.
///
/// The same mechanism also fixes the *opposite* failure, which is the more
/// damaging one. `supported_dtypes_for_op` returns `FLOAT_DTYPES` for the
/// attention family, because that is what their tensor edges carry -- but
/// `RotaryEmbedding`'s `position_ids` is int64, and
/// `GroupQueryAttention`'s `seqlens_k` / `total_sequence_length` are int32. The
/// union test then rejects those slots and the node is silently handed to ORT's
/// CPU EP, even though our kernel runs it. That contradicts this EP's contract
/// (see `provider.rs::supports_op`): a node we can execute is never
/// delegated. Listing the integer slots explicitly is what makes the two most
/// important decode ops in the engine reachable at all;
/// `plugin_ort_e2e.rs::no_supported_node_is_ever_left_to_the_ort_cpu_ep` is the
/// falsifier, and it caught both of them.
pub fn input_dtype_constraints_for_op(
    op_type: &str,
    domain: &str,
) -> &'static [(usize, &'static [DataType])] {
    // A, B, scales, zero_points, g_idx, bias.
    static MATMUL_NBITS_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, U8_ONLY),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, U8_ONLY),
        (4, I32_ONLY),
        (5, FLOAT_COMPUTE_DTYPES),
    ];
    // Native packed projections use byte storage independently of activation arithmetic.
    static BLOCK_MATMUL_SLOTS: &[(usize, &[DataType])] = &[(1, U8_ONLY)];
    static BLOCK_MULTI_MATMUL_SLOTS: &[(usize, &[DataType])] = &[
        (1, U8_ONLY),
        (3, U8_ONLY),
        (5, U8_ONLY),
        (7, U8_ONLY),
        (9, U8_ONLY),
        (11, U8_ONLY),
        (13, U8_ONLY),
        (15, U8_ONLY),
    ];
    static BLOCK_SWIGLU_SLOTS: &[(usize, &[DataType])] =
        &[(1, U8_ONLY), (2, U8_ONLY), (3, U8_ONLY)];
    static BLOCK_SHORTCONV_SLOTS: &[(usize, &[DataType])] = &[(1, U8_ONLY), (4, U8_ONLY)];
    static BLOCK_MOE_SLOTS: &[(usize, &[DataType])] = &[(2, U8_ONLY), (4, U8_ONLY), (6, U8_ONLY)];
    static INTEGER_SLOTS: &[(usize, &[DataType])] = &[
        (0, QUANTIZED_STORAGE_DTYPES),
        (1, QUANTIZED_STORAGE_DTYPES),
        (2, QUANTIZED_STORAGE_DTYPES),
        (3, QUANTIZED_STORAGE_DTYPES),
    ];
    // a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale, y_zp.
    static QLINEAR_MATMUL_SLOTS: &[(usize, &[DataType])] = &[
        (0, QUANTIZED_STORAGE_DTYPES),
        (1, F32_ONLY),
        (2, QUANTIZED_STORAGE_DTYPES),
        (3, QUANTIZED_STORAGE_DTYPES),
        (4, F32_ONLY),
        (5, QUANTIZED_STORAGE_DTYPES),
        (6, F32_ONLY),
        (7, QUANTIZED_STORAGE_DTYPES),
    ];
    // X, position_ids, cos_cache, sin_cache.
    // X, cos_cache, sin_cache, position_ids.
    static ONNX_ROTARY_SLOTS: &[(usize, &[DataType])] = &[(3, INDEX_DTYPES)];
    // query, key, value, past_key, past_value, seqlens_k, total_sequence_length,
    // cos_cache, sin_cache, position_ids. `seqlens_k` is strictly int32 (the
    // kernel rejects anything else); the other two go through `to_dense_i64`.
    // Slot 9 is optional and only present with `do_rotary`, but leaving it
    // unlisted made a `do_rotary` GQA node with explicit int64 positions fail
    // the float union and go to ORT -- the exact bug this table exists to stop.
    static GQA_SLOTS: &[(usize, &[DataType])] =
        &[(5, I32_ONLY), (6, INDEX_DTYPES), (9, INDEX_DTYPES)];
    // QMoE stores its experts int4/int8-packed in uint8, so the float union
    // rejects the weight and zero-point slots outright. Slot order:
    // input, router_probs, fc1_w, fc1_scales, fc1_bias, fc2_w, fc2_scales,
    // fc2_bias, fc3_w, fc3_scales, fc3_bias, fc1_zp, fc2_zp, fc3_zp,
    // router_weights. Mirrors the `require_dtype` calls in `qmoe.rs`.
    static QMOE_SLOTS: &[(usize, &[DataType])] = &[
        (2, U8_ONLY),
        (5, U8_ONLY),
        (8, U8_ONLY),
        (11, U8_ONLY),
        (12, U8_ONLY),
        (13, U8_ONLY),
    ];
    // signal, dft_length?, axis? (DFT-20 axis is strictly int64).
    static DFT_SLOTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, INDEX_DTYPES), (2, I64_ONLY)];
    // size (int32 or int64 scalar).
    static WINDOW_SLOTS: &[(usize, &[DataType])] = &[(0, INDEX_DTYPES)];
    // signal, frame_step, window?, frame_length?
    static STFT_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, INDEX_DTYPES),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, INDEX_DTYPES),
    ];
    // boxes, scores, max_output_boxes_per_class?, iou_threshold?, score_threshold?
    static NMS_SLOTS: &[(usize, &[DataType])] = &[
        (0, F32_ONLY),
        (1, F32_ONLY),
        (2, I64_ONLY),
        (3, F32_ONLY),
        (4, F32_ONLY),
    ];
    static DSA_INDEX_SELECT_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, FLOAT_COMPUTE_DTYPES),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, F32_ONLY),
    ];
    static TEXT_STRING_INPUT: &[(usize, &[DataType])] = &[(0, STRING_ONLY)];
    static STRING_CONCAT_INPUTS: &[(usize, &[DataType])] = &[(0, STRING_ONLY), (1, STRING_ONLY)];
    static LINALG_FLOAT_INPUT0: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    static LINALG_LU_SOLVE_INPUTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, I32_ONLY), (2, FLOAT_DTYPES)];
    match (op_type, domain) {
        ("linalg_cholesky_ex" | "linalg_lu_factor_ex", nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN) => {
            LINALG_FLOAT_INPUT0
        }
        ("linalg_lu_solve", nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN) => LINALG_LU_SOLVE_INPUTS,
        (nxrt_ir::storage_attention::WITH_LOG_NORMALIZER, nxrt_ir::RUNTIME_DOMAIN) => &[
            (0, &[DataType::Float32]),
            (1, &[DataType::Float32]),
            (2, &[DataType::Float32]),
            (3, &[DataType::Float32, DataType::Bool]),
            (4, &[DataType::Float32]),
            (5, &[DataType::Float32]),
            (6, &[DataType::Int32, DataType::Int64]),
        ],
        (nxrt_ir::storage_attention::OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::storage_attention::INPUT_DTYPES
        }
        ("ReverseSequence", "") => nxrt_ep_api::reverse_sequence::INPUT_DTYPES,
        ("DequantizePacked", "") => nxrt_ir::dequantize_packed::INPUT_DTYPES,
        (
            nxrt_ir::packed_matmul::OP | nxrt_ir::packed_matmul::ROUNDED_OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => packed_matmul::INPUT_DTYPES,
        (nxrt_ir::packed_matmul::HALF_OP, nxrt_ir::RUNTIME_DOMAIN) => {
            packed_matmul::HALF_INPUT_DTYPES
        }
        ("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN)
        | (crate::optimizer::POST_BIAS, crate::optimizer::CPU_DOMAIN) => MATMUL_NBITS_SLOTS,
        ("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN) => BLOCK_MATMUL_SLOTS,
        ("BlockQuantizedMultiMatMul", nxrt_ir::RUNTIME_DOMAIN) => BLOCK_MULTI_MATMUL_SLOTS,
        ("BlockQuantizedSwiGLU", nxrt_ir::RUNTIME_DOMAIN) => BLOCK_SWIGLU_SLOTS,
        ("BlockQuantizedShortConv", nxrt_ir::RUNTIME_DOMAIN) => BLOCK_SHORTCONV_SLOTS,
        ("BlockQuantizedMoE", nxrt_ir::RUNTIME_DOMAIN) => BLOCK_MOE_SLOTS,
        ("MatMulInteger", "") => INTEGER_SLOTS,
        ("QLinearMatMul", "") => QLINEAR_MATMUL_SLOTS,
        ("RotaryEmbedding", "") => ONNX_ROTARY_SLOTS,
        ("GroupQueryAttention", nxrt_ir::RUNTIME_DOMAIN) => GQA_SLOTS,
        ("SelectedQuantizedExperts", nxrt_ir::RUNTIME_DOMAIN) => QMOE_SLOTS,
        ("DFT", "") => DFT_SLOTS,
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => WINDOW_SLOTS,
        ("STFT", "") => STFT_SLOTS,
        (nxrt_ep_api::negative_log_likelihood_loss::OP, "") => {
            nxrt_ep_api::negative_log_likelihood_loss::INPUT_DTYPES
        }
        ("CumProd", "") => nxrt_ir::opset26::CUM_PROD_INPUT_TYPES,
        ("NonMaxSuppression", "") => NMS_SLOTS,
        ("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_SLOTS,
        (
            nxrt_ir::routed_moe::OP | nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => nxrt_ir::routed_moe::INPUT_DTYPES,
        (nxrt_ir::quantized_grouped::OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::quantized_grouped::INPUT_DTYPES
        }
        (nxrt_ir::quantized_grouped::PACKED_OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::quantized_grouped::PACKED_INPUT_DTYPES
        }
        (nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::quantized_grouped::PACKED_SWIGLU_INPUT_DTYPES
        }
        (nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_INPUT_DTYPES
        }
        ("RegexFullMatch", "") | ("StringSplit", "") => TEXT_STRING_INPUT,
        ("StringConcat", "") => STRING_CONCAT_INPUTS,
        _ => &[],
    }
}

/// Per-output-slot dtype constraints for mixed-dtype ops.
///
/// Unlisted outputs use the op-wide union from [`supported_dtypes_for_op`].
/// Listed slots mirror the corresponding kernel's execute-time output checks.
pub fn output_dtype_constraints_for_op(
    op_type: &str,
    domain: &str,
) -> &'static [(usize, &'static [DataType])] {
    static DFT_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    static WINDOW_OUTPUTS: &[(usize, &[DataType])] = &[(0, ARITH_DTYPES)];
    static DSA_INDEX_SELECT_OUTPUTS: &[(usize, &[DataType])] = &[(0, I64_ONLY)];
    static REGEX_OUTPUTS: &[(usize, &[DataType])] = &[(0, &[DataType::Bool])];
    static STRING_SPLIT_OUTPUTS: &[(usize, &[DataType])] = &[(0, STRING_ONLY), (1, I64_ONLY)];
    static LINALG_CHOLESKY_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES), (1, I32_ONLY)];
    static LINALG_LU_FACTOR_OUTPUTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, I32_ONLY), (2, I32_ONLY)];
    static LINALG_LU_SOLVE_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    match (op_type, domain) {
        (nxrt_ir::storage_attention::WITH_LOG_NORMALIZER, nxrt_ir::RUNTIME_DOMAIN) => {
            &[(0, &[DataType::Float32]), (1, &[DataType::Float32])]
        }
        ("linalg_cholesky_ex", nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN) => LINALG_CHOLESKY_OUTPUTS,
        ("linalg_lu_factor_ex", nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN) => LINALG_LU_FACTOR_OUTPUTS,
        ("linalg_lu_solve", nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN) => LINALG_LU_SOLVE_OUTPUTS,
        ("DFT", "") => DFT_OUTPUTS,
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => WINDOW_OUTPUTS,
        ("DequantizePacked", "") => nxrt_ir::dequantize_packed::OUTPUT_DTYPES,
        (
            nxrt_ir::packed_matmul::OP
            | nxrt_ir::packed_matmul::ROUNDED_OP
            | nxrt_ir::packed_matmul::HALF_OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => packed_matmul::OUTPUT_DTYPES,
        ("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_OUTPUTS,
        (
            nxrt_ir::routed_moe::OP | nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => nxrt_ir::routed_moe::OUTPUT_DTYPES,
        (
            nxrt_ir::quantized_grouped::OP
            | nxrt_ir::quantized_grouped::PACKED_OP
            | nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP
            | nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => nxrt_ir::quantized_grouped::OUTPUT_DTYPES,
        ("RegexFullMatch", "") => REGEX_OUTPUTS,
        ("StringSplit", "") => STRING_SPLIT_OUTPUTS,
        (nxrt_ep_api::negative_log_likelihood_loss::OP, "") => {
            nxrt_ep_api::negative_log_likelihood_loss::OUTPUT_DTYPES
        }
        _ => &[],
    }
}

mod dtype_support;
pub use dtype_support::*;

/// Bind `$T` to the Rust integer type stored by `$dtype` and evaluate `$body`.
/// Non-integer dtypes return an actionable unsupported-dtype error for `$op`.
macro_rules! dispatch_integer {
    ($dtype:expr, $op:expr, $T:ident => $body:expr) => {{
        match $dtype {
            nxrt_ir::DataType::Int8 => {
                type $T = i8;
                $body
            }
            nxrt_ir::DataType::Int16 => {
                type $T = i16;
                $body
            }
            nxrt_ir::DataType::Int32 => {
                type $T = i32;
                $body
            }
            nxrt_ir::DataType::Int64 => {
                type $T = i64;
                $body
            }
            nxrt_ir::DataType::Uint8 => {
                type $T = u8;
                $body
            }
            nxrt_ir::DataType::Uint16 => {
                type $T = u16;
                $body
            }
            nxrt_ir::DataType::Uint32 => {
                type $T = u32;
                $body
            }
            nxrt_ir::DataType::Uint64 => {
                type $T = u64;
                $body
            }
            other => Err($crate::dtype::unsupported_dtype($op, other)),
        }
    }};
}

pub mod activations;
pub mod add;
pub(crate) mod affine_bank;
pub mod attention;
pub mod bit_cast;
mod bit_packing;
pub mod bitshift;
pub mod bitwise;
pub mod block_quantized_fused;
pub mod block_quantized_matmul;
pub mod block_quantized_moe;
pub mod cast;
pub mod causal_conv;
pub mod compress;
pub mod concat;
#[cfg(test)]
mod constant;
pub mod constant_of_shape;
pub mod contrib_fused;
pub mod dense_elementwise;
mod det;
pub mod dft;
pub mod dropout;
pub mod dsa_index_select;
pub mod einsum;
pub mod elementwise;
#[cfg(any(test, target_arch = "aarch64"))]
mod exact_split;
pub mod expand;
pub mod eye_like;
pub(crate) mod flops;
pub mod fused_attention;
pub mod fused_gemm;
pub mod fused_matmul_bias;
pub mod gather;
pub mod gather_block_quantized;
pub mod gelu;
pub mod gemm;
pub mod group_query_attention;
mod half_gemm;
mod packed_bank;
mod random;
pub(crate) mod routed_moe;
// The GEMV is an F16C/AVX2 kernel with no portable body: off x86 the decode
// path is unchanged, so the module is not compiled at all rather than left as
// dead code.
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod bnns;
mod dequantize_packed;
mod dequantize_packed_gather;
mod expert_shapes;
mod ggml_im2col_back;
mod ggml_normalization;
mod ggml_packed_add;
mod ggml_reduction;
mod ggml_selection;
mod ggml_unary;
mod ggml_upscale;
pub mod governed_weight_cache;
mod grouped_matmul;
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
mod half_gemv;
pub mod hardmax;
mod host_rows;
pub mod identity;
pub mod index_share;
pub mod indexing;
pub(crate) mod int4_nibble;
mod integer_reduce;
pub mod is_inf;
pub mod is_nan;
pub mod layernorm;
mod linalg_ops;
pub mod linear_attention;
pub mod log_softmax;
pub mod logical;
pub mod lp_normalization;
pub mod matmul;
pub mod matmul_nbits;
mod matrix_ops;
pub mod moe;
pub mod movement_ops;
mod negative_log_likelihood_loss;

mod packed_matmul;
pub mod packed_varlen_attention;
pub mod pad;
pub(crate) mod qgemm_native;
pub mod qlinear_matmul;
pub mod qmoe;
pub mod quantization;
pub mod reduce;
pub mod reduce_ops;
pub mod relu;
pub mod reshape;
mod reverse_sequence;
pub mod rmsnorm;
mod rnn;
pub mod rotary_embedding;
pub mod sdpa;
pub mod selection;
pub mod sequence;
#[cfg(test)]
mod shape;
pub mod simd_activations;
pub mod simd_normalize;
pub mod simd_quant;
pub mod simd_sumsq;
pub mod skip_simplified_layernorm;
pub mod slice;
pub mod softmax;
mod softmax_geometry;
pub mod split;
pub mod stft;
pub mod tensor_scatter;
pub mod text;
pub mod transpose;
mod typed_workspace;
pub mod unary_math;
pub mod unsqueeze;
pub mod varlen_attention;
pub mod weight_transpose;
pub mod where_op;
pub mod window;

macro_rules! operator_group_modules {
    ($feature:literal; $($module:ident),+ $(,)?) => {
        $(
            #[cfg(feature = $feature)]
            pub mod $module;
        )+
    };
}

operator_group_modules!(
    "ops-cnn";
    affine_grid,
    batch_normalization,
    center_crop_pad,
    col2im,
    conv_transpose,
    deform_conv,
    grid_sample,
    max_roi_pool,
    max_unpool,
    mean_variance_normalization,
    norm_ops,
    pooling,
    resize,
    roi_align,
    space_depth,
);

#[cfg(feature = "ops-cnn")]
#[path = "conv_ref.rs"]
pub mod conv;
#[cfg(feature = "ops-cnn")]
mod conv_rank;

/// The set of ops the CPU EP implements for the Phase-1 BERT-on-CPU milestone.
pub const PHASE1_OPS: &[&str] = &[
    "MatMul",
    "Einsum",
    "SwiGLU",
    "GeGLU",
    "Expm1",
    "Log1p",
    "LogCumSumExp",
    "Pack",
    "Unpack",
    "GroupedMatMul",
    "Add",
    "Relu",
    "Reshape",
    "Transpose",
    "Gather",
    "LayerNormalization",
    // Elementwise binary (numpy broadcasting).
    "Sub",
    "Mul",
    "Div",
    "Mod",
    "Pow",
    "Min",
    "Max",
    "Sum",
    "Mean",
    // Elementwise unary.
    "Sqrt",
    "Erf",
    "Tanh",
    "Cast",
    "CastLike",
    // Additional elementwise unary math (unary_math.rs).
    "Abs",
    "Neg",
    "Reciprocal",
    "Exp",
    "Log",
    "Sign",
    "Floor",
    "Ceil",
    "Round",
    "Sin",
    "Cos",
    "Sigmoid",
    "Softplus",
    "Softsign",
    "Acos",
    "Acosh",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "Cosh",
    "Sinh",
    "Tan",
    "Elu",
    "LeakyRelu",
    "HardSigmoid",
    "Celu",
    "Mish",
    "HardSwish",
    // Logical / selection.
    "And",
    "Or",
    "Xor",
    "Not",
    "BitShift",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Where",
    // Reduction / normalization.
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceSumSquare",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "Softmax",
    "LogSoftmax",
    // Shape / data movement.
    "Shape",
    "Unsqueeze",
    "Expand",
    "Slice",
    "Constant",
    "Identity",
    "Concat",
    "Flatten",
    "Squeeze",
    "Split",
    "Unique",
    "Pad",
    "ConstantOfShape",
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
    "Size",
    "Trilu",
    "GatherElements",
    "GatherND",
    "ScatterElements",
    "ScatterND",
    "OneHot",
    "Compress",
    "Tile",
    "Range",
    "RNN",
    "GRU",
    "LSTM",
    "CumSum",
    "Clip",
    "ArgMax",
    "ArgMin",
    "TopK",
    "NonZero",
    "NonMaxSuppression",
    "Det",
    // GEMM.
    "Gemm",
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeLinear",
    "QLinearMatMul",
    "MatMulInteger",
    "Dropout",
];

/// Whether `op_type` is one of the Phase-1 ops the CPU EP can run.
pub fn is_phase1_op(op_type: &str) -> bool {
    PHASE1_OPS.contains(&op_type)
}

macro_rules! register_operator_group {
    ($function:ident, $feature:literal, |$registry:ident, $backend:ident| $body:block) => {
        #[cfg(feature = $feature)]
        fn $function($registry: &mut OpRegistry, $backend: crate::CpuBackend) $body

        #[cfg(not(feature = $feature))]
        fn $function(_: &mut OpRegistry, _: crate::CpuBackend) {}
    };
}

register_operator_group!(register_cnn_ops, "ops-cnn", |registry, backend| {
    registry.register(
        OpKey::new("GridSample", "", 16),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(grid_sample::GridSampleFactory { since_version: 16 }),
    );
    registry.register(
        OpKey::new("GridSample", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(grid_sample::GridSampleFactory { since_version: 20 }),
    );
    for version in nxrt_ir::roi_align::VERSIONS {
        registry.register(
            OpKey::new("RoiAlign", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(roi_align::Factory(version)),
        );
    }
    registry.register(
        OpKey::new("Resize", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(resize::ResizeFactory { since_version: 10 }),
    );
    registry.register(
        OpKey::new("Resize", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(resize::ResizeFactory { since_version: 11 }),
    );
    registry.register(
        OpKey::new("AffineGrid", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(affine_grid::AffineGridFactory),
    );
    for version in [9, 11, 22] {
        registry.register(
            OpKey::new("MaxUnpool", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(max_unpool::MaxUnpoolFactory(version)),
        );
    }
    registry.register(
        OpKey::new("Col2Im", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(col2im::Col2ImFactory),
    );
    registry.register(
        OpKey::new("ConvTranspose", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(conv_transpose::ConvTransposeFactory),
    );
    for version in [19, 22] {
        registry.register(
            OpKey::new("DeformConv", "", version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(deform_conv::Factory(version, backend)),
        );
    }
    for version in [1, 22] {
        registry.register(
            OpKey::new("MaxRoiPool", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(max_roi_pool::Factory(version)),
        );
    }
    registry.register_exact(
        OpKey::new(crate::optimizer::CONV_RELU, crate::optimizer::CPU_DOMAIN, 1),
        nxrt_ep_api::registry::CallSignature::new(2..=3, 1..=1).checked(|node| {
            !node.has_runtime_artifact()
                && (1..=2).any(|rank| crate::optimizer::conv_geometry_attributes(node, rank))
        }),
        nxrt_ep_api::registry::Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory::new(backend)),
    );
    registry.register_through(
        OpKey::new("Conv", "", 1),
        nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET - 1,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory::new(backend)),
    );
    registry.register(
        OpKey::new("Conv", "", nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory::new(backend)),
    );
    registry.register(
        OpKey::new("CenterCropPad", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(center_crop_pad::CenterCropPadFactory),
    );
    for version in [1, 7, 10, 11, 19, 22] {
        registry.register(
            OpKey::new("AveragePool", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(pooling::AveragePoolFactory),
        );
    }
    for version in [1, 8, 10, 11, 12, 22] {
        registry.register(
            OpKey::new("MaxPool", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(pooling::MaxPoolFactory),
        );
    }
    registry.register(
        OpKey::new("GlobalAveragePool", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalAveragePoolFactory),
    );
    registry.register(
        OpKey::new("GlobalMaxPool", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalMaxPoolFactory),
    );
    registry.register(
        OpKey::new("LpPool", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::LpPoolFactory),
    );
    registry.register(
        OpKey::new("GlobalLpPool", "", 2),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalLpPoolFactory),
    );
    registry.register_exact(
        OpKey::new(nxrt_ir::ai_ggml::POOL_2D_BACK, nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::registry::CallSignature::new(2..=2, 1..=1),
        nxrt_ep_api::registry::Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::Pool2dBackFactory),
    );
    registry.register(
        OpKey::new("SpaceToDepth", "", 13),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(space_depth::LegacySpaceToDepthFactory),
    );
    // BatchNormalization inference semantics are stable since opset 7, when
    // the legacy `is_test` attribute was removed.
    registry.register(
        OpKey::new("BatchNormalization", "", 7),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(batch_normalization::BatchNormalizationFactory),
    );
    registry.register(
        OpKey::new("InstanceNormalization", "", 6),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::InstanceNormFactory),
    );
    registry.register(
        OpKey::new("MeanVarianceNormalization", "", 29),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(mean_variance_normalization::MeanVarianceNormalizationFactory),
    );
    registry.register(
        OpKey::new("GroupNormalization", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::GroupNormFactory { since_version: 18 }),
    );
    registry.register(
        OpKey::new("GroupNormalization", "", 21),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::GroupNormFactory { since_version: 21 }),
    );
    registry.register(
        OpKey::new("PRelu", "", 16),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::PReluFactory),
    );
});

/// Build the Native registry. Standard ONNX operators have exactly one
/// executable revision. Other domains keep their own version ranges.
pub fn build_cpu_registry() -> nxrt_ep_api::Result<OpRegistry> {
    Ok(build_cpu_registry_with_resources(
        crate::CpuMemoryResources::default(),
        true,
        crate::CpuBackend::from_env()?,
    ))
}

/// Build the CPU registry AND return its plugin-visible registrations for
/// kernel-registry type-constraint advertisement. Native-only revisions remain
/// dispatchable without changing the shipped ORT plugin contract.
pub fn build_cpu_registry_with_descriptors()
-> nxrt_ep_api::Result<(OpRegistry, Vec<CpuOpDescriptor>)> {
    Ok(build_cpu_registry_with_descriptors_and_backend(
        crate::CpuBackend::from_env()?,
    ))
}

/// Describe a registry using an already resolved backend, without reading settings.
pub fn build_cpu_registry_with_descriptors_and_backend(
    backend: crate::CpuBackend,
) -> (OpRegistry, Vec<CpuOpDescriptor>) {
    let reg =
        build_cpu_registry_with_resources(crate::CpuMemoryResources::default(), false, backend);
    let descriptors = descriptors_from_registry(&reg);
    (reg, descriptors)
}

/// Derive one [`CpuOpDescriptor`] per plugin-visible entry in `reg`.
///
/// Reads the registry itself rather than a list accumulated during
/// registration. Those two had drifted: `register_cnn_ops` takes `&mut
/// OpRegistry` and so writes past the recording wrapper, which left 18 ops --
/// `PRelu`, `BatchNormalization`, `InstanceNormalization`,
/// `GroupNormalization`, `Conv`, and the pooling and resize family -- present
/// in the registry but absent from the descriptors.
///
/// That gap was not cosmetic. The plugin turns these descriptors into the
/// `KernelRegistryEntry` list, and `node_passes_dtype_filter` fails closed on
/// an op with no entry, so every one of those 18 was claimed by `supports_op`
/// and then dropped at capability time -- handing it to ORT's CPU EP, which is
/// exactly what this EP must never do. Deriving from [`OpRegistry::plugin_keys`]
/// keeps ordinary registrations aligned while allowing explicit native-only
/// revisions whose storage ABI the shipped plugin must not advertise.
fn descriptors_from_registry(reg: &OpRegistry) -> Vec<CpuOpDescriptor> {
    let mut descriptors: Vec<CpuOpDescriptor> = reg
        .plugin_keys()
        // These ROI kernels are supported only in standalone nxrt.
        .filter(|key| {
            !(key.domain.is_empty() && matches!(key.op_type.as_str(), "RoiAlign" | "MaxRoiPool"))
        })
        .map(|key| {
            let supports_raw_tensor_abi = input_dtype_constraints_for_op(&key.op_type, &key.domain)
                .iter()
                .chain(output_dtype_constraints_for_op(&key.op_type, &key.domain))
                .all(|(_, dtypes)| {
                    dtypes
                        .iter()
                        .any(|dtype| !matches!(dtype, DataType::String | DataType::Undefined))
                });
            let supported_dtypes = if key.op_type == "BitShift" && key.domain.is_empty() {
                nxrt_ep_api::bitshift::ORT_DTYPES
            } else if key.op_type == "Conv"
                && key.domain.is_empty()
                && key.since_version < nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET
            {
                nxrt_ir::conv::SCHEMA_PRE_BF16_DTYPES
            } else {
                supported_dtypes_for_op(&key.op_type, &key.domain)
            };
            CpuOpDescriptor {
                op_type: key.op_type.clone(),
                domain: key.domain.clone(),
                since_version: key.since_version,
                end_version: reg.explicit_end_version(key),
                supported_dtypes,
                supports_raw_tensor_abi,
            }
        })
        .collect();
    // `OpRegistry` iterates a hash map, so fix an order: callers leak these
    // into a `'static` slice ORT reads, and an unstable order makes any
    // downstream diff or snapshot test flap.
    descriptors.sort_by(|a, b| {
        (&a.domain, &a.op_type, a.since_version).cmp(&(&b.domain, &b.op_type, b.since_version))
    });
    descriptors
}

/// Build all factories against one immutable set of session memory resources.
pub(crate) fn build_cpu_registry_with_resources(
    resources: crate::CpuMemoryResources,
    standalone: bool,
    backend: crate::CpuBackend,
) -> OpRegistry {
    let host_cache = resources.expert_cache().clone();
    let derived_weights = resources.weight_memory().clone();
    let dense_weight_cache_bytes = resources.weight_cache_limits().dense_bytes;
    use nxrt_ep_api::registry::{CallSignature, Exposure};
    let mut rec = OpRegistry::new();
    rec.register_exact(
        OpKey::new(
            nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ),
        CallSignature::new(2..=8, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(routed_moe::softmax_first::Factory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::routed_moe::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=8, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(routed_moe::Factory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::quantized_grouped::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(4..=5, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::AffineFactory),
    );
    if standalone {
        rec.register_exact(
            OpKey::new(
                nxrt_ir::packed_matmul::ROUNDED_OP,
                nxrt_ir::RUNTIME_DOMAIN,
                1,
            ),
            CallSignature::new(2..=2, 1..=1),
            Exposure::Native,
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(packed_matmul::Factory),
        );
    }
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::PackedMatMul,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(packed_matmul::Factory),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::HalfWeightMatMul,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(packed_matmul::HalfFactory),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::PackedGroupedMatMul,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::PackedFactory::new(standalone)),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::PackedGroupedSwiGLU,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(grouped_matmul::PackedSwiGLUFactory),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::PackedExpertMlp,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(grouped_matmul::PackedExpertMlpFactory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::affine_gather::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=4, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather::AffineGatherFactory),
    );
    for name in ["Pack", "Unpack"] {
        rec.register(
            OpKey::new(name, "", 29),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(bit_packing::Factory),
        );
    }
    for name in ["PairwiseDistance", "PairwiseSquaredDistance"] {
        rec.register_exact(
            OpKey::new(name, nxrt_ir::RUNTIME_DOMAIN, 1),
            CallSignature::new(2..=2, 1..=1),
            Exposure::Native,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(matrix_ops::Factory),
        );
    }
    for &name in nxrt_ir::linalg_ops::OPS {
        rec.register(
            OpKey::new(name, nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(linalg_ops::Factory),
        );
    }
    rec.register(
        OpKey::new("GroupedMatMul", "", 29),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::Factory),
    );
    for (name, since) in nxrt_ir::standard_math::OPS {
        let factory: Box<dyn nxrt_ep_api::KernelFactory> = match name {
            "Expm1" | "Log1p" => Box::new(unary_math::StableUnaryFactory),
            "SwiGLU" | "GeGLU" => Box::new(activations::GatedActivationFactory),
            "LogCumSumExp" => Box::new(sequence::LogCumSumExpFactory),
            _ => unreachable!("unregistered standard math family for {name}"),
        };
        rec.register(
            OpKey::new(name, "", since),
            nxrt_ep_api::WorkspacePlanning::None,
            factory,
        );
    }
    register_cnn_ops(&mut rec, backend);
    #[cfg(feature = "ops-cnn")]
    if standalone {
        for (op, version) in [
            ("DepthToSpace", 1),
            ("SpaceToDepth", 1),
            ("SpaceToDepth", 13),
        ] {
            rec.register(
                OpKey::new(op, "", version),
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(space_depth::SpaceDepthFactory),
            );
        }
    }
    #[cfg(not(feature = "ops-cnn"))]
    let _ = standalone;
    rec.register(
        OpKey::new("MatMul", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(matmul::MatMulFactory::new(resources.clone(), backend)),
    );
    rec.register(
        OpKey::new("Einsum", "", 12),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(einsum::EinsumFactory::new_with_native_dtype_extensions(
            resources.clone(),
            standalone,
            backend,
        )),
    );
    for key in [
        OpKey::new("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN, 1),
        OpKey::new(crate::optimizer::POST_BIAS, crate::optimizer::CPU_DOMAIN, 1),
    ] {
        let signature = if key.domain == crate::optimizer::CPU_DOMAIN {
            CallSignature::new(3..=6, 1..=1)
                .min_input_slots(6)
                .checked(|n| matches!(n.inputs().get(5), Some(Some(_))))
        } else {
            CallSignature::new(3..=6, 1..=1)
        };
        rec.register_exact(
            key,
            signature,
            Exposure::Native,
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(matmul_nbits::MatMulNBitsFactory::new(
                resources.clone(),
                backend,
            )),
        );
    }
    rec.register_exact(
        OpKey::new("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=3, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_matmul::BlockQuantizedMatMulFactory::new(
            derived_weights.clone(),
            dense_weight_cache_bytes,
            backend,
        )),
    );
    rec.register_exact(
        OpKey::new(block_quantized_fused::OP_MULTI, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=17, 2..=8)
            .min_input_slots(4)
            .checked(|node| {
                // Each bank has a weight followed by an optional bias. Only the
                // last bias slot may be omitted without an explicit hole.
                let banks = node.outputs().len();
                (2 * banks..=2 * banks + 1).contains(&node.inputs().len())
                    && node.outputs().iter().all(Option::is_some)
                    && (0..banks).all(|i| node.inputs()[1 + 2 * i].is_some())
            }),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(
            block_quantized_fused::BlockQuantizedMultiMatMulFactory::new(derived_weights.clone()),
        ),
    );
    rec.register_exact(
        OpKey::new(block_quantized_fused::OP_SWIGLU, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=7, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_fused::BlockQuantizedSwiGluFactory::new(
            derived_weights.clone(),
        )),
    );
    rec.register_exact(
        OpKey::new(block_quantized_fused::OP_GATED, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=4, 1..=2),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(block_quantized_fused::GatedConvFactory),
    );
    rec.register_exact(
        OpKey::new(
            block_quantized_fused::OP_SHORTCONV,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ),
        CallSignature::new(3..=8, 1..=2),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_fused::BlockQuantizedShortConvFactory::new(
            derived_weights.clone(),
        )),
    );
    rec.register_exact(
        OpKey::new("BlockQuantizedMoE", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=9, 1..=1)
            .min_input_slots(5)
            .checked(|n| matches!(n.inputs().get(4), Some(Some(_)))),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_moe::BlockQuantizedMoEFactory::new(
            derived_weights.clone(),
            dense_weight_cache_bytes,
        )),
    );
    rec.register_exact(
        OpKey::new("IndexShare", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=7, 1..=3)
            .min_input_slots(6)
            .checked(|n| {
                n.inputs().get(5).is_some_and(Option::is_some)
                    && matches!(n.outputs(), [Some(_)] | [Some(_), Some(_), Some(_)])
            }),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(index_share::IndexShareFactory),
    );
    rec.register_exact(
        OpKey::new("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(4..=4, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(dsa_index_select::DsaIndexSelectFactory),
    );
    rec.register_exact(
        OpKey::new("VarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(5..=6, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(varlen_attention::VarlenAttentionFactory),
    );
    rec.register_exact(
        OpKey::new("PackedVarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(5..=5, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(packed_varlen_attention::PackedVarlenAttentionFactory),
    );
    rec.register_exact(
        OpKey::new("SparseKvGather", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=3, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::sparse_kv_gather::SparseKvGatherFactory),
    );
    rec.register_exact(
        OpKey::new("CompressedSparseAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(11..=20, 3..=6),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::compressed_sparse_attention::CompressedSparseAttentionFactory),
    );
    rec.register(
        OpKey::new("Add", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(add::AddFactory),
    );
    rec.register(
        OpKey::new("Relu", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(relu::ReluFactory),
    );
    rec.register(
        OpKey::new("Reshape", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reshape::ReshapeFactory),
    );
    rec.register(
        OpKey::new("Transpose", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(transpose::TransposeFactory),
    );
    rec.register(
        OpKey::new("Gather", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather::GatherFactory),
    );
    rec.register(
        OpKey::new("LayerNormalization", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(layernorm::LayerNormFactory),
    );
    // The optimizer's `MatMul + Add(bias)` fusion emits `FusedMatMulBias` in the
    // CPU domain; bind its kernel there so dispatch resolves the fused op by
    // (domain, op_type). It reuses the shared MatMul GEMM + broadcast-Add.
    rec.register_exact(
        OpKey::new("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=3, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_matmul_bias::FusedMatMulBiasFactory::new(
            resources.clone(),
            backend,
        )),
    );
    // The optimizer's `MatMul + Add(bias) + Relu` fusion emits `FusedGemm` in
    // the CPU domain; bind its kernel there so dispatch resolves the fused
    // op by (domain, op_type). It reuses the shared MatMul GEMM + broadcast-Add
    // + elementwise Relu.
    rec.register_exact(
        OpKey::new("FusedGemm", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=3, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedGemmFactory::new(
            resources.clone(),
            backend,
        )),
    );
    // The optimizer's SDPA-core fusion (MatMul(QKᵀ) → scale → [+mask] → Softmax
    // → MatMul(·V)) emits `FusedAttention` in the CPU domain; bind its
    // kernel there so dispatch resolves the fused op by (domain, op_type). It
    // reuses the shared MatMul GEMM (twice), broadcast-Add (mask) and the
    // extracted last-axis softmax helper.
    rec.register_exact(
        OpKey::new("FusedAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=4, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_attention::FusedAttentionFactory::new(backend)),
    );
    rec.register_exact(
        OpKey::new("GroupQueryAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=14, 1..=3)
            .min_input_slots(7)
            .checked(|n| {
                matches!(
                    n.inputs(),
                    [_, None, None, _, _, Some(_), Some(_), ..]
                        | [_, Some(_), Some(_), _, _, Some(_), Some(_), ..]
                )
            }),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(group_query_attention::GroupQueryAttentionFactory),
    );
    rec.register(
        OpKey::new("CompactGroupQueryAttention", "nxrt.internal", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(group_query_attention::CompactGqaFactory),
    );
    // The factory resolves the versioned dilation attribute for the standard op.
    if !standalone {
        rec.register_through(
            OpKey::new("CausalConvWithState", "", 27),
            28,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(causal_conv::CausalConvWithStateFactory),
        );
    }
    rec.register(
        OpKey::new("CausalConvWithState", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv::CausalConvWithStateFactory),
    );
    if !standalone {
        rec.register_through(
            OpKey::new("LinearAttention", "", 27),
            28,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(linear_attention::LinearAttentionFactory),
        );
    }
    if standalone {
        rec.register(
            OpKey::new("LinearAttention", "", 29),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(linear_attention::LinearAttentionFactory),
        );
    }
    // `BlockwiseEmbedding`: block-quantized embedding gather
    // (the Qwen3.5 `embed_tokens` table is uint8 with `bits = 8`). Shape-driven,
    // dequantizes on the fly to the graph's activation dtype.
    rec.register_exact(
        OpKey::new("BlockwiseEmbedding", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=4, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather_block_quantized::GatherBlockQuantizedFactory),
    );
    // Standard `ai.onnx::Attention`: the richer SDPA op with 3D/4D inputs,
    // GQA/MQA head sharing, a KV cache (`past_*`/`present_*`), causal masking,
    // softcap, and up to four outputs. Distinct from the contrib
    // `FusedAttention` above. The registry selects the newest revision at or
    // below the model opset; external KV lengths start at 24, windows at 25.
    for since_version in nxrt_ir::storage_attention::SOURCE_VERSIONS {
        rec.register(
            OpKey::new("Attention", "", u64::from(since_version)),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(attention::AttentionFactory { since_version }),
        );
    }
    if standalone {
        rec.register_exact(
            OpKey::new(
                nxrt_ir::storage_attention::WITH_LOG_NORMALIZER,
                nxrt_ir::RUNTIME_DOMAIN,
                1,
            ),
            CallSignature::new(3..=7, 2..=2),
            Exposure::PluginAndNative,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(attention::AttentionFactory { since_version: 25 }),
        );
    }
    rec.register_exact(
        OpKey::new(nxrt_ir::storage_attention::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=7, 1..=4),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(attention::StorageAttentionFactory),
    );
    rec.register_exact(
        OpKey::new("ChannelGelu", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=2, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::ChannelGeluFactory),
    );
    rec.register_exact(
        OpKey::new("ChannelTanhGelu", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=2, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::ChannelTanhGeluFactory),
    );
    rec.register_exact(
        OpKey::new("GuardedSwish", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=1, 1..=1),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::GuardedSwishFactory),
    );
    rec.register_exact(
        OpKey::new("ResidualLayerNormalization", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=5, 1..=4),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(contrib_fused::SkipLayerNormFactory),
    );
    rec.register(
        OpKey::new("SimplifiedLayerNormalization", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(contrib_fused::SimplifiedLayerNormFactory),
    );
    rec.register_exact(
        OpKey::new("ResidualRmsNormalization", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=4, 1..=4),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(skip_simplified_layernorm::SkipSimplifiedLayerNormFactory),
    );
    rec.register_exact(
        OpKey::new("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(3..=8, 1..=1)
            .min_input_slots(5)
            .checked(|n| matches!(n.inputs().get(4), Some(Some(_)))),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(moe::MoEFactory),
    );
    rec.register_exact(
        OpKey::new("SelectedQuantizedExperts", nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(4..=21, 1..=1)
            .min_input_slots(7)
            .checked(|n| matches!(n.inputs(), [_, _, _, _, _, Some(_), Some(_), ..])),
        Exposure::Native,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(qmoe::QMoEFactory::new(host_cache)),
    );
    // Standard-domain LLM/transformer primitives (ai.onnx). Registered at their
    // ONNX since_version; the registry resolves the highest since_version <=
    // model opset.
    //
    // `ai.onnx::Gelu` was added at opset 20 with the `approximate` attribute
    // ("none" = exact erf, "tanh" = tanh approximation).
    rec.register(
        OpKey::new("Gelu", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gelu::StdGeluFactory),
    );
    // `ai.onnx::RMSNormalization` added at opset 23.
    rec.register(
        OpKey::new("RMSNormalization", "", 23),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(rmsnorm::RmsNormFactory),
    );
    rec.register(
        OpKey::new("LpNormalization", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(lp_normalization::LpNormalizationFactory),
    );
    // `ai.onnx::RotaryEmbedding` added at opset 23.
    rec.register(
        OpKey::new("RotaryEmbedding", "", 23),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(rotary_embedding::RotaryEmbeddingFactory),
    );
    // `ai.onnx::Swish` added at opset 24: y = x·sigmoid(alpha·x).
    rec.register(
        OpKey::new("Swish", "", 24),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::SwishFactory),
    );
    // Elementwise binary broadcasting ops.
    rec.register(
        OpKey::new("Sub", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SubFactory),
    );
    rec.register(
        OpKey::new("Mul", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MulFactory),
    );
    rec.register(
        OpKey::new("Div", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::DivFactory),
    );
    let mod_28 = nxrt_ir::modulo::FLOAT_FLOOR_SINCE;
    if standalone {
        rec.register(
            OpKey::new("Mod", "", mod_28),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(elementwise::ModFactory {
                since_version: mod_28,
            }),
        );
    } else {
        rec.register(
            OpKey::new("Mod", "", 10),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(elementwise::ModFactory { since_version: 10 }),
        );
    }
    rec.register(
        OpKey::new("Pow", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::PowFactory),
    );
    rec.register(
        OpKey::new("IsInf", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(is_inf::IsInfFactory),
    );
    rec.register(
        OpKey::new("IsNaN", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(is_nan::IsNaNFactory),
    );
    rec.register(
        OpKey::new("EyeLike", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(eye_like::EyeLikeFactory),
    );
    rec.register(
        OpKey::new("Min", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MinFactory),
    );
    rec.register(
        OpKey::new("Max", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MaxFactory),
    );
    rec.register(
        OpKey::new("Sum", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SumFactory),
    );
    rec.register(
        OpKey::new("Mean", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MeanFactory),
    );
    // Elementwise unary ops.
    rec.register(
        OpKey::new("Sqrt", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SqrtFactory),
    );
    rec.register(
        OpKey::new("Erf", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::ErfFactory),
    );
    rec.register(
        OpKey::new("Tanh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::TanhFactory),
    );
    for opset in [1, 28] {
        rec.register(
            OpKey::new("Cast", "", opset),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastFactory { opset }),
        );
    }
    rec.register(
        OpKey::new("CastLike", "", 15),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(cast::CastLikeFactory { opset: 15 }),
    );
    for opset in [19, 24] {
        rec.register_native_only(
            OpKey::new("Cast", "", opset),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastFactory { opset }),
        );
        rec.register_native_only(
            OpKey::new("CastLike", "", opset),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastLikeFactory { opset }),
        );
    }
    rec.register(
        OpKey::new("BitCast", "", 26),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bit_cast::BitCastFactory),
    );
    // Identity: dtype-agnostic passthrough (raw byte copy).
    rec.register(
        OpKey::new("Identity", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(identity::IdentityFactory),
    );
    rec.register(
        OpKey::new("ReduceMean", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce::ReduceMeanFactory),
    );
    for version in nxrt_ep_api::negative_log_likelihood_loss::VERSIONS {
        rec.register(
            OpKey::new(nxrt_ep_api::negative_log_likelihood_loss::OP, "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(negative_log_likelihood_loss::Factory(version)),
        );
    }
    // Softmax: legacy coerce-to-2D at opset ≤ 12, per-axis at opset ≥ 13. The
    // provider's opset-aware lookup selects the version-correct kernel.
    if !standalone {
        rec.register(
            OpKey::new("Softmax", "", 1),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(softmax::SoftmaxLegacyFactory),
        );
    }
    rec.register(
        OpKey::new("Softmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(softmax::SoftmaxFactory),
    );
    // LogSoftmax shares Softmax's opset split: legacy flattened trailing axes
    // through opset 12, then one-axis normalization from opset 13.
    if !standalone {
        rec.register(
            OpKey::new("LogSoftmax", "", 1),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(log_softmax::LogSoftmaxLegacyFactory),
        );
    }
    rec.register(
        OpKey::new("LogSoftmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(log_softmax::LogSoftmaxFactory),
    );
    // Shape / data movement.
    rec.register(
        OpKey::new("Shape", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::tensor_metadata::ShapeFactory),
    );
    rec.register(
        OpKey::new("Unsqueeze", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unsqueeze::UnsqueezeFactory),
    );
    rec.register(
        OpKey::new("Expand", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(expand::ExpandFactory),
    );
    rec.register(
        OpKey::new("RegexFullMatch", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(text::RegexFullMatchFactory),
    );
    rec.register(
        OpKey::new("StringConcat", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(text::StringConcatFactory),
    );
    rec.register_native_only(
        OpKey::new("LabelEncoder", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::label_encoder::LabelEncoderFactory),
    );
    rec.register_native_only(
        OpKey::new("CategoryMapper", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::label_encoder::CategoryMapperFactory),
    );
    rec.register_native_only(
        OpKey::new("OneHotEncoder", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::one_hot_encoder::OneHotEncoderFactory),
    );
    rec.register_native_only(
        OpKey::new("ArrayFeatureExtractor", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::ml_features::FeatureExtractorFactory),
    );
    rec.register(
        OpKey::new("FeatureVectorizer", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::ml_features::FeatureVectorizerFactory),
    );
    rec.register(
        OpKey::new("LinearRegressor", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::ml_linear::LinearFactory),
    );
    rec.register(
        OpKey::new("SVMRegressor", "ai.onnx.ml", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::ml_linear::LinearFactory),
    );
    for op in ["LinearClassifier", "SVMClassifier"] {
        rec.register_native_only(
            OpKey::new(op, "ai.onnx.ml", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(nxrt_ep_ops::ml_linear::LinearFactory),
        );
    }
    rec.register_native_only(
        OpKey::new("TreeEnsemble", "ai.onnx.ml", 5),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::tree_ensemble::TreeEnsembleFactory),
    );
    for &op in nxrt_ep_ops::ml_preprocess::OPS {
        rec.register(
            OpKey::new(op, "ai.onnx.ml", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(nxrt_ep_ops::ml_preprocess::PreprocessFactory),
        );
    }
    rec.register(
        OpKey::new("StringSplit", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(text::StringSplitFactory),
    );
    rec.register(
        OpKey::new("Slice", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(slice::SliceFactory),
    );
    rec.register(
        OpKey::new("Split", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(split::SplitFactory),
    );
    rec.register(
        OpKey::new("Split", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(split::SplitFactory),
    );
    rec.register(
        OpKey::new("Unique", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::unique::UniqueFactory),
    );
    for version in [13, 22] {
        rec.register(
            OpKey::new("Dropout", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(dropout::DropoutFactory { opset: version }),
        );
    }
    rec.register(
        OpKey::new("Pad", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pad::PadFactory),
    );
    rec.register(
        OpKey::new("ConstantOfShape", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(constant_of_shape::ConstantOfShapeFactory),
    );
    for op in nxrt_ep_api::random::OPS {
        for version in nxrt_ep_api::random::VERSIONS {
            rec.register(
                OpKey::new(op, "", version),
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(random::RandomFactory(version)),
            );
        }
    }
    rec.register(
        OpKey::new("Constant", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::constant::ConstantFactory),
    );
    // GEMM.
    rec.register(
        OpKey::new("Gemm", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(gemm::GemmFactory::new(resources.clone(), backend)),
    );
    quantization::register_linear_quantization(&mut rec, standalone);
    rec.register(
        OpKey::new("DequantizePacked", "", 29),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(dequantize_packed::Factory),
    );
    let fixed = |arity| CallSignature::new(arity..=arity, 1..=1);
    nxrt_ep_ops::ops::register_private_op(
        &mut rec,
        nxrt_ep_ops::ops::PrivateOp::DequantizePackedGather,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(dequantize_packed_gather::Factory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::ai_ggml::PACKED_ADD, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=2, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_packed_add::Factory),
    );
    rec.register_exact(
        OpKey::new(
            nxrt_ir::ai_ggml::movement::PACKED_CPY,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ),
        CallSignature::new(1..=1, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_packed_add::CopyFactory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::ai_ggml::GET_ROWS_BACK, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(2..=2, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_reduction::GetRowsBackFactory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::ai_ggml::REPEAT_BACK, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=1, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_reduction::RepeatBackFactory),
    );
    rec.register_exact(
        OpKey::new(nxrt_ir::ai_ggml::IM2COL_BACK, nxrt_ir::RUNTIME_DOMAIN, 1),
        CallSignature::new(1..=1, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_im2col_back::Factory),
    );
    for op in nxrt_ir::ai_ggml::reduction::Reduction::ALL {
        rec.register_exact(
            OpKey::new(op.name(), nxrt_ir::RUNTIME_DOMAIN, 1),
            fixed(op.input_names().len()),
            Exposure::PluginAndNative,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(ggml_reduction::Factory),
        );
    }
    for op in [
        nxrt_ir::ai_ggml::selection::TOP_K,
        nxrt_ir::ai_ggml::selection::ARG_SORT,
    ] {
        rec.register_exact(
            OpKey::new(op, nxrt_ir::RUNTIME_DOMAIN, 1),
            CallSignature::new(1..=1, 1..=1),
            Exposure::PluginAndNative,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(ggml_selection::Factory),
        );
    }
    rec.register_exact(
        OpKey::new(
            nxrt_ir::ai_ggml::geometry::UPSCALE,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ),
        CallSignature::new(1..=1, 1..=1),
        Exposure::PluginAndNative,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ggml_upscale::Factory),
    );
    for kind in nxrt_ir::ai_ggml::normalization::Kind::ALL {
        rec.register_exact(
            OpKey::new(kind.name(), nxrt_ir::RUNTIME_DOMAIN, 1),
            fixed(kind.input_names().len()),
            Exposure::PluginAndNative,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(ggml_normalization::Factory),
        );
    }
    for &kind in nxrt_ir::ai_ggml::unary::Kind::ALL {
        if !kind.direct() {
            rec.register_exact(
                OpKey::new(kind.name(), nxrt_ir::RUNTIME_DOMAIN, 1),
                fixed(1),
                Exposure::PluginAndNative,
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(ggml_unary::Factory),
            );
        }
    }
    rec.register(
        OpKey::new("DynamicQuantizeLinear", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(quantization::DynamicQuantizeLinearFactory),
    );
    if standalone {
        rec.register(
            OpKey::new("MatMulInteger", "", 10),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(qlinear_matmul::integer::Factory),
        );
    }
    rec.register(
        OpKey::new("QLinearMatMul", "", 10),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(
            qlinear_matmul::QLinearMatMulFactory::new().with_scale_support(
                nxrt_ir::qlinear_matmul::ScaleSupport::for_standalone(standalone),
            ),
        ),
    );
    if standalone {
        let version = nxrt_ir::qlinear_matmul::HALF_SCALE_SINCE_VERSION;
        rec.register(
            OpKey::new("QLinearMatMul", "", version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(
                qlinear_matmul::QLinearMatMulFactory::new()
                    .with_scale_support(nxrt_ir::qlinear_matmul::ScaleSupport::FloatAndHalf),
            ),
        );
    }
    // --- Additional ep-cpu op coverage (op-coverage wave) ---------------------
    // Elementwise unary math (f32). Additive, default-domain-only registrations.
    rec.register(
        OpKey::new("Abs", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AbsFactory),
    );
    rec.register(
        OpKey::new("Neg", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::NegFactory),
    );
    rec.register(
        OpKey::new("Reciprocal", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::ReciprocalFactory),
    );
    rec.register(
        OpKey::new("Exp", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::ExpFactory),
    );
    rec.register(
        OpKey::new("Log", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::LogFactory),
    );
    rec.register(
        OpKey::new("Sign", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SignFactory),
    );
    rec.register(
        OpKey::new("Floor", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::FloorFactory),
    );
    rec.register(
        OpKey::new("Ceil", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CeilFactory),
    );
    rec.register(
        OpKey::new("Round", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::RoundFactory),
    );
    rec.register(
        OpKey::new("Sin", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SinFactory),
    );
    rec.register(
        OpKey::new("Cos", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CosFactory),
    );
    rec.register(
        OpKey::new("Sigmoid", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SigmoidFactory),
    );
    rec.register(
        OpKey::new("Softplus", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SoftplusFactory),
    );
    rec.register(
        OpKey::new("Softsign", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SoftsignFactory),
    );
    rec.register(
        OpKey::new("Acos", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AcosFactory),
    );
    rec.register(
        OpKey::new("Acosh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AcoshFactory),
    );
    rec.register(
        OpKey::new("Asin", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AsinFactory),
    );
    rec.register(
        OpKey::new("Asinh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AsinhFactory),
    );
    rec.register(
        OpKey::new("Atan", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AtanFactory),
    );
    rec.register(
        OpKey::new("Atanh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AtanhFactory),
    );
    rec.register(
        OpKey::new("Cosh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CoshFactory),
    );
    rec.register(
        OpKey::new("Sinh", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SinhFactory),
    );
    rec.register(
        OpKey::new("Tan", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::TanFactory),
    );
    rec.register(
        OpKey::new("Elu", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::EluFactory),
    );
    if standalone {
        rec.register(
            OpKey::new("Celu", "", 28),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(activations::Celu28Factory),
        );
    } else {
        rec.register(
            OpKey::new("Celu", "", 12),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(activations::CeluFactory),
        );
    }
    rec.register(
        OpKey::new("HardSwish", "", 14),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::HardSwishFactory),
    );
    rec.register(
        OpKey::new("Mish", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::MishFactory),
    );
    rec.register(
        OpKey::new("LeakyRelu", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::LeakyReluFactory),
    );
    rec.register(
        OpKey::new("HardSigmoid", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::HardSigmoidFactory),
    );
    rec.register(
        OpKey::new("Selu", "", 6),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::SeluFactory),
    );
    rec.register(
        OpKey::new("ThresholdedRelu", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(activations::ThresholdedReluFactory),
    );
    // Logical / selection.
    rec.register(
        OpKey::new("And", "", 7),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::AndFactory),
    );
    rec.register(
        OpKey::new("Or", "", 7),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::OrFactory),
    );
    rec.register(
        OpKey::new("Xor", "", 7),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::XorFactory),
    );
    rec.register(
        OpKey::new("Not", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::NotFactory),
    );
    rec.register(
        OpKey::new("Equal", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::EqualFactory),
    );
    rec.register(
        OpKey::new("Greater", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::GreaterFactory),
    );
    rec.register(
        OpKey::new("GreaterOrEqual", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::GreaterOrEqualFactory),
    );
    rec.register(
        OpKey::new("Less", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::LessFactory),
    );
    rec.register(
        OpKey::new("LessOrEqual", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(logical::LessOrEqualFactory),
    );
    rec.register(
        OpKey::new("Where", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(where_op::WhereFactory),
    );
    // Reductions (axes attribute or opset-13/18 axes input).
    rec.register(
        OpKey::new("ReduceSum", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceSumFactory),
    );
    rec.register(
        OpKey::new("ReduceMax", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceMaxFactory),
    );
    rec.register(
        OpKey::new("ReduceMin", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceMinFactory),
    );
    rec.register(
        OpKey::new("ReduceProd", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceProdFactory),
    );
    rec.register(
        OpKey::new("ReduceSumSquare", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceSumSquareFactory),
    );
    rec.register(
        OpKey::new("ReduceL1", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceL1Factory),
    );
    rec.register(
        OpKey::new("ReduceL2", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceL2Factory),
    );
    rec.register(
        OpKey::new("ReduceLogSum", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumFactory),
    );
    rec.register(
        OpKey::new("ReduceLogSumExp", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumExpFactory),
    );
    rec.register(
        OpKey::new("ReduceLogSumExp", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumExpFactory),
    );
    // Shape / data movement (dtype-agnostic byte movers).
    rec.register(
        OpKey::new("Concat", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(concat::ConcatFactory),
    );
    rec.register(
        OpKey::new("Flatten", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::FlattenFactory),
    );
    rec.register(
        OpKey::new("Squeeze", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::SqueezeFactory),
    );
    rec.register(
        OpKey::new("Size", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(nxrt_ep_ops::tensor_metadata::SizeFactory),
    );
    rec.register(
        OpKey::new("Trilu", "", 14),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::TriluFactory),
    );
    // Indexed data movement and sequence construction.
    for version in nxrt_ep_api::reverse_sequence::VERSIONS {
        rec.register(
            OpKey::new("ReverseSequence", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(reverse_sequence::ReverseSequenceFactory(version)),
        );
    }
    rec.register(
        OpKey::new("GatherElements", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(indexing::GatherElementsFactory),
    );
    for version in [11, 29] {
        rec.register(
            OpKey::new("GatherND", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(indexing::GatherNDFactory),
        );
    }
    for version in [11, 16, 18, 29] {
        rec.register(
            OpKey::new("ScatterElements", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(indexing::ScatterElementsFactory(version)),
        );
    }
    // ScatterND gained reduction at opset 16 and max/min reductions at opset 18.
    for version in [11, 16, 18, 29] {
        rec.register(
            OpKey::new("ScatterND", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(indexing::ScatterNDFactory(version)),
        );
    }
    rec.register(
        OpKey::new("OneHot", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(indexing::OneHotFactory {
            wrap_negative_indices: false,
        }),
    ); // TensorScatter (opset 24) standardizes the KV-cache update that GenAI
    // decoders previously expressed as ScatterND or a contrib op.
    rec.register(
        OpKey::new("TensorScatter", "", 24),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(tensor_scatter::TensorScatterFactory),
    );
    // OneHot-28 reuses this factory through version-floor lookup.
    rec.register(
        OpKey::new("OneHot", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(indexing::OneHotFactory {
            wrap_negative_indices: true,
        }),
    );
    rec.register(
        OpKey::new("BitShift", "", nxrt_ep_api::bitshift::SINCE_VERSION),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitshift::BitShiftFactory),
    );
    rec.register(
        OpKey::new("Compress", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(compress::CompressFactory),
    );
    rec.register(
        OpKey::new("Tile", "", 6),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(sequence::TileFactory),
    );
    if !standalone {
        rec.register_through(
            OpKey::new("Range", "", 11),
            26,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(sequence::RangeFactory),
        );
    }
    rec.register(
        OpKey::new("Range", "", 27),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(sequence::Range27Factory),
    );
    rec.register(
        OpKey::new("CumSum", "", 14),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(sequence::CumSumFactory),
    );
    for op in ["RNN", "GRU", "LSTM"] {
        if !standalone {
            rec.register_through(
                OpKey::new(op, "", 14),
                21,
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(rnn::Factory),
            );
        }
        rec.register(
            OpKey::new(op, "", 22),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(rnn::Factory),
        );
    }
    rec.register(
        OpKey::new("CumProd", "", 26),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(sequence::CumProdFactory),
    );
    rec.register(
        OpKey::new("HannWindow", "", 17),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(window::HannWindowFactory),
    );
    if !standalone {
        rec.register_through(
            OpKey::new("HammingWindow", "", 17),
            28,
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(window::HammingWindowFactory { since_version: 17 }),
        );
    }
    rec.register(
        OpKey::new("HammingWindow", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(window::HammingWindowFactory { since_version: 29 }),
    );
    rec.register(
        OpKey::new("BlackmanWindow", "", 17),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(window::BlackmanWindowFactory),
    );
    rec.register(
        OpKey::new("Det", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(det::Factory),
    );
    rec.register(
        OpKey::new("DFT", "", 17),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(dft::DftFactory),
    );
    rec.register(
        OpKey::new("STFT", "", 17),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(stft::StftFactory),
    );
    rec.register(
        OpKey::new("BitwiseAnd", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseAndFactory),
    );
    rec.register(
        OpKey::new("BitwiseOr", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseOrFactory),
    );
    rec.register(
        OpKey::new("BitwiseXor", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseXorFactory),
    );
    rec.register(
        OpKey::new("BitwiseNot", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseNotFactory),
    );
    // Value selection.
    rec.register(
        OpKey::new("Clip", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::ClipFactory),
    );
    rec.register(
        OpKey::new("ArgMax", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::ArgMaxFactory),
    );
    rec.register(
        OpKey::new("ArgMin", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::ArgMinFactory),
    );
    rec.register(
        OpKey::new("TopK", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::TopKFactory),
    );
    rec.register(
        OpKey::new("NonMaxSuppression", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::NonMaxSuppressionFactory),
    );
    rec.register(
        OpKey::new("NonZero", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(selection::NonZeroFactory {
            native_output: standalone,
        }),
    );
    rec.register(
        OpKey::new("Hardmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(hardmax::HardmaxFactory),
    );
    if standalone {
        rec.into_domain_revision("", nxrt_ir::TARGET_ONNX_OPSET)
    } else {
        rec
    }
}

mod overlap;
pub(super) use overlap::*;

/// Normalize a signed ONNX axis against `rank`, returning an actionable error
/// naming `op`, `raw`, and the valid range `[-rank, rank)`.
#[inline]
pub(super) fn resolve_axis(op: &str, raw: i64, rank: usize) -> Result<usize> {
    try_resolve_axis(raw, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: axis {raw} is out of range for rank {rank}; use an axis in [-{rank}, {rank})"
        ))
    })
}

#[cfg(test)]
pub(crate) mod testutil;

/// Detached one-output calls for provider tests. Give the registry real
/// positional slots even when a test only examines the prepared kernel.
#[cfg(test)]
pub(crate) fn test_call(id: nxrt_ir::NodeId, op: &str, count: u32) -> nxrt_ir::Node {
    nxrt_ir::Node::new(
        id,
        op,
        (0..count).map(|i| Some(nxrt_ir::ValueId(i))).collect(),
        vec![nxrt_ir::ValueId(count)],
    )
}

#[cfg(test)]
mod tests;

mod decoded_projection;
mod integer_simd;
mod packed_bytes;
mod packed_projection;
mod projection_input;
pub(crate) mod routing_workspace;
pub(crate) mod weight_cache;
