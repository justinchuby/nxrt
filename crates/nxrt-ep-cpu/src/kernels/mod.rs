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

/// Determine the supported dtypes for a given (op_type, domain) based on the
/// actual kernel dispatch implementation. Fail closed: unknown ops get f32 only.
pub fn supported_dtypes_for_op(op_type: &str, domain: &str) -> &'static [DataType] {
    // Byte-mover ops: dtype-agnostic (just copy bytes, no arithmetic).
    match (op_type, domain) {
        ("Transpose", "") => nxrt_ir::transpose::DTYPES,
        ("Identity", "")
        | ("Reshape", "")
        | ("Flatten", "")
        | ("Squeeze", "")
        | ("Unsqueeze", "")
        | ("Expand", "")
        | ("Concat", "")
        | ("Slice", "")
        | ("Split", "")
        | ("Gather", "")
        | ("GatherElements", "")
        | ("GatherND", "")
        | ("ScatterElements", "")
        | ("ScatterND", "")
        | ("Shape", "")
        | ("Size", "")
        | ("Pad", "")
        | ("ConstantOfShape", "")
        | ("Constant", "")
        | ("Tile", "")
        | ("Compress", "")
        | ("Trilu", "")
        | ("OneHot", "")
        | ("Dropout", "")
        | ("Unique", "") => ALL_DTYPES,

        ("ReverseSequence", "") => nxrt_ep_api::reverse_sequence::DTYPES,
        ("StringConcat", "") => STRING_ONLY,
        ("LabelEncoder", "ai.onnx.ml") => nxrt_ep_ops::label_encoder::DTYPES,
        ("CategoryMapper", "ai.onnx.ml") => nxrt_ep_ops::label_encoder::CATEGORY_MAPPER_DTYPES,
        ("OneHotEncoder", "ai.onnx.ml") => nxrt_ep_ops::one_hot_encoder::DTYPES,
        ("ArrayFeatureExtractor", "ai.onnx.ml") => nxrt_ep_ops::ml_features::EXTRACT_DTYPES,
        ("FeatureVectorizer", "ai.onnx.ml") => nxrt_ep_ops::ml_features::VECTOR_DTYPES,
        (
            "LinearRegressor" | "LinearClassifier" | "SVMRegressor" | "SVMClassifier",
            "ai.onnx.ml",
        ) => nxrt_ep_ops::ml_linear::DTYPES,
        ("Binarizer" | "Normalizer" | "Scaler" | "Imputer", "ai.onnx.ml") => {
            nxrt_ep_ops::ml_preprocess::DTYPES
        }
        ("TreeEnsemble", "ai.onnx.ml") => nxrt_ep_ops::tree_ensemble::DTYPES,
        ("RegexFullMatch", "") => STRING_BOOL_DTYPES,
        ("StringSplit", "") => STRING_I64_DTYPES,

        // Arithmetic ops (dispatch_arith!): f32, f16, bf16, f64, int types.
        ("Add", "")
        | ("Sub", "")
        | ("Mul", "")
        | ("Div", "")
        | ("Mod", "")
        | ("Pow", "")
        | ("Min", "")
        | ("Max", "")
        | ("Sum", "")
        | ("Mean", "") => ARITH_DTYPES,

        // TensorScatter moves bytes rather than computing, but it is dispatched
        // through `dispatch_arith!`, so it claims exactly that set instead of
        // `ALL_DTYPES`. The claim has to be honest in both directions: the
        // plugin dtype filter requires *every* input and output dtype to be in
        // this set, and `write_indices` is Int64 — which ARITH_DTYPES covers, so
        // a real KV-cache node with an f16 cache and Int64 indices passes.
        ("TensorScatter", "") => ARITH_DTYPES,

        // MatMul/Gemm support f64 as well as the three native compute dtypes.
        ("MatMul", "") | ("Gemm", "") => FLOAT_DTYPES,

        // Static union across Einsum-12 and Einsum-28. The provider performs
        // the required opset-aware BFloat16 gate before claiming the node.
        ("Einsum", "") => EINSUM_DTYPES,
        ("Pack", "") => &[DataType::Uint8],
        ("Unpack", "") => nxrt_ir::packed_routed::WORD_DTYPES,
        ("GroupedMatMul", "") => nxrt_ir::standard_math::DTYPES,
        (nxrt_ep_api::negative_log_likelihood_loss::OP, "") => {
            nxrt_ep_api::negative_log_likelihood_loss::EDGE_DTYPES
        }
        (name, "")
            if nxrt_ir::standard_math::OPS
                .iter()
                .any(|&(op, _)| op == name) =>
        {
            nxrt_ir::standard_math::DTYPES
        }

        ("Abs", "") | ("Sign", "") => ARITH_DTYPES,
        ("Neg", "") => SIGNED_ARITH_DTYPES,

        // Float-only ops (dispatch_float! or explicit float handling).
        ("Sqrt", "")
        | ("Erf", "")
        | ("Tanh", "")
        | ("Exp", "")
        | ("Log", "")
        | ("Sigmoid", "")
        | ("Softplus", "")
        | ("Softsign", "")
        | ("Reciprocal", "")
        | ("Sin", "")
        | ("Cos", "")
        | ("Tan", "")
        | ("Acos", "")
        | ("Acosh", "")
        | ("Asin", "")
        | ("Asinh", "")
        | ("Atan", "")
        | ("Atanh", "")
        | ("Cosh", "")
        | ("Sinh", "")
        | ("Floor", "")
        | ("Ceil", "")
        | ("Round", "")
        | ("Relu", "")
        | ("Elu", "")
        | ("LeakyRelu", "")
        | ("HardSigmoid", "")
        | ("Selu", "")
        | ("ThresholdedRelu", "")
        | ("Celu", "")
        | ("HardSwish", "")
        | ("Mish", "") => FLOAT_DTYPES,

        // Softmax, LogSoftmax, ReduceMean, LayerNorm, etc.: float-only.
        ("Softmax", "")
        | ("LogSoftmax", "")
        | ("ReduceMean", "")
        | ("ReduceSum", "")
        | ("ReduceMax", "")
        | ("ReduceMin", "")
        | ("ReduceProd", "")
        | ("ReduceSumSquare", "")
        | ("ReduceL1", "")
        | ("ReduceL2", "")
        | ("ReduceLogSum", "")
        | ("ReduceLogSumExp", "")
        | ("LayerNormalization", "")
        | ("Gelu", "")
        | ("RMSNormalization", "")
        | ("RotaryEmbedding", "")
        | ("Swish", "")
        | ("Attention", "")
        | ("LpNormalization", "")
        | ("Hardmax", "") => FLOAT_DTYPES,

        // Cast/CastLike handle all types.
        ("Cast", "") | ("CastLike", "") => ALL_DTYPES,

        // Clip, ArgMax, ArgMin, TopK: arithmetic types.
        ("Clip", "") | ("ArgMax", "") | ("ArgMin", "") | ("TopK", "") => ARITH_DTYPES,

        // Logical: bool/int inputs.
        ("And", "") | ("Or", "") | ("Xor", "") | ("Not", "") => &[DataType::Bool],
        ("Equal", "")
        | ("Greater", "")
        | ("GreaterOrEqual", "")
        | ("Less", "")
        | ("LessOrEqual", "") => ARITH_DTYPES,

        // Where: all types (condition is bool, data can be anything).
        ("Where", "") => ALL_DTYPES,

        // NonZero: all types.
        ("NonZero", "") => ALL_DTYPES,
        ("NonMaxSuppression", "") => NMS_DTYPES,

        // Bitwise: integer types.
        ("BitShift", "")
        | ("BitwiseAnd", "")
        | ("BitwiseOr", "")
        | ("BitwiseXor", "")
        | ("BitwiseNot", "") => &[
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ],

        // IsInf, IsNaN: float inputs.
        ("IsInf", "") | ("IsNaN", "") => FLOAT_DTYPES,
        ("EyeLike", "") => nxrt_ir::eye_like::DTYPES,
        ("Det", "") => nxrt_ep_api::det::DTYPES,
        ("PairwiseDistance" | "PairwiseSquaredDistance", nxrt_ir::RUNTIME_DOMAIN) => {
            &[DataType::Float64]
        }
        (
            "linalg_inv" | "linalg_solve_triangular" | "linalg_qr" | "linalg_svd" | "linalg_eigh",
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => FLOAT_DTYPES,
        (
            "linalg_cholesky_ex" | "linalg_lu_factor_ex" | "linalg_lu_solve",
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => &[
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int32,
        ],

        // Quantization: specific types but advertise broad.
        ("DequantizePacked", "") => nxrt_ir::dequantize_packed::DTYPES,
        (
            nxrt_ir::packed_matmul::OP | nxrt_ir::packed_matmul::ROUNDED_OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
        ],
        (nxrt_ir::packed_matmul::HALF_OP, nxrt_ir::RUNTIME_DOMAIN) => {
            &[DataType::Float32, DataType::Float16, DataType::BFloat16]
        }
        (
            nxrt_ir::quantized_grouped::PACKED_OP
            | nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP
            | nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            nxrt_ir::RUNTIME_DOMAIN,
        ) => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Int32,
            DataType::Int64,
        ],
        ("DequantizeLinear", "") => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int4,
            DataType::Uint4,
            DataType::Int8,
            DataType::Uint8,
            DataType::Int32,
        ],
        ("MatMulInteger", "") => QUANTIZED_STORAGE_DTYPES,
        ("QuantizeLinear", "") | ("DynamicQuantizeLinear", "") | ("QLinearMatMul", "") => {
            ARITH_DTYPES
        }

        // Sequence/range ops.
        ("Range", "") => &[
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ],
        ("CumSum", "") => ARITH_DTYPES,
        ("RNN", "") | ("GRU", "") | ("LSTM", "") => nxrt_ep_api::rnn::DTYPES,
        ("CumProd", "") => CUM_PROD_TYPES,
        ("BitCast", "") => BIT_CAST_TYPES,

        // Window functions: size input is int32/int64 (slot 0), output is any
        // numeric dtype (ARITH_DTYPES) per ONNX schema and dispatch_arith!.
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => ARITH_DTYPES,
        ("DFT", "") => DFT_DTYPES,
        ("STFT", "") => STFT_DTYPES,

        // Native results of provider-selected standard subgraphs.
        ("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN)
        | ("FusedGemm", nxrt_ir::RUNTIME_DOMAIN)
        | ("FusedAttention", nxrt_ir::RUNTIME_DOMAIN)
        | ("GroupQueryAttention", nxrt_ir::RUNTIME_DOMAIN)
        | ("ResidualLayerNormalization", nxrt_ir::RUNTIME_DOMAIN)
        | ("ResidualRmsNormalization", nxrt_ir::RUNTIME_DOMAIN)
        | ("BlockwiseEmbedding", nxrt_ir::RUNTIME_DOMAIN) => FLOAT_DTYPES,

        ("ChannelGelu" | "ChannelTanhGelu" | "GuardedSwish", nxrt_ir::RUNTIME_DOMAIN) => F32_ONLY,
        ("SimplifiedLayerNormalization", "") => FLOAT_DTYPES,
        ("LinearAttention", "") | ("CausalConvWithState", "") => FLOAT_COMPUTE_DTYPES,

        ("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN)
        | (crate::optimizer::POST_BIAS, crate::optimizer::CPU_DOMAIN) => MATMUL_NBITS_DTYPES,
        // `moe.rs` widens f16/bf16 to f32, computes, and narrows on the way
        // out, so advertising f32 alone declined every realistic MoE node --
        // production mixtures are exported in half precision. `QMoE` is f32 in
        // and out with the experts carried as packed uint8, whose slots are
        // listed in `input_dtype_constraints_for_op`.
        ("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN) => FLOAT_COMPUTE_DTYPES,
        ("SelectedQuantizedExperts", nxrt_ir::RUNTIME_DOMAIN) => F32_ONLY,

        ("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_DTYPES,
        (nxrt_ir::storage_attention::WITH_LOG_NORMALIZER, nxrt_ir::RUNTIME_DOMAIN) => &[
            DataType::Float32,
            DataType::Bool,
            DataType::Int32,
            DataType::Int64,
        ],
        (nxrt_ir::storage_attention::OP, nxrt_ir::RUNTIME_DOMAIN) => {
            nxrt_ir::storage_attention::DTYPES
        }

        // Remaining pkg.nxrt._private custom ops: f32-only (fail closed).
        (_, nxrt_ir::RUNTIME_DOMAIN) => F32_ONLY,

        // CNN ops (feature-gated). `Conv` computes through MLAS in f32 and
        // rejects f64 in `ConvKernel::execute`, so it must not advertise it.
        (crate::optimizer::CONV_RELU, crate::optimizer::CPU_DOMAIN) => &[DataType::Float32],
        ("Conv", "") => nxrt_ir::conv::DTYPES,
        ("DeformConv", "") => nxrt_ir::deform_conv::DTYPES,
        ("MaxRoiPool", "") => nxrt_ir::max_roi_pool::DTYPES,
        ("RoiAlign", "") => nxrt_ir::roi_align::DTYPES,

        // The rest of the CNN family dispatches through `dispatch_float!` and
        // does handle f64.
        ("ConvTranspose", "")
        | ("AveragePool", "")
        | ("MaxPool", "")
        | ("MaxUnpool", "")
        | ("GlobalAveragePool", "")
        | ("GlobalMaxPool", "")
        | ("LpPool", "")
        | ("GlobalLpPool", "")
        | ("Resize", "")
        | ("GridSample", "")
        | ("AffineGrid", "")
        | ("Col2Im", "")
        | ("CenterCropPad", "")
        | ("SpaceToDepth", "")
        | ("BatchNormalization", "")
        | ("InstanceNormalization", "")
        | ("GroupNormalization", "")
        | ("PRelu", "") => FLOAT_DTYPES,
        ("MeanVarianceNormalization", "") => nxrt_ep_api::mean_variance_normalization::DTYPES,

        // NCHWC domain ops: f32-only.

        // Fail closed: unknown op → f32 only.
        _ => F32_ONLY,
    }
}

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

// ---------------------------------------------------------------------------
// Shared view helpers
// ---------------------------------------------------------------------------

/// Fill `count` consecutive `fill.len()`-byte elements at `dst` with repeated
/// copies of `fill`. Uses `write_bytes` (`memset`) when every byte of `fill`
/// is identical (including all-zero fills and 1-byte dtypes), and doubling
/// `copy_nonoverlapping` otherwise.
///
/// # Safety
/// - `count * fill.len()` must not overflow `usize` (callers verify byte length
///   up front).
/// - `dst` must be writable for `count * fill.len()` bytes (need not be
///   initialized) and disjoint from `fill`.
pub(super) unsafe fn fill_dense_elements(dst: *mut u8, count: usize, fill: &[u8]) {
    if count == 0 || fill.is_empty() {
        return;
    }
    let esize = fill.len();
    let total_bytes = count * esize;
    if fill.iter().all(|&b| b == fill[0]) {
        // SAFETY: `dst` covers `total_bytes` writable bytes.
        unsafe { std::ptr::write_bytes(dst, fill[0], total_bytes) };
        return;
    }
    // SAFETY: `dst` covers at least `esize` writable bytes disjoint from `fill`.
    unsafe { std::ptr::copy_nonoverlapping(fill.as_ptr(), dst, esize) };
    let mut filled = esize;
    while filled < total_bytes {
        let chunk = filled.min(total_bytes - filled);
        // SAFETY: `[dst, dst + chunk)` is initialized and disjoint from
        // `[dst + filled, dst + filled + chunk)` because `chunk <= filled`.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk) };
        filled += chunk;
    }
}

/// Conservatively check whether `input`'s addressed byte span (accounting for
/// arbitrary/negative strides) may overlap `output`'s addressed byte span.
///
/// Empty views never overlap; if either dtype has zero byte width or range
/// arithmetic overflows, conservatively returns `true` so callers take a
/// snapshot before writing.
fn tensor_byte_span(
    base: usize,
    byte_offset: usize,
    shape: &[usize],
    strides: &[i64],
    esize: usize,
) -> Option<Option<(i128, i128)>> {
    if shape.contains(&0) {
        return Some(None);
    }
    if esize == 0 {
        return None;
    }
    let Some(range) = nxrt_ir::ViewElementRange::new(shape, strides).ok()? else {
        return Some(None);
    };
    // Reject wrapped `base + byte_offset` or spans outside native address
    // space (`[0, usize::MAX + 1]`) by returning `None` (conservative overlap).
    let origin_usize = base.checked_add(byte_offset)?;
    let origin = i128::try_from(origin_usize).ok()?;
    let esize = i128::try_from(esize).ok()?;
    let start = origin.checked_add(range.minimum().checked_mul(esize)?)?;
    let end = origin
        .checked_add(range.maximum().checked_mul(esize)?)?
        .checked_add(esize)?;
    let addr_limit = i128::try_from(usize::MAX).ok()?.checked_add(1)?;
    if start < 0 || end > addr_limit {
        return None;
    }
    Some(Some((start, end)))
}

fn spans_may_overlap(a: Option<Option<(i128, i128)>>, b: Option<Option<(i128, i128)>>) -> bool {
    let (Some(a_span), Some(b_span)) = (a, b) else {
        return true;
    };
    match (a_span, b_span) {
        (Some((a_start, a_end)), Some((b_start, b_end))) => a_start < b_end && b_start < a_end,
        _ => false,
    }
}

pub(super) fn view_may_overlap_output(input: &TensorView, output: &TensorMut) -> bool {
    let in_span = tensor_byte_span(
        input.data.0 as usize,
        input.byte_offset,
        input.shape,
        input.strides,
        input.dtype.byte_size(),
    );
    let out_span = tensor_byte_span(
        output.data.0 as usize,
        output.byte_offset,
        output.shape,
        output.strides,
        output.dtype.byte_size(),
    );
    spans_may_overlap(in_span, out_span)
}

pub(super) fn outputs_may_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    let a_span = tensor_byte_span(
        a.data.0 as usize,
        a.byte_offset,
        a.shape,
        a.strides,
        a.dtype.byte_size(),
    );
    let b_span = tensor_byte_span(
        b.data.0 as usize,
        b.byte_offset,
        b.shape,
        b.strides,
        b.dtype.byte_size(),
    );
    spans_may_overlap(a_span, b_span)
}

/// Exact element-level byte-overlap check for two outputs whose bounding spans
/// intersect (`outputs_may_overlap(a, b) == true`). Returns `true` when any
/// addressed byte is written by both outputs (or when address arithmetic cannot
/// prove disjointness), and `false` for genuinely disjoint interleaved strided
/// views (e.g. slots `{0, 3}` vs `{1, 2}`).
pub(super) fn outputs_actually_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    if !outputs_may_overlap(a, b) {
        return false;
    }
    if a.is_contiguous() && b.is_contiguous() {
        return true;
    }
    let (a_esize, b_esize) = (a.dtype.byte_size(), b.dtype.byte_size());
    if a_esize == 0 || b_esize == 0 {
        return true;
    }
    // Fast O(1) check on element 0 of each output before allocating intervals.
    if let (Some(a0), Some(b0)) = (
        (a.data.0 as usize).checked_add(a.byte_offset),
        (b.data.0 as usize).checked_add(b.byte_offset),
    ) && let (Ok(a0), Ok(b0), Ok(ae), Ok(be)) = (
        i128::try_from(a0),
        i128::try_from(b0),
        i128::try_from(a_esize),
        i128::try_from(b_esize),
    ) && let (Some(a0_end), Some(b0_end)) = (a0.checked_add(ae), b0.checked_add(be))
        && a0 < b0_end
        && b0 < a0_end
    {
        return true;
    }
    fn collect_intervals(out: &TensorMut) -> Option<Vec<(i128, i128)>> {
        // Bound exact element-level interval enumeration so huge strided views
        // (e.g. forward vs reversed 100M-element aliases) cannot exhaust memory;
        // views above this cap conservatively report overlap (`None` -> `true`).
        const MAX_EXACT_OVERLAP_ELEMENTS: usize = 65_536;
        let esize = out.dtype.byte_size();
        if esize == 0 {
            return None;
        }
        let n = nxrt_ir::checked_numel(out.shape)?;
        if n > MAX_EXACT_OVERLAP_ELEMENTS {
            return None;
        }
        let origin = i128::try_from((out.data.0 as usize).checked_add(out.byte_offset)?).ok()?;
        let esize_i = i128::try_from(esize).ok()?;
        let mut intervals = Vec::new();
        intervals.try_reserve_exact(n).ok()?;
        let rank = out.shape.len();
        let mut coords = vec![0usize; rank];
        for _ in 0..n {
            let mut elem_off = 0i128;
            for (&c, &s) in coords.iter().zip(out.strides) {
                elem_off =
                    elem_off.checked_add(i128::try_from(c).ok()?.checked_mul(i128::from(s))?)?;
            }
            let start = origin.checked_add(elem_off.checked_mul(esize_i)?)?;
            let end = start.checked_add(esize_i)?;
            intervals.push((start, end));
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        intervals.sort_unstable_by_key(|&(s, _)| s);
        Some(intervals)
    }

    let (Some(a_iv), Some(b_iv)) = (collect_intervals(a), collect_intervals(b)) else {
        return true;
    };
    let (mut i, mut j) = (0usize, 0usize);
    while i < a_iv.len() && j < b_iv.len() {
        let (as_, ae) = a_iv[i];
        let (bs, be) = b_iv[j];
        if as_ < be && bs < ae {
            return true;
        }
        if ae <= bs {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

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
pub(crate) mod testutil {
    //! Helpers to build owning-buffer-backed views for kernel unit tests.

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId, compute_contiguous_strides};

    /// Dense fixed-width fixture materialized with padded, reversed or packed
    /// origins. Input shapes are positive and source bytes are canonical dense.
    pub(crate) struct Repacked {
        backing: Vec<u128>,
        shape: Vec<usize>,
        strides: Vec<i64>,
        base: usize,
        offset: usize,
        dtype: DataType,
    }
    impl Repacked {
        pub(crate) fn new(source: &Owned, mode: usize) -> Self {
            let shape = source.shape.clone();
            let width = source.dtype.byte_size();
            let mut strides = compute_contiguous_strides(&shape)
                .expect("fixture shape has representable contiguous strides");
            if matches!(mode, 1..=3 | 5) {
                let mut step = if mode == 2 { 2 } else { 1 };
                for (axis, &dim) in shape.iter().enumerate().rev() {
                    strides[axis] = step;
                    step = step * dim as i64 + 3;
                }
            }
            let extent = shape
                .iter()
                .zip(&strides)
                .map(|(&d, &s)| (d - 1) * s as usize)
                .sum::<usize>();
            let offset = if mode == 3 {
                extent * width
            } else if mode == 5 {
                (shape[0] - 1) * strides[0] as usize * width
            } else {
                0
            };
            if mode == 3 {
                strides.iter_mut().for_each(|s| *s = -*s);
            }
            if mode == 5 {
                strides[0] = -strides[0];
            }
            let base = usize::from(mode == 4);
            let len = (extent + 1) * width + base;
            let mut backing = vec![0xccccccccccccccccccccccccccccccccu128; len.div_ceil(16)];
            let storage = unsafe {
                std::slice::from_raw_parts_mut(
                    backing.as_mut_ptr().cast::<u8>(),
                    backing.len() * 16,
                )
            };
            for (logical, value) in source.bytes.chunks_exact(width).enumerate() {
                let mut n = logical;
                let mut at = (offset + base) as i64;
                for (axis, &dim) in shape.iter().enumerate().rev() {
                    let coordinate = n % dim;
                    n /= dim;
                    at += coordinate as i64 * strides[axis] * width as i64;
                }
                let at = at as usize;
                storage[at..at + width].copy_from_slice(value);
            }
            Self {
                backing,
                shape,
                strides,
                base,
                offset,
                dtype: source.dtype,
            }
        }
        pub(crate) fn view(&self) -> TensorView<'_> {
            TensorView::new(
                DevicePtr(unsafe { self.backing.as_ptr().cast::<u8>().add(self.base).cast() }),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(self.offset)
        }
    }

    pub trait InitialWorkspaceForTest {
        fn initial_requirement(self) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceRequirement>;
    }
    impl InitialWorkspaceForTest for nxrt_ep_api::WorkspaceExecutionPreparation {
        fn initial_requirement(self) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceRequirement> {
            match self {
                Self::Ready(requirement) => Ok(requirement),
                Self::HostAdmission(minimum) => Ok(minimum.requirement()),
                Self::Bind(_) => Err(nxrt_ep_api::EpError::KernelFailed("test geometry requires a bound workspace refinement; resolve its prefix with a real owner".into())),
            }
        }
    }

    pub trait PreparedTestKernel: nxrt_ep_api::Kernel {
        fn execute_prepared(
            &self,
            inputs: &[nxrt_ep_api::TensorView],
            outputs: &mut [nxrt_ep_api::TensorMut],
        ) -> nxrt_ep_api::Result<()>;
    }
    fn execute_test_kernel(
        kernel: &dyn nxrt_ep_api::Kernel,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        use nxrt_ep_api::{ExecutionProvider, WorkspaceAdmissionRequest, WorkspaceTightFloor};
        let metadata = inputs
            .iter()
            .map(|input| {
                nxrt_ep_api::TensorMetadata::new(input.dtype, input.shape, !input.is_absent())
            })
            .collect::<Vec<_>>();
        let output_metadata = outputs
            .iter()
            .map(nxrt_ep_api::OutputMetadata::from_view)
            .collect::<Vec<_>>();
        let preparation = kernel.workspace_requirement_for_execution(
            inputs,
            outputs,
            &metadata,
            &output_metadata,
            None,
        )?;
        let provider = matches!(
            preparation,
            nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
        )
        .then(|| crate::CpuExecutionProvider::new().unwrap());
        let host = provider
            .as_ref()
            .and_then(|provider| provider.synchronous_host_workspace())
            .map(|service| service.execution_proof());
        let mut backing = Vec::<u128>::new();
        let resolved = preparation.resolve_execution(kernel, inputs, host, WorkspaceTightFloor::Unresolved, |request| {
            if let WorkspaceAdmissionRequest::Upgrade { .. } = request {
                return Ok((!backing.is_empty()).then(|| nxrt_ep_api::WorkspaceView::new(nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),backing.len()*16)));
            }
            let WorkspaceAdmissionRequest::Fit(requirement) = request else {
                return Err(nxrt_ep_api::EpError::KernelFailed("test Vec workspace has no governed tight-replacement service; use a real CPU pool fixture to test retirement".into()));
            };
            assert!(requirement.alignment <= std::mem::align_of::<u128>());
            backing.resize((requirement.capacity.preferred() as usize).div_ceil(16), 0);
            Ok((!backing.is_empty()).then(|| nxrt_ep_api::WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()), backing.len() * 16)))
        })?;
        kernel.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
    }
    impl<T: nxrt_ep_api::Kernel> PreparedTestKernel for T {
        fn execute_prepared(
            &self,
            inputs: &[nxrt_ep_api::TensorView],
            outputs: &mut [nxrt_ep_api::TensorMut],
        ) -> nxrt_ep_api::Result<()> {
            execute_test_kernel(self, inputs, outputs)
        }
    }
    impl PreparedTestKernel for dyn nxrt_ep_api::Kernel + '_ {
        fn execute_prepared(
            &self,
            inputs: &[nxrt_ep_api::TensorView],
            outputs: &mut [nxrt_ep_api::TensorMut],
        ) -> nxrt_ep_api::Result<()> {
            execute_test_kernel(self, inputs, outputs)
        }
    }

    #[test]
    fn prepared_test_adapter_keeps_host_admission_guard_through_success_error_and_unwind() {
        use nxrt_ep_api::{
            HostAdmissionAttempt, HostAdmissionDecision, HostAdmissionRequirement,
            HostWorkspaceOffer, Kernel, TensorMetadata, WorkspaceExecutionPreparation,
            WorkspaceRequirement,
        };
        struct Probe {
            pending: std::cell::Cell<bool>,
            discarded: std::cell::Cell<usize>,
            exit: u8,
        }
        impl Kernel for Probe {
            fn workspace_requirement_for_execution(
                &self,
                _: &[TensorView],
                _: &[TensorMut],
                _: &[TensorMetadata<'_>],
                _: &[nxrt_ep_api::OutputMetadata<'_>],
                _: Option<nxrt_ep_api::WorkspacePreparation>,
            ) -> nxrt_ep_api::Result<WorkspaceExecutionPreparation> {
                Ok(WorkspaceExecutionPreparation::HostAdmission(
                    HostAdmissionRequirement::new(WorkspaceRequirement {
                        capacity: nxrt_ep_api::CapacityRange::exact(16),
                        alignment: 16,
                        ..WorkspaceRequirement::NONE
                    })?,
                ))
            }
            fn prepare_host_workspace_admission(
                &self,
                _: &[TensorView],
                offer: HostWorkspaceOffer,
                _: HostAdmissionAttempt,
            ) -> nxrt_ep_api::Result<HostAdmissionDecision> {
                assert_eq!(offer.bytes(), 16);
                assert!(offer.tight_target().is_none());
                assert!(!self.pending.replace(true));
                Ok(HostAdmissionDecision::Ready)
            }
            fn discard_host_workspace_admission(&self) {
                assert!(self.pending.replace(false));
                self.discarded.set(self.discarded.get() + 1);
            }
            fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
                panic!("test adapter bypassed its workspace execution route")
            }
            fn execute_in_context(
                &self,
                _: &[TensorView],
                _: &mut [TensorMut],
                kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
            ) -> nxrt_ep_api::Result<()> {
                let workspace = kernel_execution_context.workspace();

                assert!(
                    self.pending.get(),
                    "cleanup guard must remain live through execution"
                );
                assert_eq!(workspace.unwrap().bytes(), 16);
                match self.exit {
                    0 => Ok(()),
                    1 => Err(nxrt_ep_api::EpError::KernelFailed(
                        "injected test adapter execution refusal".into(),
                    )),
                    _ => panic!("injected test adapter execution unwind"),
                }
            }
        }
        for exit in 0..3 {
            let probe = Probe {
                pending: std::cell::Cell::new(false),
                discarded: std::cell::Cell::new(0),
                exit,
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let kernel: &dyn Kernel = &probe;
                kernel.execute_prepared(&[], &mut [])
            }));
            match exit {
                0 => result.unwrap().unwrap(),
                1 => assert!(
                    result
                        .unwrap()
                        .unwrap_err()
                        .to_string()
                        .contains("execution refusal")
                ),
                _ => assert!(result.is_err()),
            }
            assert!(!probe.pending.get());
            assert_eq!(probe.discarded.get(), 1);
        }
    }

    /// Observe real issuer callbacks, including zero-byte requests, while
    /// keeping the ledger's pressure/retry protocol intact.
    #[derive(Clone)]
    pub struct RecordingGovernor(std::sync::Arc<RecordingBooks>);
    #[derive(Debug)]
    struct RecordingBooks {
        governor: nxrt_memory_governor::MemoryLedger,
        claims: std::sync::atomic::AtomicUsize,
        releases: std::sync::atomic::AtomicUsize,
    }
    impl RecordingGovernor {
        pub fn new(host_bytes: u64) -> Self {
            Self(std::sync::Arc::new(RecordingBooks {
                governor: nxrt_memory_governor::MemoryLedger::new(
                    nxrt_memory_governor::LeaseLedger::new(0, host_bytes, 0),
                ),
                claims: std::sync::atomic::AtomicUsize::new(0),
                releases: std::sync::atomic::AtomicUsize::new(0),
            }))
        }
        pub fn new_host(host_bytes: u64) -> Self {
            Self(std::sync::Arc::new(RecordingBooks {
                governor: nxrt_memory_governor::MemoryLedger::new(
                    nxrt_memory_governor::LeaseLedger::new_for_device(
                        nxrt_memory_api::DeviceKey::HOST,
                        0,
                        host_bytes,
                        0,
                    ),
                ),
                claims: std::sync::atomic::AtomicUsize::new(0),
                releases: std::sync::atomic::AtomicUsize::new(0),
            }))
        }
        /// Probe the actual test issuer; MemoryLease deliberately skips a
        /// zero-byte drop, so that wrapper cannot falsify this counter itself.
        pub fn probe_zero_release(&self) {
            nxrt_memory_governor::LeaseAccounting::release(
                self.0.as_ref(),
                nxrt_memory_api::Tier::Host,
                0,
            );
        }
        pub fn claims(&self) -> usize {
            self.0.claims.load(std::sync::atomic::Ordering::Relaxed)
        }
        pub fn releases(&self) -> usize {
            self.0.releases.load(std::sync::atomic::Ordering::Relaxed)
        }
        pub fn weight_memory(
            &self,
            holder: nxrt_memory_governor::HolderId,
        ) -> crate::DerivedWeightMemory {
            crate::DerivedWeightMemory::governed(self, holder).unwrap()
        }
    }
    impl nxrt_memory_governor::LeaseAccounting for RecordingBooks {
        fn authority_id(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
            Some(nxrt_memory_governor::MemoryAuthority::authority_id(
                &self.governor,
                nxrt_memory_api::Tier::Host,
            ))
        }
        fn try_claim(
            &self,
            tier: nxrt_memory_api::Tier,
            bytes: u64,
            role: nxrt_memory_api::MemoryRole,
        ) -> std::result::Result<(), nxrt_memory_api::MemoryError> {
            self.claims
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.governor.ledger().try_claim(tier, bytes, role)
        }
        fn release(&self, tier: nxrt_memory_api::Tier, bytes: u64) {
            self.releases
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            nxrt_memory_governor::LeaseAccounting::release(
                self.governor.ledger().as_ref(),
                tier,
                bytes,
            );
        }
    }
    impl nxrt_memory_governor::MemoryAuthority for RecordingGovernor {
        fn authority_id(
            &self,
            tier: nxrt_memory_api::Tier,
        ) -> nxrt_memory_governor::MemoryAuthorityId {
            self.0.governor.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: nxrt_memory_api::Tier,
            bytes: u64,
            role: nxrt_memory_api::MemoryRole,
            holder: nxrt_memory_governor::HolderId,
        ) -> std::result::Result<nxrt_memory_governor::MemoryLease, nxrt_memory_api::MemoryError>
        {
            nxrt_memory_governor::LeaseAccounting::try_claim(self.0.as_ref(), tier, bytes, role)?;
            Ok(nxrt_memory_governor::MemoryLease::new(
                tier,
                bytes,
                role,
                holder,
                self.0.clone(),
            ))
        }
        fn available(&self, tier: nxrt_memory_api::Tier) -> u64 {
            self.0.governor.available(tier)
        }
        fn used(&self, tier: nxrt_memory_api::Tier) -> u64 {
            self.0.governor.used(tier)
        }
        fn pressure_registry(
            &self,
            tier: nxrt_memory_api::Tier,
        ) -> Option<nxrt_memory_governor::PressureRegistry> {
            self.0.governor.pressure_registry(tier)
        }
    }

    /// A dense f32 buffer plus the shape/stride metadata a view needs.
    #[derive(Debug)]
    pub struct Owned {
        pub bytes: Vec<u8>,
        pub shape: Vec<usize>,
        pub strides: Vec<i64>,
        pub dtype: DataType,
    }

    impl Owned {
        pub fn f32(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float32,
            }
        }

        pub fn f64(shape: &[usize], data: &[f64]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 8);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float64,
            }
        }

        pub fn i64(shape: &[usize], data: &[i64]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 8);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Int64,
            }
        }

        pub fn i32(shape: &[usize], data: &[i32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Int32,
            }
        }

        /// An f16 buffer built by rounding `data` (given in f32) to half.
        pub fn f16(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float16,
            }
        }

        /// An f16 buffer built from raw 16-bit patterns (for adversarial
        /// NaN/inf/denormal cases that must survive without f32-reinterpret).
        pub fn f16_bits(shape: &[usize], bits: &[u16]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float16,
            }
        }

        /// A bf16 buffer built by rounding `data` (given in f32) to bfloat16.
        pub fn bf16(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::BFloat16,
            }
        }

        /// A bf16 buffer built from raw 16-bit patterns.
        pub fn bf16_bits(shape: &[usize], bits: &[u16]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::BFloat16,
            }
        }

        /// A u8 buffer.
        pub fn u8(shape: &[usize], data: &[u8]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            Self {
                bytes: data.to_vec(),
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Uint8,
            }
        }

        pub fn bool_(shape: &[usize], data: &[bool]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let bytes = data.iter().map(|&b| b as u8).collect();
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Bool,
            }
        }

        /// A zero-filled f32 output buffer of `shape`.
        pub fn zeros_f32(shape: &[usize]) -> Self {
            let n: usize = shape.iter().product();
            Self::f32(shape, &vec![0.0; n])
        }

        /// A zero-filled output buffer of `shape` with element type `dtype`.
        pub fn zeros(dtype: DataType, shape: &[usize]) -> Self {
            let n: usize = shape.iter().product();
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            Self {
                bytes: vec![0u8; dtype.storage_bytes(n)],
                shape: shape.to_vec(),
                strides,
                dtype,
            }
        }

        /// Override strides/shape to expose the same bytes as a strided view
        /// (e.g. a transpose without copying).
        pub fn with_view(mut self, shape: &[usize], strides: &[i64]) -> Self {
            self.shape = shape.to_vec();
            self.strides = strides.to_vec();
            self
        }

        pub fn view(&self) -> TensorView<'_> {
            TensorView::new(
                DevicePtr(self.bytes.as_ptr() as *const std::ffi::c_void),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
        }

        pub fn view_mut(&mut self) -> TensorMut<'_> {
            TensorMut::new(
                DevicePtrMut(self.bytes.as_mut_ptr() as *mut std::ffi::c_void),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
        }

        pub fn to_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        pub fn to_f64(&self) -> Vec<f64> {
            self.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect()
        }

        pub fn to_i64(&self) -> Vec<i64> {
            self.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect()
        }

        pub fn to_i32(&self) -> Vec<i32> {
            self.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        pub fn to_bool(&self) -> Vec<bool> {
            self.bytes.iter().map(|&b| b != 0).collect()
        }

        /// Widen an f16 buffer to f32 for comparison.
        pub fn to_f16_as_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }

        /// The raw 16-bit patterns of an f16/bf16 buffer (to assert no
        /// f32-reinterpret corruption of NaN/inf/denormal inputs).
        pub fn to_u16_bits(&self) -> Vec<u16> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }

        /// Widen a bf16 buffer to f32 for comparison.
        pub fn to_bf16_as_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }

        pub fn to_u8(&self) -> Vec<u8> {
            self.bytes.clone()
        }
    }
}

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
mod tests {

    #[test]
    fn unique_bfloat16_requires_current_revision() {
        use super::testutil::Owned;
        use nxrt_ep_api::{ExecutionProvider, resources::KernelExecutionContext};
        use nxrt_ir::{DataType, Node, NodeId, TensorLayout, ValueId, static_shape};

        let provider = crate::provider::CpuExecutionProvider::new().unwrap();
        let node = Node::new(
            NodeId(0),
            "Unique",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        let input = Owned::zeros(DataType::BFloat16, &[2]);
        for opset in [27, 29] {
            let claim = provider.supports_op(
                &node,
                opset,
                &[static_shape([2])],
                &[DataType::BFloat16],
                &[TensorLayout::contiguous()],
            );
            if opset == 27 {
                assert!(claim.reason().unwrap().contains("requires opset 29"));
                assert!(provider.get_kernel(&node, &[vec![2]], opset).is_err());
            } else {
                let output = provider
                    .get_kernel(&node, &[vec![2]], opset)
                    .unwrap()
                    .execute_kernel_sized(
                        &[input.view()],
                        &[true],
                        KernelExecutionContext::new(None, None),
                    );

                assert!(claim.is_supported(), "{claim:?}");
                let output = output.unwrap();
                let y = output[0].as_ref().unwrap();
                assert_eq!(y.dtype, DataType::BFloat16);
                assert_eq!(y.shape, [1]);
            }
        }
    }

    #[test]
    fn dsa_index_select_advertises_exact_mixed_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(
            dtypes,
            &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Int64,
            ]
        );

        let constraints = input_dtype_constraints_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(constraints.len(), 4);
        assert_eq!(constraints[0], (0, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[1], (1, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[2], (2, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[3], (3, F32_ONLY));

        assert_eq!(
            output_dtype_constraints_for_op("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN),
            &[(0, I64_ONLY)]
        );
    }

    /// The plugin EP's node filter refuses a node unless *every* input and
    /// output dtype appears in this list, so a list written from the compute
    /// dtype alone silently excludes the whole op. `MatMulNBits` carries a
    /// `uint8` packed weight, an optional `uint8` zero-point and an optional
    /// `int32` `g_idx` alongside its float activation.
    #[test]
    fn matmul_nbits_advertises_its_quantized_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN);
        for required in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Int32,
        ] {
            assert!(
                dtypes.contains(&required),
                "MatMulNBits must advertise {required:?}; without it the plugin EP's \
                 dtype filter drops every node and ORT runs the op instead"
            );
        }
    }

    /// Same trap, other quantized matmul: `QLinearMatMul` mixes `uint8`/`int8`
    /// operands with `float` scales.
    #[test]
    fn qlinear_matmul_advertises_its_quantized_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("QLinearMatMul", "");
        for required in [DataType::Float32, DataType::Uint8, DataType::Int8] {
            assert!(
                dtypes.contains(&required),
                "QLinearMatMul must advertise {required:?}"
            );
        }
    }

    #[test]
    fn dft_advertises_floating_signal_output_and_integer_control_roles() {
        assert_eq!(supported_dtypes_for_op("DFT", ""), DFT_DTYPES);
        assert_eq!(
            input_dtype_constraints_for_op("DFT", ""),
            [(0, FLOAT_DTYPES), (1, INDEX_DTYPES), (2, I64_ONLY),]
        );
        assert_eq!(
            output_dtype_constraints_for_op("DFT", ""),
            [(0, FLOAT_DTYPES)]
        );
    }

    #[test]
    fn stft_advertises_only_its_f32_compute_and_scalar_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("STFT", "");
        assert_eq!(dtypes, STFT_DTYPES);
        assert!(!dtypes.contains(&DataType::Float64));

        let slots = input_dtype_constraints_for_op("STFT", "");
        assert_eq!(slots[0], (0, FLOAT_COMPUTE_DTYPES));
        assert_eq!(slots[1], (1, INDEX_DTYPES));
        assert_eq!(slots[2], (2, FLOAT_COMPUTE_DTYPES));
        assert_eq!(slots[3], (3, INDEX_DTYPES));
    }

    #[test]
    fn nms_advertises_exact_mixed_edge_dtypes() {
        assert_eq!(supported_dtypes_for_op("NonMaxSuppression", ""), NMS_DTYPES);
        assert_eq!(
            input_dtype_constraints_for_op("NonMaxSuppression", ""),
            [
                (0, F32_ONLY),
                (1, F32_ONLY),
                (2, I64_ONLY),
                (3, F32_ONLY),
                (4, F32_ONLY),
            ]
        );
    }

    use super::*;
    use crate::strided::{elem_offset, next_index};
    use nxrt_ep_api::tensor::view_in_bounds;
    use testutil::Owned;

    #[cfg(not(feature = "ops-cnn"))]
    #[test]
    fn minimal_registry_excludes_deselected_cnn_group() {
        use nxrt_operator_selection::CPU_OPERATOR_CATALOG;

        let registry = build_cpu_registry().unwrap();
        assert!(registry.lookup("MatMul", "ai.onnx", 21).is_some());
        for entry in CPU_OPERATOR_CATALOG
            .iter()
            .filter(|entry| entry.group.feature == "ops-cnn")
        {
            assert!(
                registry
                    .lookup(entry.op_type, entry.domain, entry.since_version)
                    .is_none(),
                "{}::{} should be excluded without ops-cnn",
                entry.domain,
                entry.op_type
            );
        }
    }

    #[test]
    fn shared_numeric_accessors_accept_unaligned_origins_and_strides() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;

        let floats = [f32::from_bits(0x7fc0_1234), -0., -3.5];
        for dtype in [DataType::Float32, DataType::Int32, DataType::Int64] {
            let encoded: Vec<Vec<u8>> = match dtype {
                DataType::Float32 => floats.iter().map(|v| v.to_le_bytes().to_vec()).collect(),
                DataType::Int32 => [-7i32, 0, 99]
                    .iter()
                    .map(|v| v.to_le_bytes().to_vec())
                    .collect(),
                _ => [-7i64, 0, 99]
                    .iter()
                    .map(|v| v.to_le_bytes().to_vec())
                    .collect(),
            };
            let size = dtype.byte_size();
            for stride in [1i64, 2, -2] {
                let strides = [stride];
                for offset in [0, size] {
                    // Aligned backing + one byte establishes misalignment even
                    // under allocators that normally overalign small objects.
                    let mut backing = [0u64; 8];
                    let len = std::mem::size_of_val(&backing);
                    // SAFETY: unique byte access to live all-bits-valid u64 storage.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), len)
                    };
                    bytes.fill(0xa5);
                    let origin = offset + if stride < 0 { 4 * size } else { 0 };
                    let positions: Vec<usize> = (0..3)
                        .map(|i| (1 + origin) as isize + i * stride as isize * size as isize)
                        .map(|i| i as usize)
                        .collect();
                    let mut touched = vec![false; bytes.len()];
                    for (&start, value) in positions.iter().zip(&encoded) {
                        bytes[start..start + size].copy_from_slice(value);
                        touched[start..start + size].fill(true);
                    }
                    {
                        let view = TensorView::new(
                            DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
                            dtype,
                            &[3],
                            &strides,
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(origin);
                        if dtype == DataType::Float32 {
                            assert_eq!(
                                to_dense_f32(&view)
                                    .unwrap()
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                        } else {
                            assert_eq!(to_dense_i64(&view).unwrap(), [-7, 0, 99]);
                        }
                    }
                    if dtype == DataType::Float32 {
                        for &start in &positions {
                            bytes[start..start + size].fill(0);
                        }
                        let mut out = TensorMut::new(
                            DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
                            dtype,
                            &[3],
                            &strides,
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(origin);
                        write_dense_f32(&mut out, &floats).unwrap();
                        for (&start, value) in positions.iter().zip(&encoded) {
                            assert_eq!(&bytes[start..start + size], value);
                        }
                    }
                    for (&byte, touched) in bytes.iter().zip(touched) {
                        if !touched {
                            assert_eq!(byte, 0xa5);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_f32_borrow_checks_alignment_but_accepts_empty_byte_storage() {
        use nxrt_ep_api::DevicePtr;
        use nxrt_ir::DeviceId;
        let storage = [0u64; 2];
        let pointer = storage.as_ptr().cast::<u8>().wrapping_add(1);
        let view = TensorView::new(
            DevicePtr(pointer.cast()),
            DataType::Float32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let error = contiguous_f32_slice(&view).unwrap_err().to_string();
        assert!(
            error.contains("aligned element origin") && error.contains("owned conversion"),
            "{error}"
        );
        let empty = TensorView::new(
            DevicePtr(pointer.cast()),
            DataType::Float32,
            &[0],
            &[1],
            DeviceId::cpu(),
        );
        assert!(contiguous_f32_slice(&empty).unwrap().is_empty());
        let floats = [1f32, 2.];
        let aligned = TensorView::new(
            DevicePtr(floats.as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let borrowed = contiguous_f32_slice(&aligned).unwrap();
        assert_eq!(borrowed.as_ptr(), floats.as_ptr());
        assert_eq!(borrowed, floats);
    }

    #[test]
    fn dense_roundtrip_contiguous() {
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let v = a.view();
        assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn dense_reads_transposed_view() {
        // Backing [2,3] row-major; expose as transposed [3,2] with strides [1,3].
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).with_view(&[3, 2], &[1, 3]);
        let v = a.view();
        // Transpose of [[1,2,3],[4,5,6]] is [[1,4],[2,5],[3,6]].
        assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    fn write_dense_contiguous_bulk_copies() {
        // Contiguous output takes the bulk-copy fast path.
        let mut backing = Owned::f32(&[2, 3], &[0.0; 6]);
        let mut out = backing.view_mut();
        write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(backing.to_f32(), vec![1., 2., 3., 4., 5., 6.]);
    }

    /// Transcription of the pre-bulk-copy `to_dense_bytes` body: the
    /// per-element strided walk with no contiguity fast path. This is the
    /// oracle the bulk-copy path must reproduce byte for byte.
    fn to_dense_bytes_via_strided_walk(view: &TensorView) -> Vec<u8> {
        let esize = elem_size(view.dtype).unwrap();
        let n = numel(view.shape);
        let mut out = vec![0u8; n * esize];
        if n == 0 {
            return out;
        }
        let origin = view.data_ptr::<u8>();
        let mut idx = vec![0usize; view.shape.len()];
        let mut w = 0usize;
        loop {
            let byte_off = elem_offset(view.strides, &idx) * esize as isize;
            // SAFETY: same in-shape, in-bounds read as the production walk.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    origin.offset(byte_off),
                    out.as_mut_ptr().add(w),
                    esize,
                );
            }
            w += esize;
            if !next_index(view.shape, &mut idx) {
                break;
            }
        }
        out
    }

    #[test]
    fn to_dense_bytes_bulk_copy_matches_the_strided_walk() {
        // The contiguous fast path must be byte-identical to the walk it
        // replaces. Odd dimensions and a rank-3 shape exercise the carry chain;
        // the payload spans the full `u8` range so a truncation or sign bug
        // could not hide.
        for shape in [
            vec![7usize],
            vec![3, 5],
            vec![2, 3, 7],
            vec![1, 41],
            vec![41, 1],
        ] {
            let n: usize = shape.iter().product();
            let data: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37) % 256) as u8).collect();
            let owned = Owned::u8(&shape, &data);
            let view = owned.view();
            assert!(view.is_contiguous(), "{shape:?} should be contiguous");
            assert_eq!(
                to_dense_bytes(&view).unwrap(),
                to_dense_bytes_via_strided_walk(&view),
                "bulk copy diverged from the strided walk for {shape:?}"
            );
            assert_eq!(to_dense_bytes(&view).unwrap(), data, "payload changed");
        }
    }

    #[test]
    fn to_dense_bytes_still_gathers_a_strided_view() {
        // Backing [2,3] row-major exposed as transposed [3,2] with strides
        // [1,3]: not contiguous, so the fast path must be skipped and the
        // gather must still apply the strides. Without this the fast path could
        // be reached unconditionally and every test above would still pass.
        let owned = Owned::u8(&[2, 3], &[1, 2, 3, 4, 5, 6]).with_view(&[3, 2], &[1, 3]);
        let view = owned.view();
        assert!(!view.is_contiguous());
        assert_eq!(to_dense_bytes(&view).unwrap(), vec![1, 4, 2, 5, 3, 6]);
        assert_eq!(
            to_dense_bytes(&view).unwrap(),
            to_dense_bytes_via_strided_walk(&view)
        );
    }

    #[test]
    fn to_dense_bytes_reads_multi_byte_elements_whole() {
        // `esize > 1` is where a byte/element unit mix-up in the bulk copy
        // shows up: it must copy `n * esize` bytes, not `n`.
        let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
        let owned = Owned::i64(&[2, 3], &data);
        let view = owned.view();
        let dense = to_dense_bytes(&view).unwrap();
        assert_eq!(dense.len(), 6 * 8);
        assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));
        assert_eq!(dense, owned.bytes);
    }

    #[test]
    fn write_dense_bytes_bulk_copy_and_scatter_agree_with_their_layouts() {
        // The same payload written through a contiguous output (fast path) and
        // through a transposed output (strided scatter) must land in storage
        // the way each layout dictates, so the fast path cannot be taken
        // unconditionally.
        let payload: Vec<u8> = (1..=6u8).collect();

        let mut contiguous = Owned::u8(&[2, 3], &[0; 6]);
        write_dense_bytes(&mut contiguous.view_mut(), &payload).unwrap();
        assert_eq!(contiguous.bytes, payload);

        let mut strided = Owned::u8(&[2, 3], &[0; 6]).with_view(&[3, 2], &[1, 3]);
        write_dense_bytes(&mut strided.view_mut(), &payload).unwrap();
        assert_eq!(strided.bytes, vec![1, 3, 5, 2, 4, 6]);
    }

    #[test]
    fn write_dense_bytes_round_trips_multi_byte_elements() {
        let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
        let source = Owned::i64(&[2, 3], &data);
        let dense = to_dense_bytes(&source.view()).unwrap();

        let mut sink = Owned::i64(&[2, 3], &[0; 6]);
        write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
        assert_eq!(sink.to_i64(), data);
        assert_eq!(sink.bytes, source.bytes);
    }

    #[test]
    fn to_dense_bytes_honors_a_nonzero_byte_offset() {
        // The fast path must read from the *element origin*
        // (`data + byte_offset`), not from the allocation base. `Owned::view`
        // builds a zero-offset view, so construct the offset view directly.
        // Both paths route through `data_ptr`, but nothing else here pins that
        // down for the bulk copy.
        let backing = Owned::u8(&[6], &[10, 20, 30, 40, 50, 60]);
        let shape = [3usize];
        let strides = [1i64];
        let mut view = TensorView::new(
            nxrt_ep_api::DevicePtr(backing.bytes.as_ptr() as *const std::ffi::c_void),
            DataType::Uint8,
            &shape,
            &strides,
            nxrt_ir::DeviceId::cpu(),
        );
        view.byte_offset = 2;
        assert!(view.is_contiguous());
        assert_eq!(to_dense_bytes(&view).unwrap(), vec![30, 40, 50]);
        assert_eq!(
            to_dense_bytes(&view).unwrap(),
            to_dense_bytes_via_strided_walk(&view)
        );
    }

    #[test]
    fn to_dense_bytes_handles_a_rank_zero_scalar() {
        // `numel([]) == 1` and `is_contiguous([], [])` is true, so a scalar
        // takes the fast path with `n * esize == esize`.
        let owned = Owned::i64(&[], &[-7]);
        let view = owned.view();
        assert!(view.is_contiguous());
        let dense = to_dense_bytes(&view).unwrap();
        assert_eq!(dense.len(), 8);
        assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));

        let mut sink = Owned::i64(&[], &[0]);
        write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
        assert_eq!(sink.to_i64(), vec![-7]);
    }

    #[test]
    fn write_dense_strided_matches_logical_order() {
        // Backing [2,3] row-major exposed as transposed [3,2] with strides
        // [1,3] so the write must scatter through the non-contiguous stride
        // walk. `to_f32` reads raw storage order to confirm the scatter.
        let mut backing = Owned::f32(&[2, 3], &[0.0; 6]).with_view(&[3, 2], &[1, 3]);
        let mut out = backing.view_mut();
        // Logical [[1,2],[3,4],[5,6]] over strides [1,3] lands in storage as
        // [1,3,5, 2,4,6].
        write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(backing.to_f32(), vec![1., 3., 5., 2., 4., 6.]);
    }

    #[cfg(feature = "full")]
    #[test]
    fn private_registrations_pin_revision_and_validate_calls() {
        use nxrt_ir::{Node, NodeId, RUNTIME_DOMAIN, ValueId};
        let reg = build_cpu_registry().unwrap();
        for key in reg.keys().filter(|k| {
            matches!(
                k.domain.as_str(),
                RUNTIME_DOMAIN | crate::optimizer::CPU_DOMAIN
            )
        }) {
            assert_eq!(reg.explicit_end_version(key), key.since_version, "{key:?}");
            let blank = Node::new(NodeId(0), &key.op_type, vec![], vec![]).with_domain(&key.domain);
            assert!(
                reg.lookup_node(&blank, key.since_version).is_none(),
                "{key:?}"
            );
        }
        // Exercise real slots as well as the blank negative controls above.
        // A unary signature on RmsNormMul used to pass those controls.
        use nxrt_ir::ai_ggml::{normalization::Kind, reduction::Reduction};
        for name in Kind::ALL
            .map(Kind::name)
            .into_iter()
            .chain(Reduction::ALL.map(Reduction::name))
        {
            let arity = if matches!(name, "RmsNormBack" | "RmsNormMul" | "CountEqual") {
                2
            } else {
                1
            };
            for len in 1..=3 {
                let mut node = Node::new(
                    NodeId(0),
                    name,
                    vec![Some(ValueId(0)); len],
                    vec![ValueId(1)],
                )
                .with_domain(RUNTIME_DOMAIN);
                assert_eq!(
                    reg.lookup_node(&node, 1).is_some(),
                    len == arity,
                    "{name} with {len} slots"
                );
                node.set_input(len - 1, None);
                assert!(
                    reg.lookup_node(&node, 1).is_none(),
                    "{name} missing operand"
                );
            }
        }
        let v = ValueId(0);
        let mut call = Node::new(
            NodeId(0),
            "BlockQuantizedMultiMatMul",
            vec![Some(v), Some(v), None, Some(v)],
            vec![ValueId(1), ValueId(2)],
        )
        .with_domain(RUNTIME_DOMAIN);
        assert!(reg.lookup_node(&call, 1).is_some());
        assert!(reg.lookup_node(&call, 2).is_none());
        call.version = Some(2);
        assert!(reg.lookup_node(&call, 1).is_none());
        call.version = Some(1);
        call.overload = "different".into();
        assert!(reg.lookup_node(&call, 1).is_none());
        call.overload.clear();
        call.set_input(3, None);
        assert!(reg.lookup_node(&call, 1).is_none());
    }

    #[cfg(feature = "full")]
    #[test]
    fn registry_has_all_phase1_ops() {
        let reg = build_cpu_registry().unwrap();
        let current = nxrt_ir::TARGET_ONNX_OPSET;
        for key in reg.keys().filter(|k| k.domain.is_empty()) {
            assert_eq!(key.since_version, current, "{}", key.op_type);
            assert!(reg.supports(&key.op_type, "ai.onnx", current));
            for revision in [1, current - 1, current + 1] {
                assert!(!reg.supports(&key.op_type, "", revision));
            }
        }
        assert_eq!(
            reg.keys()
                .filter(|key| {
                    key.domain == nxrt_ir::RUNTIME_DOMAIN
                        && key.op_type == nxrt_ir::routed_moe::softmax_first::OP
                })
                .map(|key| key.since_version)
                .collect::<Vec<_>>(),
            [1],
        );
        for op in PHASE1_OPS.iter().copied().chain([
            "AveragePool",
            "BitCast",
            "BlackmanWindow",
            "Conv",
            "ConvTranspose",
            "CumProd",
            "CumSum",
            "DFT",
            "Dropout",
            "GlobalLpPool",
            "GridSample",
            "HammingWindow",
            "HannWindow",
            "LogSoftmax",
            "LpPool",
            "MaxPool",
            "QLinearMatMul",
            "ReduceLogSumExp",
            "Resize",
            "STFT",
            "ScatterND",
            "Softmax",
            "SpaceToDepth",
            "Split",
            "Unique",
        ]) {
            assert!(
                reg.lookup(op, "", current).is_some(),
                "missing {op} at opset {current}"
            );
        }
        assert!(
            reg.lookup("MatMulNBits", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("SelectedQuantizedExperts", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert_eq!(nxrt_ir::RUNTIME_DOMAIN, "pkg.nxrt._private");
        for key in reg
            .keys()
            .filter(|key| key.domain == nxrt_ir::RUNTIME_DOMAIN)
        {
            assert!(
                reg.lookup(&key.op_type, "pkg.nxrt", key.since_version)
                    .is_none(),
                "old private domain must not alias {} at opset {}",
                key.op_type,
                key.since_version
            );
        }
        assert!(
            reg.lookup("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(reg.lookup("GroupedMatMul", "", 29).is_some());
        assert!(
            reg.lookup("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup(block_quantized_fused::OP_MULTI, nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup(block_quantized_fused::OP_SWIGLU, nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup(
                block_quantized_fused::OP_SHORTCONV,
                nxrt_ir::RUNTIME_DOMAIN,
                1
            )
            .is_some()
        );
        assert!(
            reg.lookup(block_quantized_fused::OP_GATED, nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("BlockQuantizedMoE", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("IndexShare", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("VarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("PackedVarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("PackedMultiHeadAttention", "com.microsoft", 1)
                .is_none()
        );
        assert!(
            reg.lookup("SparseKvGather", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("CompressedSparseAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(reg.keys().all(|k| k.domain != "com.microsoft"));
        assert!(reg.lookup("Conv", "", 29).is_some());
        assert!(
            reg.lookup("GroupQueryAttention", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("MultiHeadAttention", "com.microsoft", 1)
                .is_none()
        );
        assert!(
            reg.lookup("CausalConvWithState", "com.microsoft", 1)
                .is_none()
        );
        assert!(reg.lookup("LinearAttention", "com.microsoft", 1).is_none());
        for op in ["LinearAttention", "CausalConvWithState"] {
            assert!(!reg.supports(op, "", 26));
            assert!(!reg.supports(op, "ai.onnx", 28));
            assert!(reg.supports(op, "", 29));
            assert!(reg.lookup(op, "", 29).is_some());
        }
        assert!(
            reg.lookup("BlockwiseEmbedding", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(reg.lookup("SimplifiedLayerNormalization", "", 29).is_some());
        assert!(reg.supports("MatMul", "ai.onnx", 29));
        // The `MatMul + Add` fusion's contrib op now has a CPU kernel.
        assert!(reg.supports("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN, 1));
        // The `MatMul + Add + Relu` fusion's contrib op now has a CPU kernel.
        assert!(reg.supports("FusedGemm", nxrt_ir::RUNTIME_DOMAIN, 1));
        assert!(
            reg.lookup("FusedGemm", nxrt_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(reg.supports("SelectedExperts", nxrt_ir::RUNTIME_DOMAIN, 1));
        for op in [
            "SkipLayerNormalization",
            "SkipSimplifiedLayerNormalization",
            "SimplifiedLayerNormalization",
        ] {
            assert!(reg.lookup(op, "com.microsoft", 1).is_none());
        }
        for op in [
            "BatchNormalization",
            "Gelu",
            "GroupNormalization",
            "InstanceNormalization",
            "LpNormalization",
            "MeanVarianceNormalization",
            "PRelu",
            "RMSNormalization",
            "RotaryEmbedding",
            "Selu",
            "ThresholdedRelu",
        ] {
            assert!(reg.lookup(op, "", current).is_some(), "{op}");
        }
        assert!(reg.lookup("RotaryEmbedding", "com.microsoft", 1).is_none());
        for &op in nxrt_ir::linalg_ops::OPS {
            assert!(
                reg.lookup(op, nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1)
                    .is_some(),
                "missing factory for pkg.torch.aten::{op}"
            );
        }
        for op in ["Swish", "Attention"] {
            assert!(reg.lookup(op, "ai.onnx", current).is_some());
        }
    }

    #[test]
    fn dense_read_stays_in_bounds() {
        let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]);
        let v = a.view();
        view_in_bounds(v.shape, v.strides, v.byte_offset, 4, a.bytes.len()).unwrap();
    }

    // ─── Registry-entry derivation tests ─────────────────────────────────

    /// Shared fixture: build the registry + descriptors once for all
    /// descriptor-related tests, avoiding ~8 redundant full-registry
    /// constructions that inflate peak memory and wall-clock time.
    fn shared_registry_with_descriptors() -> &'static (OpRegistry, Vec<CpuOpDescriptor>) {
        use std::sync::OnceLock;
        static FIXTURE: OnceLock<(OpRegistry, Vec<CpuOpDescriptor>)> = OnceLock::new();
        FIXTURE.get_or_init(|| build_cpu_registry_with_descriptors().unwrap())
    }

    #[test]
    fn build_cpu_registry_with_descriptors_returns_nonempty() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        assert!(
            descriptors.len() > 100,
            "expected >100 descriptors, got {}",
            descriptors.len()
        );
    }

    #[test]
    fn descriptors_include_add_with_f16_bf16() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        let add_entries: Vec<_> = descriptors
            .iter()
            .filter(|d| d.op_type == "Add" && d.domain.is_empty())
            .collect();
        assert!(!add_entries.is_empty(), "Add must appear in descriptors");
        for entry in &add_entries {
            assert!(
                entry.supported_dtypes.contains(&DataType::Float16),
                "Add must advertise Float16"
            );
            assert!(
                entry.supported_dtypes.contains(&DataType::BFloat16),
                "Add must advertise BFloat16"
            );
        }
    }

    #[test]
    fn descriptors_include_matmul_with_f16_bf16() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        let matmul_entries: Vec<_> = descriptors
            .iter()
            .filter(|d| d.op_type == "MatMul" && d.domain.is_empty())
            .collect();
        assert!(
            !matmul_entries.is_empty(),
            "MatMul must appear in descriptors"
        );
        for entry in &matmul_entries {
            assert!(
                entry.supported_dtypes.contains(&DataType::Float16),
                "MatMul must advertise Float16"
            );
            assert!(
                entry.supported_dtypes.contains(&DataType::BFloat16),
                "MatMul must advertise BFloat16"
            );
        }
    }

    #[test]
    fn fail_closed_unknown_op_gets_f32_only() {
        // An op not in our dtype mapping should get only f32.
        let dtypes = supported_dtypes_for_op("TotallyFakeOp", "");
        assert_eq!(dtypes, &[DataType::Float32]);
        assert!(
            !dtypes.contains(&DataType::Float16),
            "unknown op must not advertise Float16"
        );
    }

    #[test]
    fn fail_closed_pkg_nxrt_ops_get_f32_only() {
        let dtypes = supported_dtypes_for_op("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN);
        assert_eq!(dtypes, &[DataType::Float32]);
    }

    #[test]
    fn descriptors_derived_from_real_registry_not_hand_maintained() {
        // Every plugin-visible registration must have a descriptor.
        //
        // This used to allow a delta of up to 50 and documented CNN ops as the
        // expected difference. That tolerance was hiding a real bug: the plugin
        // builds its `KernelRegistryEntry` list from these descriptors and
        // `node_passes_dtype_filter` fails closed on an op with no entry, so
        // each of the 18 missing ops (`PRelu`, `BatchNormalization`,
        // `InstanceNormalization`, `GroupNormalization`, `Conv`, pooling,
        // `Resize`, ...) was claimed by `supports_op` and then silently handed
        // back to ORT's CPU EP at capability time.
        let (reg, descriptors) = shared_registry_with_descriptors();
        let advertised: std::collections::BTreeSet<_> = descriptors
            .iter()
            .map(|d| (d.op_type.as_str(), d.domain.as_str(), d.since_version))
            .collect();
        let expected: std::collections::BTreeSet<_> = reg
            .plugin_keys()
            .filter(|k| {
                !(k.domain.is_empty() && matches!(k.op_type.as_str(), "RoiAlign" | "MaxRoiPool"))
            })
            .map(|k| (k.op_type.as_str(), k.domain.as_str(), k.since_version))
            .collect();
        assert_eq!(advertised, expected);
        assert_eq!(descriptors.len(), expected.len());
    }

    #[test]
    fn bitshift_plugin_descriptor_keeps_open_ended_unsigned_coverage() {
        let (_, descriptors) = shared_registry_with_descriptors();
        let shifts: Vec<_> = descriptors
            .iter()
            .filter(|d| d.domain.is_empty() && d.op_type == "BitShift")
            .collect();
        assert_eq!(shifts.len(), 1);
        assert_eq!(
            (shifts[0].since_version, shifts[0].end_version),
            (11, u64::MAX)
        );
        assert_eq!(
            shifts[0].supported_dtypes,
            &[
                DataType::Uint8,
                DataType::Uint16,
                DataType::Uint32,
                DataType::Uint64
            ]
        );
    }

    /// Advertised dtypes must be what the kernel accepts, not a superset.
    ///
    /// The plugin turns these into the `KernelRegistryEntry` dtype filter, so
    /// an over-claim is not harmless: ORT routes the node to us, capability
    /// passes, and it fails at `Run` instead of being declined up front.
    /// `Conv` is the live case -- it computes through MLAS in f32 and
    /// `ConvKernel::execute` rejects f64 outright, so it must advertise
    /// `FLOAT_COMPUTE_DTYPES` and not `FLOAT_DTYPES`.
    #[test]
    fn conv_does_not_advertise_a_dtype_its_kernel_rejects() {
        let dtypes = supported_dtypes_for_op("Conv", "");
        assert!(
            !dtypes.contains(&DataType::Float64),
            "Conv advertises f64 but ConvKernel::execute rejects it: {dtypes:?}"
        );
        for want in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            assert!(dtypes.contains(&want), "Conv must still advertise {want:?}");
        }
    }

    #[test]
    fn conv_descriptors_advertise_bf16_only_from_opset_22() {
        let (_, descriptors) = shared_registry_with_descriptors();
        let conv = descriptors
            .iter()
            .filter(|descriptor| descriptor.domain.is_empty() && descriptor.op_type == "Conv")
            .collect::<Vec<_>>();
        assert_eq!(conv.len(), 2);
        assert_eq!((conv[0].since_version, conv[0].end_version), (1, 21));
        assert_eq!(
            conv[0].supported_dtypes,
            nxrt_ir::conv::SCHEMA_PRE_BF16_DTYPES
        );
        assert_eq!((conv[1].since_version, conv[1].end_version), (22, u64::MAX));
        assert_eq!(conv[1].supported_dtypes, nxrt_ir::conv::DTYPES);
    }

    #[test]
    fn einsum_descriptor_matches_the_canonical_kernel_dtype_contract() {
        let dtypes = supported_dtypes_for_op("Einsum", "");
        assert_eq!(dtypes, ARITH_DTYPES);
        assert!(dtypes.contains(&DataType::BFloat16));
    }

    #[test]
    fn abs_neg_sign_descriptors_advertise_supported_integers() {
        assert_eq!(supported_dtypes_for_op("Abs", ""), ARITH_DTYPES);
        assert_eq!(supported_dtypes_for_op("Sign", ""), ARITH_DTYPES);
        assert_eq!(supported_dtypes_for_op("Neg", ""), SIGNED_ARITH_DTYPES);

        let (_reg, descriptors) = build_cpu_registry_with_descriptors().unwrap();
        let neg = descriptors
            .iter()
            .find(|d| d.domain.is_empty() && d.op_type == "Neg")
            .unwrap();
        assert!(neg.supported_dtypes.contains(&DataType::Int8));
        assert!(neg.supported_dtypes.contains(&DataType::Int16));
        assert!(!neg.supported_dtypes.contains(&DataType::Uint8));

        let sign = descriptors
            .iter()
            .find(|d| d.domain.is_empty() && d.op_type == "Sign")
            .unwrap();
        assert!(sign.supported_dtypes.contains(&DataType::Int16));
        assert!(sign.supported_dtypes.contains(&DataType::Uint8));
    }

    /// The descriptor order is leaked into a `'static` slice handed to ORT, so
    /// it must not depend on hash-map iteration order.
    #[test]
    fn descriptors_are_deterministically_ordered() {
        let (_r, a) = build_cpu_registry_with_descriptors().unwrap();
        let (_r2, b) = build_cpu_registry_with_descriptors().unwrap();
        let key = |d: &CpuOpDescriptor| (d.domain.clone(), d.op_type.clone(), d.since_version);
        assert_eq!(
            a.iter().map(key).collect::<Vec<_>>(),
            b.iter().map(key).collect::<Vec<_>>()
        );
    }

    #[test]
    fn packed_cast_dtypes_do_not_expand_plugin_descriptors() {
        let (registry, descriptors) = build_cpu_registry_with_descriptors().unwrap();
        for opset in [21, 25] {
            assert!(registry.supports("Cast", "", opset));
            assert!(registry.supports("CastLike", "", opset));
        }
        let cast_versions = descriptors
            .iter()
            .filter(|descriptor| descriptor.op_type == "Cast")
            .map(|descriptor| descriptor.since_version)
            .collect::<Vec<_>>();
        let cast_like_versions = descriptors
            .iter()
            .filter(|descriptor| descriptor.op_type == "CastLike")
            .map(|descriptor| descriptor.since_version)
            .collect::<Vec<_>>();
        assert_eq!(cast_versions, vec![1, 28]);
        assert_eq!(cast_like_versions, vec![15]);
        for descriptor in descriptors
            .iter()
            .filter(|descriptor| matches!(descriptor.op_type.as_str(), "Cast" | "CastLike"))
        {
            for packed in [
                DataType::Uint4,
                DataType::Int4,
                DataType::Uint2,
                DataType::Int2,
            ] {
                assert!(
                    !descriptor.supported_dtypes.contains(&packed),
                    "CPU ORT plugin descriptor {:?} must not advertise standalone packed dtype {packed:?}",
                    descriptor.op_type
                );
            }
        }
    }

    #[test]
    fn dense_byte_helpers_reject_non_host_and_avoid_empty_shape_overflow() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;

        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let err = to_dense_bytes(&gpu_in).unwrap_err().to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let err = write_dense_bytes(&mut gpu_out, &[0u8; 8])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        // Huge non-zero axes paired with a zero axis must return empty without overflowing.
        let huge = 1usize << (usize::BITS / 2 + 1);
        let empty_shape = [huge, huge, 0];
        let empty_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        assert!(to_dense_bytes(&empty_in).unwrap().is_empty());

        let mut empty_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        write_dense_bytes(&mut empty_out, &[]).unwrap();

        // Broadcast view whose materialized byte count exceeds isize::MAX must
        // return a clean error rather than panicking inside `vec!`.
        let mut one = 7u8;
        let giant_shape = [1usize << (usize::BITS - 2), 2];
        let giant = TensorView::new(
            DevicePtr((&raw mut one).cast()),
            DataType::Uint8,
            &giant_shape,
            &[0, 0],
            DeviceId::cpu(),
        );
        let err = to_dense_bytes(&giant).unwrap_err().to_string();
        assert!(err.contains("allocation limit"), "{err}");

        // `to_dense_f32` and `write_dense_f32` share the same host & empty-shape guards.
        assert!(
            to_dense_f32(&gpu_in)
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
        assert!(
            write_dense_f32(&mut gpu_out, &[0.0, 0.0])
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
        assert!(to_dense_f32(&empty_in).unwrap().is_empty());
        assert!(contiguous_f32_slice(&empty_in).unwrap().is_empty());
        write_dense_f32(&mut empty_out, &[]).unwrap();
    }
}

mod decoded_projection;
mod integer_simd;
mod packed_bytes;
mod packed_projection;
mod projection_input;
pub(crate) mod routing_workspace;
pub(crate) mod weight_cache;
