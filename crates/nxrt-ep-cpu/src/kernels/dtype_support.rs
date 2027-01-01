use super::*;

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
