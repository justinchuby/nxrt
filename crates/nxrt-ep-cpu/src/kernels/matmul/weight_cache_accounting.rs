use super::*;
use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};

/// Whether an operator can retain weight-scaled transpose bytes, and
/// hence whether it owes
/// [`node_weight_transpose_cache_bytes`] a prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightCacheClass {
    /// Reaches a weight-transpose cache for some input configuration. The
    /// reconciliation test below builds a graph for it and asserts
    /// `predicted == actual`.
    CachesTransposedWeight,
    /// Retains no weight-scaled transpose bytes. The `&'static str`
    /// is the reason, and exists to make a wrong classification obvious in
    /// review rather than being a bare `false`.
    NoWeightCache(&'static str),
}

/// The classification every registered CPU op must have.
///
/// Deliberately a total function over op name rather than a `HashMap`
/// literal: the `match` has no fallback arm that could absorb a new op, and
/// the caller turns `None` into a failure naming the op. Adding a kernel
/// therefore has exactly one way to proceed — decide, here, what it
/// retains.
fn weight_cache_accounting_classification(op_type: &str) -> Option<WeightCacheClass> {
    use WeightCacheClass::{CachesTransposedWeight, NoWeightCache};
    Some(match op_type {
        // --- the MatMul family: all three share `try_half_decode_gemv_into` ---
        "MatMul" | "FusedMatMulBias" | "Gemm" => CachesTransposedWeight,

        "FusedGemm" => CachesTransposedWeight,

        // Quantized/packed matmuls own their own prepack caches, which are
        // governed and accounted separately (`matmul_nbits`'s borrowed
        // packed cache, #1619/#1628). They never call the f32/f16
        // weight-transpose caches this predictor covers.
        "MatMulNBits"
        | crate::optimizer::POST_BIAS
        | "MatMulInteger"
        | "QLinearMatMul"
        | "DynamicQuantizeMatMul"
        | "MatMulIntegerToFloat"
        | "BlockQuantizedMatMul"
        | "BlockQuantizedMultiMatMul"
        | "BlockQuantizedSwiGLU"
        | "BlockQuantizedShortConv"
        | "BlockQuantizedMoE"
        | "BlockwiseEmbedding" => NoWeightCache("owns a separately governed packed-weight cache"),

        crate::optimizer::CONV_RELU => NoWeightCache(
            "uses the Conv workspace and borrows folded filters from graph initializers",
        ),
        "GatedCausalConvWithState" => NoWeightCache(
            "borrows the depthwise filter and keeps channel tiles on the execution stack",
        ),
        "Expm1" | "GeGLU" | "Log1p" | "LogCumSumExp" | "SwiGLU" => {
            NoWeightCache("elementwise and scan buffers are local to each execution")
        }
        "RegexFullMatch" | "StringConcat" | "StringSplit" => {
            NoWeightCache("processes managed strings without transposing tensor weights")
        }
        "Pack" | "Unpack" => {
            NoWeightCache("packing and unpacking write outputs without retaining packed data")
        }
        "DequantizePacked" => {
            NoWeightCache("decodes each block into stack scratch and writes the caller output")
        }
        "BitCast" => NoWeightCache("reinterprets or copies input bytes without retaining them"),
        "DeformConv" => NoWeightCache(
            "samples into execution-local panels and consumes weights without retaining them",
        ),
        "MaxRoiPool" => {
            NoWeightCache("pools execution-local feature maps without retaining inputs")
        }
        "RNN" | "GRU" | "LSTM" => {
            NoWeightCache("W/R weights and any transformed staging remain execution-local")
        }
        "PairwiseDistance" | "PairwiseSquaredDistance" => {
            NoWeightCache("distance scratch is local to each execution")
        }
        "linalg_inv"
        | "linalg_cholesky_ex"
        | "linalg_solve_triangular"
        | "linalg_lu_factor_ex"
        | "linalg_lu_solve"
        | "linalg_qr"
        | "linalg_svd"
        | "linalg_eigh" => NoWeightCache(
            "linear-algebra factorization and solve scratch is local to each execution",
        ),
        "RoiAlign" => NoWeightCache(
            "retains only parsed attributes; tensor copies and pooled output staging are per execution",
        ),
        "GroupedMatMul" => NoWeightCache(
            "indexes weight layouts directly using execution-local dense views or copies",
        ),
        "AffineQuantizedGather" | "DequantizePackedGather" => {
            NoWeightCache("dequantizes selected codes per call without retaining decoded weights")
        }
        "AffineQuantizedGroupedMatMul"
        | "PackedGroupedMatMul"
        | nxrt_ir::quantized_grouped::PACKED_SWIGLU_OP
        | nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP => {
            NoWeightCache("decodes packed weights on demand in the dot product without prepacking")
        }
        nxrt_ir::routed_moe::OP | nxrt_ir::routed_moe::softmax_first::OP => NoWeightCache(
            "borrows expert banks and decodes dot products into execution-local scratch without retaining transposes",
        ),

        nxrt_ir::packed_matmul::OP
        | nxrt_ir::packed_matmul::ROUNDED_OP
        | nxrt_ir::packed_matmul::HALF_OP => NoWeightCache(
            "reads packed or pre-transposed half weights directly without MatMulPrepack caching",
        ),
        "ArgSort" | "CountEqual" | "GeluErf" | "GeluQuick" | "GetRowsBack" | "GgmlPackedAdd"
        | "GgmlPackedCpy" | "Im2ColBack" | "L2Norm" | "Norm" | "Pool2dBack" | "RepeatBack"
        | "RmsNorm" | "RmsNormBack" | "RmsNormMul" | "Sgn" | "Step" | "SumRows" | "Trunc"
        | "Upscale" | "Xielu" => NoWeightCache(
            "pkg.gguf elementwise, normalization, movement, and backward ops retain no transposed weight cache",
        ),

        nxrt_ir::storage_attention::OP => NoWeightCache(
            "retains only attention metadata; uses execution-local tiles and explicit KV inputs/outputs",
        ),
        nxrt_ir::storage_attention::WITH_LOG_NORMALIZER => {
            NoWeightCache("reduces execution-local score rows and retains no weights")
        }
        "CompactGroupQueryAttention" => NoWeightCache(
            "retains only parsed attention attributes; SDPA and candidate KV buffers are execution-local",
        ),

        // Attention/MoE fusions call the shared GEMM on *activations*
        // (Q·K^T, ·V), whose operands are not graph-constant, so no
        // constant weight ever reaches a transpose cache.
        "FusedAttention"
        | "GroupQueryAttention"
        | "Attention"
        | "SparseAttention"
        | "SelectedExperts"
        | "SelectedQuantizedExperts"
        | "PackedVarlenAttention"
        | "VarlenAttention"
        | "LinearAttention"
        | "CompressedSparseAttention"
        | "SparseKvGather" => {
            NoWeightCache("GEMM operands are activations, never constant weights")
        }

        "ArrayFeatureExtractor"
        | "Binarizer"
        | "CategoryMapper"
        | "FeatureVectorizer"
        | "Imputer"
        | "LabelEncoder"
        | "LinearClassifier"
        | "LinearRegressor"
        | "Normalizer"
        | "OneHotEncoder"
        | "SVMClassifier"
        | "SVMRegressor"
        | "Scaler"
        | "TreeEnsemble" => {
            NoWeightCache("shared ai.onnx.ml kernels do not use the CPU MatMulPrepack cache")
        }

        // Everything else: elementwise, shape, reduction, normalization,
        // sampling and control ops. None hold weight-scaled process-global
        // state. Grouped rather than enumerated because the grouping *is*
        // the claim, and the test asserts the claim by executing the
        // predictor against them.
        other => NoWeightCache(match other {
            _ if is_known_non_caching_op(other) => "no weight-scaled transpose cache",
            _ => return None,
        }),
    })
}

/// The bulk of the registry: ops with no weight-scaled cache. Kept as an
/// explicit list, not a wildcard, so a *new* op falls through to `None` and
/// fails the test instead of being absorbed.
fn is_known_non_caching_op(op_type: &str) -> bool {
    const NON_CACHING: &[&str] = &[
        "Abs",
        "Acos",
        "Acosh",
        "Add",
        "AffineGrid",
        "And",
        "ArgMax",
        "ArgMin",
        "Asin",
        "Asinh",
        "Atan",
        "Atanh",
        "AveragePool",
        "BatchNormalization",
        "ChannelGelu",
        "BiasSplitGelu",
        "BitShift",
        "BitwiseAnd",
        "BlackmanWindow",
        "BitwiseNot",
        "BitwiseOr",
        "BitwiseXor",
        "Cast",
        "CastLike",
        "CausalConvWithState",
        "Ceil",
        "Celu",
        "CenterCropPad",
        "Clip",
        "Col2Im",
        "Compress",
        "Concat",
        "Constant",
        "ConstantOfShape",
        "Conv",
        "ConvInteger",
        "ConvTranspose",
        "Cos",
        "Cosh",
        "CumProd",
        "CumSum",
        "DFT",
        "DepthToSpace",
        "DequantizeLinear",
        "Det",
        "Div",
        "Dropout",
        "DsaIndexSelect",
        "DynamicQuantizeLinear",
        "Einsum",
        "Elu",
        "Equal",
        "Erf",
        "Exp",
        "Expand",
        "EyeLike",
        "ChannelTanhGelu",
        "Flatten",
        "Floor",
        "Gather",
        "GatherElements",
        "GatherND",
        "Gelu",
        "GlobalAveragePool",
        "GlobalLpPool",
        "GlobalMaxPool",
        "Greater",
        "GreaterOrEqual",
        "GridSample",
        "GroupNorm",
        "GroupNormalization",
        "HammingWindow",
        "HannWindow",
        "HardSigmoid",
        "HardSwish",
        "Hardmax",
        "Identity",
        "If",
        "IndexShare",
        "InstanceNormalization",
        "IsInf",
        "IsNaN",
        "LayerNormalization",
        "LeakyRelu",
        "Less",
        "LessOrEqual",
        "Log",
        "LogSoftmax",
        "Loop",
        "LpNormalization",
        "LpPool",
        "MatMulBnb4",
        "Max",
        "MaxPool",
        "MaxUnpool",
        "Mean",
        "MeanVarianceNormalization",
        "MelWeightMatrix",
        "Min",
        "Mish",
        "Mod",
        "Mul",
        "Neg",
        "NegativeLogLikelihoodLoss",
        "NhwcConv",
        "NonMaxSuppression",
        "NonZero",
        "Not",
        "OneHot",
        "Or",
        "PRelu",
        "Pad",
        "Pow",
        "QLinearAdd",
        "QLinearAveragePool",
        "QLinearConcat",
        "QLinearConv",
        "QLinearGlobalAveragePool",
        "QLinearLeakyRelu",
        "QLinearMul",
        "QLinearSigmoid",
        "QLinearSoftmax",
        "QuantizeLinear",
        "GuardedSwish",
        "RMSNormalization",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
        "Range",
        "Reciprocal",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceMax",
        "ReduceMean",
        "ReduceMin",
        "ReduceProd",
        "ReduceSum",
        "ReduceSumSquare",
        "Relu",
        "Reshape",
        "Resize",
        "ReverseSequence",
        "RotaryEmbedding",
        "Round",
        "STFT",
        "ScatterElements",
        "ScatterND",
        "Selu",
        "Shape",
        "Shrink",
        "Sigmoid",
        "Sign",
        "Silu",
        "SimplifiedLayerNormalization",
        "Sin",
        "Sinh",
        "Size",
        "Skip",
        "ResidualLayerNormalization",
        "ResidualRmsNormalization",
        "Slice",
        "Softmax",
        "SoftmaxCrossEntropyLoss",
        "Softplus",
        "Softsign",
        "SpaceToDepth",
        "Split",
        "Sqrt",
        "Squeeze",
        "Sub",
        "Sum",
        "Swish",
        "Tan",
        "Tanh",
        "TensorScatter",
        "ThresholdedRelu",
        "Tile",
        "TopK",
        "Transpose",
        "Trilu",
        "Unique",
        "Unsqueeze",
        "Upsample",
        "Where",
        "Xor",
    ];
    NON_CACHING.contains(&op_type)
}

/// **The anti-omission property.** Walks the *real* registry, so an op
/// cannot be added without a deliberate accounting decision.
#[test]
fn every_registered_cpu_op_is_classified_for_weight_cache_accounting() {
    let registry = crate::kernels::build_cpu_registry().unwrap();
    let mut unclassified: Vec<String> = registry
        .keys()
        .map(|key| key.op_type.clone())
        .filter(|op| weight_cache_accounting_classification(op).is_none())
        .collect();
    unclassified.sort();
    unclassified.dedup();
    assert!(
        unclassified.is_empty(),
        "these CPU kernels are registered but have no weight-cache accounting \
             classification: {unclassified:?}\n\
             \n\
             Add each to `weight_cache_accounting_classification` in \
             `crates/nxrt-ep-cpu/src/kernels/matmul.rs`. If the kernel can \
             route a *constant* weight through `MatMulPrepack::transposed_b*` \
             (directly or via `try_half_decode_gemv_into`), classify it \
             `CachesTransposedWeight` AND give it an arm in \
             `node_weight_transpose_cache_bytes`, or the memory plan will \
             under-budget it (#1702). Otherwise classify it `NoWeightCache` with \
             the reason it retains nothing."
    );
}

/// A single-node fixture for a supported transpose route: f32 for the
/// dense-only fusion, f16 for the shared half-decode family.
fn transpose_weight_graph(op_type: &str, domain: &str, k: usize, n: usize) -> Graph {
    let mut graph = Graph::new();
    let dtype = if op_type == "FusedGemm" {
        DataType::Float32
    } else {
        DataType::Float16
    };
    let width = if dtype == DataType::Float32 { 4 } else { 2 };
    let a = graph.create_named_value("A", dtype, static_shape([1, k]));
    let b = graph.create_named_value("B", dtype, static_shape([k, n]));
    let y = graph.create_named_value("Y", dtype, static_shape([1, n]));
    graph.add_input(a);
    graph.add_input(b);
    let mut inputs = vec![Some(a), Some(b)];
    if matches!(op_type, "FusedMatMulBias" | "FusedGemm") {
        let bias = graph.create_named_value("C", dtype, static_shape([n]));
        graph.add_input(bias);
        inputs.push(Some(bias));
        graph.set_initializer(
            bias,
            WeightRef::Inline(TensorData::from_raw(dtype, vec![n], vec![0u8; n * width]).into()),
        );
    }
    let mut node = Node::new(NodeId(0), op_type, inputs, vec![y]);
    node.set_domain(domain);
    graph.insert_node(node);
    graph.add_output(y);
    graph.set_initializer(
        b,
        WeightRef::Inline(TensorData::from_raw(dtype, vec![k, n], vec![0u8; k * n * width]).into()),
    );
    graph
}

/// Every registered transpose route has its declared-width forecast.
/// Public provider and Gemm controls separately reconcile actual Host grants.
#[test]
fn transpose_forecast_covers_every_registered_preparation_route() {
    // Reads only the pure `node_weight_transpose_cache_bytes` predictor, so
    // unlike `gemm.rs`'s reconciliation it touches no process-global cache
    // and needs no global admission overrides (#1056).
    // Distinctive geometry so a stray same-shaped entry cannot alias it,
    // and an odd `k` so a tail-handling bug cannot hide.
    let (k, n) = (83usize, 41usize);
    let registry = crate::kernels::build_cpu_registry().unwrap();

    let mut checked = 0usize;
    for key in registry.keys() {
        if weight_cache_accounting_classification(&key.op_type)
            != Some(WeightCacheClass::CachesTransposedWeight)
        {
            continue;
        }
        // `Gemm` reaches the cache through its own `transB` arm, which
        // `gemm.rs` reconciles at f32 width; this graph builder feeds the
        // 16-bit `transB = 0` route the MatMul family shares.
        let graph = transpose_weight_graph(&key.op_type, &key.domain, k, n);
        let node = graph.nodes().values().next().expect("single-node graph");
        let predicted = node_weight_transpose_cache_bytes(node, &graph);
        // A binary predicts exactly what its own kernels allocate. The
        // shared 16-bit decode GEMV exists only on x86. Apple's Accelerate
        // paths retain the same f16 transpose for MatMul and
        // FusedMatMulBias, but Gemm does not enter those paths.
        let x86 = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
        let apple_matmul =
            cfg!(any(target_os = "macos", target_os = "ios")) && key.op_type != "Gemm";
        let expected = if key.op_type == "FusedGemm" {
            if cfg!(any(target_os = "macos", target_os = "ios")) {
                (k * n * 4) as u64
            } else {
                0
            }
        } else if x86 || apple_matmul {
            (k * n * 2) as u64
        } else {
            0
        };
        assert_eq!(
            predicted, expected,
            "{} must predict exactly the transpose bytes this target's \
                 kernels retain; a 0 where the GEMV exists is the #1702 \
                 under-budget bug, and a non-zero where it does not exist \
                 over-budgets every projection",
            key.op_type
        );
        checked += 1;
    }
    assert!(
        checked >= 4,
        "expected MatMul, FusedMatMulBias, FusedGemm and Gemm to be reconciled, \
             got {checked} -- did the classification silently narrow?"
    );
}

/// **The domain-gate property, enumerated from the registry.**
///
/// The Opus review of #1702 found the *same* defect a second time, in
/// `node_matmul_dense_cache_bytes`: a blanket `!node.is_default_domain()`
/// bail silently zeroing every `FusedMatMulBias` node. Two independent
/// instances of one mistake is a pattern, not an accident, and the
/// transpose-only guard above would not have caught the second one.
///
/// So this checks **both** predictors, and it takes the domain from
/// `OpRegistry::keys()` rather than from a literal. That is the whole
/// point: the registry is the only place that knows an op ships in
/// `pkg.nxrt._private`, so a predictor that gates on the wrong domain is
/// caught by construction instead of by someone remembering. A third
/// weight-scaled predictor added later gets covered by adding one line
/// here, and until then its absence is at least visible in one place.
#[test]
fn no_predictor_zeroes_a_caching_op_because_of_its_shipping_domain() {
    let (k, n) = (12usize, 9usize);
    let registry = crate::kernels::build_cpu_registry().unwrap();
    let mut checked = 0usize;

    for key in registry.keys() {
        if weight_cache_accounting_classification(&key.op_type)
            != Some(WeightCacheClass::CachesTransposedWeight)
        {
            continue;
        }
        // Built with the domain the registry says this op ships in. A
        // predictor gated on `is_default_domain()` returns 0 here for any
        // private-domain op while still looking correct in a test that
        // hardcodes `domain = ""`.
        let graph = transpose_weight_graph(&key.op_type, &key.domain, k, n);
        let node = graph.nodes().values().next().expect("single-node graph");

        // `Gemm` is excluded from the dense predictor by design (it has its
        // own f32 transpose accounting), so only the MatMul family is
        // checked there; the transpose predictor covers all three.
        if key.op_type == "MatMul" || key.op_type == "FusedMatMulBias" {
            assert_ne!(
                node_matmul_dense_cache_bytes(node, &graph),
                0,
                "`node_matmul_dense_cache_bytes` returned 0 for {} in its \
                     shipping domain {:?}. If that is because of a domain gate, \
                     it is the #1702 defect again: gate each op to the domain \
                     it actually ships in, not to one shared \
                     `is_default_domain()` check.",
                key.op_type,
                key.domain,
            );
        }
        let x86 = cfg!(any(target_arch = "x86", target_arch = "x86_64"));
        let apple_matmul =
            cfg!(any(target_os = "macos", target_os = "ios")) && key.op_type != "Gemm";
        if (x86 && key.op_type != "FusedGemm") || apple_matmul {
            assert_ne!(
                node_weight_transpose_cache_bytes(node, &graph),
                0,
                "`node_weight_transpose_cache_bytes` returned 0 for {} in \
                     its shipping domain {:?} on a target whose kernels do \
                     retain the transpose",
                key.op_type,
                key.domain,
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 4,
        "expected MatMul, FusedMatMulBias, FusedGemm and Gemm; got {checked}"
    );
}

/// Mutation check: the predictor must key on *reaching the shared helper*,
/// not on an op-name allowlist. Restoring the pre-#1702 behaviour (naming
/// `MatMul` and excluding `FusedMatMulBias`) must be observable here.
#[test]
fn fused_matmul_bias_is_budgeted_exactly_like_matmul() {
    let (k, n) = (83usize, 41usize);
    let bytes = |op: &str, domain: &str| {
        let graph = transpose_weight_graph(op, domain, k, n);
        let node = graph.nodes().values().next().unwrap();
        node_weight_transpose_cache_bytes(node, &graph)
    };
    // Arch-independent: whatever `MatMul` is budgeted on this target,
    // `FusedMatMulBias` must be budgeted the same, because since #1702 they
    // are the same code path. That equality is the invariant, so the test
    // does not need to know which target it is on.
    let matmul = bytes("MatMul", "");
    // The *shipping* domain: the optimizer emits the fusion into private,
    // and the predictor's blanket non-default-domain bail used to zero it
    // there even once the op name was accepted. Passing "" here would make
    // this test pass against a predictor that is dead in production.
    let fused = bytes("FusedMatMulBias", nxrt_ir::RUNTIME_DOMAIN);
    assert_eq!(
        fused, matmul,
        "since #1702 `FusedMatMulBias` routes through the *same* \
             `try_half_decode_gemv_into` as `MatMul`, so it retains the same bytes \
             and must be budgeted identically. A 0 here means the predictor \
             went back to an op-name allowlist and the plan under-budgets \
             every fused projection."
    );
}

/// A non-constant `B` is not cacheable, so neither op may budget for it.
/// Guards the opposite error: over-budgeting on the strength of op name
/// alone.
#[test]
fn no_op_budgets_a_non_constant_weight() {
    let mut graph = Graph::new();
    let a = graph.create_named_value("A", DataType::Float16, static_shape([1, 8]));
    let b = graph.create_named_value("B", DataType::Float16, static_shape([8, 4]));
    let y = graph.create_named_value("Y", DataType::Float16, static_shape([1, 4]));
    graph.add_input(a);
    graph.add_input(b);
    let mut node = Node::new(
        NodeId(0),
        "FusedMatMulBias",
        vec![Some(a), Some(b)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph.insert_node(node);
    graph.add_output(y);
    // No `set_initializer`: `B` stays an activation.
    let node = graph.nodes().values().next().unwrap();
    assert_eq!(
        node_weight_transpose_cache_bytes(node, &graph),
        0,
        "an activation `B` is never cached, so it must never be budgeted"
    );
}
