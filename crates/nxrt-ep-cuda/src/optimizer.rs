use nxrt_ir::pattern::{MatchBudgetScope, MatchOptions, MatchSession, Pattern};
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use nxrt_optimizer::RecognitionRule;
use nxrt_optimizer::recognition::{
    SILU_DECOMPOSITION, capture_node, capture_value, rewrite_matmul_nbits_bias,
};

use nxrt_ir::graph_rewrite::Result as OptimizerResult;
use nxrt_ir::graph_rewrite::{OptimizationPass, OptimizerError, PassContext};
use std::sync::{Arc, LazyLock};

use crate::CUDA_DOMAIN;
use crate::kernels::elementwise::{DECOMPOSED_SILU_DTYPES, DECOMPOSED_SILU_OP};

static QUANTIZED_PROJECTION: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_native(&format!(
        "(args:slots[0:*]) => {{
        y = com.microsoft.MatMulNBits(...args) | {}::MatMulNBits(...args)
        return y
    }}",
        nxrt_ir::RUNTIME_DOMAIN
    ))
    .expect("built-in quantized projection pattern must compile; fix its textual definition")
});

// The affine conversion can request a narrow weight store before the
// product. CUDA dequantizes inside its GEMV and cannot promise that store.
pub(crate) fn native_projection_geometry(node: &Node) -> bool {
    [
        "weight_prepacked",
        nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS,
    ]
    .iter()
    .all(|name| node.attr(name).is_none_or(|v| v.as_int() == Some(0)))
}

// Do not infer a future Native wire revision from the operation name.
fn supported_projection_revision(graph: &Graph, id: NodeId) -> bool {
    let node = graph.node(id);
    node.domain() == MICROSOFT_DOMAIN
        || (node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && graph.effective_opset(node) == Some(1)
            && native_projection_geometry(node)
            && node.overload.is_empty()
            && !node.has_runtime_artifact())
}

static CAST: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("(x) => { out = Cast(x); return out }")
        .expect("built-in Cast pattern must compile; fix its textual definition")
});

struct CudaStorageAttentionFusion;

impl OptimizationPass for CudaStorageAttentionFusion {
    fn name(&self) -> &str {
        "CudaStorageAttentionFusion"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> OptimizerResult<()> {
        nxrt_optimizer::recognition::rewrite_storage_attention(
            graph,
            nxrt_ir::storage_attention::KvComputePrecision::Storage,
            |graph, region| {
                // A KV-shared layer may consume the stored present directly. It
                // reads the same bound capacity buffer after lowering, and the
                // executor keys such consumers on that physical extent.
                if region.has_present_shape_observers() {
                    return false;
                }
                let node = region.replacement();
                let dtypes = node
                    .inputs()
                    .iter()
                    .map(|value| {
                        value.map_or(DataType::Undefined, |value| graph.value(value).dtype())
                    })
                    .collect::<Vec<_>>();
                let q_rank = node.inputs()[0].map(|value| graph.value(value).shape().len());
                crate::kernels::standard_attention::validate_logical_storage_attention(
                    node, q_rank, &dtypes,
                )
                .is_ok()
            },
        )
    }
}

static CONSTANT: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("() => { out = Constant(); return out }")
        .expect("built-in Constant pattern must compile; fix its textual definition")
});

static THRESHOLD: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        "(x, threshold) => {
            out = Greater(x, threshold) | GreaterOrEqual(x, threshold)
            return out
        }",
    )
    .expect("built-in threshold pattern must compile; fix its textual definition")
});

static BETA_GATE: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort("(raw) => { out = Sigmoid(raw); return out }")
        .expect("built-in beta gate pattern must compile; fix its textual definition")
});

static DECAY_GATES: LazyLock<[Pattern; 2]> = LazyLock::new(|| {
    ["coefficient = c", "exp = Exp(c); coefficient = Neg(exp)"].map(|coefficient| {
        Pattern::parse_ort(&format!(
            "(a, bias, c) => {{
                {coefficient}
                sum = Add(a, bias) | Add(bias, a)
                soft = Softplus(sum)
                product = Mul(coefficient, soft) | Mul(soft, coefficient)
                out = Cast(product) | product
                return out
            }}"
        ))
        .expect("built-in decay gate pattern must compile; fix its textual definition")
    })
});

type CastIndex = std::collections::HashMap<NodeId, (ValueId, ValueId)>;

fn cast_index(session: &MatchSession<'_>) -> OptimizerResult<CastIndex> {
    session
        .find_matches(
            &CAST,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )?
        .into_iter()
        .map(|matched| {
            Ok((
                capture_node(&matched, "out")?,
                (
                    capture_value(&matched, "x")?,
                    capture_value(&matched, "out")?,
                ),
            ))
        })
        .collect()
}

static RSQRT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA rsqrt",
        "(x) => {
            sqrt = Sqrt(x)
            out = Reciprocal(sqrt)
            return out
        }",
        "sqrt",
    )
    .expect("built-in rsqrt pattern must compile; fix its textual definition")
});

static L2_NORMALIZE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization",
        "(x, axes:slots[0:*]) => {
            sq = ReduceSumSquare(x, ...axes)
            nrm = Sqrt(sq)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

/// The same normalization with the square stored by `Mul(x, x)` and summed by
/// `ReduceSum` (mobius Gated-DeltaNet).
static L2_NORMALIZE_SQUARE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization (Mul square)",
        "(x, axes:slots[0:*]) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, ...axes)
            nrm = Sqrt(sum)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

/// `L2_NORMALIZE_SQUARE` with an epsilon added to the sum before `Sqrt`.
static L2_NORMALIZE_SQUARE_EPS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA L2 normalization (Mul square, epsilon)",
        "(x, eps, axes:slots[0:*]) => {
            sq = Mul(x, x)
            sum = ReduceSum(sq, ...axes)
            biased = Add(sum, eps) | Add(eps, sum)
            nrm = Sqrt(biased)
            out = Div(x, nrm)
            return out
        }",
        "out",
    )
    .expect("built-in L2 normalization pattern must compile; fix its textual definition")
});

static SWIGLU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA SwiGLU",
        &format!("(gate, up) => {{
            silu = {CUDA_DOMAIN}::{DECOMPOSED_SILU_OP}(gate) | com.microsoft.Silu(gate) | Swish(gate)
            out = Mul(silu, up) | Mul(up, silu)
            return out
        }}"),
        "silu",
    )
    .expect("built-in SwiGLU pattern must compile; fix its textual definition")
});

pub(crate) const SILU_MUL_OP: &str = "SiluMul";
pub(crate) const GATE_UP_OP: &str = "GateUpQ4";
pub(crate) const ROUND_SIGMOID: &str = "round_sigmoid";

pub(crate) fn native_pair(n: &Node) -> bool {
    n.domain() == CUDA_DOMAIN && n.op_type == GATE_UP_OP
}

fn paired(n: &Node) -> bool {
    ProjectionArithmetic::read(n).pair
}

/// The plugin checkpoint keeps the public Mul spelling for ORT sizing.
/// Only the in-memory rewrite can attach the corresponding arithmetic.
pub(crate) struct OrtSiluMul {
    pub round_sigmoid: bool,
}
pub(crate) fn silu_mul(n: &Node) -> Option<bool> {
    if n.domain() == CUDA_DOMAIN && n.op_type == SILU_MUL_OP && StandaloneCudaRewrite::matches(n) {
        return Some(n.attr(ROUND_SIGMOID)?.as_int()? == 1);
    }
    if n.is_default_domain() && n.op_type == "Mul" {
        return n.runtime_artifact::<OrtSiluMul>().map(|a| a.round_sigmoid);
    }
    None
}
pub(crate) fn round_sigmoid(n: &Node) -> bool {
    if n.domain() == CUDA_DOMAIN {
        n.attr(ROUND_SIGMOID).and_then(Attribute::as_int) == Some(1)
    } else {
        silu_mul(n) == Some(true)
    }
}

static GATE_UP_SWIGLU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    let private = nxrt_ir::RUNTIME_DOMAIN;
    RecognitionRule::parse(
        "CUDA gate/up SwiGLU",
        &format!(
            "(x, gs:slots[0:*], us:slots[0:*]) => {{
            gate = com.microsoft.MatMulNBits(x, ...gs) | {private}::MatMulNBits(x, ...gs)
            up = com.microsoft.MatMulNBits(x, ...us) | {private}::MatMulNBits(x, ...us)
            out = Mul(gate, up) | SwiGLU(gate, up) | {CUDA_DOMAIN}::{SILU_MUL_OP}(gate, up)
            return out
        }}"
        ),
        "out",
    )
    .expect("built-in gate/up SwiGLU pattern must compile; fix its textual definition")
});

static SKIP_RMSNORM: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA residual RMS normalization",
        &format!("(a, b, gamma, rest:slots[0:*]) => {{
            sum = Add(a, b)
            out = SimplifiedLayerNormalization(sum, gamma, ...rest) | RMSNormalization(sum, gamma, ...rest) | {CUDA_DOMAIN}::SimplifiedLayerNormalization(sum, gamma, ...rest)
            return out, sum
        }}"),
        "out",
    )
    .expect("built-in residual norm pattern must compile; fix its textual definition")
});

static FUSED_GEMM_RELU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA dense MatMul+Add+Relu",
        "(a, b, bias) => {
            mm = MatMul(a, b)
            sum = Add(mm, bias) | Add(bias, mm)
            out = Relu(sum)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA FusedGemm pattern must compile; fix its textual definition")
});

static FUSED_MATMUL_BIAS: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA dense MatMul+Add",
        "(a, b, bias) => {
            mm = MatMul(a, b)
            out = Add(mm, bias) | Add(bias, mm)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA FusedMatMulBias pattern must compile; fix its textual definition")
});

static BIAS_GELU: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CUDA FP32 Bias+Gelu",
        "(x, bias) => {
            sum = Add(x, bias) | Add(bias, x)
            out = Gelu(sum)
            return out
        }",
        "out",
    )
    .expect("built-in CUDA BiasGelu pattern must compile; fix its textual definition")
});

use crate::kernels::linear_attention::gates;
use crate::runtime::CudaDeviceCapabilities;

pub(crate) const RSQRT_OP: &str = "RoundedRsqrt";
pub(crate) const L2_OP: &str = "RoundedL2";

/// ORT requires advertised standard shape rules inside its compilation
/// checkpoint. Keep its nonstandard arithmetic out of serialized models.
pub(crate) struct OrtRsqrt;
pub(crate) struct OrtL2 {
    pub square_rounded: bool,
    pub epsilon: Option<f32>,
}

use projection::Arithmetic as ProjectionArithmetic;

const MICROSOFT_DOMAIN: &str = "com.microsoft";

/// Capability constraints of the paired gate/up SwiGLU kernel
/// (`matmul_nbits_gemv_f16_gate_up_swiglu`), derived from the kernel itself —
/// **not** from any model's dimensions. The kernel takes `K`, `N`, `k_blocks`
/// and `blob_size` as runtime arguments and guards `column < n`, so it is
/// generic over `K`/`N`. Its real limits are:
///
/// * `block_size == 32`: the scale index is computed as `column*k_blocks +
///   (lane>>2)`, i.e. one scale per four lanes = per 32 activation elements, so
///   only block-32 quantization maps scales correctly.
/// * `bits == 4`: weights are unpacked as `>> (i*4) & 15` with a subtract-8
///   zero point.
/// * fp16 activation, scales and output: the epilogue rounds each projection to
///   fp16 and evaluates `silu(gate)*up` in the exact term order of the two-op
///   path, so the fused decode stays byte-identical.
///
/// `K` and `N` are unconstrained beyond block alignment: the kernel's 256-wide
/// main loop plus `min(8, k - tail_depth)` tail handles any `K`, and the grid
/// is `ceil(N / columns_per_block)` with a `column < n` guard, so any `N` is
/// safe. This lets the fusion fire on every model that exhibits the paired
/// gate/up → `Silu(gate)*up` structure, not just one architecture.
const GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE: usize = 32;
const GATE_UP_SWIGLU_SUPPORTED_BITS: i64 = 4;

/// Preserve the rounding contract explicitly on native calls. The ORT
/// checkpoint uses its advertised binary shape rule.
#[derive(Clone, Copy, Debug)]
struct CudaSwiGluFusion(CudaRewriteTarget);

#[derive(Clone, Copy, Debug)]
pub(crate) enum CudaRewriteTarget {
    Standalone,
    OrtPlugin,
}

impl CudaRewriteTarget {
    fn domain(self) -> &'static str {
        match self {
            Self::Standalone => CUDA_DOMAIN,
            // ORT compile admission requires an advertised schema and shape plan.
            Self::OrtPlugin => MICROSOFT_DOMAIN,
        }
    }

    fn stamp(self, node: &mut Node, op: &'static str) {
        match self {
            Self::Standalone => StandaloneCudaRewrite::stamp(node, op),
            Self::OrtPlugin => {
                node.op_type = op.into();
                node.set_domain(MICROSOFT_DOMAIN);
            }
        }
    }
}

/// Lower a closed `x * Sigmoid(x)` pair while preserving both narrow stores.
struct CudaSiluFusion(CudaRewriteTarget);

/// In-memory marker only for ORT's internal rewrite checkpoint: it requires
/// an advertised schema and shape plan, so it still uses the contrib spelling.
pub(crate) struct OrtDecomposedSilu;

pub(crate) struct OrtDecomposedBiasGelu;

mod private;
pub(crate) mod projection;
pub(crate) use private::StandaloneCudaRewrite;

pub(crate) fn cuda_optimization_passes(
    device: Option<CudaDeviceCapabilities>,
    target: CudaRewriteTarget,
) -> Vec<Box<dyn OptimizationPass>> {
    let mut passes: Vec<Box<dyn OptimizationPass>> = vec![
        Box::new(nxrt_optimizer::grouped_attention::GroupedAttentionFusion {
            domain: "com.microsoft",
        }),
        Box::new(nxrt_optimizer::quantized_matmul::SelectedExpertsFusion {
            domain: "com.microsoft",
            floating: None,
            packed: "QMoE",
        }),
        Box::new(nxrt_optimizer::quantized_matmul::BlockProjectionFusion {
            domain: "com.microsoft",
        }),
        // Read half-precision projection weights in place before the constant
        // folds could widen an inline copy of them.
        Box::new(CudaHalfWeightMatMulFusion(target)),
        Box::new(nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion),
        Box::new(nxrt_optimizer::affine_gather::AffineGatherFusion),
        Box::new(nxrt_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion),
        // Collapse the SSM/linear-attention `Reciprocal(Sqrt(x))` normalize-scale
        // glue into a single byte-identical `rsqrt` kernel (drops the standalone
        // reciprocal kernel + its fp16 intermediate round-trip, ~1.2% of decode
        // GPU-kernel time on qwen3.5-0.8b-hybrid; see the profiling drop).
        Box::new(CudaRsqrtFusion(target)),
        // Collapse the Gated-DeltaNet Q/K L2-normalize glue
        // `Div(x, Sqrt(ReduceSumSquare(x, axis)))` into a single fused
        // `LpNormalization` (p=2) kernel — one pass over HBM instead of three
        // launches (ReduceSumSquare + Sqrt + Div) per site, 96 sites/token on
        // Qwen3.8-27B. The fused node runs a byte-faithful kernel that replays the
        // chain's intermediate rounding, so greedy decode stays token-identical.
        Box::new(CudaL2NormalizeFusion(target)),
        // Fold the gated-delta `LinearAttention` beta-`Sigmoid` and decay
        // `Softplus` gate chains into the kernel while they are still in their
        // pristine exported form (before the cast-dropping passes run). Drops a
        // handful of tiny per-layer elementwise nodes from the captured decode
        // graph; byte-identical (the kernel reproduces each op's rounding).
        Box::new(CudaLinearAttentionGatingFusion(target)),
        Box::new(CudaFoldConstantTranspose),
        Box::new(CudaFoldConstantCast),
        // Fuse the per-layer Q/K/V projections into one wider MatMulNBits while
        // the projections are still pristine three/four-input GEMVs (before the
        // norm-into-matmul fusion could add a gamma slot). Reuses the existing
        // MatMulNBits + Split kernels; no new kernel required.
        Box::new(CudaQkvProjectionFusion),
        // Runs before the fusions so they see the fp16-native normalization
        // form (no `Cast` wrappers) that the rest of the pipeline expects.
        Box::new(CudaDropNormalizationCasts(target)),
        // Collapse the now-clean bf16 residual `Add → SimplifiedLayerNormalization`
        // seam into a single byte-exact `SkipSimplifiedLayerNormalization`. Placed
        // before the MatMulNBits fusions so it does not race the residual `Add`
        // (which is an activation+activation add, never a bias add).
        Box::new(CudaSkipRmsNormFusion(target)),
        Box::new(CudaMatMulNBitsBiasFusion(target)),
        // Seal the SiLU operand only after producer folds have finished
        // redirecting values such as MatMulNBits' fused bias output.
        Box::new(CudaSiluFusion(target)),
        Box::new(CudaSwiGluFusion(target)),
        Box::new(CudaGateUpSwiGluFusion(target)),
        Box::new(CudaSkipRmsNormMatMulFusion {
            device,
            native: matches!(target, CudaRewriteTarget::Standalone),
        }),
        // Lower a capture-unsafe LongRoPE-style `If(Greater, const, const)` cos/sin
        // cache selector into an on-device `Where`, collapsing the per-token host
        // cond readback / graph split so decode captures as a single graph.
        Box::new(CudaOnDeviceConstantSelect),
        // Runs last so it also sweeps up any identity `Cast` left behind by the
        // fusions above (and the ~90 fp32→fp32 export casts per forward), rewiring
        // consumers onto the pre-cast value. Byte-identical, shape/dtype-driven.
        Box::new(CudaDropIdentityCast),
        // Recover single-launch cuBLASLt `FusedMatMulBias` / `FusedGemm` and
        // FP32 `BiasGelu` / `FastGelu` kernels from standard-ONNX subgraphs
        // (including graphs lowered by pre-EP `MicrosoftDomainLowering`).
        Box::new(CudaFusedGemmFusion(target)),
        Box::new(CudaBiasGeluFusion(target)),
    ];
    let implements = crate::kernels::implements_packed_arithmetic;
    passes.push(Box::new(
        nxrt_optimizer::quantized_matmul::PackedGroupedArithmeticStamp { implements },
    ));
    passes.push(Box::new(
        nxrt_optimizer::quantized_matmul::AffineMatMulFusion {
            packed_domain: "com.microsoft",
            single_row_only: true,
            max_columns: device
                .filter(|caps| {
                    caps.max_threads_per_block() >= crate::kernels::matmul_nbits::BLOCK_THREADS
                })
                .map_or(0, |caps| caps.max_grid_dim_x() as usize),
            gguf_layout: crate::kernels::block_quantized_matmul::packed_matmul_layout,
            arithmetic_implements: Some(implements),
        },
    ));
    passes.push(Box::new(CudaGgufPackedArithmetic));
    if matches!(target, CudaRewriteTarget::Standalone) {
        passes.push(Box::new(CudaFp32ResidualRmsFusion));
        passes.push(Box::new(CudaStorageAttentionFusion));
    }
    passes
}

mod packed;
use packed::*;

// Each stage contracts closed regions onto their result producers. No
// stage creates another match of its own pattern, so one immutable match
// session suffices. The next stage sees only committed replacements.
// ORT checkpoints can carry transient arithmetic on both sides of a fold.
fn rewrite_closed_stage(
    graph: &mut Graph,
    rule: &RecognitionRule,
    domain: Option<&str>,
    mut build: impl FnMut(&Graph, &nxrt_ir::pattern::Match<'_>, NodeId) -> OptimizerResult<Option<Node>>,
) -> OptimizerResult<()> {
    use nxrt_optimizer::selection::{Candidate, Selection};
    if domain.is_some_and(|d| graph.opset_import(d).is_some_and(|v| v != 1)) {
        return Ok(());
    }
    let session = MatchSession::new(graph)?;
    let matches = rule.candidates(&session)?;
    if matches.is_empty() {
        return Ok(());
    }
    let order = graph
        .topological_order()
        .map_err(|e| OptimizerError::from(vec![e]))?;
    let mut selection = Selection::new(graph, &order);
    let mut skipped = std::collections::HashSet::new();
    let mut groups = Vec::new();
    for (_, matched) in matches {
        let anchor = capture_node(&matched, "out")?;
        let Some(call) = build(graph, &matched, anchor)? else {
            continue;
        };
        if call.domain() == CUDA_DOMAIN && StandaloneCudaRewrite::candidate(graph, &call).is_none()
        {
            continue;
        }
        let mut members: Vec<_> = matched
            .nodes()
            .iter()
            .copied()
            .filter(|&id| id != anchor)
            .collect();
        if selection.commit(
            Candidate::new(anchor, members.iter().copied()),
            &mut skipped,
            || true,
        ) {
            members.push(anchor);
            groups.push((members, call));
        }
    }
    graph.try_replace_node_groups(groups, domain.map(|d| (d, 1)))?;
    Ok(())
}

mod activation;
pub(crate) use activation::*;

mod linear_attention;
pub(crate) use linear_attention::*;

mod normalization;
pub(crate) use normalization::*;

/// Read a `Cast` node's `to` attribute as a [`DataType`].
fn cast_target(node: &nxrt_ir::Node) -> Option<DataType> {
    let raw = node.attr("to").and_then(Attribute::as_int)?;
    DataType::from_onnx(raw as i32)
}

mod constants;
pub(crate) use constants::*;

mod nbits_bias;
pub(crate) use nbits_bias::*;

mod projection_norm;
pub(crate) use projection_norm::*;

mod swiglu;
use swiglu::*;

mod qkv;
pub(crate) use qkv::*;

mod constant_select;
pub(crate) use constant_select::*;

mod gemm;
use gemm::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod gguf_packed_arithmetic_tests;

#[cfg(test)]
mod half_weight_matmul_tests;
