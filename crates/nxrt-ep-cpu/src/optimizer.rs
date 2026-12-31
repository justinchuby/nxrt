mod activation;
mod distance;
mod embedding;
mod normalizer;
mod residual;
mod segmented;

use nxrt_ir::graph_rewrite::Result as OptimizerResult;
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
use nxrt_ir::pattern::MatchSession;
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
#[cfg(not(feature = "fusion-ablation"))]
use nxrt_optimizer::OpFusion;
use nxrt_optimizer::RecognitionRule;
use nxrt_optimizer::recognition::{capture_node, capture_value, rewrite_matmul_nbits_bias};
use nxrt_optimizer::selection::{Materializations, materialize_batch, private_reader};
use std::sync::LazyLock;

static NATIVE_GATE_UP: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU SwiGLU projections",
        "(x, gs:slots[0:*], us:slots[0:*]) => {
            gate = pkg.nxrt._private.MatMulNBits(x, ...gs)
            up = pkg.nxrt._private.MatMulNBits(x, ...us)
            out = SwiGLU(gate, up)
            return out
        }",
        "out",
    )
    .expect("built-in CPU SwiGLU pattern must compile")
});

static GATE_UP: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU gate/up",
        "(x, gs:slots[0:*], us:slots[0:*]) => {
            gate = pkg.nxrt._private.MatMulNBits(x, ...gs)
            up = pkg.nxrt._private.MatMulNBits(x, ...us)
            activation = Swish(gate)
            out = Mul(activation, up) | Mul(up, activation)
            return out
        }",
        "activation",
    )
    .expect("built-in CPU gate/up pattern must compile; fix its textual definition")
});

static CONV_BN: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU Conv/BatchNormalization",
        "(args:slots[0:*], scale, bias, mean, var) => {
            conv = Conv(...args)
            bn = BatchNormalization(conv, scale, bias, mean, var)
            out = Relu(bn) | bn
            return out
        }",
        "bn",
    )
    .expect("built-in Conv/BatchNormalization pattern must compile; fix its textual definition")
});

static SIBLING_PROJECTION: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "CPU sibling projection",
        "(activation, args:slots[1:*]) => {
            out = MatMul(activation, ...args) | pkg.nxrt._private.FusedMatMulBias(activation, ...args)
            return out
        }",
        "out",
    )
    .expect("built-in sibling projection pattern must compile; fix its textual definition")
});

const PROJECTION_FUSION_ENV: &str = "NXRT_PROJECTION_FUSION";
const PACKED_DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;

/// CPU-only gate/up `MatMulNBits` fusion.
///
/// The environment gate is captured once when the pass is constructed, so a
/// session's optimization policy cannot change midway through graph rewriting.
pub struct ProjectionFusion {
    enabled: bool,
}

impl ProjectionFusion {
    pub fn new() -> Self {
        Self {
            enabled: std::env::var_os(PROJECTION_FUSION_ENV).is_some_and(|value| value == "1"),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }
}

impl Default for ProjectionFusion {
    fn default() -> Self {
        Self::new()
    }
}

/// The ordered CPU EP optimization registry.
pub fn cpu_optimization_passes() -> Vec<Box<dyn OptimizationPass>> {
    let mut passes = cpu_routed_preparation_passes();
    passes.extend(cpu_sparse_preparation_passes());
    passes.extend(cpu_compute_optimization_passes(true));
    passes
}

/// Preserve sparse reads and routed projection boundaries before an enclosing
/// device provider claims the remaining standard compute. In particular, a
/// rejected device decode must not materialize an entire sparse table on CPU.
pub(crate) fn cpu_routed_preparation_passes() -> Vec<Box<dyn OptimizationPass>> {
    vec![
        Box::new(nxrt_optimizer::grouped_matmul::GroupedMatMulTransposeFusion),
        Box::new(nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion),
    ]
}

/// Fusing a unique decoded-table consumer preserves sparse reads without
/// claiming any independent grouped matrix-multiply boundary.
pub(crate) fn cpu_sparse_preparation_passes() -> Vec<Box<dyn OptimizationPass>> {
    vec![
        Box::new(nxrt_optimizer::affine_gather::AffineGatherFusion),
        Box::new(nxrt_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion),
    ]
}

/// Cache updates and routing both rely on the complete lowered dataflow.
pub(crate) fn cpu_recovery_passes() -> Vec<Box<dyn OptimizationPass>> {
    vec![
        Box::new(nxrt_optimizer::grouped_attention::GroupedAttentionFusion {
            domain: nxrt_ir::RUNTIME_DOMAIN,
        }),
        Box::new(nxrt_optimizer::quantized_matmul::SelectedExpertsFusion {
            domain: nxrt_ir::RUNTIME_DOMAIN,
            floating: Some("SelectedExperts"),
            packed: "SelectedQuantizedExperts",
        }),
    ]
}

pub(crate) fn cpu_compute_optimization_passes(standalone: bool) -> Vec<Box<dyn OptimizationPass>> {
    let mut passes = cpu_recovery_passes();
    let compute: Vec<Box<dyn OptimizationPass>> = vec![
        Box::new(nxrt_optimizer::quantized_matmul::BlockProjectionFusion {
            domain: PACKED_DOMAIN,
        }),
        Box::new(nxrt_optimizer::ConvFilterFolding),
        Box::new(nxrt_optimizer::standard_fusion::LocalSwish),
        Box::new(crate::storage_attention_fusion::StorageAttentionFusion::new()),
    ];
    passes.extend(compute);
    if standalone {
        passes.push(Box::new(segmented::Fusion));
        passes.push(Box::new(normalizer::Fusion));
    }
    let projection_fusion = ProjectionFusion::new();
    if projection_fusion.enabled() {
        passes.push(Box::new(projection_fusion));
    }
    // Preserve immutable quantized RHS topology before generic MatMul+Add
    // becomes FusedMatMulBias. A channel bias authored as Gemm C goes directly
    // to the packed kernel. Preserve separately authored Add rounding and
    // overlay/base-output identity.
    // q8_k lowers Q2_K/Q4_K/Q5_K/Q6_K to ggml Q8_K integer activation dots and
    // q8_0 lowers Q4_0/Q5_0/Q8_0 to per-32 f16-scale Q8_0 activation dots,
    // as the model's packed activation arithmetic metadata selects.
    let implements = crate::kernels::block_quantized_matmul::implements_packed_arithmetic;
    passes.push(Box::new(
        nxrt_optimizer::quantized_matmul::PackedGroupedArithmeticStamp { implements },
    ));
    passes.push(Box::new(
        nxrt_optimizer::quantized_matmul::AffineMatMulFusion {
            packed_domain: PACKED_DOMAIN,
            single_row_only: false,
            max_columns: usize::MAX,
            gguf_layout: crate::kernels::block_quantized_matmul::packed_matmul_layout,
            arithmetic_implements: Some(implements),
        },
    ));
    // Fuse Cast(F16/BF16 [N,K] weight -> F32) -> Gemm(transB=1)/Transpose+MatMul
    // so decode reads half-precision weights directly without widening them to
    // temporary F32 buffers on every forward pass.
    let packed = nxrt_optimizer::packed_matmul::PackedMatMulFusion::selecting(|node| {
        node.op_type == nxrt_ir::packed_matmul::ROUNDED_OP
            || (node.op_type == nxrt_ir::packed_matmul::HALF_OP
                && nxrt_ir::packed_matmul::half_metadata(node).is_ok())
    });
    passes.push(Box::new(if standalone {
        packed.with_rounded_weights()
    } else {
        packed
    }));
    // The generic fusion machinery emits standard and CPU-private ops that the CPU
    // EP registers kernels for. Keeping it EP-scoped prevents those rewrites from
    // shrinking another provider's chance to claim the original standard ops.
    #[cfg(not(feature = "fusion-ablation"))]
    passes.push(Box::new(OpFusion::new(nxrt_ir::RUNTIME_DOMAIN)));
    // The built-in scanner already processes each pattern to completion
    // before advancing. Preserve its order while exposing individual rules.
    #[cfg(feature = "fusion-ablation")]
    passes.extend(nxrt_optimizer::ablation::builtin_patterns(
        nxrt_ir::RUNTIME_DOMAIN,
    ));
    // Q/K/V sibling-projection merge: when 3 (or 2) FusedMatMulBias nodes share
    // the same activation input, merge them into a single wider GEMM + Split.
    //
    // Gated behind ONNX_RT_SIBLING_MERGE=1 — measurement on Apple M1 Max shows
    // BNNS prefers individual smaller GEMMs over one wide merged GEMM:
    //   TTFT +68% regression (91→153 ms at load 6-8, both arms same conditions).
    // Root cause: BNNS internal AMX tiling handles [40,896]×[896,896] more
    // efficiently than [40,896]×[896,1152]. The 24 fewer dispatches do not
    // compensate for the kernel-level efficiency loss.
    //
    // Expected to HELP on the `half_gemm.rs` path (x86_64, non-Apple aarch64)
    // where rayon thread-pool dispatch overhead per call is significant and
    // 1 call with more N-tiles load-balances better than 3 separate calls.
    // Re-evaluate when targeting those platforms.
    let sibling_merge = SiblingProjectionMerge::new();
    if sibling_merge.enabled() {
        passes.push(Box::new(sibling_merge));
    }
    // Use a private epilogue that preserves the intermediate store before Add.
    passes.push(Box::new(MatMulNBitsBiasFusion::new()));
    // Always-on Conv+BatchNormalization(+Relu) fold: pushes the inference-time BN
    // affine transform back into the Conv weight/bias and folds a trailing Relu
    // into the Conv activation epilogue, eliminating standalone BN/Relu kernels.
    passes.push(Box::new(ConvBatchNormActivationFusion::new()));
    // Always-on, canonical-arithmetic-aware FP32 packed-quantized fusions:
    // 1. Fold constant [N] biases into BlockQuantizedMatMul slot 2
    // 2. Fuse [B|C|X] ShortConv chains into BlockQuantizedShortConv
    // 3. Fuse gate + up + Swish/Silu + Mul (+ down) into BlockQuantizedSwiGLU
    // 4. Fuse remaining sibling projections sharing (x, K) into BlockQuantizedMultiMatMul
    // 5. Fold trailing Gelu / FastGelu / BiasGelu / Silu epilogues onto standalone BlockQuantizedMatMul
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedBiasFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedShortConvFusion::default(),
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedSwiGluFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedSiblingFusion,
    ));
    passes.push(Box::new(
        crate::packed_fp32_fusion::CpuBlockQuantizedEpilogueFusion,
    ));
    if standalone {
        passes.push(Box::new(activation::Fusion));
        passes.push(Box::new(distance::Fusion));
        passes.push(Box::new(embedding::Fusion));
        passes.push(Box::new(residual::Fusion));
    }
    // Let compute fusions inspect original edges before moving conversions
    // across broadcasts. CPU Expand can lend the converted row as a view.
    passes.push(Box::new(nxrt_optimizer::CompactExpand));
    // Share only after packed and compound patterns have inspected reader counts.
    if standalone {
        passes.push(Box::new(nxrt_optimizer::ShareExpressions));
    }
    passes
}

impl OptimizationPass for ProjectionFusion {
    fn name(&self) -> &str {
        "CpuProjectionFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if !self.enabled || graph.opset_import("").is_none_or(|v| v < 13) {
            return Ok(());
        }

        // Both spellings leave their activation and original projection
        // outputs in place. Neither can introduce a new match in this stage.
        materialize_batch(
            graph,
            |graph, batch| {
                let session = MatchSession::new(graph)?;
                for (rule, native) in [(&*GATE_UP, false), (&*NATIVE_GATE_UP, true)] {
                    for (_, matched) in rule.candidates(&session)? {
                        let activation_id = if native {
                            None
                        } else {
                            Some(capture_node(&matched, "activation")?)
                        };
                        let gate = capture_value(&matched, "gate")?;
                        let up = capture_value(&matched, "up")?;
                        let mul = capture_node(&matched, "out")?;
                        if let Some(pair) =
                            GateUpCandidate::members(graph, activation_id, gate, up, mul)
                        {
                            batch.offer(
                                pair.to_vec(),
                                &[Some(capture_value(&matched, "x")?)],
                                &[gate, up],
                                pair,
                            )?;
                        }
                    }
                }
                Ok(())
            },
            |g, [gate, up]| {
                let Some(candidate) = GateUpCandidate::prepare(g, gate, up, ctx) else {
                    return false;
                };
                candidate.apply(g);
                true
            },
        )?;
        Ok(())
    }
}

fn is_silu_like_activation(node: &Node) -> bool {
    nxrt_optimizer::expression::swish_alpha(node) == Some(1.0)
}

/// Folds a standalone bias `Add` into the preceding `MatMulNBits`.
///
/// Recognizes the generic pattern `Add(MatMulNBits(A, ...), bias)` where `bias`
/// is a rank-1 `[N]` tensor broadcast over the `MatMulNBits` output's last (`N`)
/// dimension, and rewrites it to the private `MatMulNBitsBias` with the
/// bias at index 5. The kernel preserves the original
/// projection store before adding the broadcast vector.
pub struct MatMulNBitsBiasFusion;

impl MatMulNBitsBiasFusion {
    pub fn new() -> Self {
        Self
    }
}

impl Default for MatMulNBitsBiasFusion {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) const CPU_DOMAIN: &str = "pkg.nxrt._private.cpu";
pub(crate) const CONV_RELU: &str = "ConvRelu";

// Only carry Conv geometry on the wire. The epilogue is part of the
// operator identity and cannot be inferred from an arbitrary annotation.
pub(crate) fn conv_geometry_attributes(node: &Node, spatial: usize) -> bool {
    if node.attr("pads").is_some()
        && node
            .attr("auto_pad")
            .is_some_and(|p| p.as_str() != Some("NOTSET"))
    {
        return false;
    }
    node.attributes
        .iter()
        .all(|(key, value)| match key.as_str() {
            "auto_pad" => matches!(
                value.as_str(),
                Some("NOTSET" | "SAME_UPPER" | "SAME_LOWER" | "VALID")
            ),
            "group" => value.as_int().is_some_and(|v| v > 0),
            "pads" => value
                .as_ints()
                .is_some_and(|v| v.len() == 2 * spatial && v.iter().all(|&p| p >= 0)),
            "kernel_shape" | "dilations" | "strides" => value
                .as_ints()
                .is_some_and(|v| v.len() == spatial && v.iter().all(|&p| p > 0)),
            _ => false,
        })
}

pub(crate) const POST_BIAS: &str = "MatMulNBitsBias";

impl OptimizationPass for MatMulNBitsBiasFusion {
    fn name(&self) -> &str {
        "CpuMatMulNBitsBiasFusion"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        rewrite_matmul_nbits_bias(
            PACKED_DOMAIN,
            Some(CPU_DOMAIN),
            graph,
            |_, _| true,
            |n| {
                n.op_type = POST_BIAS.into();
                n.version = Some(1);
            },
        )
    }
}

struct Projection {
    node_id: NodeId,
    activation: ValueId,
    output: ValueId,
    weight: ValueId,
    scales: ValueId,
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    accuracy_level: i64,
}

impl Projection {
    fn parse<'a>(
        graph: &'a Graph,
        node_id: NodeId,
        ctx: &'a PassContext,
    ) -> Option<(Self, &'a [u8], &'a [u8])> {
        let node = graph.try_node(node_id)?;
        if node.op_type != "MatMulNBits"
            || node.domain() != PACKED_DOMAIN
            || graph.effective_opset(node) != Some(1)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.outputs().len() != 1
            || !(3..=6).contains(&node.inputs().len())
            || node.inputs().iter().skip(3).any(Option::is_some)
        {
            return None;
        }
        const ALLOWED_ATTRIBUTES: &[&str] = &[
            "K",
            "N",
            "bits",
            "block_size",
            "accuracy_level",
            "weight_prepacked",
        ];
        if node
            .attributes
            .keys()
            .any(|attribute| !ALLOWED_ATTRIBUTES.contains(&attribute.as_str()))
        {
            return None;
        }

        let activation = node.inputs()[0]?;
        let weight = node.inputs()[1]?;
        let scales = node.inputs()[2]?;
        let output = node.outputs()[0]?;
        let k = positive_attr(node, "K")?;
        let n = positive_attr(node, "N")?;
        let bits = optional_nonnegative_attr(node, "bits", 4)?;
        let block_size = positive_attr(node, "block_size")?;
        let accuracy_level = match node.attr("accuracy_level") {
            None => 0,
            Some(attr) => attr.as_int()?,
        };
        let weight_prepacked = optional_nonnegative_attr(node, "weight_prepacked", 0)?;
        if !graph.is_constant_initializer(weight)
            || !graph.is_constant_initializer(scales)
            || bits != 4
            || weight_prepacked != 0
            || block_size < 16
            || !block_size.is_power_of_two()
            || graph.value(activation).dtype() != DataType::Float32
            || graph.value(activation).shape().last() != Some(&Dim::Static(k))
            || graph.value(output).dtype() != DataType::Float32
        {
            return None;
        }

        let output_shape = &graph.value(output).shape();
        let input_shape = graph.value(activation).shape();
        if output_shape.last() != Some(&Dim::Static(n))
            || input_shape.len() != output_shape.len()
            || input_shape[..input_shape.len() - 1] != output_shape[..output_shape.len() - 1]
        {
            return None;
        }

        let k_blocks = k.div_ceil(block_size);
        let packed_block_bytes = block_size.checked_mul(bits)?.checked_div(8)?;
        let expected_weight_bytes = n.checked_mul(k_blocks)?.checked_mul(packed_block_bytes)?;
        let expected_scale_values = n.checked_mul(k_blocks)?;
        let expected_scale_bytes =
            expected_scale_values.checked_mul(DataType::Float32.byte_size())?;

        let weight_ref = graph.initializers().get(&weight)?;
        if weight_ref.dtype() != DataType::Uint8
            || weight_ref.dims() != [n, k_blocks, packed_block_bytes]
        {
            return None;
        }
        let scale_ref = graph.initializers().get(&scales)?;
        if scale_ref.dtype() != DataType::Float32
            || !(scale_ref.dims() == [n, k_blocks] || scale_ref.dims() == [expected_scale_values])
        {
            return None;
        }

        let weight_bytes = ctx.initializer_bytes(weight_ref)?;
        let scale_bytes = ctx.initializer_bytes(scale_ref)?;
        if weight_bytes.len() != expected_weight_bytes || scale_bytes.len() != expected_scale_bytes
        {
            return None;
        }

        Some((
            Self {
                node_id,
                activation,
                output,
                weight,
                scales,
                k,
                n,
                bits,
                block_size,
                accuracy_level,
            },
            weight_bytes,
            scale_bytes,
        ))
    }

    fn compatible_with(&self, other: &Self, graph: &Graph) -> bool {
        self.activation == other.activation
            && self.k == other.k
            && self.bits == other.bits
            && self.block_size == other.block_size
            && self.accuracy_level == other.accuracy_level
            && graph.value(self.output).shape()[..graph.value(self.output).shape().len() - 1]
                == graph.value(other.output).shape()[..graph.value(other.output).shape().len() - 1]
    }
}

struct GateUpCandidate {
    gate: Projection,
    up: Projection,
    total_n: usize,
    fused_weight: Vec<u8>,
    fused_scales: Vec<u8>,
}

impl GateUpCandidate {
    fn members(
        graph: &Graph,
        activation_id: Option<NodeId>,
        gate_output: ValueId,
        up_output: ValueId,
        mul_id: NodeId,
    ) -> Option<[NodeId; 2]> {
        if let Some(id) = activation_id {
            let activation = graph.try_node(id)?;
            if !is_silu_like_activation(activation) {
                return None;
            }
            let output = activation.outputs()[0]?;
            if private_reader(graph, output) != Some(mul_id) {
                return None;
            }
        } else if !nxrt_ir::standard_math::is_unit_swiglu(graph, graph.try_node(mul_id)?) {
            return None;
        }
        if private_reader(graph, gate_output) != Some(activation_id.unwrap_or(mul_id)) {
            return None;
        }
        if up_output == gate_output || private_reader(graph, up_output) != Some(mul_id) {
            return None;
        }

        let gate_id = graph.value(gate_output).producer()?;
        let up_id = graph.value(up_output).producer()?;
        if gate_id == up_id {
            return None;
        }
        Some([gate_id, up_id])
    }

    fn prepare(graph: &Graph, gate_id: NodeId, up_id: NodeId, ctx: &PassContext) -> Option<Self> {
        let (gate, gw, gs) = Projection::parse(graph, gate_id, ctx)?;
        let (up, uw, us) = Projection::parse(graph, up_id, ctx)?;
        if !gate.compatible_with(&up, graph) {
            return None;
        }
        let total_n = gate.n.checked_add(up.n)?;
        i64::try_from(total_n).ok()?;
        let fused_weight = concatenate_initializer_bytes(gw, uw)?;
        let fused_scales = concatenate_initializer_bytes(gs, us)?;

        Some(Self {
            gate,
            up,
            total_n,
            fused_weight,
            fused_scales,
        })
    }

    fn apply(self, graph: &mut Graph) {
        let first_id = self.gate.node_id.0;
        let k_blocks = self.gate.k.div_ceil(self.gate.block_size);
        let packed_block_bytes = self.gate.block_size * self.gate.bits / 8;
        let total_n = self.total_n;

        let fused_weight = self.fused_weight;
        let fused_scales = self.fused_scales;

        let weight_name = format!("__nxrt_fused_projection_{first_id}_weight");
        let fused_weight_value = graph.create_named_value(
            weight_name,
            DataType::Uint8,
            static_shape([total_n, k_blocks, packed_block_bytes]),
        );
        graph.set_initializer(
            fused_weight_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Uint8,
                    vec![total_n, k_blocks, packed_block_bytes],
                    fused_weight,
                )
                .into(),
            ),
        );

        let scales_name = format!("__nxrt_fused_projection_{first_id}_scales");
        let fused_scale_value = graph.create_named_value(
            scales_name,
            DataType::Float32,
            static_shape([total_n, k_blocks]),
        );
        graph.set_initializer(
            fused_scale_value,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![total_n, k_blocks], fused_scales)
                    .into(),
            ),
        );

        let split_name = format!("__nxrt_fused_projection_{first_id}_split");
        let split_value = graph.create_named_value(split_name, DataType::Int64, static_shape([2]));
        let mut split_bytes = Vec::with_capacity(2 * std::mem::size_of::<i64>());
        split_bytes.extend_from_slice(&(self.gate.n as i64).to_le_bytes());
        split_bytes.extend_from_slice(&(self.up.n as i64).to_le_bytes());
        graph.set_initializer(
            split_value,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![2], split_bytes).into()),
        );

        let mut fused_shape = graph.value(self.gate.output).shape().to_vec();
        *fused_shape
            .last_mut()
            .expect("MatMulNBits output has a last dimension") = Dim::Static(total_n);
        let fused_output = graph.create_named_value(
            format!("__nxrt_fused_projection_{first_id}_output"),
            DataType::Float32,
            fused_shape,
        );

        let mut fused_node = graph.node(self.gate.node_id).clone();
        fused_node.name = format!("fused_projection_gate_up_{first_id}");
        fused_node.set_inputs(vec![
            Some(self.gate.activation),
            Some(fused_weight_value),
            Some(fused_scale_value),
        ]);
        fused_node.set_outputs(vec![Some(fused_output)]);
        fused_node
            .attributes
            .insert("N".to_string(), Attribute::Int(total_n as i64));

        graph.remove_node(self.gate.node_id);
        graph.remove_node(self.up.node_id);
        graph.insert_node(fused_node);

        let mut split = Node::new(
            NodeId(0),
            "Split",
            vec![Some(fused_output), Some(split_value)],
            vec![self.gate.output, self.up.output],
        );
        split.name = format!("fused_projection_split_{first_id}");
        split
            .attributes
            .insert("axis".to_string(), Attribute::Int(-1));
        graph.insert_node(split);

        remove_orphan_initializer(graph, self.gate.weight);
        remove_orphan_initializer(graph, self.gate.scales);
        remove_orphan_initializer(graph, self.up.weight);
        remove_orphan_initializer(graph, self.up.scales);
    }
}

/// Folds `Conv -> BatchNormalization` (and an optional trailing `Relu`) into a
/// single `Conv` with adjusted weight/bias initializers and a fused activation.
///
/// Batch normalization at inference is an affine per-output-channel transform
/// `y = a[c]*x + b[c]` with `a[c] = scale[c]/sqrt(var[c]+eps)` and
/// `b[c] = beta[c] - a[c]*mean[c]`. Because a convolution is linear in its
/// weights and bias, that transform can be pushed back into the Conv:
/// `W'[c] = a[c]*W[c]` and `B'[c] = a[c]*(B[c]-mean[c]) + beta[c]`. ORT folds BN
/// this way in its `nchwc_transformer`, eliminating a full-tensor BN kernel per
/// convolution (which profiling showed dominates ResNet/MobileNet inference on
/// the native EP). A private ConvRelu call requests the existing CPU
/// epilogue. Portable export keeps Relu as a standard operation.
///
/// The match is purely structural and only fires when BN's scale/B/mean/var (and
/// the Conv weight/bias) are constant `Float32` initializers, so it is a general
/// graph rewrite with no model-specific knowledge.
pub struct ConvBatchNormActivationFusion;

impl ConvBatchNormActivationFusion {
    pub fn new() -> Self {
        Self
    }
}

impl Default for ConvBatchNormActivationFusion {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for ConvBatchNormActivationFusion {
    fn name(&self) -> &str {
        "CpuConvBatchNormActivationFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        materialize_batch(
            graph,
            |graph, batch| {
                let session = MatchSession::new(graph)?;
                for (_, matched) in CONV_BN.candidates(&session)? {
                    let bn = capture_node(&matched, "bn")?;
                    let conv = capture_node(&matched, "conv")?;
                    let bn_output = capture_value(&matched, "bn")?;
                    let output = capture_value(&matched, "out")?;
                    let Some(&Some(x)) = graph.node(conv).inputs().first() else {
                        continue;
                    };
                    let mut region = vec![conv, bn];
                    let mut relu = None;
                    if output != bn_output {
                        let id = capture_node(&matched, "out")?;
                        let node = graph.node(id);
                        if cfg!(feature = "ops-cnn")
                            && !ctx.requires_serializable_graph()
                            && graph.opset_import(CPU_DOMAIN).is_none_or(|v| v == 1)
                            && private_reader(graph, bn_output) == Some(id)
                            && conv_geometry_attributes(graph.node(conv), 2)
                            && graph.value(output).tensor_dtype() == Some(DataType::Float32)
                            && [x, output].into_iter().all(|v| {
                                graph.value(v).tensor_shape().is_some_and(|s| s.len() == 4)
                            })
                            // Private ConvRelu has no standard Conv shape inference.
                            // Every dynamic result extent must be bound by the caller.
                            && graph.value(output).shape().iter().all(|dim| {
                                dim.as_static().is_some() || graph.inputs().iter().any(|&input| {
                                    graph.value(input).tensor_shape().is_some_and(|shape|shape.contains(dim))
                                })
                            })
                            && node.attributes.is_empty()
                            && node.overload.is_empty()
                            && !node.has_runtime_artifact()
                        {
                            region.push(id);
                            relu = Some((id, output));
                        }
                    }
                    batch.offer(
                        region,
                        &[Some(x)],
                        &[relu.map_or(bn_output, |(_, v)| v)],
                        (bn, conv, relu),
                    )?;
                }
                Ok(())
            },
            |g, (bn, conv, relu)| {
                let Some(fusion) = ConvBnFusion::prepare(g, bn, conv, relu, ctx) else {
                    return false;
                };
                fusion.apply(g);
                true
            },
        )?;
        Ok(())
    }
}

struct ConvBnFusion {
    conv_id: NodeId,
    bn_id: NodeId,
    /// The shared value produced by Conv and consumed by BN.
    conv_output: ValueId,
    bn_output: ValueId,
    old_weight: ValueId,
    old_bias: Option<ValueId>,
    bn_params: Vec<ValueId>,
    weight_dims: Vec<usize>,
    new_weight: Vec<f32>,
    new_bias: Vec<f32>,
    /// `(relu_node, relu_output)` when a trailing `Relu` is folded in.
    relu: Option<(NodeId, ValueId)>,
}

impl ConvBnFusion {
    fn prepare(
        graph: &Graph,
        bn_id: NodeId,
        conv_id: NodeId,
        relu: Option<(NodeId, ValueId)>,
        ctx: &PassContext,
    ) -> Option<Self> {
        let bn = graph.try_node(bn_id)?;
        let conv_output = bn.inputs()[0]?;
        let bn_output = bn.outputs()[0]?;

        let conv = graph.try_node(conv_id)?;
        // The affine transform removes an intermediate store. Folding it
        // across a narrow Conv would change rounding before normalization.
        if conv
            .input_values()
            .chain([conv_output, bn_output])
            .any(|v| graph.value(v).tensor_dtype() != Some(DataType::Float32))
        {
            return None;
        }
        if conv
            .input_values()
            .skip(1)
            .chain(bn.input_values().skip(1))
            .any(|id| !graph.is_constant_initializer(id))
            || conv.attr("activation").is_some()
            || !(2..=3).contains(&conv.inputs().len())
            || !conv.overload.is_empty()
            || !bn.overload.is_empty()
            || !matches!(bn.attr("training_mode"), None | Some(Attribute::Int(0)))
            || !matches!(bn.attr("spatial"), None | Some(Attribute::Int(1)))
            || !matches!(bn.attr("epsilon"), None | Some(Attribute::Float(_)))
            || bn.attributes.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "epsilon" | "momentum" | "training_mode" | "spatial"
                )
            })
        {
            return None;
        }
        // The Conv result must be private to this BN so it can be rewritten away.
        if private_reader(graph, conv_output) != Some(bn_id) {
            return None;
        }

        let weight = conv.inputs().get(1).copied().flatten()?;
        let weight_ref = graph.initializers().get(&weight)?;
        if weight_ref.dtype() != DataType::Float32 || weight_ref.dims().len() != 4 {
            return None;
        }
        let weight_dims = weight_ref.dims().to_vec();
        let out_ch = weight_dims[0];
        if out_ch == 0 {
            return None;
        }
        let weight_vals = bytes_to_f32(ctx.initializer_bytes(weight_ref)?)?;
        if weight_dims
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))?
            != weight_vals.len()
        {
            return None;
        }

        let old_bias = conv.inputs().get(2).copied().flatten();
        let bias_vals = match old_bias {
            Some(bias) => {
                let bias_ref = graph.initializers().get(&bias)?;
                if bias_ref.dtype() != DataType::Float32 || bias_ref.dims() != [out_ch] {
                    return None;
                }
                bytes_to_f32(ctx.initializer_bytes(bias_ref)?)?
            }
            None => vec![0.0f32; out_ch],
        };

        // scale, B (beta), mean, var — all per-output-channel constants.
        let mut bn_params: Vec<ValueId> = Vec::with_capacity(4);
        let mut params: Vec<Vec<f32>> = Vec::with_capacity(4);
        for slot in 0..4 {
            let value = bn.inputs()[slot + 1]?;
            let param_ref = graph.initializers().get(&value)?;
            if param_ref.dtype() != DataType::Float32 || param_ref.dims() != [out_ch] {
                return None;
            }
            bn_params.push(value);
            params.push(bytes_to_f32(ctx.initializer_bytes(param_ref)?)?);
        }
        if bias_vals.len() != out_ch || params.iter().any(|v| v.len() != out_ch) {
            return None;
        }
        let (scale, beta, mean, var) = (&params[0], &params[1], &params[2], &params[3]);
        let epsilon = bn
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        let mut a = vec![0.0f32; out_ch];
        for c in 0..out_ch {
            let denom = (var[c] + epsilon).sqrt();
            if !denom.is_finite() || denom <= 0.0 {
                return None;
            }
            a[c] = scale[c] / denom;
        }

        let per_filter = weight_vals.len() / out_ch;
        let mut new_weight = weight_vals;
        for c in 0..out_ch {
            let factor = a[c];
            for value in &mut new_weight[c * per_filter..(c + 1) * per_filter] {
                *value *= factor;
            }
        }
        let mut new_bias = vec![0.0f32; out_ch];
        for c in 0..out_ch {
            new_bias[c] = (bias_vals[c] - mean[c]) * a[c] + beta[c];
        }

        Some(Self {
            conv_id,
            bn_id,
            conv_output,
            bn_output,
            old_weight: weight,
            old_bias,
            bn_params,
            weight_dims,
            new_weight,
            new_bias,
            relu,
        })
    }

    fn apply(self, graph: &mut Graph) {
        let conv_index = self.conv_id.0;
        let out_ch = self.weight_dims[0];

        let weight_value = graph.create_named_value(
            format!("__nxrt_convbn_{conv_index}_weight"),
            DataType::Float32,
            static_shape(self.weight_dims.iter().copied()),
        );
        graph.set_initializer(
            weight_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    self.weight_dims.clone(),
                    f32_to_bytes(&self.new_weight),
                )
                .into(),
            ),
        );

        let bias_value = graph.create_named_value(
            format!("__nxrt_convbn_{conv_index}_bias"),
            DataType::Float32,
            static_shape([out_ch]),
        );
        graph.set_initializer(
            bias_value,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![out_ch],
                    f32_to_bytes(&self.new_bias),
                )
                .into(),
            ),
        );

        let mut conv = graph.node(self.conv_id).clone();
        if conv.inputs().len() < 3 {
            conv.resize_inputs(3, None);
        }
        conv.set_input(1, Some(weight_value));
        conv.set_input(2, Some(bias_value));
        if self.relu.is_some() {
            conv.set_domain(CPU_DOMAIN);
            conv.op_type = CONV_RELU.into();
            conv.version = Some(1);
            graph.ensure_opset_import(CPU_DOMAIN, 1);
        }
        // Keep the final value ID, name and declared metadata: it may be an
        // ORT output or a lexical capture, not just a positional consumer.
        let output = self.relu.map_or(self.bn_output, |(_, output)| output);
        conv.set_outputs(vec![Some(output)]);
        graph.replace_node(self.conv_id, conv);
        graph.remove_node(self.bn_id);
        if let Some((relu_id, _)) = self.relu {
            graph.remove_node(relu_id);
        }
        graph.gc_value_if_orphan(self.conv_output);
        graph.gc_value_if_orphan(self.bn_output);

        // Drop initializers left orphaned by the rewrite.
        remove_orphan_initializer(graph, self.old_weight);
        if let Some(bias) = self.old_bias {
            remove_orphan_initializer(graph, bias);
        }
        for param in self.bn_params {
            remove_orphan_initializer(graph, param);
        }
    }
}

/// Reinterpret a little-endian `Float32` initializer blob as `f32` values.
fn bytes_to_f32(bytes: &[u8]) -> Option<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
    )
}

/// Serialize `f32` values into a little-endian byte blob for an initializer.
fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn positive_attr(node: &Node, name: &str) -> Option<usize> {
    usize::try_from(node.attr(name)?.as_int()?)
        .ok()
        .filter(|&v| v > 0)
}

fn optional_nonnegative_attr(node: &Node, name: &str, default: usize) -> Option<usize> {
    match node.attr(name) {
        Some(value) => usize::try_from(value.as_int()?).ok(),
        None => Some(default),
    }
}

fn checked_combined_initializer_len(first: usize, second: usize) -> Option<usize> {
    first
        .checked_add(second)
        .filter(|&combined| combined <= isize::MAX as usize)
}

fn concatenate_initializer_bytes(first: &[u8], second: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(checked_combined_initializer_len(first.len(), second.len())?)
        .ok()?;
    bytes.extend_from_slice(first);
    bytes.extend_from_slice(second);
    Some(bytes)
}

fn remove_orphan_initializer(graph: &mut Graph, value: ValueId) {
    if !graph.has_uses(value)
        && !graph.inputs().contains(&value)
        && !graph.outputs().contains(&value)
        && !graph
            .captured_inputs_by_node()
            .values()
            .flatten()
            .any(|&capture| capture == value)
    {
        graph.remove_initializer(value);
    }
}

// ---------------------------------------------------------------------------
// SiblingProjectionMerge: merge sibling FusedMatMulBias (or plain MatMul)
// nodes that share the same activation input into a single wider GEMM + Split.
// ---------------------------------------------------------------------------

/// Merges two or more sibling `FusedMatMulBias` (or plain `MatMul`) nodes sharing the
/// same first input into a single wider GEMM + `Split`, cutting dispatch overhead.
///
/// The merge is only attempted when:
/// - All siblings have identical K dimension (same activation width)
/// - All siblings have static N dimension (known at optimization time)
/// - Weight and bias data are accessible as initializers
/// - No intermediate value escapes the merged region (consumed only by the Split outputs)
///
/// The rewrite physically concatenates weight matrices along the N axis and
/// concatenates biases, producing a single `FusedMatMulBias` (or `MatMul`) whose
/// output is split in the original port order. A wider GEMM can select a
/// different kernel, so verify numerical parity for each enabled dtype.
pub struct SiblingProjectionMerge;

impl SiblingProjectionMerge {
    pub fn new() -> Self {
        Self
    }

    /// Enabled when `ONNX_RT_SIBLING_MERGE=1`. Disabled by default because
    /// measurement shows BNNS prefers smaller individual GEMMs on Apple Silicon
    /// (TTFT +68% regression). May help on `half_gemm.rs` path (x86_64,
    /// non-Apple aarch64) where per-call rayon overhead is more significant.
    pub fn enabled(&self) -> bool {
        std::env::var("ONNX_RT_SIBLING_MERGE")
            .map(|v| v == "1")
            .unwrap_or(false)
    }
}

impl Default for SiblingProjectionMerge {
    fn default() -> Self {
        Self::new()
    }
}

impl OptimizationPass for SiblingProjectionMerge {
    fn name(&self) -> &str {
        "CpuSiblingProjectionMerge"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // Split sizes are an input beginning with opset 13.
        if graph.opset_import("").is_none_or(|v| v < 13) {
            return Ok(());
        }
        materialize_batch(graph, select_sibling_groups, |g, group| {
            apply_sibling_merge(g, &group, ctx)
        })?;
        Ok(())
    }
}

/// A group of sibling projection nodes eligible for merging.
struct SiblingGroup {
    /// The shared activation input.
    activation: ValueId,
    /// Whether these are FusedMatMulBias (true) or plain MatMul (false).
    has_bias: bool,
    /// Per-sibling: (weight_value_id, bias_value_id_or_none, N_dim)
    projections: Vec<SiblingProjection>,
}

struct SiblingProjection {
    node_id: NodeId,
    weight: ValueId,
    bias: Option<ValueId>,
    output: ValueId,
    n: usize,
    k: usize,
}

fn select_sibling_groups(
    graph: &Graph,
    batch: &mut Materializations<'_, SiblingGroup>,
) -> OptimizerResult<()> {
    let mut groups = std::collections::BTreeMap::<_, Vec<NodeId>>::new();
    let session = MatchSession::new(graph)?;
    for (id, matched) in SIBLING_PROJECTION.candidates(&session)? {
        let activation = capture_value(&matched, "activation")?;
        let has_bias = graph.node(id).op_type == "FusedMatMulBias";
        groups.entry((activation, has_bias)).or_default().push(id);
    }
    for ((activation, has_bias), candidates) in groups {
        if candidates.len() < 2 {
            continue;
        }
        let Some(mut projections) = parse_siblings(graph, &candidates, has_bias) else {
            continue;
        };
        projections.sort_by(|a, b| b.n.cmp(&a.n).then(a.node_id.0.cmp(&b.node_id.0)));
        let node_ids: Vec<_> = projections.iter().map(|p| p.node_id).collect();
        let outputs: Vec<_> = projections.iter().map(|p| p.output).collect();
        batch.offer(
            node_ids,
            &[Some(activation)],
            &outputs,
            SiblingGroup {
                activation,
                has_bias,
                projections,
            },
        )?;
    }
    Ok(())
}

fn parse_siblings(
    graph: &Graph,
    candidates: &[NodeId],
    has_bias: bool,
) -> Option<Vec<SiblingProjection>> {
    let mut projections = Vec::with_capacity(candidates.len());
    for &node_id in candidates {
        let node = graph.node(node_id);
        if !node.attributes.is_empty()
            || !node.overload.is_empty()
            || (has_bias && graph.effective_opset(node) != Some(1))
            || node.inputs().len() != 2 + usize::from(has_bias)
            || node.outputs().len() != 1
        {
            return None;
        }
        let output = node.outputs()[0]?;
        let weight = node.inputs()[1]?;
        let bias = if has_bias {
            Some(node.inputs()[2]?)
        } else {
            None
        };
        let [Dim::Static(k), Dim::Static(n)] = graph.value(weight).shape() else {
            return None;
        };
        let (k, n) = (*k, *n);
        let dtype = graph.value(weight).dtype();
        let input = graph.value(node.inputs()[0]?);
        let result = graph.value(output);
        if k == 0
            || n == 0
            || result.is_graph_output()
            || !graph.is_constant_initializer(weight)
            || matches!(input.shape().last(),Some(Dim::Static(width)) if *width != k)
            || input.dtype() != dtype
            || result.dtype() != dtype
            || result.shape().last() != Some(&Dim::Static(n))
            || input.shape().len() != result.shape().len()
            || input.shape()[..input.shape().len() - 1]
                != result.shape()[..result.shape().len() - 1]
            || bias.is_some_and(|b| {
                !graph.is_constant_initializer(b)
                    || graph.value(b).shape() != [Dim::Static(n)]
                    || graph.value(b).dtype() != dtype
            })
        {
            return None;
        }
        projections.push(SiblingProjection {
            node_id,
            weight,
            bias,
            output,
            n,
            k,
        });
    }
    projections
        .iter()
        .all(|p| p.k == projections[0].k)
        .then_some(projections)
}

// Resolve each external tensor exactly once per group. Validate all lengths
// before the first graph edit, including when the last bias is unavailable.
fn sibling_bytes(
    graph: &Graph,
    group: &SiblingGroup,
    ctx: &PassContext,
) -> Option<(Vec<u8>, Vec<u8>, usize)> {
    let k = group.projections[0].k;
    let dtype = graph.value(group.activation).dtype();
    let size = dtype.byte_size();
    if size == 0 {
        return None;
    }
    let total_n = group
        .projections
        .iter()
        .try_fold(0usize, |sum, p| sum.checked_add(p.n))?;
    i64::try_from(total_n).ok()?;
    let row_bytes = total_n.checked_mul(size)?;
    let read = |v, dims: &[usize], len| {
        let w = graph.initializers().get(&v)?;
        if w.dims() != dims || w.dtype() != dtype {
            return None;
        }
        ctx.initializer_bytes(w).filter(|data| data.len() == len)
    };
    let mut sources = Vec::with_capacity(group.projections.len());
    let mut biases = Vec::new();
    if group.has_bias {
        biases.try_reserve_exact(row_bytes).ok()?;
    }
    for p in &group.projections {
        let stride = p.n.checked_mul(size)?;
        let data = read(p.weight, &[k, p.n], k.checked_mul(stride)?)?;
        sources.push((data, stride));
        if let Some(b) = p.bias {
            biases.extend_from_slice(read(b, &[p.n], stride)?);
        }
    }
    let mut weights = Vec::new();
    weights.try_reserve_exact(k.checked_mul(row_bytes)?).ok()?;
    for row in 0..k {
        for &(data, stride) in &sources {
            weights.extend_from_slice(&data[row * stride..(row + 1) * stride]);
        }
    }
    Some((weights, biases, total_n))
}

fn apply_sibling_merge(graph: &mut Graph, group: &SiblingGroup, ctx: &PassContext) -> bool {
    let Some((merged_weight_bytes, bias_bytes, total_n)) = sibling_bytes(graph, group, ctx) else {
        return false;
    };
    let k = group.projections[0].k;
    let weight_dtype = graph.value(group.projections[0].weight).dtype();

    // Create merged weight initializer.
    let merged_weight_name = format!(
        "__nxrt_sibling_merged_{}_weight",
        group.projections[0].node_id.0
    );
    let merged_weight_vid = graph.create_named_value(
        &merged_weight_name,
        weight_dtype,
        static_shape([k, total_n]),
    );
    graph.set_initializer(
        merged_weight_vid,
        WeightRef::Inline(
            TensorData::from_raw(weight_dtype, vec![k, total_n], merged_weight_bytes).into(),
        ),
    );

    // Concatenate biases if present: each bias is [N_i], merged to [total_N].
    let merged_bias_vid = if group.has_bias {
        let bias_dtype = graph.value(group.projections[0].bias.unwrap()).dtype();
        let merged_bias_bytes = bias_bytes;
        let merged_bias_name = format!(
            "__nxrt_sibling_merged_{}_bias",
            group.projections[0].node_id.0
        );
        let vid = graph.create_named_value(&merged_bias_name, bias_dtype, static_shape([total_n]));
        graph.set_initializer(
            vid,
            WeightRef::Inline(
                TensorData::from_raw(bias_dtype, vec![total_n], merged_bias_bytes).into(),
            ),
        );
        Some(vid)
    } else {
        None
    };

    // Create the merged GEMM output value. Copy the shape of the first projection's
    // output but replace the last dimension with total_N.
    let first_output_shape = graph.value(group.projections[0].output).shape().to_vec();
    let output_dtype = graph.value(group.projections[0].output).dtype();
    let mut merged_shape: Vec<Dim> = first_output_shape;
    if let Some(last) = merged_shape.last_mut() {
        *last = Dim::Static(total_n);
    }
    let merged_output_vid = graph.create_value(output_dtype, merged_shape.clone());

    // Create the merged GEMM node (FusedMatMulBias or MatMul).
    let merged_inputs = if group.has_bias {
        vec![
            Some(group.activation),
            Some(merged_weight_vid),
            Some(merged_bias_vid.unwrap()),
        ]
    } else {
        vec![Some(group.activation), Some(merged_weight_vid)]
    };

    let merged_node = Node::new(
        NodeId(0),
        if group.has_bias {
            "FusedMatMulBias".to_string()
        } else {
            "MatMul".to_string()
        },
        merged_inputs,
        vec![merged_output_vid],
    );
    let mut merged_node = merged_node;
    if group.has_bias {
        merged_node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    }
    graph.insert_node(merged_node);

    // Create Split node: splits the merged output along the last axis.
    let split_sizes: Vec<i64> = group.projections.iter().map(|p| p.n as i64).collect();
    let split_sizes_name = format!(
        "__nxrt_sibling_merged_{}_split_sizes",
        group.projections[0].node_id.0
    );
    let split_sizes_vid = graph.create_named_value(
        &split_sizes_name,
        DataType::Int64,
        static_shape([split_sizes.len()]),
    );
    let split_sizes_bytes: Vec<u8> = split_sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        split_sizes_vid,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![split_sizes.len()], split_sizes_bytes)
                .into(),
        ),
    );

    // The Split outputs reuse the ORIGINAL output ValueIds so downstream wiring
    // is preserved automatically (same technique as OpFusion's apply_fusion).
    let split_outputs: Vec<ValueId> = group.projections.iter().map(|p| p.output).collect();

    let mut split_node = Node::new(
        NodeId(0),
        "Split".to_string(),
        vec![Some(merged_output_vid), Some(split_sizes_vid)],
        split_outputs,
    );
    // axis = -1 (last dimension) — encode as the resolved positive index.
    let rank = graph.value(group.projections[0].output).shape().len();
    split_node
        .attributes
        .insert("axis".to_string(), Attribute::Int(rank as i64 - 1));
    graph.insert_node(split_node);

    // Remove the original projection nodes and clean up orphaned initializers.
    for proj in &group.projections {
        graph.remove_node(proj.node_id);
        remove_orphan_initializer(graph, proj.weight);
        if let Some(b) = proj.bias {
            remove_orphan_initializer(graph, b);
        }
    }
    true
}

fn rewrite_closed(
    g: &mut Graph,
    recognize: impl Fn(&Graph, NodeId) -> Option<(Vec<NodeId>, Node)>,
) -> OptimizerResult<()> {
    nxrt_optimizer::selection::rewrite_batch(g, nxrt_ir::RUNTIME_DOMAIN, 1, |g, batch| {
        for id in g.nodes().keys() {
            if let Some((mut ids, node)) = recognize(g, id) {
                ids.push(id);
                batch.offer(ids, node)?;
            }
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::checked_combined_initializer_len;
    use super::{MatMulNBitsBiasFusion, PACKED_DOMAIN};
    use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, static_shape};

    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};

    #[test]
    fn model_arithmetic_preference_is_format_scoped_on_cpu() {
        use nxrt_ir::packed_arithmetic::{ActivationArithmetic, ArithmeticPreference};
        use nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy;
        let policy = |value: &str| {
            let mut graph = Graph::new();
            ArithmeticPreference::parse(value)
                .unwrap()
                .stamp_model_metadata(&mut graph);
            PackedArithmeticPolicy::from_graph(
                &graph,
                crate::kernels::block_quantized_matmul::implements_packed_arithmetic,
            )
            .unwrap()
        };
        assert!(
            PackedArithmeticPolicy::from_graph(
                &Graph::new(),
                crate::kernels::block_quantized_matmul::implements_packed_arithmetic,
            )
            .unwrap()
            .is_none()
        );
        assert!(policy("float32").is_none());
        let q8_k = policy("q8_k").unwrap();
        for (format, implemented) in [
            ("gguf:q4_k", true),
            ("gguf:q5_k", true),
            ("gguf:q6_k", true),
            ("gguf:q4_0", false),
            ("gguf:q3_k", false),
        ] {
            assert_eq!(q8_k.select(format).is_some(), implemented, "{format}");
        }
        let composite = policy("q8_k,q8_0").unwrap();
        for (format, expected) in [
            ("gguf:q4_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q5_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q6_k", Some(ActivationArithmetic::Q8K)),
            ("gguf:q8_0", Some(ActivationArithmetic::Q8_0)),
            ("gguf:q4_0", Some(ActivationArithmetic::Q8_0)),
            ("gguf:q3_k", None),
        ] {
            assert_eq!(composite.select(format), expected, "{format}");
        }
        assert_eq!(
            policy("q8_0").unwrap().select("gguf:q4_k"),
            None,
            "q8_0 alone must not claim K-quant weights"
        );
    }
    #[test]
    fn fused_initializer_capacity_rejects_overflow_and_isize_excess() {
        assert_eq!(checked_combined_initializer_len(usize::MAX, 1), None);
        assert_eq!(
            checked_combined_initializer_len(isize::MAX as usize, 1),
            None
        );
        assert_eq!(
            checked_combined_initializer_len(0, isize::MAX as usize),
            Some(isize::MAX as usize)
        );
    }

    const K: usize = 32;
    const N: usize = 4;

    fn silu_decomposition_graph(opset: u64, extra_sigmoid_consumer: bool) -> (Graph, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let shape = static_shape([2]);
        let x = graph.create_named_value("x", DataType::Float32, shape.clone());
        let sigmoid_out = graph.create_named_value("sigmoid", DataType::Float32, shape.clone());
        let silu_out = graph.create_named_value("silu", DataType::Float32, shape.clone());
        graph.add_input(x);
        graph.add_output(silu_out);
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(x)],
            vec![sigmoid_out],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(sigmoid_out), Some(x)],
            vec![silu_out],
        ));
        if extra_sigmoid_consumer {
            let identity_out = graph.create_named_value("identity", DataType::Float32, shape);
            graph.add_output(identity_out);
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(sigmoid_out)],
                vec![identity_out],
            ));
        }
        (graph, x)
    }

    #[test]
    fn cpu_silu_fusion_prefers_standard_swish_when_opset_allows() {
        let (mut graph, x) = silu_decomposition_graph(29, false);

        nxrt_optimizer::standard_fusion::LocalSwish
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Swish");
        assert!(fused.domain().is_empty());
        assert_eq!(fused.version, None);
        assert_eq!(fused.inputs(), vec![Some(x)]);
        assert!(!graph.opset_imports().contains_key("com.microsoft"));
    }

    #[test]
    fn cpu_silu_fusion_records_swish_opset_without_raising_graph_import() {
        let (mut graph, x) = silu_decomposition_graph(21, false);

        nxrt_optimizer::standard_fusion::LocalSwish
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(graph.num_nodes(), 1);
        let fused = graph.nodes().values().next().unwrap();
        assert_eq!(fused.op_type, "Swish");
        assert!(fused.domain().is_empty());
        assert_eq!(fused.version, Some(24));
        assert_eq!(fused.inputs(), vec![Some(x)]);
        assert_eq!(graph.opset_imports()[""], 21);
    }

    #[test]
    fn cpu_silu_rule_rejects_near_miss_identity_domain_and_output_slots() {
        for case in 0..3 {
            let (mut graph, _) = silu_decomposition_graph(24, false);
            let (sigmoid_id, mut sigmoid) = graph
                .nodes()
                .iter()
                .find(|(_, node)| node.op_type == "Sigmoid")
                .map(|(id, node)| (id, node.clone()))
                .unwrap();
            match case {
                0 => {
                    let other =
                        graph.create_named_value("other", DataType::Float32, static_shape([2]));
                    graph.add_input(other);
                    sigmoid.set_input(0, Some(other));
                }
                1 => {
                    sigmoid.set_domain("custom");
                    graph.set_opset_import("custom", 1);
                }
                _ => {
                    let second = graph.create_value(DataType::Float32, static_shape([2]));
                    sigmoid.push_output(Some(second));
                }
            }
            graph.replace_node(sigmoid_id, sigmoid);
            nxrt_optimizer::standard_fusion::LocalSwish
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(count(&graph, "Sigmoid"), 1, "case {case}");
            assert_eq!(count(&graph, "Mul"), 1, "case {case}");
        }
    }

    #[test]
    fn local_swish_preserves_narrow_rounding_and_malformed_alpha() {
        let (mut graph, _) = silu_decomposition_graph(24, false);
        let ids: Vec<_> = graph.values().keys().collect();
        for v in ids {
            graph.value_mut(v).set_dtype(DataType::Float16);
        }
        nxrt_optimizer::standard_fusion::LocalSwish
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(count(&graph, "Sigmoid"), 1);
        let (mut graph, _) = silu_decomposition_graph(24, false);
        nxrt_optimizer::standard_fusion::LocalSwish
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let mut node = graph.nodes().values().next().unwrap().clone();
        assert_eq!(nxrt_optimizer::expression::swish_alpha(&node), Some(1.));
        node.attributes.insert("alpha".into(), Attribute::Int(1));
        assert!(nxrt_optimizer::expression::swish_alpha(&node).is_none());
    }

    #[test]
    fn cpu_silu_fusion_requires_private_sigmoid_output() {
        let (mut graph, _) = silu_decomposition_graph(24, true);

        nxrt_optimizer::standard_fusion::LocalSwish
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Sigmoid")
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Mul")
                .count(),
            1
        );
    }

    /// Builds `add = Add(MatMulNBits(a, w, s), bias)` and returns the graph plus
    /// the MatMulNBits node id and the bias value id. `bias_shape` lets tests
    /// exercise the row-vector requirement; `swap_add_inputs` puts the bias on
    /// the first Add operand to check operand-order independence.
    fn matmul_bias_graph(bias_shape: &[Dim], swap_add_inputs: bool) -> (Graph, NodeId, ValueId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        graph.set_opset_import(PACKED_DOMAIN, 1);

        let a = graph.create_named_value("a", DataType::Float32, static_shape([1, K]));
        let weight = graph.create_named_value("w", DataType::Uint8, static_shape([N, 1, K / 2]));
        let scales = graph.create_named_value("s", DataType::Float32, static_shape([N, 1]));
        let bias = graph.create_named_value("bias", DataType::Float32, bias_shape.to_vec());
        for value in [a, weight, scales, bias] {
            graph.add_input(value);
        }

        let mm_out = graph.create_named_value("mm", DataType::Float32, static_shape([1, N]));
        let mut mm = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(a), Some(weight), Some(scales)],
            vec![mm_out],
        );
        mm.set_domain(PACKED_DOMAIN);
        mm.attributes.insert("K".into(), Attribute::Int(K as i64));
        mm.attributes.insert("N".into(), Attribute::Int(N as i64));
        mm.attributes.insert("bits".into(), Attribute::Int(4));
        mm.attributes
            .insert("block_size".into(), Attribute::Int(K as i64));
        let mm_id = graph.insert_node(mm);

        let add_out = graph.create_named_value("y", DataType::Float32, static_shape([1, N]));
        let add_inputs = if swap_add_inputs {
            vec![Some(bias), Some(mm_out)]
        } else {
            vec![Some(mm_out), Some(bias)]
        };
        let add = Node::new(NodeId(0), "Add", add_inputs, vec![add_out]);
        graph.insert_node(add);
        graph.add_output(add_out);

        (graph, mm_id, bias)
    }

    fn count(graph: &Graph, op_type: &str) -> usize {
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == op_type)
            .count()
    }

    fn run_pass(graph: &mut Graph) {
        MatMulNBitsBiasFusion::new()
            .run(graph, &PassContext::new())
            .expect("bias fusion pass");
    }

    #[test]
    fn folds_bias_add_into_matmul_nbits() {
        let (mut graph, mm_id, bias) = matmul_bias_graph(&static_shape([N]), false);
        let result = graph.outputs()[0];
        let original = graph.node(mm_id).outputs()[0].unwrap();
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 0, "standalone Add should be folded");
        assert_eq!(count(&graph, super::POST_BIAS), 1);
        let mm = graph.node(mm_id);
        assert_eq!(mm.inputs().len(), 6, "bias occupies contrib input slot 5");
        assert_eq!(mm.inputs()[3], None);
        assert_eq!(mm.inputs()[4], None);
        assert_eq!(mm.inputs()[5], Some(bias));
        // The fused MatMulNBits output now feeds the graph output directly.
        assert_eq!(
            graph.outputs(),
            vec![mm.outputs()[0].expect("MatMul output must be present")]
        );
        assert_eq!(graph.outputs(), [result]);
        assert!(graph.try_value(original).is_none());
        let wire = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        drop(graph);
        let graph = nxrt_loader::load_model_ir_bytes(&wire, &Default::default()).unwrap();
        let result = graph.outputs()[0];
        assert_eq!(graph.value(result).name.as_deref(), Some("y"));
        let n = graph.node(graph.value(result).producer().unwrap());
        assert_eq!(n.domain(), super::CPU_DOMAIN);
        assert_eq!(n.op_type, super::POST_BIAS);
        assert_eq!(graph.effective_opset(n), Some(1));
        use nxrt_ep_api::ExecutionProvider;
        let cpu = crate::CpuExecutionProvider::new().unwrap();
        cpu.get_kernel(
            n,
            &[
                vec![1, K],
                vec![N, 1, K / 2],
                vec![N, 1],
                vec![],
                vec![],
                vec![N],
            ],
            1,
        )
        .unwrap();
        assert_eq!(n.inputs()[3..5], [None, None]);
        assert!(graph.validate().is_ok());
    }

    #[cfg(feature = "fusion-ablation")]
    #[test]
    fn cpu_post_bias_respects_ablation_and_existing_domains() {
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_optimizer::ablation::Ablation;
        let rule = crate::fusion::Rules::CpuMatMulNBitsBiasFusion;
        for (enabled, revision) in [(true, 1), (true, 2), (false, 1)] {
            let (mut graph, _, _) = matmul_bias_graph(&static_shape([N]), false);
            graph.set_opset_import(super::CPU_DOMAIN, revision);
            let result = graph.outputs()[0];
            let mut policy = Ablation::default().observed();
            if !enabled {
                policy = policy.without_exact([rule.clone()]);
            }
            let provider = crate::CpuExecutionProvider::new()
                .unwrap()
                .with_ablation(policy.clone());
            for pass in provider
                .custom_passes()
                .into_iter()
                .filter(|p| p.name() == "CpuMatMulNBitsBiasFusion")
            {
                pass.run(&mut graph, &PassContext::new()).unwrap();
            }
            let counts = &policy.snapshot()[&rule];
            let fused = enabled && revision == 1;
            assert_eq!(
                (counts.changed, counts.skipped),
                (usize::from(fused), usize::from(!enabled))
            );
            assert_eq!(count(&graph, super::POST_BIAS), usize::from(fused));
            assert_eq!(graph.outputs(), [result]);
            assert_eq!(graph.opset_import(super::CPU_DOMAIN), Some(revision));
        }
    }

    #[test]
    fn folds_bias_add_regardless_of_operand_order() {
        let (mut graph, mm_id, bias) = matmul_bias_graph(&static_shape([N]), true);
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 0);
        assert_eq!(graph.node(mm_id).inputs()[5], Some(bias));
    }

    #[test]
    fn keeps_add_when_matmul_nbits_already_has_bias() {
        let (mut graph, mm_id, add_bias) = matmul_bias_graph(&static_shape([N]), false);
        let existing_bias =
            graph.create_named_value("existing_bias", DataType::Float32, static_shape([N]));
        graph.add_input(existing_bias);
        graph.resize_inputs(mm_id, 6);
        graph.replace_input(mm_id, 5, Some(existing_bias));

        run_pass(&mut graph);

        assert_eq!(
            count(&graph, "Add"),
            1,
            "already-biased MatMulNBits must not fold"
        );
        assert_eq!(graph.node(mm_id).inputs()[5], Some(existing_bias));
        assert_ne!(graph.node(mm_id).inputs()[5], Some(add_bias));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn keeps_add_when_bias_is_not_a_row_vector() {
        // A rank-2 [1, N] bias is not the `[N]` shape the kernel accepts.
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([1, N]), false);
        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1, "non-row bias must not be folded");
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    #[test]
    fn keeps_add_when_matmul_output_has_another_consumer() {
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([N]), false);
        // Add a second consumer of the MatMulNBits output so it is no longer
        // private to the Add and cannot be dropped.
        let mm_out = graph.node(mm_id).outputs()[0].expect("MatMul output must be present");
        let other = graph.create_named_value("other", DataType::Float32, static_shape([1, N]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(mm_out)],
            vec![other],
        ));
        graph.add_output(other);

        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1, "shared output blocks the fold");
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    #[test]
    fn keeps_add_when_matmul_output_is_a_graph_output() {
        let (mut graph, mm_id, _) = matmul_bias_graph(&static_shape([N]), false);
        // Expose the intermediate MatMulNBits result as a graph output; folding
        // would remove an observable value.
        let mm_out = graph.node(mm_id).outputs()[0].expect("MatMul output must be present");
        let mut outputs = graph.outputs().to_vec();
        outputs.push(mm_out);
        graph.set_outputs(outputs);

        run_pass(&mut graph);

        assert_eq!(count(&graph, "Add"), 1);
        assert_eq!(graph.node(mm_id).inputs().len(), 3);
    }

    use super::{ConvBatchNormActivationFusion, f32_to_bytes};
    use nxrt_ir::{TensorData, WeightRef};

    fn set_f32_initializer(graph: &mut Graph, name: &str, dims: &[usize], data: &[f32]) -> ValueId {
        let value = graph.create_named_value(name, DataType::Float32, static_shape(dims.to_vec()));
        graph.set_initializer(
            value,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, dims.to_vec(), f32_to_bytes(data)).into(),
            ),
        );
        value
    }

    fn read_f32_initializer(graph: &Graph, value: ValueId) -> Vec<f32> {
        let weight = graph
            .initializers()
            .get(&value)
            .expect("initializer present");
        let WeightRef::Inline(tensor) = weight else {
            panic!("expected inline initializer");
        };
        tensor
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Builds `Conv(x, w[, b]) -> BatchNormalization -> [Relu]` with constant BN
    /// parameters and returns the graph plus the Conv node id.
    #[allow(clippy::too_many_arguments)]
    fn conv_bn_graph(
        weight: &[f32],
        weight_dims: &[usize],
        bias: Option<&[f32]>,
        scale: &[f32],
        beta: &[f32],
        mean: &[f32],
        var: &[f32],
        epsilon: f32,
        with_relu: bool,
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let out_ch = weight_dims[0];

        let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 3, 8, 8]));
        graph.add_input(x);
        let w = set_f32_initializer(&mut graph, "w", weight_dims, weight);
        let mut conv_inputs = vec![Some(x), Some(w)];
        if let Some(bias) = bias {
            conv_inputs.push(Some(set_f32_initializer(&mut graph, "b", &[out_ch], bias)));
        }

        let conv_out = graph.create_named_value(
            "conv_out",
            DataType::Float32,
            static_shape([1, out_ch, 6, 6]),
        );
        let conv = Node::new(NodeId(0), "Conv", conv_inputs, vec![conv_out]);
        let conv_id = graph.insert_node(conv);

        let scale_v = set_f32_initializer(&mut graph, "scale", &[out_ch], scale);
        let beta_v = set_f32_initializer(&mut graph, "beta", &[out_ch], beta);
        let mean_v = set_f32_initializer(&mut graph, "mean", &[out_ch], mean);
        let var_v = set_f32_initializer(&mut graph, "var", &[out_ch], var);
        let bn_out =
            graph.create_named_value("bn_out", DataType::Float32, static_shape([1, out_ch, 6, 6]));
        let mut bn = Node::new(
            NodeId(0),
            "BatchNormalization",
            vec![
                Some(conv_out),
                Some(scale_v),
                Some(beta_v),
                Some(mean_v),
                Some(var_v),
            ],
            vec![bn_out],
        );
        bn.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
        graph.insert_node(bn);

        let final_out = if with_relu {
            let relu_out = graph.create_named_value(
                "relu_out",
                DataType::Float32,
                static_shape([1, out_ch, 6, 6]),
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(bn_out)],
                vec![relu_out],
            ));
            relu_out
        } else {
            bn_out
        };
        graph.add_output(final_out);
        (graph, conv_id)
    }

    fn run_conv_bn_pass(graph: &mut Graph) {
        ConvBatchNormActivationFusion::new()
            .run(graph, &PassContext::new())
            .expect("conv-bn fusion pass");
    }

    #[test]
    fn conv_bn_declines_training_or_incomplete_literals_before_editing() {
        let (source, conv) = conv_bn_graph(
            &[1.; 27],
            &[1, 3, 3, 3],
            None,
            &[1.],
            &[0.],
            &[0.],
            &[1.],
            1e-5,
            true,
        );
        let bn = source.consumers(source.node(conv).outputs()[0].unwrap())[0];
        for (name, attr) in [
            ("training_mode", Attribute::Int(1)),
            ("epsilon", Attribute::Int(0)),
            ("spatial", Attribute::Int(0)),
        ] {
            let mut graph = source.clone();
            graph
                .node_mut(bn)
                .attributes_mut()
                .insert(name.into(), attr);
            run_conv_bn_pass(&mut graph);
            assert_eq!(graph.num_nodes(), 3);
        }
        for id in [
            source.node(conv).inputs()[1].unwrap(),
            source.node(bn).inputs()[4].unwrap(),
        ] {
            let mut graph = source.clone();
            let dims = graph.initializers()[&id].dims().to_vec();
            graph.set_initializer(
                id,
                WeightRef::Inline(TensorData::from_raw(DataType::Float32, dims, vec![]).into()),
            );
            run_conv_bn_pass(&mut graph);
            assert_eq!(graph.num_nodes(), 3);
        }
    }

    #[test]
    fn unavailable_sibling_weight_does_not_block_an_independent_group() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        for i in 0..2 {
            let x =
                graph.create_named_value(format!("x{i}"), DataType::Float32, static_shape([1, 2]));
            graph.add_input(x);
            for j in 0..2 {
                let bytes: &[f32] = if i == 0 && j == 1 { &[1.] } else { &[1., 2.] };
                let w = set_f32_initializer(&mut graph, &format!("w{i}{j}"), &[2, 1], bytes);
                let mm = graph.create_value(DataType::Float32, static_shape([1, 1]));
                let y = graph.create_value(DataType::Float32, static_shape([1, 1]));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "MatMul",
                    vec![Some(x), Some(w)],
                    vec![mm],
                ));
                graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(mm)], vec![y]));
                graph.add_output(y);
            }
        }
        let outputs = graph.outputs().to_vec();
        super::SiblingProjectionMerge::new()
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.outputs(), outputs);
        assert_eq!(count(&graph, "MatMul"), 3);
        assert_eq!(count(&graph, "Split"), 1);
        assert_eq!(graph.initializers().len(), 4);
    }

    #[test]
    fn conv_bn_fusion_preserves_lexical_observers_and_captured_weights() {
        for target in ["conv_out", "bn_out", "w"] {
            let (mut graph, _) = conv_bn_graph(
                &[1.; 27],
                &[1, 3, 3, 3],
                None,
                &[2.],
                &[1.],
                &[0.],
                &[1.],
                0.,
                true,
            );
            let value = graph
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some(target))
                .unwrap()
                .0;
            let shape = graph.value(value).shape().to_vec();
            let condition = graph.create_value(DataType::Bool, static_shape([]));
            graph.add_input(condition);
            let observed = graph.create_value(DataType::Float32, shape.clone());
            let owner = graph.insert_node(Node::new(
                NodeId(0),
                "If",
                vec![Some(condition)],
                vec![observed],
            ));
            graph.add_output(observed);
            let mut body = Graph::new();
            body.set_opset_import(String::new(), 17);
            let capture = body.create_named_value(target, DataType::Float32, shape.clone());
            let output = body.create_value(DataType::Float32, shape);
            body.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(capture)],
                vec![output],
            ));
            body.add_output(output);
            graph.set_subgraph(owner, "then_branch", body.clone());
            graph.set_subgraph(owner, "else_branch", body);
            let boundary = graph.outputs().to_vec();
            run_conv_bn_pass(&mut graph);
            assert_eq!(graph.outputs(), boundary);
            assert!(
                graph.captured_inputs_by_node()[&owner].contains(&value),
                "{target}: lexical dependency disappeared"
            );
            if target == "conv_out" {
                assert_eq!(count(&graph, "BatchNormalization"), 1);
            } else if target == "bn_out" {
                assert_eq!(
                    count(&graph, "Relu"),
                    1,
                    "captured BN output must precede Relu"
                );
                assert!(graph.value(value).producer().is_some());
            } else {
                assert_eq!(count(&graph, "BatchNormalization"), 0);
                assert!(
                    graph.initializers().contains_key(&value),
                    "captured original weights must remain bound"
                );
            }
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn portable_or_incompatible_conv_keeps_standard_activation() {
        for portable in [false, true] {
            let (mut g, id) = conv_bn_graph(
                &[1.; 27],
                &[1, 3, 3, 3],
                None,
                &[1.],
                &[0.],
                &[0.],
                &[1.],
                1e-5,
                true,
            );
            let mut ctx = PassContext::new();
            if portable {
                ctx = ctx.with_serializable_graph();
            } else {
                g.set_opset_import(super::CPU_DOMAIN, 2);
            }
            ConvBatchNormActivationFusion::new()
                .run(&mut g, &ctx)
                .unwrap();
            assert_eq!(count(&g, "Conv"), 1);
            assert_eq!(count(&g, "Relu"), 1);
            assert_eq!(count(&g, "BatchNormalization"), 0);
            assert!(g.node(id).attr("activation").is_none());
            assert_eq!(g.opset_import(super::CPU_DOMAIN), (!portable).then_some(2));
        }
    }

    #[cfg(feature = "ops-cnn")]
    #[test]
    fn conv_relu_requires_bound_output_extents() {
        for bound in [true, false] {
            let (mut g, _) = conv_bn_graph(
                &[1.; 27],
                &[1, 3, 3, 3],
                None,
                &[1.],
                &[0.],
                &[0.],
                &[1.],
                1e-5,
                true,
            );
            let input = g.inputs()[0];
            let output = g.outputs()[0];
            let batch = nxrt_ir::Dim::Symbolic(g.intern_symbol("batch"));
            g.value_mut(input).set_dim(0, batch);
            g.value_mut(output).set_dim(0, batch);
            if !bound {
                let spatial = nxrt_ir::Dim::Symbolic(g.intern_symbol("derived"));
                g.value_mut(output).set_dim(2, spatial);
            }
            run_conv_bn_pass(&mut g);
            assert_eq!(count(&g, "BatchNormalization"), 0);
            assert_eq!(count(&g, super::CONV_RELU), usize::from(bound));
            assert_eq!(count(&g, "Relu"), usize::from(!bound));
        }
    }

    #[cfg(feature = "ops-cnn")]
    #[test]
    fn folds_conv_bn_relu_into_conv() {
        // Two output channels, 3 input channels, 3x3 kernel.
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight: Vec<f32> = (0..out_ch * per_filter)
            .map(|i| (i as f32) * 0.01)
            .collect();
        let bias = [0.5f32, -0.25];
        let scale = [1.5f32, 0.75];
        let beta = [0.1f32, -0.2];
        let mean = [0.3f32, 0.6];
        let var = [4.0f32, 9.0];
        let epsilon = 1e-5f32;

        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            Some(&bias),
            &scale,
            &beta,
            &mean,
            &var,
            epsilon,
            true,
        );
        let boundary = graph.outputs().to_vec();
        let output_name = graph.value(boundary[0]).name.clone();
        run_conv_bn_pass(&mut graph);
        assert_eq!(
            graph.outputs(),
            boundary,
            "fusion must preserve boundary value IDs"
        );
        assert_eq!(graph.value(boundary[0]).name, output_name);

        assert_eq!(count(&graph, "BatchNormalization"), 0, "BN folded away");
        assert_eq!(count(&graph, "Relu"), 0, "Relu folded into activation");
        let conv = graph.node(conv_id);
        assert_eq!(conv.domain(), super::CPU_DOMAIN);
        assert_eq!(conv.op_type, super::CONV_RELU);
        assert_eq!(graph.effective_opset(conv), Some(1));
        assert!(conv.attr("activation").is_none());
        let folded_w = read_f32_initializer(&graph, conv.inputs()[1].unwrap());
        let folded_b = read_f32_initializer(&graph, conv.inputs()[2].unwrap());

        for c in 0..out_ch {
            let a = scale[c] / (var[c] + epsilon).sqrt();
            for j in 0..per_filter {
                let expected = weight[c * per_filter + j] * a;
                assert!((folded_w[c * per_filter + j] - expected).abs() < 1e-6);
            }
            let expected_b = (bias[c] - mean[c]) * a + beta[c];
            assert!((folded_b[c] - expected_b).abs() < 1e-6);
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_conv_bn_without_bias_or_relu() {
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight: Vec<f32> = (0..out_ch * per_filter)
            .map(|i| (i as f32) * 0.02)
            .collect();
        let scale = [2.0f32, 0.5];
        let beta = [0.0f32, 1.0];
        let mean = [1.0f32, -1.0];
        let var = [1.0f32, 4.0];
        let epsilon = 1e-5f32;

        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            None,
            &scale,
            &beta,
            &mean,
            &var,
            epsilon,
            false,
        );
        run_conv_bn_pass(&mut graph);

        assert_eq!(count(&graph, "BatchNormalization"), 0);
        let conv = graph.node(conv_id);
        assert!(conv.attr("activation").is_none(), "no Relu to fold");
        let folded_b = read_f32_initializer(&graph, conv.inputs()[2].unwrap());
        for c in 0..out_ch {
            let a = scale[c] / (var[c] + epsilon).sqrt();
            let expected_b = (0.0 - mean[c]) * a + beta[c];
            assert!((folded_b[c] - expected_b).abs() < 1e-6);
        }
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn skips_fusion_when_conv_output_is_shared() {
        let out_ch = 2usize;
        let per_filter = 3 * 3 * 3;
        let weight = vec![0.01f32; out_ch * per_filter];
        let (mut graph, conv_id) = conv_bn_graph(
            &weight,
            &[out_ch, 3, 3, 3],
            None,
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            1e-5,
            false,
        );
        // Expose the Conv output as a graph output so folding would drop an
        // observable value.
        let conv_out = graph.node(conv_id).outputs()[0].expect("Conv output must be present");
        let mut outputs = graph.outputs().to_vec();
        outputs.push(conv_out);
        graph.set_outputs(outputs);

        run_conv_bn_pass(&mut graph);
        assert_eq!(
            count(&graph, "BatchNormalization"),
            1,
            "shared Conv output blocks the fold"
        );
    }
}
