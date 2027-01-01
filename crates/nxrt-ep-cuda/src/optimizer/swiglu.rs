use super::*;

impl CudaSwiGluFusion {
    /// Contrib SiLU and alpha=1 Swish have single-op rounding, unlike the
    /// CUDA-private activation recovered from a narrow Sigmoid/Mul pair.
    ///
    /// `com.microsoft.Silu` is the contrib spelling. Standard-domain `Swish` is
    /// the same function whenever its `alpha` is 1 (`Swish(x) = x *
    /// sigmoid(alpha * x)`, and `alpha` defaults to 1), which is how current
    /// exporters emit SwiGLU — Muse-Glimmer's decoder carries 52 of them, one
    /// per layer. Matching only the contrib spelling is what left those models
    /// on the unfused `swish` + `mul` path and, transitively, blocked
    /// `CudaGateUpSwiGluFusion` too, since that pass keys off the call this
    /// one writes (#1528).
    pub(super) fn is_silu(node: &Node) -> bool {
        if node.inputs().len() != 1 || node.outputs().len() != 1 {
            return false;
        }
        match node.op_type.as_str() {
            DECOMPOSED_SILU_OP => StandaloneCudaRewrite::matches(node),
            "Silu" => node.domain() == MICROSOFT_DOMAIN,
            "Swish" => nxrt_optimizer::expression::swish_alpha(node) == Some(1.0),
            _ => false,
        }
    }
}

impl OptimizationPass for CudaSwiGluFusion {
    fn name(&self) -> &str {
        "CudaSwiGluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_closed_stage(
            graph,
            &SWIGLU,
            matches!(self.0, CudaRewriteTarget::Standalone).then_some(CUDA_DOMAIN),
            |graph, matched, mul_id| {
                let silu_id = capture_node(matched, "silu")?;
                let silu_output = capture_value(matched, "silu")?;
                let gate = capture_value(matched, "gate")?;
                let up = capture_value(matched, "up")?;
                let silu = graph.node(silu_id);
                let mul = graph.node(mul_id);
                if !Self::is_silu(silu)
                    || (silu.domain() == CUDA_DOMAIN
                        && !StandaloneCudaRewrite::selected(graph, silu))
                    || (silu.has_runtime_artifact()
                        && silu.runtime_artifact::<OrtDecomposedSilu>().is_none())
                    || mul.has_runtime_artifact()
                    || !mul.overload.is_empty()
                    || nxrt_optimizer::selection::private_reader(graph, silu_output) != Some(mul_id)
                    || !mul.attributes.is_empty()
                {
                    return Ok(None);
                }

                let gate_value = graph.value(gate);
                let up_value = graph.value(up);
                let result = graph.value(capture_value(matched, "out")?);
                if [up_value, graph.value(silu_output), result]
                    .iter()
                    .any(|v| {
                        v.tensor_dtype() != gate_value.tensor_dtype()
                            || v.tensor_shape() != gate_value.tensor_shape()
                    })
                    || gate_value.tensor_shape().is_none()
                    || !matches!(
                        gate_value.dtype(),
                        DataType::Float16 | DataType::Float32 | DataType::BFloat16
                    )
                {
                    return Ok(None);
                }
                let decomposed = silu.domain() == CUDA_DOMAIN
                    || silu.runtime_artifact::<OrtDecomposedSilu>().is_some();
                if decomposed && !DECOMPOSED_SILU_DTYPES.contains(&gate_value.dtype()) {
                    return Ok(None);
                }
                let mut fused = mul.clone();
                fused.set_inputs(vec![Some(gate), Some(up)]);
                if matches!(self.0, CudaRewriteTarget::Standalone) {
                    StandaloneCudaRewrite::stamp(&mut fused, SILU_MUL_OP);
                    fused
                        .attributes
                        .insert(ROUND_SIGMOID.into(), Attribute::Int(decomposed.into()));
                } else {
                    fused.set_runtime_artifact(Arc::new(OrtSiluMul {
                        round_sigmoid: decomposed,
                    }));
                }
                Ok(Some(fused))
            },
        )
    }
}

/// Fuse compatible block-32 int4 projections and their SwiGLU. Native
/// GateUpQ4 has ordered activation, gate weight/scale, up weight/scale,
/// optional RMS gamma and a pair of optional packed zero points. The
/// ORT checkpoint retains the MatMulNBits shape rule.
#[derive(Clone, Copy, Debug)]
pub(super) struct CudaGateUpSwiGluFusion(pub(super) CudaRewriteTarget);

pub(super) struct GateUpSwiGluPlan {
    pub(super) activation: ValueId,
    pub(super) gate_weight: ValueId,
    pub(super) gate_scales: ValueId,
    pub(super) gate_zero_points: Option<ValueId>,
    pub(super) up_weight: ValueId,
    pub(super) up_scales: ValueId,
    pub(super) up_zero_points: Option<ValueId>,
    pub(super) decomposed_silu: bool,
}

impl OptimizationPass for CudaGateUpSwiGluFusion {
    fn name(&self) -> &str {
        "CudaGateUpSwiGluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_closed_stage(
            graph,
            &GATE_UP_SWIGLU,
            Some(self.0.domain()),
            |graph, matched, mul_id| {
                let product = graph.node(mul_id);
                let fused_mul = matches!(self.0, CudaRewriteTarget::OrtPlugin)
                    && product.is_default_domain()
                    && silu_mul(product).is_some();
                let native = matches!(self.0, CudaRewriteTarget::Standalone)
                    && product.op_type == SILU_MUL_OP
                    && StandaloneCudaRewrite::selected(graph, product);
                if !fused_mul && !native && !nxrt_ir::standard_math::is_unit_swiglu(graph, product)
                {
                    return Ok(None);
                }
                let gate = capture_node(matched, "gate")?;
                let up = capture_node(matched, "up")?;
                if graph.node(gate).domain() != graph.node(up).domain()
                    || !supported_projection_revision(graph, gate)
                    || !supported_projection_revision(graph, up)
                    || (matches!(self.0, CudaRewriteTarget::OrtPlugin)
                        && graph.node(gate).domain() != MICROSOFT_DOMAIN)
                {
                    return Ok(None);
                }
                let Some(plan) = self.plan_fuse(graph, mul_id, gate, up) else {
                    return Ok(None);
                };
                let mut fused = graph.node(gate).clone();
                fused.set_id(mul_id);
                fused.set_inputs(vec![
                    Some(plan.activation),
                    Some(plan.gate_weight),
                    Some(plan.gate_scales),
                    Some(plan.up_weight),
                    Some(plan.up_scales),
                ]);
                // Asymmetric weights carry per-projection zero points at slots 6/7.
                // Slot 5 is reserved for the RMS-norm gamma that
                // `CudaSkipRmsNormMatMulFusion` folds in later, so leave it empty
                // (None) here; symmetric weights add no trailing slots at all and
                // stay byte-identical to the pre-zero-point contract.
                if let (Some(gate_zp), Some(up_zp)) = (plan.gate_zero_points, plan.up_zero_points) {
                    fused.push_input(None);
                    fused.push_input(Some(gate_zp));
                    fused.push_input(Some(up_zp));
                }
                fused.set_outputs(graph.node(mul_id).outputs().to_vec());
                if matches!(self.0, CudaRewriteTarget::Standalone) {
                    StandaloneCudaRewrite::stamp(&mut fused, GATE_UP_OP);
                    fused
                        .attributes
                        .retain(|key, _| matches!(key.as_str(), "K" | "N" | "block_size"));
                    fused.attributes.insert("bits".into(), Attribute::Int(4));
                    fused.attributes.insert(
                        ROUND_SIGMOID.into(),
                        Attribute::Int(plan.decomposed_silu.into()),
                    );
                } else {
                    ProjectionArithmetic {
                        pair: true,
                        round_sigmoid: plan.decomposed_silu,
                        ..Default::default()
                    }
                    .attach(&mut fused);
                }
                Ok(Some(fused))
            },
        )
    }
}

impl CudaGateUpSwiGluFusion {
    pub(super) fn plan_fuse(
        &self,
        graph: &Graph,
        mul_id: NodeId,
        gate_matmul_id: NodeId,
        up_matmul_id: NodeId,
    ) -> Option<GateUpSwiGluPlan> {
        let mul = graph.try_node(mul_id)?;
        // `CudaSwiGluFusion` always emits `[gate, up]` in this order.
        let gate_out = mul.inputs()[0]?;
        let up_out = mul.inputs()[1]?;
        if gate_out == up_out {
            return None;
        }

        // Each projection output must feed only this multiply and must not
        // escape as a graph output.
        for out in [gate_out, up_out] {
            if nxrt_optimizer::selection::private_reader(graph, out) != Some(mul_id) {
                return None;
            }
        }

        let gate = self.eligible_projection(graph, gate_matmul_id)?;
        let up = self.eligible_projection(graph, up_matmul_id)?;

        // Structural pairing: both projections must consume the *same*
        // activation and share output width (`N`) and contraction depth (`K`).
        // Paired gate/up projections are structurally required to have equal
        // `N` (they feed the same elementwise `Mul`) and equal `K` (same
        // activation), independent of any specific model's dimensions.
        if gate.activation != up.activation || gate.n != up.n || gate.k != up.k {
            return None;
        }
        // Either both projections carry an asymmetric zero point or neither
        // does: the fused kernel takes both zero-point tensors together.
        if gate.zero_points.is_some() != up.zero_points.is_some() {
            return None;
        }

        Some(GateUpSwiGluPlan {
            activation: gate.activation,
            gate_weight: gate.weight,
            gate_scales: gate.scales,
            gate_zero_points: gate.zero_points,
            up_weight: up.weight,
            up_scales: up.scales,
            up_zero_points: up.zero_points,
            decomposed_silu: round_sigmoid(mul),
        })
    }

    /// Validate one projection `MatMulNBits` against the paired kernel's
    /// **capability** contract (not any model's dimensions) and return its
    /// `[x, W, scales, (zero_points?)]` value ids plus its `N`/`K` for
    /// structural pairing.
    pub(super) fn eligible_projection(
        &self,
        graph: &Graph,
        matmul_id: NodeId,
    ) -> Option<Projection> {
        let matmul = graph.try_node(matmul_id)?;
        if matmul.outputs().len() != 1
            || matmul.has_runtime_artifact()
            || !matmul.overload.is_empty()
            || matmul
                .attr("weight_prepacked")
                .is_some_and(|a| a.as_int() != Some(0))
            || matmul
                .attr(nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS)
                .is_some_and(|a| a.as_int() != Some(0))
            || matmul
                .attr("accuracy_level")
                .is_some_and(|a| !matches!(a.as_int(), Some(0..=4)))
        {
            return None;
        }

        // A/B/scales with an optional asymmetric zero-point (slot 3). The paired
        // kernel dequantizes `(code - zp) * scale` per block, so a 4-input
        // MatMulNBits (Phi-4-mini) fuses just like the 3-input symmetric form
        // (Qwen); a symmetric weight simply omits the zero point. Reject group
        // index (slot 4) and bias (slot 5), which the kernel does not model.
        let present: Vec<ValueId> = matmul.input_values().collect();
        if !(present.len() == 3 || present.len() == 4)
            || matmul.inputs().iter().skip(4).any(Option::is_some)
        {
            return None;
        }
        let zero_points = matmul.inputs().get(3).copied().flatten();

        let n = matmul.attr("N").and_then(Attribute::as_int)? as usize;
        let k = matmul.attr("K").and_then(Attribute::as_int)? as usize;
        let block_size = matmul.attr("block_size").and_then(Attribute::as_int)? as usize;
        let bits = matmul.attr("bits").and_then(Attribute::as_int).unwrap_or(4);
        // Capability compatibility, derived from the paired kernel: block-32
        // scale indexing and 4-bit weight unpacking. `K`/`N` are intentionally
        // unconstrained (the kernel handles any block-aligned `K` via its tail
        // and any `N` via a `column < n` guard), so the fusion generalizes
        // across every model exhibiting the pattern.
        if block_size != GATE_UP_SWIGLU_SUPPORTED_BLOCK_SIZE
            || bits != GATE_UP_SWIGLU_SUPPORTED_BITS
        {
            return None;
        }

        let activation = matmul.inputs()[0]?;
        let weight = matmul.inputs()[1]?;
        let scales = matmul.inputs()[2]?;

        // A single half-precision dtype shared by activation, output and scales,
        // plus persistent (initializer) weights/scales: the exact form the paired
        // kernel reproduces bit-for-bit and the only form that is capture-safe
        // with a fixed device signature.
        //
        // BFloat16 qualifies because `MatMulNBits::run_bf16` stages every dynamic
        // BFloat16 operand into an fp16 arena and caches the two constant scale
        // slots (2 and 4 — the gate/up pair's slots, reserved for exactly this
        // fusion) before dispatching the same fp16 paired kernel. Restricting the
        // gate to Float16 was what kept every BFloat16 decode model on the
        // unfused two-GEMV + `swish` + `mul` path (#1528).
        let activation_dtype = graph.value(activation).dtype();
        if !matches!(activation_dtype, DataType::Float16 | DataType::BFloat16)
            || graph.value(matmul.outputs()[0]?).dtype() != activation_dtype
            || graph.value(scales).dtype() != activation_dtype
        {
            return None;
        }
        if !private::packed_owner(graph, weight) || !private::packed_owner(graph, scales) {
            return None;
        }
        // A persistent zero point (uint8 initializer) is required when present so
        // the fused kernel's fixed device signature stays capture-safe.
        if let Some(zero_points) = zero_points
            && (graph.value(zero_points).dtype() != DataType::Uint8
                || !private::packed_owner(graph, zero_points))
        {
            return None;
        }

        if matches!(self.0, CudaRewriteTarget::Standalone)
            && (graph.value(weight).tensor_dtype() != Some(DataType::Uint8)
                || graph.value(activation).shape().last() != Some(&Dim::Static(k))
                || !private::projection_shape(
                    k,
                    n,
                    graph.value(weight).shape(),
                    graph.value(scales).shape(),
                    zero_points.map(|id| graph.value(id).shape()),
                ))
        {
            return None;
        }
        Some(Projection {
            activation,
            weight,
            scales,
            zero_points,
            n,
            k,
        })
    }
}
