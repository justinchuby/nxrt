use super::*;

pub(super) fn fused_gemm_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(FUSED_GEMM_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Opt-in recovery of CUDA cuBLASLt FP32 `FusedGemm` (`MatMul + Add + Relu`)
/// and `FusedMatMulBias` (`MatMul + Add`) from standard ONNX subgraphs.
///
/// Off by default (`NXRT_CUDA_ENABLE_FUSED_GEMM_FUSION=1` to enable) so
/// capturable dense 2-D `MatMul` chains retain CUDA graph capture (cuBLASLt
/// `FusedMatMulBias`/`FusedGemm` decline capture). Restricted strictly to
/// `Float32` so narrow FP16/BF16 graphs keep unfused ONNX intermediate rounding
/// between `MatMul` and `Add`. Eligibility is gated directly by
/// [`crate::kernels::fused_gemm::unsupported_reason`].
pub(super) struct CudaFusedGemmFusion(pub(super) CudaRewriteTarget);

impl OptimizationPass for CudaFusedGemmFusion {
    fn name(&self) -> &str {
        "CudaFusedGemmFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() || !fused_gemm_fusion_enabled() {
            return Ok(());
        }
        // Commit the longer chains before offering any remaining prefixes.
        for (rule, op) in [
            (&*FUSED_GEMM_RELU, "FusedGemm"),
            (&*FUSED_MATMUL_BIAS, "FusedMatMulBias"),
        ] {
            rewrite_closed_stage(
                graph,
                rule,
                Some(self.0.domain()),
                |graph, matched, anchor| {
                    let a = capture_value(matched, "a")?;
                    let b = capture_value(matched, "b")?;
                    let bias = capture_value(matched, "bias")?;
                    let out = capture_value(matched, "out")?;
                    if matched.nodes().iter().any(|&id| {
                        let node = graph.node(id);
                        !node.is_default_domain()
                            || !node.attributes.is_empty()
                            || !node.overload.is_empty()
                            || node.has_runtime_artifact()
                            || node
                                .output_values()
                                .any(|v| graph.value(v).dtype() != DataType::Float32)
                    }) {
                        return Ok(None);
                    }
                    let Some(mut call) = plan_cuda_fused_gemm(graph, op, [a, b, bias], out) else {
                        return Ok(None);
                    };
                    call.name = graph.node(anchor).name.clone();
                    self.0.stamp(&mut call, op);
                    Ok(Some(call))
                },
            )?;
        }
        Ok(())
    }
}

pub(super) fn plan_cuda_fused_gemm(
    graph: &Graph,
    fused_op: &str,
    [a, b, bias]: [ValueId; 3],
    out: ValueId,
) -> Option<Node> {
    // Restrict to Float32 so narrow Float16/BFloat16 intermediate rounding
    // between MatMul and Add is never silently altered by cuBLASLt FP32 epilogue.
    if graph.value(a).dtype() != DataType::Float32
        || [b, bias, out]
            .into_iter()
            .any(|v| graph.value(v).dtype() != DataType::Float32)
    {
        return None;
    }
    let a_shape = graph.value(a).tensor_shape()?.clone();
    let b_shape = graph.value(b).tensor_shape()?.clone();
    let bias_shape = graph.value(bias).tensor_shape()?.clone();
    let replacement = Node::new(
        NodeId(0),
        fused_op,
        vec![Some(a), Some(b), Some(bias)],
        vec![out],
    );
    if crate::kernels::fused_gemm::unsupported_reason(&replacement, &[a_shape, b_shape, bias_shape])
        .is_some()
    {
        return None;
    }
    Some(replacement)
}

/// Recover single-launch CUDA FP32 `BiasGelu` (`approximate="none"`) and
/// `FastGelu` (`approximate="tanh"`) from standard `Add(X, bias) → Gelu`.
///
/// Restricted to `Float32` where `Add + Gelu` is bit-identical to the fused
/// kernel (narrow `Float16`/`BFloat16` `BiasGelu` / biased `FastGelu` stay
/// unlowered pre-EP to preserve FP32 intermediate accumulation).
pub(super) struct CudaBiasGeluFusion(pub(super) CudaRewriteTarget);

impl OptimizationPass for CudaBiasGeluFusion {
    fn name(&self) -> &str {
        "CudaBiasGeluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_closed_stage(
            graph,
            &BIAS_GELU,
            Some(self.0.domain()),
            |graph, matched, gelu_id| {
                let add_id = capture_node(matched, "sum")?;
                let x = capture_value(matched, "x")?;
                let bias = capture_value(matched, "bias")?;
                let out = capture_value(matched, "out")?;
                let Some(op) = plan_cuda_bias_gelu(graph, add_id, gelu_id, x, bias, out) else {
                    return Ok(None);
                };
                let mut call = Node::new(NodeId(0), op, vec![Some(x), Some(bias)], vec![out]);
                self.0.stamp(&mut call, op);
                if matches!(self.0, CudaRewriteTarget::OrtPlugin) {
                    call.set_runtime_artifact(Arc::new(OrtDecomposedBiasGelu));
                }
                call.name = graph.node(gelu_id).name.clone();
                Ok(Some(call))
            },
        )
    }
}

pub(super) fn plan_cuda_bias_gelu(
    graph: &Graph,
    add_id: NodeId,
    gelu_id: NodeId,
    x: ValueId,
    bias: ValueId,
    out: ValueId,
) -> Option<&'static str> {
    let add = graph.try_node(add_id)?;
    let gelu = graph.try_node(gelu_id)?;
    if !add.is_default_domain()
        || !add.attributes.is_empty()
        || !add.overload.is_empty()
        || add.has_runtime_artifact()
        || !gelu.is_default_domain()
        || !gelu.overload.is_empty()
        || gelu.has_runtime_artifact()
        || gelu.attributes.keys().any(|k| k != "approximate")
    {
        return None;
    }
    let fused_op = match gelu.attr("approximate") {
        None => "BiasGelu",
        Some(attr) => match attr.as_str()? {
            "none" => "BiasGelu",
            "tanh" => "FastGelu",
            _ => return None,
        },
    };
    if add
        .output_values()
        .any(|v| graph.value(v).dtype() != DataType::Float32)
    {
        return None;
    }
    if graph.value(x).dtype() != DataType::Float32
        || graph.value(bias).dtype() != DataType::Float32
        || graph.value(out).dtype() != DataType::Float32
    {
        return None;
    }
    let x_shape = graph.value(x).tensor_shape()?;
    let bias_shape = graph.value(bias).tensor_shape()?;
    if x_shape.len() < 2 {
        return None;
    }
    let last_dim = crate::kernels::fused_gelu::last_axis_bias_width(x_shape, bias_shape)?;
    if matches!(last_dim, Dim::Static(0)) {
        return None;
    }
    Some(fused_op)
}
