use super::*;

/// Lower verified packed `pkg.gguf` projections to the CUDA private nodes with
/// the activation arithmetic the model's metadata selects. Projections the
/// model leaves at float32 keep their verified call, which the provider
/// specializes when it selects a kernel.
pub(super) struct CudaGgufPackedArithmetic;

impl OptimizationPass for CudaGgufPackedArithmetic {
    fn name(&self) -> &str {
        "CudaGgufPackedArithmetic"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let Some(policy) = nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy::from_graph(
            graph,
            crate::kernels::implements_packed_arithmetic,
        )?
        else {
            return Ok(());
        };
        let lowered: Vec<_> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                let spec = nxrt_ir::gguf_functions::parse_verified(node)?;
                let lowered = crate::provider::specialize_cuda_gguf_op(node, spec, Some(&policy));
                if nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(&lowered).ok()?
                    == nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
                {
                    return None;
                }
                // Keep a call CUDA would decline, so legalization can still
                // expand its portable body.
                let activation = node
                    .inputs()
                    .first()
                    .copied()
                    .flatten()
                    .map(|value| graph.value(value));
                let supported = if lowered.op_type == "BlockQuantizedMatMul" {
                    crate::kernels::block_quantized_matmul::unsupported_reason(&lowered).is_none()
                } else {
                    lowered.op_type == nxrt_ir::quantized_grouped::PACKED_OP
                        && crate::provider::packed_grouped_unsupported_reason(
                            &lowered,
                            activation
                                .and_then(|value| value.tensor_shape())
                                .map(|shape| shape.len()),
                            activation.map(|value| value.dtype()),
                        )
                        .is_none()
                };
                supported.then_some((id, lowered))
            })
            .collect();
        for (id, node) in lowered {
            graph.ensure_opset_import(node.domain(), 1);
            graph.replace_node(id, node);
        }
        Ok(())
    }
}

/// Lower dense `pkg.gguf::MulMat(X, W)`, `MatMul(X, Transpose(Cast(W)))` and
/// `Gemm(X, Cast(W), transB=1)` over a Float16/BFloat16 weight initializer
/// `W[N, K]` to the CUDA-private
/// `HalfWeightMatMul(X, W)`, which reads `W` in its stored precision instead
/// of widening and transposing the whole weight on every step.
pub(super) struct CudaHalfWeightMatMulFusion(pub(super) CudaRewriteTarget);

impl OptimizationPass for CudaHalfWeightMatMulFusion {
    fn name(&self) -> &str {
        "CudaHalfWeightMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // ORT admission has no schema for this private op.
        if ctx.requires_serializable_graph() || !matches!(self.0, CudaRewriteTarget::Standalone) {
            return Ok(());
        }
        let plans: Vec<_> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| half_weight_matmul_plan(graph, node).map(|plan| (id, plan)))
            .collect();
        if plans.is_empty() {
            return Ok(());
        }
        let op = crate::kernels::half_weight_matmul::OP;
        // Replacement only rewires ordinary edges. Check those live after
        // each replacement, keeping output and capture visibility fixed.
        let exposed = nxrt_optimizer::selection::exposed_values(graph);
        for (id, plan) in plans {
            let mut replacement = Node::new(
                NodeId(0),
                op,
                vec![Some(plan.x), Some(plan.weight)],
                vec![plan.output],
            );
            replacement.name = graph.node(id).name.clone();
            self.0.stamp(&mut replacement, op);
            graph.replace_node(id, replacement);
            // Drop the widening chain once nothing else reads it.
            for (node, value) in plan.chain.into_iter().rev().flatten() {
                if graph.try_node(node).is_some()
                    && !graph.has_uses(value)
                    && !exposed.contains(&value)
                {
                    graph.remove_node(node);
                }
            }
        }
        graph.ensure_opset_import(self.0.domain(), 1);
        graph.validate().map_err(OptimizerError::from)
    }
}

pub(super) struct HalfWeightMatMulPlan {
    pub(super) x: ValueId,
    pub(super) weight: ValueId,
    pub(super) output: ValueId,
    /// `(node, output)` of the Cast and, for `MatMul`, the Transpose.
    pub(super) chain: [Option<(NodeId, ValueId)>; 2],
}

pub(super) fn half_weight_matmul_plan(graph: &Graph, node: &Node) -> Option<HalfWeightMatMulPlan> {
    if node.has_runtime_artifact() {
        return None;
    }
    let (x, rhs) = match node.inputs() {
        [Some(x), Some(rhs)] => (x, rhs),
        [Some(x), Some(rhs), None] if node.is_default_domain() && node.op_type == "Gemm" => {
            (x, rhs)
        }
        _ => return None,
    };
    let [Some(output)] = node.outputs() else {
        return None;
    };
    if node.domain() == nxrt_ir::gguf_functions::DOMAIN {
        // A verified half `MulMat` is the function body
        // `MatMul(X, Transpose(Cast(W, Float32)))` over Float32 activations.
        let Some(nxrt_ir::gguf_functions::VerifiedGgufOp::HalfMulMat(spec)) =
            nxrt_ir::gguf_functions::parse_verified(node)
        else {
            return None;
        };
        let weight = half_weight_operand(graph, *x, *rhs, *output)?;
        if spec.activation_dtype != DataType::Float32
            || spec.output_dtype != DataType::Float32
            || spec.weight_dtype != graph.value(weight).dtype()
        {
            return None;
        }
        return Some(HalfWeightMatMulPlan {
            x: *x,
            weight,
            output: *output,
            chain: [None, None],
        });
    }
    if !node.is_default_domain() || !node.overload.is_empty() {
        return None;
    }
    let producer = |value: ValueId| {
        let id = graph.value(value).producer()?;
        let node = graph.node(id);
        (node.is_default_domain()
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.inputs().len() == 1
            && node.outputs().len() == 1)
            .then_some((id, node))
    };
    let (widened, transpose) = match node.op_type.as_str() {
        "MatMul" if node.attributes.is_empty() => {
            let (id, transpose) = producer(*rhs)?;
            let swaps = match transpose.attr("perm") {
                None => true,
                Some(perm) => perm.as_ints() == Some(&[1, 0][..]),
            };
            if transpose.op_type != "Transpose" || !swaps {
                return None;
            }
            (transpose.inputs()[0]?, Some((id, *rhs)))
        }
        "Gemm" => {
            for (name, value) in &node.attributes {
                let plain = match name.as_str() {
                    "transB" => value.as_int() == Some(1),
                    "transA" => value.as_int() == Some(0),
                    "alpha" => value.as_float() == Some(1.0),
                    // Without C the beta term is absent.
                    "beta" => true,
                    _ => false,
                };
                if !plain {
                    return None;
                }
            }
            if node.attr("transB").and_then(Attribute::as_int) != Some(1) {
                return None;
            }
            (*rhs, None)
        }
        _ => return None,
    };
    let (cast_id, cast) = producer(widened)?;
    if cast.op_type != "Cast"
        || cast.attributes.len() != 1
        || cast.attr("to").and_then(Attribute::as_int) != Some(DataType::Float32 as i64)
    {
        return None;
    }
    let weight = half_weight_operand(graph, *x, cast.inputs()[0]?, *output)?;
    Some(HalfWeightMatMulPlan {
        x: *x,
        weight,
        output: *output,
        chain: [Some((cast_id, widened)), transpose],
    })
}

/// `weight` when it is a rank-2 Float16/BFloat16 initializer multiplying a
/// Float32 activation into a Float32 result.
pub(super) fn half_weight_operand(
    graph: &Graph,
    x: ValueId,
    weight: ValueId,
    output: ValueId,
) -> Option<ValueId> {
    let stored = graph.value(weight);
    (stored.producer().is_none()
        && graph.initializers().contains_key(&weight)
        && crate::kernels::half_weight_matmul::supports_weight_dtype(stored.dtype())
        // An empty contraction or projection keeps its standard lowering.
        && stored
            .tensor_shape()
            .and_then(static_shape_dims)
            .is_some_and(|dims| dims.len() == 2 && !dims.contains(&0))
        && graph.value(x).dtype() == DataType::Float32
        && graph.value(output).dtype() == DataType::Float32)
        .then_some(weight)
}

pub(super) fn static_shape_dims(shape: &nxrt_ir::Shape) -> Option<Vec<usize>> {
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .collect()
}
