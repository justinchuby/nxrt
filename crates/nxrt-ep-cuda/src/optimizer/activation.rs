use super::*;

impl OptimizationPass for CudaSiluFusion {
    fn name(&self) -> &str {
        "CudaSiluFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_closed_stage(
            graph,
            &SILU_DECOMPOSITION,
            Some(self.0.domain()),
            |graph, matched, mul_id| {
                let sigmoid_id = capture_node(matched, "sigmoid")?;
                let x = capture_value(matched, "x")?;
                if !DECOMPOSED_SILU_DTYPES.contains(&graph.value(x).dtype())
                    || [sigmoid_id, mul_id].into_iter().any(|id| {
                        let node = graph.node(id);
                        !node.attributes.is_empty()
                            || !node.overload.is_empty()
                            || node.has_runtime_artifact()
                    })
                {
                    return Ok(None);
                }
                let mul = graph.node(mul_id);
                let mut silu = mul.clone();
                silu.version = None;
                silu.set_inputs(vec![Some(x)]);
                match self.0 {
                    CudaRewriteTarget::Standalone => {
                        StandaloneCudaRewrite::stamp(&mut silu, DECOMPOSED_SILU_OP);
                    }
                    CudaRewriteTarget::OrtPlugin => {
                        silu.op_type = "Silu".into();
                        silu.set_domain(MICROSOFT_DOMAIN);
                        silu.set_runtime_artifact(Arc::new(OrtDecomposedSilu));
                    }
                }
                Ok(Some(silu))
            },
        )
    }
}

/// Collapse an ONNX `Reciprocal(Sqrt(x))` pair into a single fused `rsqrt`
/// kernel.
///
/// ## The pattern
///
/// SSM / linear-attention decoders (e.g. qwen3.5-*-hybrid) normalize the SSM
/// query/key by a sum-of-squares scale, which exporters emit as the primitive
/// chain `... Add(sumsq, eps) → Sqrt → Reciprocal → Mul(x, scale)`. The `Sqrt`
/// and `Reciprocal` land as two standalone per-layer kernels
/// (`sqrt_{dtype}` + `reciprocal_{dtype}`); a captured-graph node trace of
/// qwen3.5-0.8b-hybrid decode measured the standalone `reciprocal_f16` at ~1.2%
/// of decode GPU-kernel time (fires 2× per SSM layer), each reading and writing
/// the full scale tensor.
///
/// ## The rewrite
///
/// The reciprocal reads the rounded square root, even when both arithmetic
/// operations share a launch. Only the standard ORT checkpoint uses a tag.
pub(crate) struct CudaRsqrtFusion(pub(super) CudaRewriteTarget);

pub(crate) struct CudaL2NormalizeFusion(pub(super) CudaRewriteTarget);

#[derive(Clone, Copy)]
pub(super) enum RoundingChain {
    Rsqrt,
    SumSquare,
    SquareSum,
    SquareSumEpsilon,
}

impl RoundingChain {
    pub(super) fn rule(self) -> &'static RecognitionRule {
        match self {
            Self::Rsqrt => &RSQRT,
            Self::SumSquare => &L2_NORMALIZE,
            Self::SquareSum => &L2_NORMALIZE_SQUARE,
            Self::SquareSumEpsilon => &L2_NORMALIZE_SQUARE_EPS,
        }
    }

    pub(super) fn prepare(
        self,
        graph: &Graph,
        matched: &nxrt_ir::pattern::Match<'_>,
        target: CudaRewriteTarget,
    ) -> OptimizerResult<Option<(Vec<NodeId>, Node)>> {
        let x = capture_value(matched, "x")?;
        let dtype = graph.value(x).dtype();
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Ok(None);
        }
        let root = capture_node(matched, "out")?;
        let mut call = graph.node(root).clone();
        let mut members = vec![root];
        call.set_inputs(vec![Some(x)]);
        call.attributes.clear();
        call.version = None;
        if matches!(self, Self::Rsqrt) {
            members.push(capture_node(matched, "sqrt")?);
            match target {
                CudaRewriteTarget::Standalone => StandaloneCudaRewrite::stamp(&mut call, RSQRT_OP),
                CudaRewriteTarget::OrtPlugin => call.set_runtime_artifact(Arc::new(OrtRsqrt)),
            }
        } else {
            let square_rounded = !matches!(self, Self::SumSquare);
            let reduce = capture_node(matched, if square_rounded { "sum" } else { "sq" })?;
            members.extend([capture_node(matched, "nrm")?, reduce]);
            let Some(axis) = CudaL2NormalizeFusion::reduce_axis(graph, graph.node(reduce)) else {
                return Ok(None);
            };
            let shape = graph.value(x).shape();
            if !private::valid_l2_axis(shape, axis, square_rounded) {
                return Ok(None);
            }
            if square_rounded {
                members.push(capture_node(matched, "sq")?);
            }
            let epsilon = if matches!(self, Self::SquareSumEpsilon) {
                members.push(capture_node(matched, "biased")?);
                let eps = capture_value(matched, "eps")?;
                let Some(WeightRef::Inline(t)) = graph.initializers().get(&eps) else {
                    return Ok(None);
                };
                if !graph.is_constant_initializer(eps)
                    || t.dims.len().max(graph.value(eps).shape().len()) > shape.len()
                {
                    return Ok(None);
                }
                let Some(value) = scalar_float(graph, eps, dtype) else {
                    return Ok(None);
                };
                Some(value)
            } else {
                None
            };
            call.attributes.insert("axis".into(), Attribute::Int(axis));
            match target {
                CudaRewriteTarget::Standalone => {
                    StandaloneCudaRewrite::stamp(&mut call, L2_OP);
                    call.attributes.insert(
                        "round_square".into(),
                        Attribute::Int(i64::from(square_rounded)),
                    );
                    if let Some(eps) = epsilon {
                        call.attributes
                            .insert("epsilon".into(), Attribute::Float(eps));
                    }
                }
                CudaRewriteTarget::OrtPlugin => {
                    call.op_type = "LpNormalization".into();
                    call.set_domain("");
                    call.attributes.insert("p".into(), Attribute::Int(2));
                    call.set_runtime_artifact(Arc::new(OrtL2 {
                        square_rounded,
                        epsilon,
                    }));
                }
            }
        }
        // A widened intermediate changes the storage rounding points.
        if members.iter().any(|&id| {
            let n = graph.node(id);
            !n.overload.is_empty()
                || n.has_runtime_artifact()
                || (!matches!(n.op_type.as_str(), "ReduceSum" | "ReduceSumSquare")
                    && !n.attributes.is_empty())
                || n.outputs().len() != 1
                || n.output_values().any(|v| graph.value(v).dtype() != dtype)
        }) || call
            .output_values()
            .any(|v| graph.value(v).shape() != graph.value(x).shape())
        {
            return Ok(None);
        }
        Ok(Some((members, call)))
    }
}

pub(super) fn rewrite_rounding_chains(
    graph: &mut Graph,
    target: CudaRewriteTarget,
    rules: &[RoundingChain],
) -> OptimizerResult<()> {
    if matches!(target, CudaRewriteTarget::Standalone) {
        nxrt_optimizer::selection::rewrite_batch(graph, CUDA_DOMAIN, 1, |g, batch| {
            let session = MatchSession::new(g)?;
            for &chain in rules {
                for (_, m) in chain.rule().candidates(&session)? {
                    if let Some((ids, node)) = chain.prepare(g, &m, target)? {
                        batch.offer(ids, node)?;
                    }
                }
            }
            Ok(())
        })?;
    } else {
        // ORT keys its shape plan by the result producer. The reversible
        // batch keeps that slot and prepare proves any omitted axes/epsilon
        // are immutable. No private opset is imported for these checkpoints.
        for &chain in rules {
            rewrite_closed_stage(graph, chain.rule(), None, |g, m, _| {
                Ok(chain.prepare(g, m, target)?.map(|(_, call)| call))
            })?;
        }
    }
    Ok(())
}

impl OptimizationPass for CudaRsqrtFusion {
    fn name(&self) -> &str {
        "CudaRsqrtFusion"
    }
    fn run(&self, g: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_rounding_chains(g, self.0, &[RoundingChain::Rsqrt])
    }
}

impl OptimizationPass for CudaL2NormalizeFusion {
    fn name(&self) -> &str {
        "CudaL2NormalizeFusion"
    }
    fn run(&self, g: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        rewrite_rounding_chains(
            g,
            self.0,
            &[
                RoundingChain::SumSquare,
                RoundingChain::SquareSum,
                RoundingChain::SquareSumEpsilon,
            ],
        )
    }
}

impl CudaL2NormalizeFusion {
    /// The single reduced axis of a `ReduceSumSquare`, if it reduces exactly one
    /// axis with `keepdims=1` (so the following `Div` broadcasts cleanly). Reads
    /// the `axes` attribute (opset < 18) or the `axes` initializer input (opset
    /// ≥ 18); falls back to deriving it from the input/output static shapes. The
    /// returned axis may be negative — [`LpNormalizationKernel`] normalizes it
    /// against the input rank at launch.
    pub(super) fn reduce_axis(graph: &Graph, rss: &Node) -> Option<i64> {
        if rss
            .attr("keepdims")
            .and_then(Attribute::as_int)
            .unwrap_or(1)
            != 1
        {
            return None;
        }
        // A variadic pattern captures the optional axes slot. Never
        // discard extra input bindings while contracting the reduction.
        if rss.inputs().len() > 2 {
            return None;
        }
        // With `noop_with_empty_axes`, omitted or empty axes make the reduce an
        // identity, while static shapes may still record reduce-all.
        let noop_with_empty_axes =
            rss.attr("noop_with_empty_axes").and_then(Attribute::as_int) == Some(1);
        // opset < 18: axes attribute.
        if let Some(attr) = rss.attr("axes") {
            if rss.inputs().get(1).is_some_and(Option::is_some) {
                return None;
            }
            let axes = attr.as_ints()?;
            return (axes.len() == 1).then(|| axes[0]);
        }
        // opset >= 18: axes is the second (optional) input, an int64 initializer.
        if let Some(Some(axes_val)) = rss.inputs().get(1) {
            if graph.is_constant_initializer(*axes_val)
                && let Some(WeightRef::Inline(t)) = graph.initializers().get(axes_val)
                && t.dtype == DataType::Int64
                && t.dims == [1]
                && t.data.len() == 8
            {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&t.data[..8]);
                return Some(i64::from_le_bytes(bytes));
            }
            // An axes input we cannot statically read (dynamic or external) —
            // refuse rather than guess the reduced axis.
            return None;
        }
        // No axes given: derive from the static shapes (the one dim reduced to 1).
        if noop_with_empty_axes {
            return None;
        }
        let x = rss.inputs().first().copied().flatten()?;
        let in_shape = &graph.value(x).shape();
        let out_shape = &graph.value(rss.outputs()[0]?).shape();
        if in_shape.len() != out_shape.len() {
            return None;
        }
        let mut axis = None;
        for (index, (a, b)) in in_shape.iter().zip(out_shape.iter()).enumerate() {
            let (Some(a), Some(b)) = (a.as_static(), b.as_static()) else {
                return None;
            };
            // Without axes the reduction spans every dimension. A single
            // axis is equivalent only when all remaining extents are one.
            if b != 1 {
                return None;
            }
            if a != b {
                if axis.is_some() {
                    return None;
                }
                axis = Some(index as i64);
            }
        }
        axis
    }
}

/// The finite value of a one-element inline initializer of `dtype`.
pub(super) fn scalar_float(graph: &Graph, value: ValueId, dtype: DataType) -> Option<f32> {
    let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&value) else {
        return None;
    };
    if tensor.dtype != dtype || tensor.numel() != 1 {
        return None;
    }
    let bytes = &tensor.data;
    let value = match dtype {
        DataType::Float32 => f32::from_le_bytes(bytes.get(..4)?.try_into().ok()?),
        DataType::Float16 => {
            half::f16::from_bits(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?)).to_f32()
        }
        DataType::BFloat16 => {
            half::bf16::from_bits(u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?)).to_f32()
        }
        _ => return None,
    };
    value.is_finite().then_some(value)
}
