use super::*;

/// Drop the redundant `Cast` pairs that some exporters (e.g. Phi-4-mini,
/// Muse-Glimmer) wrap around every simplified-layer-norm / RMS-norm, running the
/// norm directly on its narrow (fp16 or bf16) activations instead.
///
/// ## The pattern
///
/// Certain decoders export each `SimplifiedLayerNormalization` /
/// `SkipSimplifiedLayerNormalization` / `RMSNormalization` in fp32: each narrow
/// (fp16 or bf16) activation input is preceded by a `Cast(narrow → fp32)`, and
/// each fp32 result is followed by a `Cast(fp32 → narrow)` back to the residual
/// stream. A 32-layer fp16 decoder emits ~256 of these tiny `Cast` kernels per
/// token; a 52-layer bf16 decoder such as Muse-Glimmer emits ~624 (a `Cast`
/// pair around every one of its 312 RMS-norms) — a per-token launch/round-trip
/// cost that is pure overhead. Models like Qwen2.5 instead run the same norm in
/// their native storage dtype with **no** surrounding casts.
///
/// ## Where the win lands
///
/// Removing the casts shrinks the graph and drops hundreds of kernels per
/// token. On the **eager** decode path each removed kernel is a saved launch
/// (measured on Phi-4-mini/H200: ~25 %). On a **CUDA-graph captured** decode
/// step, replay amortizes per-kernel launch overhead, so for a norm count that
/// is a small slice of the graph (Phi's fp16 path) captured throughput is flat
/// within noise. But when the cast kernels themselves dominate captured GPU
/// time — Muse-Glimmer's 626 casts/token are ~40 % of decode, each reading and
/// writing the full hidden state — removing them removes real memory traffic
/// from every replay, which is a direct captured-path speedup.
///
/// ## The rewrite
///
/// For a matching norm this pass rewires each activation input to the narrow
/// value feeding its `Cast` and binds each consumed result to an existing
/// narrow output before deleting its surrounding `Cast` nodes. The CUDA
/// norm kernels already accept fp16/bf16 activations with fp32 accumulation (and
/// either a narrow or fp32 `gamma`/`scale`), so the fp32 scale weight is left
/// untouched — the arithmetic is the same fp32-accumulate / narrow-rounded
/// scheme those kernels use for natively fp16/bf16 models. (Muse-Glimmer's RMS
/// scale is a constant `Cast(weight_bf16 → fp32) + 1` expression on input 1,
/// which is not an activation index and so is left exactly as exported.)
///
/// ## Generality and safety
///
/// The rewrite is driven purely by topology + tensor dtypes, never by model
/// identity:
/// * the node is a simplified-layer-norm / RMS-norm in its expected domain;
/// * every activation data input is produced by a `Cast(→ fp32)` whose source
///   is the **same** narrow float dtype (fp16 or bf16), and weights are
///   producer-less initializers or non-activation inputs, so they never match
///   and are left alone;
/// * every consumed norm output feeds only `Cast(→ narrow)` nodes (matching the
///   activation dtype). No FP32 result is public or captured and at most
///   one narrowed result per slot is public or captured;
/// * an optional norm bias is required absent (kept conservative).
///
/// When any condition fails the norm is left exactly as exported. Input `Cast`
/// nodes are deleted only once they are provably orphaned, so a `Cast` shared
/// with another consumer stays intact.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaDropNormalizationCasts(pub(super) CudaRewriteTarget);

/// A planned rewrite of one cast-wrapped normalization node.
pub(super) struct NormCastFoldPlan {
    pub(super) node_id: NodeId,
    pub(super) new_inputs: Vec<Option<ValueId>>,
    /// Keep the actual narrow SSA ports, including externally named results.
    pub(super) new_outputs: Vec<Option<ValueId>>,
    pub(super) output_casts: Vec<NodeId>,
    /// Only unobservable duplicates may be redirected to a retained port.
    pub(super) aliases: Vec<(ValueId, ValueId)>,
    /// Input `Cast` nodes to delete once they are left with no consumers.
    pub(super) dead_input_casts: Vec<NodeId>,
}

impl OptimizationPass for CudaDropNormalizationCasts {
    fn name(&self) -> &str {
        "CudaDropNormalizationCasts"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        // Fold one norm at a time, re-planning against the live graph. Adjacent
        // layers share a residual `Cast`, so folding one layer moves the value
        // its neighbour's plan referenced; re-planning after every rewrite keeps
        // every source value current. Each fold deletes at least one `Cast`, so
        // the loop strictly shrinks the graph and always terminates.
        // Neither public ports nor captured value IDs change during a fold.
        let exposed = nxrt_optimizer::selection::exposed_values(graph);
        let mut changed = false;
        loop {
            let session = MatchSession::new(graph)?;
            let casts = cast_index(&session)?;
            let candidates: Vec<NodeId> = graph
                .nodes()
                .iter()
                .filter_map(|(id, node)| Self::activation_input_indices(node).map(|_| id))
                .collect();
            let Some(plan) = candidates
                .into_iter()
                .find_map(|id| self.plan_fold(graph, id, &casts, &exposed))
            else {
                break;
            };
            self.apply_fold(graph, plan);
            changed = true;
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaDropNormalizationCasts {
    pub(super) fn apply_fold(&self, graph: &mut Graph, plan: NormCastFoldPlan) {
        // Rewire the norm onto its pre-cast FP16 or BF16 activation inputs.
        let mut node = graph.node(plan.node_id).clone();
        node.set_inputs(plan.new_inputs);
        // The ONNX result follows the scale type. Preserve the narrow store
        // explicitly in native graphs, without inventing an ai.onnx schema.
        if node.op_type == "RMSNormalization" {
            if matches!(self.0, CudaRewriteTarget::Standalone) {
                let eps = node
                    .attr("epsilon")
                    .and_then(Attribute::as_float)
                    .unwrap_or(1e-5);
                node.attributes.clear();
                StandaloneCudaRewrite::stamp_with_epsilon(
                    &mut node,
                    "SimplifiedLayerNormalization",
                    eps,
                );
                graph.ensure_opset_import(CUDA_DOMAIN, 1);
            } else {
                node.op_type = "SimplifiedLayerNormalization".into();
            }
        }
        // A graph output or captured branch input cannot be renamed to the
        // former FP32 result. Transfer its producer in one group replacement.
        node.set_outputs(plan.new_outputs);
        for (old, retained) in plan.aliases {
            graph.replace_all_uses(old, retained);
        }
        let mut removed = plan.output_casts;
        removed.push(plan.node_id);
        let outputs = graph.outputs().iter().copied().collect();
        graph.replace_node_groups(vec![(removed, node)], &outputs);

        for cast_id in plan.dead_input_casts {
            if let Some(cast) = graph.try_node(cast_id) {
                let cast_output = cast
                    .outputs()
                    .first()
                    .copied()
                    .flatten()
                    .expect("Cast has one present output");
                if graph.consumers(cast_output).is_empty()
                    && !graph.value(cast_output).is_graph_output()
                {
                    graph.remove_node(cast_id);
                }
            }
        }
    }
}

impl CudaDropNormalizationCasts {
    /// The activation (non-weight) input indices for a supported simplified
    /// layer-norm, or `None` if the node is not one. `SkipSimplified*` takes
    /// `(input, skip, gamma[, bias])`; the plain `Simplified*` / `RMSNormalization`
    /// take `(X, scale)`. Only the data inputs are candidates for un-casting; the
    /// weight (`gamma` / `scale`) and any bias are left untouched (they may be
    /// producer-less initializers or a constant `weight + 1` scale expression).
    pub(super) fn activation_input_indices(node: &nxrt_ir::Node) -> Option<&'static [usize]> {
        match (node.op_type.as_str(), node.domain()) {
            ("SkipSimplifiedLayerNormalization", MICROSOFT_DOMAIN) => Some(&[0, 1]),
            ("SimplifiedLayerNormalization", "" | "ai.onnx") => Some(&[0]),
            ("RMSNormalization", "" | "ai.onnx")
                if node
                    .attr("stash_type")
                    .is_none_or(|attribute| attribute.as_int() == Some(1)) =>
            {
                Some(&[0])
            }
            _ => None,
        }
    }

    /// If `value` is produced by a `Cast(narrow → fp32)` where `narrow` is a
    /// narrow float storage dtype (fp16 or bf16), return the `Cast` node, its
    /// narrow source value, and that narrow dtype.
    pub(super) fn fp32_cast_from_narrow(
        &self,
        graph: &Graph,
        value: ValueId,
        casts: &CastIndex,
    ) -> Option<(NodeId, ValueId, DataType)> {
        let producer = graph.try_value(value)?.producer()?;
        let &(source, output) = casts.get(&producer)?;
        if output != value {
            return None;
        }
        let node = graph.try_node(producer)?;
        if cast_target(node)? != DataType::Float32 {
            return None;
        }
        let source_dtype = graph.try_value(source)?.dtype();
        if source_dtype != DataType::Float16 && source_dtype != DataType::BFloat16 {
            return None;
        }
        Some((producer, source, source_dtype))
    }

    pub(super) fn plan_fold(
        &self,
        graph: &Graph,
        node_id: NodeId,
        casts: &CastIndex,
        exposed: &std::collections::HashSet<ValueId>,
    ) -> Option<NormCastFoldPlan> {
        let node = graph.try_node(node_id)?;
        let activation_indices = Self::activation_input_indices(node)?;
        if node.has_runtime_artifact() || !node.overload.is_empty() {
            return None;
        }

        // A norm bias (index 3 for the skip form) is left conservatively alone.
        if node.op_type == "SkipSimplifiedLayerNormalization"
            && node.inputs().get(3).copied().flatten().is_some()
        {
            return None;
        }

        // The narrow call has no statistics port.
        if node.op_type == "RMSNormalization" && node.outputs().len() != 1 {
            return None;
        }

        // Every activation input must be a narrow (fp16/bf16) → fp32 `Cast`;
        // rewire it to the narrow source. All activation inputs must share the
        // same narrow dtype.
        let mut new_inputs = node.inputs().to_vec();
        let mut dead_input_casts = Vec::new();
        let mut narrow_dtype: Option<DataType> = None;
        for &index in activation_indices {
            let value = node.inputs().get(index).copied().flatten()?;
            let (cast_id, source, source_dtype) =
                self.fp32_cast_from_narrow(graph, value, casts)?;
            if *narrow_dtype.get_or_insert(source_dtype) != source_dtype {
                return None;
            }
            new_inputs[index] = Some(source);
            if !exposed.contains(&value) {
                dead_input_casts.push(cast_id);
            }
        }
        let narrow_dtype = narrow_dtype?;

        if node.op_type == "RMSNormalization" && matches!(self.0, CudaRewriteTarget::Standalone) {
            let [Some(x), Some(scale)] = new_inputs.as_slice() else {
                return None;
            };
            let x = graph.value(*x);
            let scale = graph.value(*scale);
            let last = i64::try_from(x.tensor_shape()?.len()).ok()? - 1;
            if graph.opset_import(CUDA_DOMAIN).is_some_and(|v| v != 1)
                || !StandaloneCudaRewrite::narrow_rms(
                    x.tensor_shape()?,
                    scale.tensor_shape()?,
                    narrow_dtype,
                    scale.tensor_dtype()?,
                )
                || !node
                    .attributes
                    .keys()
                    .all(|k| matches!(k.as_str(), "epsilon" | "axis" | "stash_type"))
                || node.attr("epsilon").is_some() && StandaloneCudaRewrite::epsilon(node).is_none()
                || node
                    .attr("axis")
                    .is_some_and(|a| !matches!(a.as_int(),Some(i) if i == -1 || i == last))
                || graph.value(node.outputs()[0]?).tensor_dtype()? != DataType::Float32
                || graph.value(node.outputs()[0]?).tensor_shape()? != x.tensor_shape()?
            {
                return None;
            }
        }
        // Every consumed float output must feed only `Cast(→ narrow)` nodes,
        // where `narrow` matches the activation dtype.
        let mut new_outputs = node.outputs().to_vec();
        let mut output_casts = Vec::new();
        let mut aliases = Vec::new();
        for port in &mut new_outputs {
            let Some(output) = *port else { continue };
            if exposed.contains(&output) {
                return None;
            }
            let mut narrow = Vec::new();
            let mut public = None;
            for consumer in graph.consumers(output) {
                let cast = graph.try_node(consumer)?;
                let &(source, result) = casts.get(&consumer)?;
                debug_assert_eq!(source, output);
                if cast_target(cast)? != narrow_dtype
                    || graph.value(result).dtype() != narrow_dtype
                    || StandaloneCudaRewrite::protects_uses_of(graph, result)
                {
                    return None;
                }
                // One norm slot cannot define two different externally visible names.
                if exposed.contains(&result) && public.replace(result).is_some() {
                    return None;
                }
                narrow.push(result);
                output_casts.push(consumer);
            }
            if let Some(retained) = public.or_else(|| narrow.first().copied()) {
                *port = Some(retained);
                aliases.extend(
                    narrow
                        .into_iter()
                        .filter(|&v| v != retained)
                        .map(|v| (v, retained)),
                );
            }
        }
        if new_outputs.first()?.is_none() || new_outputs[0] == node.outputs()[0] {
            return None;
        }
        Some(NormCastFoldPlan {
            node_id,
            new_inputs,
            new_outputs,
            output_casts,
            aliases,
            dead_input_casts,
        })
    }
}

/// Opt-in switch for [`CudaSkipRmsNormFusion`]. The fold is **off by default**:
/// it is byte-exact but, on a launch-amortized CUDA-graph decode (the production
/// path), collapsing the residual `Add` + norm into one `SkipSimplifiedLayerNorm`
/// launch measured a small *regression* on H200 (~-1.7%, 47.9 -> 47.1 tok/s),
/// matching the established finding (#898/#899) that M=1 decode sits at its
/// launch-amortized latency floor, so node-collapse recovers ~0 and the single
/// heavier skip kernel is net-negative. The kernel itself is proven byte-exact
/// and kept for future bf16 GEMV-prologue fusion work; the fold is retained,
/// gated off, purely for A/B measurement. Set to a non-empty, non-`0` value to
/// enable it (e.g. on a bandwidth-bound device where the trade may flip).
pub(super) const SKIP_RMSNORM_FUSION_ENABLE_ENV: &str = "NXRT_CUDA_ENABLE_SKIP_RMSNORM_FUSION";

pub(super) fn skip_rmsnorm_fusion_enabled() -> bool {
    crate::bench_tuning::var_os(SKIP_RMSNORM_FUSION_ENABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Collapse a residual `Add(a, b) → SimplifiedLayerNormalization(sum, gamma)`
/// seam into a single CUDA residual RMSNorm kernel, deleting
/// the standalone `Add` and norm launches.
///
/// ## Why this is byte-exact (and only for bf16)
///
/// The native bf16 `SkipSimplifiedLayerNormalization` kernel
/// (`skip_rmsnorm_bf16`) rounds the residual sum to bf16 **before** the RMS
/// reduction — bit-for-bit what a standalone bf16 `Add` writes
/// (`__float2bfloat16_rn(f32(a) + f32(b))`) — and reuses the identical
/// `rmsnorm_bf16` block-tree reduction. So the fused node produces exactly the
/// same `y` (normalized output) and `sum` (residual reused by the next layer) as
/// running the two ops separately; greedy tokens are unchanged. The residual
/// `sum` value is reused in place, so the next block's residual `Add` transparently
/// consumes the fused node's output.
///
/// This holds **only for bf16**: the fp16 skip kernels use a warp reduction whose
/// order differs from `Add(f16)` + `rmsnorm_f16`, so folding fp16 here would not
/// be byte-exact (that path is instead handled, into the neighbouring GEMVs, by
/// [`CudaSkipRmsNormMatMulFusion`], which explicitly requires fp16). f32 has no
/// fused Skip kernel gain worth the risk. The pass therefore fires only when the
/// residual and gamma are bf16/f32 over bf16 activations, and defers to the f32
/// staging fallback for anything exotic (bias, broadcast skip). Off by default;
/// enable for A/B with `NXRT_CUDA_ENABLE_SKIP_RMSNORM_FUSION` (see that env
/// const for the H200 regression rationale).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaSkipRmsNormFusion(pub(super) CudaRewriteTarget);

pub(super) struct SkipRmsNormFoldPlan {
    pub(super) add_id: NodeId,
    pub(super) norm_id: NodeId,
    pub(super) a: ValueId,
    pub(super) b: ValueId,
    pub(super) gamma: ValueId,
    pub(super) normalized_out: ValueId,
    pub(super) residual_sum: ValueId,
    pub(super) epsilon: f32,
    pub(super) stat_shape: nxrt_ir::Shape,
}

impl OptimizationPass for CudaSkipRmsNormFusion {
    fn name(&self) -> &str {
        "CudaSkipRmsNormFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if (matches!(self.0, CudaRewriteTarget::Standalone) && ctx.requires_serializable_graph())
            || !skip_rmsnorm_fusion_enabled()
        {
            return Ok(());
        }
        let changed = SKIP_RMSNORM.rewrite(
            graph,
            |graph, matched| {
                Ok(self.plan_fold(
                    graph,
                    capture_node(matched, "out")?,
                    capture_node(matched, "sum")?,
                ))
            },
            |graph, plan| {
                // Delete the `Add` first, leaving its output value alive (its other
                // consumer — the next block's residual add — keeps it referenced) but
                // producer-less, so the skip node can reclaim it as `sum` output[3].
                graph.remove_node(plan.add_id);

                let mean_v = graph.create_value(DataType::Float32, plan.stat_shape.clone());
                let invstd_v = graph.create_value(DataType::Float32, plan.stat_shape.clone());

                let mut skip = Node::new(
                    NodeId(0),
                    "SkipSimplifiedLayerNormalization",
                    vec![Some(plan.a), Some(plan.b), Some(plan.gamma)],
                    vec![plan.normalized_out, mean_v, invstd_v, plan.residual_sum],
                );
                match self.0 {
                    CudaRewriteTarget::Standalone => StandaloneCudaRewrite::stamp_with_epsilon(
                        &mut skip,
                        "SkipSimplifiedLayerNormalization",
                        plan.epsilon,
                    ),
                    CudaRewriteTarget::OrtPlugin => {
                        skip.set_domain(MICROSOFT_DOMAIN);
                        skip.attributes
                            .insert("epsilon".into(), Attribute::Float(plan.epsilon));
                    }
                }
                // Reuse the norm's NodeId (and reclaim `normalized_out`/`residual_sum`
                // producers) by replacing the norm node in place.
                graph.replace_node(plan.norm_id, skip);
                graph.ensure_opset_import(self.0.domain(), 1);
            },
        )?;

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

pub(super) fn is_narrow_rms(graph: &Graph, node: &Node) -> bool {
    node.domain() == CUDA_DOMAIN
        && node.op_type == "SimplifiedLayerNormalization"
        && StandaloneCudaRewrite::selected(graph, node)
}

impl CudaSkipRmsNormFusion {
    pub(super) fn plan_fold(
        &self,
        graph: &Graph,
        norm_id: NodeId,
        add_id: NodeId,
    ) -> Option<SkipRmsNormFoldPlan> {
        let norm = graph.try_node(norm_id)?;
        if !(norm.is_default_domain() || is_narrow_rms(graph, norm))
            || !norm.overload.is_empty()
            || norm.has_runtime_artifact()
        {
            return None;
        }
        if let Some(attr) = norm.attr("stash_type")
            && attr.as_int() != Some(1)
        {
            return None;
        }
        // Only the single normalized output; a norm that also emits stats is left
        // alone (the folded kernel's stats are unused placeholders).
        if norm.outputs().len() != 1 || norm.inputs().len() < 2 {
            return None;
        }
        let norm_input = norm.inputs()[0]?;
        let gamma = norm.inputs()[1]?;
        if norm.inputs().get(2).copied().flatten().is_some() {
            return None; // no bias slot support in the byte-exact fused path
        }
        let normalized_out = norm.outputs().first().copied().flatten()?;
        if graph.value(normalized_out).is_graph_output() {
            return None;
        }
        // The fused kernel is byte-exact only for bf16 activations and outputs
        // (standalone `RMSNormalization` with fp32 scale can emit an fp32 output,
        // whereas `SkipSimplifiedLayerNormalization` always matches `X`'s dtype).
        if graph.value(norm_input).dtype() != DataType::BFloat16
            || graph.value(normalized_out).dtype() != DataType::BFloat16
        {
            return None;
        }
        // gamma must be bf16 or f32 (a final multiplicand only; both are read at
        // full precision by the kernel).
        let gamma_dtype = graph.value(gamma).dtype();
        if gamma_dtype != DataType::BFloat16 && gamma_dtype != DataType::Float32 {
            return None;
        }

        let add = graph.try_node(add_id)?;
        if !add.is_default_domain() || !add.overload.is_empty() || add.has_runtime_artifact() {
            return None;
        }
        let a = add.inputs()[0]?;
        let b = add.inputs()[1]?;
        let residual_sum = add.outputs().first().copied().flatten()?;
        if residual_sum != norm_input || graph.value(residual_sum).is_graph_output() {
            return None;
        }
        // Both residual operands must be dense bf16 with identical shapes (no
        // broadcast), so the fused kernel's per-element bf16-rounded add matches
        // the standalone `Add(bf16)` bit-for-bit.
        let a_meta = graph.value(a);
        let b_meta = graph.value(b);
        let sum_meta = graph.value(residual_sum);
        if a_meta.dtype() != DataType::BFloat16 || b_meta.dtype() != DataType::BFloat16 {
            return None;
        }
        if a_meta.shape() != sum_meta.shape() || b_meta.shape() != sum_meta.shape() {
            return None;
        }
        // The hidden (last) dim must be known; per-group stat outputs then span
        // the leading dims. `SkipSimplifiedLayerNormalization` requires a 1-D
        // `[hidden]` scale vector (standalone `RMSNormalization` accepts `[1, hidden]`).
        let hidden_dim = *sum_meta.shape().last()?;
        if graph.value(gamma).tensor_shape().map(Vec::as_slice) != Some(&[hidden_dim]) {
            return None;
        }
        let last_axis = (sum_meta.shape().len() - 1) as i64;
        if let Some(attr) = norm.attr("axis") {
            let axis = attr.as_int()?;
            if axis != -1 && axis != last_axis {
                return None;
            }
        }
        let stat_shape: nxrt_ir::Shape = sum_meta.shape()[..sum_meta.shape().len() - 1].to_vec();

        let epsilon = norm
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        Some(SkipRmsNormFoldPlan {
            add_id,
            norm_id,
            a,
            b,
            gamma,
            normalized_out,
            residual_sum,
            epsilon,
            stat_shape,
        })
    }
}

pub(super) struct CudaFp32ResidualRmsFusion;

impl OptimizationPass for CudaFp32ResidualRmsFusion {
    fn name(&self) -> &str {
        "CudaFp32ResidualRmsFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        if ctx.requires_serializable_graph()
            || crate::bench_tuning::var("NXRT_CUDA_ENABLE_F32_RESIDUAL_RMS_FUSION").as_deref()
                != Some("1")
        {
            return Ok(());
        }
        let exposed = nxrt_optimizer::selection::exposed_values(graph);
        let changed = SKIP_RMSNORM.rewrite(
            graph,
            |graph, matched| {
                let add_id = capture_node(matched, "sum")?;
                let rms_id = capture_node(matched, "out")?;
                let add = graph.node(add_id);
                let rms = graph.node(rms_id);
                let ([Some(a), Some(b)], [Some(sum)], [Some(input), Some(scale)], [Some(y)]) =
                    (add.inputs(), add.outputs(), rms.inputs(), rms.outputs())
                else {
                    return Ok(None);
                };
                if *sum != *input
                    || !add.is_default_domain()
                    || !rms.is_default_domain()
                    || rms.op_type != "RMSNormalization"
                    || graph.effective_opset(rms).is_none_or(|opset| opset < 29)
                    || !add.overload.is_empty()
                    || !rms.overload.is_empty()
                    || add.has_runtime_artifact()
                    || rms.has_runtime_artifact()
                    || !add.attributes.is_empty()
                    || !rms
                        .attributes
                        .keys()
                        .all(|key| matches!(key.as_str(), "stash_type" | "epsilon" | "axis"))
                    || !matches!(rms.attr("stash_type"), None | Some(Attribute::Int(1)))
                    || [*sum, *y].into_iter().any(|id| exposed.contains(&id))
                {
                    return Ok(None);
                }
                let Some(shape) = graph.value(*sum).tensor_shape() else {
                    return Ok(None);
                };
                let Some(Dim::Static(width)) = shape.last().copied() else {
                    return Ok(None);
                };
                let axis = shape.len() as i64 - 1;
                if width == 0
                    || ![a, b, sum, y].into_iter().all(|&id| {
                        let value = graph.value(id);
                        value.tensor_dtype() == Some(DataType::Float32)
                            && value.tensor_shape() == Some(shape)
                    })
                    || graph.value(*scale).tensor_dtype() != Some(DataType::Float32)
                    || !graph.is_constant_initializer(*scale)
                    || graph.value(*scale).rank() != Some(1)
                    || graph.value(*scale).shape() != [Dim::Static(width)]
                    || rms.attr("axis").is_some_and(|attr| {
                        !matches!(attr.as_int(), Some(-1)) && attr.as_int() != Some(axis)
                    })
                {
                    return Ok(None);
                }
                let epsilon = match rms.attr("epsilon") {
                    None => 1e-5,
                    Some(Attribute::Float(value)) if value.is_finite() && *value >= 0.0 => *value,
                    _ => return Ok(None),
                };
                let op = crate::kernels::normalization::FP32_RESIDUAL_RMS_OP;
                let mut fused = Node::new(
                    rms_id,
                    op,
                    vec![Some(*a), Some(*b), Some(*scale)],
                    vec![*y, *sum],
                );
                StandaloneCudaRewrite::stamp_with_epsilon(&mut fused, op, epsilon);
                Ok(Some((add_id, rms_id, fused)))
            },
            |graph, (add_id, rms_id, fused)| {
                graph.ensure_opset_import(CUDA_DOMAIN, 1);
                graph.remove_node(add_id);
                graph.replace_node(rms_id, fused);
            },
        )?;
        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}
