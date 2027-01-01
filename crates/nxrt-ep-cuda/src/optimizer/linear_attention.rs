use super::*;

/// Fold the standalone gate chains that feed a gated-delta `LinearAttention`
/// (Gated DeltaNet, Qwen3.5 / Qwen3-Next hybrid family) into the CUDA
/// `LinearAttention` kernel itself, so the per-layer decode graph loses a handful
/// of tiny elementwise nodes per layer:
///
/// * **`beta = Sigmoid(x)`** — the delta-rule mixing gate. The kernel already
///   consumes `beta`; the fold rewires it onto the pre-`Sigmoid` value and marks
///   [`gates::BETA`], so the kernel applies the sigmoid inline.
/// * **`g = exp(neg_exp_A · Softplus(a + dt_bias))`** — the per-head decay gate.
///   The exported chain is `Add(a, dt_bias) → Softplus → Mul(neg_exp_A, ·) →
///   [Cast]`, feeding the kernel's `exp`. The fold rewires the decay slot onto
///   `a`, appends `dt_bias` and `neg_exp_A` as trailing inputs, and marks
///   [`gates::DECAY`]; the kernel recomputes the whole chain.
///
/// ## Byte-identity
///
/// The kernel reproduces each folded op's device function bit-for-bit
/// (`la_sigmoid`/`la_softplus` mirror `op_sigmoid`/`op_softplus`) **and** rounds
/// every intermediate through the storage dtype (`round_store<T>`) exactly where
/// the standalone `Add`/`Softplus`/`Mul`/`Sigmoid` kernels round. So on the fp32
/// text export (chain runs in f32, rounding is a no-op) and the fp16-I/O hybrid
/// (chain rounds to f16 at every op boundary) greedy tokens stay identical. The
/// fold is refused unless every folded operand shares the kernel's I/O dtype, so
/// a dtype-changing `Cast` is never silently skipped.
///
/// ## Generality and safety
///
/// The match is purely structural — driven by op type, single-consumer /
/// no-escape topology, and which `Mul`/`Add` operand is a graph initializer — so
/// it fires for any head count and layer count and never bakes in a Qwen3.5
/// shape. Each rewritten gate requires its whole chain to be single-consumer and
/// not a graph output, so no value another node still observes is removed. When
/// any condition fails the gate is left exactly as exported.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CudaLinearAttentionGatingFusion(pub(super) CudaRewriteTarget);

/// Environment opt-out for [`CudaLinearAttentionGatingFusion`], mirroring the
/// other CUDA-fusion switches. Any value other than unset/empty/`0` restores the
/// exact exported (unfused) gate chains — for A/B measurement or rollback.
pub(super) const LINEAR_ATTENTION_GATING_DISABLE_ENV: &str =
    "NXRT_CUDA_DISABLE_LINATTN_GATING_FUSION";

pub(super) fn linear_attention_gating_disabled() -> bool {
    crate::bench_tuning::var_os(LINEAR_ATTENTION_GATING_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// A `Sigmoid` gate folded into the kernel: `sigmoid_id` is removed and the
/// beta slot is rewired onto `raw` (its pre-`Sigmoid` source).
pub(super) struct BetaSigmoidFold {
    pub(super) sigmoid_id: NodeId,
    pub(super) raw: ValueId,
}

/// A decay `Softplus` chain folded into the kernel.
pub(super) struct DecaySoftplusFold {
    /// Pre-chain activation `a` (the `Add`'s non-initializer operand).
    pub(super) a: ValueId,
    pub(super) dt_bias: ValueId,
    /// The decay coefficient operand passed in the kernel's `neg_exp_A` slot.
    /// When `fuse_neg_exp` is false this is the precomputed `neg_exp_A`
    /// initializer; when true it is the raw `A_log` initializer and the kernel
    /// folds the `Neg(Exp(A_log))` constant chain inline.
    pub(super) neg_exp_a: ValueId,
    /// Whether the exported `neg_exp_A = Neg(Exp(A_log))` constant chain was also
    /// absorbed (so `neg_exp_a` above is `A_log`).
    pub(super) fuse_neg_exp: bool,
    /// Chain nodes to delete, consumer-first so each is orphaned before removal.
    pub(super) dead: Vec<NodeId>,
}

impl CudaLinearAttentionGatingFusion {
    /// A `LinearAttention` node (standard or `com.microsoft` domain) with
    /// exactly the `q, k, v, past, decay, beta` slots and no trajectory output.
    pub(super) fn is_gated_delta_la(node: &Node) -> bool {
        node.op_type == "LinearAttention"
            && matches!(node.domain(), MICROSOFT_DOMAIN | "" | "ai.onnx")
            && node.inputs().len() == 6
            && node.outputs().len() == 2
            && !node.has_runtime_artifact()
            && node.overload.is_empty()
    }

    /// Match `beta = Sigmoid(raw)` where `raw` shares `io_dtype`.
    pub(super) fn match_beta_sigmoid(
        graph: &Graph,
        session: &MatchSession<'_>,
        beta: ValueId,
        la_id: NodeId,
        io_dtype: DataType,
    ) -> OptimizerResult<Option<BetaSigmoidFold>> {
        if nxrt_optimizer::selection::private_reader(graph, beta) != Some(la_id) {
            return Ok(None);
        }
        let Some(sigmoid_id) = graph.value(beta).producer() else {
            return Ok(None);
        };
        let Some(matched) = session.match_at(
            &BETA_GATE,
            sigmoid_id,
            MatchOptions {
                budget_scope: MatchBudgetScope::Root,
                ..Default::default()
            },
        )?
        else {
            return Ok(None);
        };
        let raw = capture_value(&matched, "raw")?;
        let sigmoid = graph.node(sigmoid_id);
        if sigmoid.has_runtime_artifact()
            || !sigmoid.overload.is_empty()
            || !sigmoid.attributes.is_empty()
        {
            return Ok(None);
        }
        Ok((graph.value(raw).dtype() == io_dtype
            && graph.value(beta).dtype() == io_dtype
            && graph.value(raw).tensor_shape() == graph.value(beta).tensor_shape())
        .then_some(BetaSigmoidFold { sigmoid_id, raw }))
    }

    /// Match `decay = [Cast](Mul(neg_exp_A, Softplus(Add(a, dt_bias))))` with an
    /// optional identity `Cast` tail, every intermediate single-consumer and of
    /// `io_dtype`, `dt_bias` a graph initializer, and `neg_exp_A` either a graph
    /// initializer or the foldable `Neg(Exp(A_log))` constant chain.
    pub(super) fn match_decay_softplus(
        graph: &Graph,
        session: &MatchSession<'_>,
        decay: ValueId,
        la_id: NodeId,
        io_dtype: DataType,
    ) -> OptimizerResult<Option<DecaySoftplusFold>> {
        let Some(root) = graph.value(decay).producer() else {
            return Ok(None);
        };
        for (index, pattern) in DECAY_GATES.iter().enumerate() {
            let matched = session.match_at_where(
                pattern,
                root,
                MatchOptions {
                    budget_scope: MatchBudgetScope::Root,
                    ..Default::default()
                },
                |matched| {
                    for &node in matched.nodes() {
                        let step = graph.node(node);
                        if step.has_runtime_artifact() || !step.overload.is_empty() {
                            return Ok(false);
                        }
                        if step.op_type == "Cast" {
                            if step.attr("to").and_then(Attribute::as_int)
                                != Some(io_dtype.to_onnx() as i64)
                            {
                                return Ok(false);
                            }
                        } else if !step.attributes.is_empty() {
                            return Ok(false);
                        }
                        for output in step.output_values() {
                            let consumers = graph.consumers(output);
                            if graph.value(output).dtype() != io_dtype
                                || graph.outputs().contains(&output)
                                || consumers.len() != 1
                                || (consumers[0] != la_id
                                    && !matched.nodes().contains(&consumers[0]))
                            {
                                return Ok(false);
                            }
                        }
                    }
                    for name in ["bias", "c"] {
                        let value = capture_value(matched, name)?;
                        if !graph.initializers().contains_key(&value)
                            || graph.value(value).dtype() != io_dtype
                        {
                            return Ok(false);
                        }
                    }
                    let a = capture_value(matched, "a")?;
                    let product = capture_value(matched, "product")?;
                    // The kernel indexes both constants by the decay's last
                    // axis, so fold only when the chain keeps `a`'s shape and
                    // each constant is one value per element of that axis.
                    let a_shape = graph.value(a).tensor_shape();
                    let Some(last) = a_shape.and_then(|shape| shape.last().cloned()) else {
                        return Ok(false);
                    };
                    if graph.value(decay).tensor_shape() != a_shape {
                        return Ok(false);
                    }
                    for name in ["bias", "c"] {
                        let value = capture_value(matched, name)?;
                        match graph.value(value).tensor_shape().map(Vec::as_slice) {
                            Some([dim]) if *dim == last => {}
                            _ => return Ok(false),
                        }
                    }
                    Ok(graph.value(a).dtype() == io_dtype
                        && (graph.node(root).op_type != "Cast"
                            || graph.value(product).dtype() == io_dtype))
                },
            )?;
            if let Some(matched) = matched {
                return Ok(Some(DecaySoftplusFold {
                    a: capture_value(&matched, "a")?,
                    dt_bias: capture_value(&matched, "bias")?,
                    neg_exp_a: capture_value(&matched, "c")?,
                    fuse_neg_exp: index == 1,
                    dead: matched.nodes().iter().rev().copied().collect(),
                }));
            }
        }
        Ok(None)
    }
}

impl OptimizationPass for CudaLinearAttentionGatingFusion {
    fn name(&self) -> &str {
        "CudaLinearAttentionGatingFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // Portable export retains the original gate chains. Native partitions
        // serialize the revisioned CUDA call and ORT keeps its shape schema.
        if linear_attention_gating_disabled() || ctx.requires_serializable_graph() {
            return Ok(());
        }
        let la_ids: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| Self::is_gated_delta_la(node).then_some(id))
            .collect();
        let native = matches!(self.0, CudaRewriteTarget::Standalone);
        if la_ids.is_empty() || (native && graph.opset_import(CUDA_DOMAIN).is_some_and(|v| v != 1))
        {
            return Ok(());
        }
        use nxrt_optimizer::selection::{Candidate, Selection};
        let order = graph
            .topological_order()
            .map_err(|e| OptimizerError::from(vec![e]))?;
        let mut selection = Selection::new(graph, &order);
        let mut skipped = std::collections::HashSet::new();
        let session = MatchSession::new(graph)?;
        let mut plans = Vec::new();
        for la_id in la_ids {
            let Some(la) = graph.try_node(la_id) else {
                continue;
            };
            let standard = match (la.is_default_domain(), graph.effective_opset(la)) {
                (true, Some(v @ 27..=29)) => Some(v),
                (false, Some(1)) => None,
                _ => continue,
            };
            if !gates::source_attributes(la, standard) {
                continue;
            }
            // The kernel widens every input to f32 and rounds folded gates back
            // through this storage dtype, so all folded operands must match it.
            let Some(io_dtype) = la.inputs()[0].map(|v| graph.value(v).dtype()) else {
                continue;
            };
            let beta_slot = la.inputs().get(5).copied().flatten();
            let decay_slot = la.inputs().get(4).copied().flatten();
            // A rewired gate must feed exactly the slot being rewritten; a
            // value shared with another slot keeps its producer.
            let single_use = |value: ValueId| {
                la.inputs()
                    .iter()
                    .filter(|&&input| input == Some(value))
                    .count()
                    == 1
            };
            let beta_slot = beta_slot.filter(|&value| single_use(value));
            let decay_slot = decay_slot.filter(|&value| single_use(value));
            let beta_fold = match beta_slot {
                Some(beta) => Self::match_beta_sigmoid(graph, &session, beta, la_id, io_dtype)?,
                None => None,
            };
            let decay_fold = match decay_slot {
                Some(decay) => Self::match_decay_softplus(graph, &session, decay, la_id, io_dtype)?,
                None => None,
            };
            if beta_fold.is_none() && decay_fold.is_none() {
                continue;
            }
            let flags = gates::Gates {
                beta: beta_fold.is_some(),
                decay: decay_fold.is_some(),
                log: decay_fold.as_ref().is_some_and(|f| f.fuse_neg_exp),
            };
            let mut call = la.clone();
            let mut dead = Vec::new();
            if let Some(fold) = beta_fold {
                call.set_input(5, Some(fold.raw));
                dead.push(fold.sigmoid_id);
            }
            if let Some(fold) = decay_fold {
                call.set_input(4, Some(fold.a));
                call.push_input(Some(fold.dt_bias));
                call.push_input(Some(fold.neg_exp_a));
                dead.extend(fold.dead);
            }
            // Check both targets against the same arithmetic and port contract.
            let mut wire = call.clone();
            StandaloneCudaRewrite::stamp(&mut wire, gates::OP);
            flags.write(&mut wire, standard);
            if StandaloneCudaRewrite::candidate(graph, &wire).is_none()
                || !selection.commit(
                    Candidate::new(la_id, dead.iter().copied()),
                    &mut skipped,
                    || true,
                )
            {
                continue;
            }
            if native {
                call = wire
            } else {
                call.set_runtime_artifact(Arc::new(flags))
            }
            plans.push((la_id, call, dead));
        }
        let changed = !plans.is_empty();
        if changed && native {
            graph.ensure_opset_import(CUDA_DOMAIN, 1);
        }
        for (la_id, call, dead) in plans {
            graph.replace_node(la_id, call);
            graph.remove_nodes(&dead);
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}
