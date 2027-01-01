use super::*;

/// Whether a fused RMS-norm-prologue GEMV kernel exists for `block_size`.
pub(super) fn rmsnorm_fusion_supports_block_size(block_size: i64) -> bool {
    RMSNORM_FUSION_SUPPORTED_BLOCK_SIZES.contains(&block_size)
}

/// The fused prologue/epilogue reproduce `skip_rmsnorm_f16_warp_half4`, which
/// covers the hidden size in 128-wide (`32 lanes * 4 halves`) chunks, so the
/// fusion only fires when the hidden size is a whole multiple of 128.
pub(super) const RMSNORM_FUSION_WARP_HALF4_MULTIPLE: usize = 128;

/// The **single calibrated anchor point** for the fold's M=1 hidden-size floor,
/// and the fallback used when the device is unknown. See
/// [`fusion_benefit_is_positive`] for how the live per-device floor is derived
/// from this one measurement rather than applied globally (#1421).
///
/// Expressed as ten [`RMSNORM_FUSION_WARP_HALF4_MULTIPLE`]-wide reduction chunks
/// (`10 * 128 == 1280`): on the calibration device the measured M=1 throughput
/// crossover sits between a hidden of seven chunks (896, which regressed) and
/// twelve chunks (1536, which won), so the anchor is the granularity-aligned
/// midpoint. It is a property of the kernel's 128-lane reduction, never of any
/// model.
///
/// **Regime this anchor was measured in** ("a tuning constant should carry the
/// regime it was calibrated in"):
/// * **What was varied:** hidden width (896 vs 1536).
/// * **What was held fixed:** **M=1 single-stream** decode, greedy, one following
///   GEMV, on an **H200** (`sm_90`, 132 SMs), commit `05e1fd10`.
/// * **Workload shape:** resident (not streaming) decode, M=1.
///
/// Two facts make a *global* 1280 the wrong default outside that regime, and both
/// are handled by [`fusion_benefit_is_positive`] instead of here:
/// * **Batch.** At **M>=2** the fold makes the gate/up node capture-safe and
///   collapses the batch-decode CUDA-graph segmentation (25 -> 1 segments),
///   saving ~20 ms/step — dwarfing the M=1 prologue cost. This is a *structural*
///   win independent of hidden width. It changes the fp16 reduction order (not
///   bit-identical — see [`CudaSkipRmsNormMatMulFusion`]) but preserves greedy
///   tokens except at rare argmax near-ties. The optimizer cannot see M
///   (the decode graph is shared across all batch sizes; batch dims are
///   symbolic), so M cannot gate the fold per-step — see the note in
///   [`fusion_benefit_is_positive`].
/// * **Device.** The M=1 cost is hardware-dependent: on an RTX 4060 (`sm_89`,
///   24 SMs) the same hidden-896 fold measured neutral-to-faster, not a
///   regression, because a small GPU has far less parallel slack to make the
///   standalone norm "almost free". The live floor is therefore *derived from SM
///   count*, anchored on this H200 point.
pub(super) const RMSNORM_FUSION_MIN_HIDDEN: usize = 10 * RMSNORM_FUSION_WARP_HALF4_MULTIPLE;

/// SM count of the device the [`RMSNORM_FUSION_MIN_HIDDEN`] anchor was calibrated
/// on (H200, `sm_90`, 132 streaming multiprocessors). The derived per-device
/// floor scales linearly from this `(sm_count, floor)` anchor.
pub(super) const RMSNORM_FUSION_ANCHOR_SM_COUNT: u32 = 132;

/// Derive the M=1 fold hidden-size floor for a device from its SM count, anchored
/// on the one calibrated point ([`RMSNORM_FUSION_MIN_HIDDEN`] on
/// [`RMSNORM_FUSION_ANCHOR_SM_COUNT`] SMs).
///
/// **Physics (from [`fusion_benefit_is_positive`]'s cost model):** the fold's
/// only M=1 downside is the added serialized single-warp prologue latency; its
/// upside is eliminating the standalone norm launch, which is "almost free"
/// exactly to the extent the device has parallel slack to absorb it. That slack
/// scales with the number of SMs, so the hidden width at which the upside
/// overtakes the fixed downside — the crossover floor — scales with SM count:
/// more SMs make the standalone norm cheaper to keep, pushing the floor up.
///
/// This is a **one-point anchor plus a proportionality**, not a two-point fit:
/// the slope is fixed by the single H200 calibration, and the RTX 4060 point only
/// *corroborates* it (24 SMs → `round(10 * 24 / 132) = 2` chunks = 256, so
/// hidden 896 folds — consistent with the measured neutral-to-faster there). The
/// result is rounded to whole 128-wide chunks (the fold only fires on 128
/// multiples anyway) and clamped to at least one chunk (a device with very few
/// SMs folds essentially always). An unseen device gets a floor from its own SM
/// count — a big datacenter part inherits the protective H200-class floor, a
/// small edge part folds aggressively — with no per-device table.
pub(super) fn derived_min_hidden(sm_count: u32) -> usize {
    let sm_count = sm_count.max(1);
    let anchor_chunks = (RMSNORM_FUSION_MIN_HIDDEN / RMSNORM_FUSION_WARP_HALF4_MULTIPLE) as u64;
    let anchor_sm = u64::from(RMSNORM_FUSION_ANCHOR_SM_COUNT);
    // Round-nearest so the anchor reproduces itself exactly (132 SM -> 10 chunks).
    let chunks = (anchor_chunks * u64::from(sm_count) + anchor_sm / 2) / anchor_sm;
    (chunks.max(1) as usize) * RMSNORM_FUSION_WARP_HALF4_MULTIPLE
}

/// Decide whether folding a `SkipSimplifiedLayerNormalization` into its following
/// GEMV(s) is projected to be a net win, purely from the kernel's own cost model
/// (no model identity, no per-model constants).
///
/// The fused prologue reproduces `skip_rmsnorm_f16_warp_half4`: a **single warp**
/// reduces the whole hidden vector (`norm_size / 128` half4 chunks) while the
/// block's other warps idle at a `__syncthreads`, and then the standard int4 dot
/// runs. Folding therefore trades one fully parallel, CUDA-graph-captured (so
/// ~free-to-launch) standalone reduction for a serialized single-warp reduction
/// that is **re-executed once per following GEMV** — the normalized activation is
/// never materialized to be shared, so a fan-out re-runs the reduction in every
/// branch.
///
/// The benefit (the eliminated standalone kernel) grows with the hidden width and
/// with how memory bound the model is, while on a tiny decoder the standalone
/// norm is already almost free under decode graph capture and the added serial
/// prologue latency dominates. Measured throughput bears this out: the fusion
/// regresses at a hidden of 896 but wins from 1536 upward *on the H200 anchor*,
/// so the gate keeps the standalone norm whenever `norm_size` is below the
/// floor derived for `device` by [`derived_min_hidden`].
///
/// **The floor is now per-device, derived from SM count** ([`derived_min_hidden`]),
/// rather than the historical global 1280. Rationale, and what each axis buys:
/// * **Device-aware (derived).** The M=1 downside is a fixed serialized-prologue
///   latency; the upside — eliminating the standalone norm — is only "almost
///   free" in proportion to the device's parallel slack (∝ SM count). So the
///   crossover floor scales with SM count, anchored on the one H200 calibration.
///   A small GPU (few SMs) gets a low floor and folds aggressively; a large GPU
///   keeps the protective H200-class floor at M=1. This also *captures the M>=2
///   structural win by default on small/edge GPUs*, which is where batching small
///   models is most common.
/// * **Batch-aware — as far as the optimizer can be.** At M>=2 the fold is a
///   large, *structural* win (segmentation 25 -> 1; a reduction-order change,
///   not bit-identical), independent of hidden width. Ideally M>=2 would fold
///   unconditionally. **But the
///   optimizer does not know M**: this pass runs once at model-load on a decode
///   graph whose batch dimension is symbolic and shared across every batch size,
///   so there is no per-step M to test here. Plumbing M would require a
///   deployment-wide "batched decode expected" hint threaded from session config
///   → EP → [`cuda_optimization_passes`] into this pass, and even then it would
///   be a build-time hint, not a per-step value. Until such a hint exists, the
///   SM-derived floor covers the common small-GPU batch case but remains
///   conservative for batched small models on large GPUs.
///
/// The `fanout`/`following_min_n` signals are accepted for completeness but the
/// hidden floor is the decisive term. `device == None` (device unknown, e.g. in
/// unit tests) falls back to [`RMSNORM_FUSION_MIN_HIDDEN`], reproducing the
/// historical global behavior.
pub(super) fn fusion_benefit_is_positive(
    norm_size: usize,
    _fanout: usize,
    _following_min_n: usize,
    device: Option<CudaDeviceCapabilities>,
) -> bool {
    let floor = device
        .map(|caps| derived_min_hidden(caps.multiprocessor_count()))
        .unwrap_or(RMSNORM_FUSION_MIN_HIDDEN);
    norm_size >= floor
}

/// Fold a `SkipSimplifiedLayerNormalization` (the standalone `skip_rmsnorm`
/// kernel — the single largest consumer of decode GPU time) into its two
/// neighbouring `MatMulNBits` GEMVs, deleting the separate normalization launch.
///
/// This is a purely topological rewrite driven by tensor roles, never by model
/// identity. It matches a `SkipSimplifiedLayerNormalization` whose:
/// * residual output (`input + skip`) is produced entirely by folding into the
///   **preceding** GEMV's bias-slot epilogue — the preceding GEMV must be a
///   plain int4/fp16 `MatMulNBits` whose only consumer is this norm, so it can
///   emit the byte-identical residual sum (`fp16(fp16(acc) + residual)` ==
///   `skip_rmsnorm`'s `__hadd2(input, skip)`); and
/// * normalized output feeds only prologue-capable **following** GEMVs (general
///   int4/fp16 `MatMulNBits`, `K <= N` so the general — not down — variant is
///   selected), which absorb the RMS normalization into an in-kernel prologue.
///
/// The fusion is gated on exactly the conditions under which the standalone norm
/// uses `skip_rmsnorm_f16_warp_half4` (dense skip, fp16 input/gamma, no norm
/// bias, hidden % 128 == 0). The residual epilogue is bit-identical
/// (`fp16(fp16(acc) + residual)` == `skip_rmsnorm`'s `__hadd2`), but folding the
/// RMS normalization into the following GEMV's prologue **changes the fp16
/// reduction order, so the fused result is not bit-for-bit identical** to the
/// standalone norm — at a greedy-argmax near-tie it can flip a token. This was
/// long claimed to be byte-identical; it is not, and that claim had never been
/// checked. Measured on qwen0.5B (hidden 896): 1 of 6 sampled prompts flipped one
/// token (at index 49, a 0.0156-nats gap between the top-2 logits). A CPU-EP
/// full-prefill oracle over the 60-token prefix put the *folded* token (`448`)
/// closer to the high-precision reference than the unfused one (`304`) — i.e. the
/// reorder rounded toward the more accurate result, not away from it, so this is
/// a reduction-order effect, not a fusion bug. Any other shape safely keeps the
/// standalone norm.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CudaSkipRmsNormMatMulFusion {
    pub(super) native: bool,
    /// Device capabilities used to derive the batch-agnostic hidden-size floor
    /// (see [`fusion_benefit_is_positive`]). `None` means "device unknown" — the
    /// pass then falls back to the H200-calibrated [`RMSNORM_FUSION_MIN_HIDDEN`],
    /// reproducing the historical global behavior (used by the unit tests and any
    /// non-provider construction path).
    pub(super) device: Option<CudaDeviceCapabilities>,
}

impl CudaSkipRmsNormMatMulFusion {
    /// Construct the pass for a specific device (or `None` when the device is
    /// unknown). The provider passes `Some(runtime.capabilities())` so the fold
    /// floor is derived from this GPU's SM count rather than a global constant.
    #[cfg(test)]
    pub(super) fn for_device(device: Option<CudaDeviceCapabilities>) -> Self {
        Self {
            device,
            native: false,
        }
    }
}

pub(super) struct SkipRmsNormPlan {
    pub(super) skip_id: NodeId,
    /// Present when folding a standard-ONNX `Add(a, b) → RMSNormalization` /
    /// `SimplifiedLayerNormalization` seam; `None` for legacy
    /// `com.microsoft::SkipSimplifiedLayerNormalization`.
    pub(super) add_id: Option<NodeId>,
    pub(super) preceding_id: NodeId,
    pub(super) preceding_out: ValueId,
    pub(super) residual: ValueId,
    pub(super) gamma: ValueId,
    pub(super) epsilon: f32,
    pub(super) normalized_out: ValueId,
    pub(super) sum_out: Option<ValueId>,
    pub(super) following_ids: Vec<NodeId>,
}

impl SkipRmsNormPlan {
    pub(super) fn preceding(&self, g: &Graph, residual: ValueId, native: bool) -> Node {
        let mut n = g.node(self.preceding_id).clone();
        n.resize_inputs(6, None);
        n.set_input(5, Some(residual));
        if native {
            projection::stamp(&mut n, true, None)
        } else {
            ProjectionArithmetic {
                post: true,
                ..Default::default()
            }
            .attach(&mut n);
        }
        n
    }

    pub(super) fn following(&self, g: &Graph, id: NodeId, native: bool) -> Node {
        let mut n = g.node(id).clone();
        n.set_input(0, Some(self.preceding_out));
        // Gate/up reserves slot 5 for gamma, including asymmetric calls
        // with both zero points after it. A single projection uses slot 6.
        let slot = if paired(&n) { 5 } else { 6 };
        while n.inputs().len() <= slot {
            n.push_input(None)
        }
        n.set_input(slot, Some(self.gamma));
        if native_pair(&n) {
            n.attributes
                .insert("epsilon".into(), Attribute::Float(self.epsilon));
        } else if native {
            let post = projection::native(&n);
            projection::stamp(&mut n, post, Some(self.epsilon));
        } else {
            ProjectionArithmetic {
                epsilon: Some(self.epsilon),
                ..ProjectionArithmetic::read(&n)
            }
            .attach(&mut n);
        }
        n
    }

    pub(super) fn admits_native(&self, g: &Graph) -> bool {
        StandaloneCudaRewrite::candidate(g, &self.preceding(g, self.residual, true)).is_some()
            && self.following_ids.iter().all(|&id| {
                StandaloneCudaRewrite::candidate(g, &self.following(g, id, true)).is_some()
            })
    }
}

impl OptimizationPass for CudaSkipRmsNormMatMulFusion {
    fn name(&self) -> &str {
        "CudaSkipRmsNormMatMulFusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> OptimizerResult<()> {
        // These folds attach CUDA-only rounding or gamma metadata.
        if ctx.requires_serializable_graph() {
            return Ok(());
        }
        if self.native && graph.opset_import(CUDA_DOMAIN).is_some_and(|v| v != 1) {
            return Ok(());
        }
        let projections: std::collections::HashSet<NodeId> = {
            let session = MatchSession::new(graph)?;
            session
                .find_matches(
                    &QUANTIZED_PROJECTION,
                    MatchOptions {
                        budget_scope: MatchBudgetScope::Root,
                        ..Default::default()
                    },
                )?
                .into_iter()
                .map(|matched| matched.nodes()[0])
                .filter(|&id| supported_projection_revision(graph, id))
                .collect()
        };
        let norm_nodes: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                let is_skip = node.op_type == "SkipSimplifiedLayerNormalization"
                    && node.domain() == MICROSOFT_DOMAIN;
                let is_std_rms = node.is_default_domain()
                    && matches!(
                        node.op_type.as_str(),
                        "RMSNormalization" | "SimplifiedLayerNormalization"
                    );
                (is_skip || is_std_rms || is_narrow_rms(graph, node)).then_some(id)
            })
            .collect();

        let captured = collect_captured_values(graph);
        let mut plans: Vec<SkipRmsNormPlan> = Vec::new();
        if norm_nodes.is_empty() {
            return Ok(());
        }
        use nxrt_optimizer::selection::{Candidate, Selection};
        let order = graph
            .topological_order()
            .map_err(|e| OptimizerError::from(vec![e]))?;
        let mut selection = Selection::new(graph, &order);
        let mut skipped = std::collections::HashSet::new();
        for norm_id in norm_nodes {
            if let Some(plan) = self.plan_fusion(graph, norm_id, &projections, &captured) {
                if self.native && !plan.admits_native(graph) {
                    continue;
                }
                // The residual becomes available at the Add (or SkipRMS).
                // Reserve all following launches atomically, including a
                // separate normalization when the source used two nodes.
                let sum = Candidate::new(plan.add_id.unwrap_or(plan.skip_id), [plan.preceding_id]);
                let launches = plan
                    .add_id
                    .map(|_| plan.skip_id)
                    .into_iter()
                    .chain(plan.following_ids.iter().copied())
                    .map(|id| Candidate::new(id, []));
                if !selection.commit_group(std::iter::once(sum).chain(launches), &mut skipped) {
                    continue;
                }
                plans.push(plan);
            }
        }

        let changed = !plans.is_empty();
        if changed && self.native {
            graph.ensure_opset_import(CUDA_DOMAIN, 1);
        }
        // Chained decoder blocks share values across plans: one block's norm
        // residual sum (`sum_out`) is the *next* block's norm residual (`skip`)
        // input. Applying a plan rewires and garbage-collects that `sum_out`, so
        // a later plan that captured it as its `residual` would reference a
        // deleted value. Track every rewiring here and resolve each plan's
        // residual through it at apply time, following redirect chains.
        let mut value_redirects: std::collections::HashMap<ValueId, ValueId> =
            std::collections::HashMap::new();
        let resolve = |redirects: &std::collections::HashMap<ValueId, ValueId>,
                       mut value: ValueId| {
            while let Some(&next) = redirects.get(&value) {
                if next == value {
                    break;
                }
                value = next;
            }
            value
        };
        for plan in plans {
            let residual = resolve(&value_redirects, plan.residual);

            // 1. Rewire the norm's outputs onto the preceding GEMV output, which
            //    the residual epilogue now makes hold the byte-identical residual
            //    sum. The following GEMVs then normalize it in their prologue.
            graph.replace_all_uses(plan.normalized_out, plan.preceding_out);
            value_redirects.insert(plan.normalized_out, plan.preceding_out);
            if let Some(sum_out) = plan.sum_out {
                graph.replace_all_uses(sum_out, plan.preceding_out);
                value_redirects.insert(sum_out, plan.preceding_out);
            }

            for &id in &plan.following_ids {
                graph.replace_node(id, plan.following(graph, id, self.native));
            }
            graph.replace_node(
                plan.preceding_id,
                plan.preceding(graph, residual, self.native),
            );
            graph.remove_node(plan.skip_id);
            if let Some(add_id) = plan.add_id {
                graph.remove_node(add_id);
            }
        }

        if changed {
            graph.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

impl CudaSkipRmsNormMatMulFusion {
    pub(super) fn plan_fusion(
        &self,
        graph: &Graph,
        skip_id: NodeId,
        projections: &std::collections::HashSet<NodeId>,
        captured: &std::collections::HashSet<ValueId>,
    ) -> Option<SkipRmsNormPlan> {
        let skip = graph.try_node(skip_id)?;
        let (add_id, input_value, skip_value, gamma, normalized_out, sum_out) = if skip.op_type
            == "SkipSimplifiedLayerNormalization"
            && skip.domain() == MICROSOFT_DOMAIN
        {
            // Inputs: [input, skip, gamma, (bias)]. A norm bias would break the
            // warp_half4 byte-identity contract, so require it absent.
            if skip.inputs().len() < 3 {
                return None;
            }
            let input_value = skip.inputs()[0]?;
            let skip_value = skip.inputs()[1]?;
            let gamma = skip.inputs()[2]?;
            if skip.inputs().get(3).copied().flatten().is_some() {
                return None;
            }
            // Outputs: [normalized, mean, inv_std, residual_sum]. mean/inv_std must
            // be unused (the fused path does not compute stats).
            let normalized_out = skip.outputs().first().copied().flatten()?;
            for stat in skip.outputs().iter().skip(1).take(2) {
                let Some(stat) = *stat else { continue };
                if !graph.consumers(stat).is_empty()
                    || graph.value(stat).is_graph_output()
                    || captured.contains(&stat)
                {
                    return None;
                }
            }
            let sum_out = skip.outputs().get(3).copied().flatten();
            (
                None,
                input_value,
                skip_value,
                gamma,
                normalized_out,
                sum_out,
            )
        } else {
            // Standard-ONNX `Add(input, skip) → RMSNormalization` /
            // `SimplifiedLayerNormalization` seam.
            if !(skip.is_default_domain() || is_narrow_rms(graph, skip))
                || !skip.overload.is_empty()
                || skip.has_runtime_artifact()
                || skip.outputs().len() != 1
                || skip.inputs().len() != 2
            {
                return None;
            }
            if let Some(attr) = skip.attr("stash_type")
                && attr.as_int() != Some(1)
            {
                return None;
            }
            let sum_val = skip.inputs()[0]?;
            let gamma = skip.inputs()[1]?;
            let normalized_out = skip.outputs()[0]?;
            let add_node_id = graph.value(sum_val).producer()?;
            let add = graph.try_node(add_node_id)?;
            if !add.is_default_domain()
                || add.op_type != "Add"
                || !add.overload.is_empty()
                || add.has_runtime_artifact()
                || !add.attributes.is_empty()
            {
                return None;
            }
            let [Some(a), Some(b)] = add.inputs() else {
                return None;
            };
            if add.outputs() != [Some(sum_val)] {
                return None;
            }
            let rank = graph.value(sum_val).shape().len();
            if rank == 0 {
                return None;
            }
            if let Some(attr) = skip.attr("axis") {
                let axis = attr.as_int()?;
                if axis != -1 && axis != (rank - 1) as i64 {
                    return None;
                }
            }
            (
                Some(add_node_id),
                *a,
                *b,
                gamma,
                normalized_out,
                Some(sum_val),
            )
        };

        if graph.value(normalized_out).is_graph_output()
            || captured.contains(&normalized_out)
            || graph.consumers(normalized_out).iter().any(|&id| {
                let node = graph.node(id);
                StandaloneCudaRewrite::matches(node)
                    && !native_pair(node)
                    && !projection::native(node)
            })
        {
            return None;
        }
        if let Some(sum_out) = sum_out
            && (graph.value(sum_out).is_graph_output()
                || captured.contains(&sum_out)
                || StandaloneCudaRewrite::protects_uses_of(graph, sum_out))
        {
            return None;
        }

        // Gate on the standalone warp_half4 conditions for byte-identity:
        // fp16 input/skip, dense skip (identical shapes), hidden % 128 == 0.
        // Gamma may be fp16 OR fp32 — it is only a final multiplicand (never in
        // the fp32 variance accumulation), so an fp32 gamma (e.g. Phi-4-mini)
        // is numerically safe and the fused kernel reads it at full precision.
        let input_meta = graph.value(input_value);
        let skip_meta = graph.value(skip_value);
        let gamma_meta = graph.value(gamma);
        if input_meta.dtype() != DataType::Float16
            || skip_meta.dtype() != DataType::Float16
            || (gamma_meta.dtype() != DataType::Float16 && gamma_meta.dtype() != DataType::Float32)
        {
            return None;
        }
        if input_meta.shape() != skip_meta.shape() {
            return None;
        }
        // Only the hidden (last) dimension must be static; batch/sequence dims
        // stay symbolic in the shared decode/prefill graph, so requiring the
        // whole shape static would (wrongly) never fire.
        let norm_size = input_meta.shape().last()?.as_static()?;
        if norm_size == 0 || !norm_size.is_multiple_of(RMSNORM_FUSION_WARP_HALF4_MULTIPLE) {
            return None;
        }
        let gamma_dims = nxrt_ir::as_static_shape(gamma_meta.shape())?;
        if gamma_dims != [norm_size] {
            return None;
        }

        // Identify which data input is produced by a fusable preceding GEMV; the
        // other is the residual.
        let input_probe =
            self.preceding_gemv_attributed(graph, input_value, norm_size, projections);
        let skip_probe = self.preceding_gemv_attributed(graph, skip_value, norm_size, projections);
        tracing::debug!(
            norm = graph.try_node(skip_id).map_or("<unnamed>", |n| n.name.as_str()),
            input = ?input_probe,
            skip = ?skip_probe,
            "CUDA RMSNorm projection fusion eligibility"
        );
        let (preceding_id, preceding_out, residual) = match (input_probe, skip_probe) {
            (Ok(preceding), Err(_)) => (preceding, input_value, skip_value),
            (Err(_), Ok(preceding)) => (preceding, skip_value, input_value),
            _ => return None,
        };
        if graph.value(residual).dtype() != DataType::Float16 || captured.contains(&preceding_out) {
            return None;
        }

        // The normalized output must feed at least one, and only, prologue-capable
        // following GEMV(s), strictly and exclusively in activation input slot 0
        // (never as bias or any other slot).
        let following_ids = graph.consumers(normalized_out);
        if following_ids.is_empty() {
            return None;
        }
        for following_id in &following_ids {
            let following = graph.node(*following_id);
            if following.inputs().first().copied().flatten() != Some(normalized_out)
                || following.inputs()[1..].contains(&Some(normalized_out))
            {
                return None;
            }
            if !self.following_gemv_is_fusable(graph, *following_id, projections) {
                let n = graph.node(*following_id);
                tracing::debug!(
                    op = n.op_type.as_str(),
                    node = n.name.as_str(),
                    inputs = n.input_values().count(),
                    k = ?n.attr("K").and_then(Attribute::as_int),
                    n = ?n.attr("N").and_then(Attribute::as_int),
                    "CUDA RMSNorm projection fusion declined: consuming GEMV cannot fuse the prologue"
                );
                return None;
            }
        }
        // A following GEMV must not also be the preceding GEMV (no self-fusion).
        if following_ids.contains(&preceding_id) {
            return None;
        }

        // Size-floor gate: skip the fusion (keep the standalone norm) when the
        // projected benefit is negative — see [`fusion_benefit_is_positive`].
        let following_min_n = following_ids
            .iter()
            .filter_map(|id| graph.node(*id).attr("N").and_then(Attribute::as_int))
            .min()
            .unwrap_or(0)
            .max(0) as usize;
        if !fusion_benefit_is_positive(norm_size, following_ids.len(), following_min_n, self.device)
        {
            return None;
        }

        let epsilon = skip
            .attr("epsilon")
            .and_then(Attribute::as_float)
            .unwrap_or(1e-5);

        Some(SkipRmsNormPlan {
            skip_id,
            add_id,
            preceding_id,
            preceding_out,
            residual,
            gamma,
            epsilon,
            normalized_out,
            sum_out,
            following_ids,
        })
    }

    /// A preceding GEMV is fusable when it is an int4/fp16 `MatMulNBits` with an
    /// optional asymmetric zero point (no group index or existing bias), its
    /// only consumer is the norm, it is not a graph output, and its output width
    /// equals the hidden size (so the residual add is well-shaped).
    /// Retain the decline reason for diagnostics.
    ///
    /// The reasons are what turns "half the norms do not fold" into an
    /// actionable finding: inferring them from the pre-optimization graph is
    /// guesswork, because several of these predicates depend on what earlier
    /// passes already did to the producer.
    pub(super) fn preceding_gemv_attributed(
        &self,
        graph: &Graph,
        value: ValueId,
        norm_size: usize,
        projections: &std::collections::HashSet<NodeId>,
    ) -> Result<NodeId, &'static str> {
        let producer = graph
            .try_value(value)
            .and_then(|v| v.producer())
            .ok_or("no producer")?;
        let node = graph.try_node(producer).ok_or("producer missing")?;
        if !projections.contains(&producer) {
            return Err("producer is not a supported MatMulNBits");
        }
        if paired(node) {
            return Err("producer already carries the gate/up SwiGLU fusion");
        }
        if ProjectionArithmetic::read(node).epsilon.is_some() {
            return Err("producer already carries an RMSNorm prologue");
        }
        // A/B/scales with an optional asymmetric zero point (slot 3); no group
        // index (slot 4) or pre-existing bias (slot 5), which the residual fold
        // reuses.
        let value_count = node.input_values().count();
        if !matches!(node.inputs(), [Some(_), Some(_), Some(_), ..])
            || !(value_count == 3 || value_count == 4)
        {
            return Err("producer is not the A/B/scales(+zero-points) form");
        }
        if node.inputs().iter().skip(4).any(Option::is_some) {
            return Err("producer has a group index or pre-existing bias");
        }
        // A present zero point (slot 3) must be uint8.
        if let Some(zero_points) = node.inputs().get(3).copied().flatten()
            && graph.try_value(zero_points).map(|value| value.dtype()) != Some(DataType::Uint8)
        {
            return Err("producer zero-points are not uint8");
        }
        if !self.is_fusable_bits_fp16_matmul(graph, node) {
            return Err("producer is not a fusable int4/int8 fp16 GEMV");
        }
        if node.attr("N").and_then(Attribute::as_int).ok_or("no N")? as usize != norm_size {
            return Err("producer N does not equal the hidden size");
        }
        if graph.consumers(value).len() != 1 {
            return Err("producer output has more than one consumer");
        }
        if graph.value(value).is_graph_output() {
            return Err("producer output is a graph output");
        }
        Ok(producer)
    }

    /// A following GEMV is prologue-capable when it is a general int4/int8 fp16
    /// `MatMulNBits` (an optional asymmetric zero point and/or bias allowed, no
    /// group index), with `K <= N` so the general — not the tall-skinny down —
    /// variant runs.
    pub(super) fn following_gemv_is_fusable(
        &self,
        graph: &Graph,
        id: NodeId,
        projections: &std::collections::HashSet<NodeId>,
    ) -> bool {
        let Some(node) = graph.try_node(id) else {
            return false;
        };
        let typed_pair = native_pair(node) && StandaloneCudaRewrite::selected(graph, node);
        let typed_bias = self.native
            && projection::native(node)
            && node.inputs().len() == 6
            && StandaloneCudaRewrite::selected(graph, node);
        if !projections.contains(&id) && !typed_pair && !typed_bias {
            return false;
        }
        // A node that already carries the RMS prologue cannot take a second one.
        if ProjectionArithmetic::read(node).epsilon.is_some() {
            return false;
        }
        if !self.is_fusable_bits_fp16_matmul(graph, node) {
            return false;
        }
        let (Some(k), Some(n)) = (
            node.attr("K").and_then(Attribute::as_int),
            node.attr("N").and_then(Attribute::as_int),
        ) else {
            return false;
        };
        // A paired gate/up SwiGLU node (from CudaGateUpSwiGluFusion) folds the
        // fan-out-2 post-attention norm into a single kernel that reduces once
        // for both projections. Its inputs are [x, W_gate, scales_gate, W_up,
        // scales_up] for symmetric weights, or those five plus a reserved gamma
        // slot and both projections' zero points for asymmetric weights; the up
        // scales at slot 4 are legitimate, so the plain zero-point/group-index
        // slot checks below do not apply.
        if paired(node) {
            let value_count = node.input_values().count();
            return (value_count == 5 || value_count == 7) && k <= n;
        }
        // An optional asymmetric zero point (slot 3, uint8) is allowed — the
        // fused GEMVs dequant it exactly as the non-fused path. No group index
        // (slot 4), no pre-existing gamma (slot 6); an optional bias (slot 5) is
        // allowed.
        if let Some(zero_points) = node.inputs().get(3).copied().flatten()
            && graph.try_value(zero_points).map(|value| value.dtype()) != Some(DataType::Uint8)
        {
            return false;
        }
        if node.inputs().get(4).copied().flatten().is_some()
            || node.inputs().get(6).copied().flatten().is_some()
        {
            return false;
        }
        // Keep the general scales_f16 entry: the down variant is chosen when
        // K > N, and it has no normalization prologue.
        k <= n
    }

    /// Shared block-quantization + fp16-scales checks for the fused GEMVs. Admits
    /// both int4 (packed nibble) and int8 (one byte per weight) MatMulNBits: the
    /// fused decode GEMVs and prefill GEMM implement both layouts, keyed off the
    /// `bits` attribute — never a model name.
    pub(super) fn is_fusable_bits_fp16_matmul(&self, graph: &Graph, node: &nxrt_ir::Node) -> bool {
        if !RMSNORM_FUSION_SUPPORTED_BITS
            .contains(&node.attr("bits").and_then(Attribute::as_int).unwrap_or(4))
        {
            return false;
        }
        if !node
            .attr("block_size")
            .and_then(Attribute::as_int)
            .is_some_and(rmsnorm_fusion_supports_block_size)
        {
            return false;
        }
        // Scales (input 2) must be fp16 so the general scales_f16 kernel runs.
        let Some(scales) = node.inputs().get(2).copied().flatten() else {
            return false;
        };
        graph
            .try_value(scales)
            .is_some_and(|value| value.dtype() == DataType::Float16)
    }
}
