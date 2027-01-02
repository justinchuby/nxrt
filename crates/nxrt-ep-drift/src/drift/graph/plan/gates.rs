use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) permuted_gates: HashMap<NodeId, fixed::PermutedGate>,
    pub(super) rotary_layouts: HashMap<NodeId, fixed::rotary::Rotary>,
    pub(super) gated_norms: HashMap<NodeId, GatedRms>,
    pub(super) packed_swiglu_pairs: HashMap<NodeId, PackedSwiGluPair>,
    pub(super) rotary_rms_pairs: HashMap<NodeId, fixed::rotary::Paired>,
}

impl Layout<'_> {
    pub(in crate::drift::graph) fn configure_attention(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
    ) {
        self.bounded_decode_keys =
            crate::attention::bounded_decode_keys(device_info.max_workgroup_bytes);
        self.parallel_mask_bounds = self.subgroup
            && self.bounded_decode_keys > 1024
            && crate::drift::builder::supports_x(device_info, 32);
        self.fused_visibility_bound =
            self.parallel_mask_bounds && crate::drift::builder::supports_x(device_info, 128);
    }
}

impl Discovery<'_> {
    pub(super) fn gates(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let subgroup = self.layout.subgroup;
        for node in graph.nodes().values() {
            if let Some((op, consumed)) = permuted_sigmoid_gate(graph, &self.layout.matcher, node)
                && self.layout.selection.commit(
                    selection::Candidate::new(node.id(), consumed),
                    &mut self.layout.skipped_views,
                    || enabled!(DriftPermutedGate, api),
                )
            {
                // A later RMS upgrade may absorb this gate. Count only the
                // final emitted kernel, never this provisional reservation.
                self.gate.permuted_gates.insert(node.id(), op);
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for matched in self
                .layout
                .matcher
                .find_matches(&ROUTER_PROJECTION_PATTERN, closed_options())
                .map_err(|error| invalid(format!("matching router projection patterns: {error}")))?
            {
                if let Some((topk_id, router)) = router_projection(graph, &matched) {
                    if !self.layout.selection.commit(
                        selection::Candidate::new(topk_id, router.skipped)
                            .publish([router.weights, router.indices]),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftRouter, api),
                    ) {
                        continue;
                    }
                    self.expert.routers.insert(topk_id, router);
                }
            }
        }
        if subgroup {
            for node in graph.nodes().values() {
                if let Some((tail, skipped)) = crate::drift::stream_writeback::projection_tail(
                    graph,
                    &self.layout.matcher,
                    node,
                ) && tail.supports(device_info)
                {
                    if !admit!(
                        DriftStreamTail,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        node.id(),
                        skipped.iter().copied()
                    ) {
                        continue;
                    }
                    self.state.stream_tails.insert(node.id(), tail);
                }
            }
            // Fuse `StreamProjectionSlices` directly into its sole
            // `ProjectionTail` (`normalized` input) and `StreamWriteback`
            // (`gate` input) consumers when neither output is observable.
            let mut tail_by_x: HashMap<ValueId, NodeId> = HashMap::new();
            for (&tail_id, tail) in &self.state.stream_tails {
                tail_by_x.insert(tail.x, tail_id);
            }
            for node in graph.nodes().values() {
                if self.layout.skipped_views.contains(&node.id())
                    || !dense_call(
                        graph,
                        node,
                        crate::drift::stream_writeback::PROJECTION_SLICES_OP,
                    )
                {
                    continue;
                }
                let ([Some(src)], [Some(norm), Some(gate)]) = (node.inputs(), node.outputs())
                else {
                    continue;
                };
                if graph.outputs().contains(norm) || graph.outputs().contains(gate) {
                    continue;
                }
                let Some(&tail_id) = tail_by_x.get(norm) else {
                    continue;
                };
                if graph.uses(*norm).len() != 1 {
                    continue;
                }
                let gate_uses = graph.uses(*gate);
                let [(wb_id, 2)] = gate_uses.as_slice() else {
                    continue;
                };
                let wb = graph.node(*wb_id);
                if self.layout.skipped_views.contains(wb_id)
                    || !dense_call(graph, wb, crate::drift::stream_writeback::OP)
                {
                    continue;
                }
                let Some(wb_out) = wb.outputs().first().copied().flatten() else {
                    continue;
                };
                let Ok(wb_tensor) = tensor(graph, wb_out) else {
                    continue;
                };
                let [1, 1, rows, _] = wb_tensor.shape() else {
                    continue;
                };
                let Ok(norm_tensor) = tensor(graph, *norm) else {
                    continue;
                };
                let [1, 1, norm_rows, norm_channels] = norm_tensor.shape() else {
                    continue;
                };
                // Standalone slices may ignore trailing columns. Both fused
                // consumers expect the four gates to end each source row.
                let Ok(source) = tensor(graph, *src) else {
                    continue;
                };
                let Some(width) = norm_channels.checked_add(4) else {
                    continue;
                };
                if rows != norm_rows || source.shape() != [1, 1, rows, width] {
                    continue;
                }
                let Some(divisor_bits) = node
                    .attr("divisor_bits")
                    .and_then(|v| v.as_int())
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    continue;
                };
                let Some(multiplier_bits) = node
                    .attr("multiplier_bits")
                    .and_then(|v| v.as_int())
                    .and_then(|v| u32::try_from(v).ok())
                else {
                    continue;
                };
                let swish = node.attr("swish").and_then(|v| v.as_int()) == Some(1);
                if let Some(tail) = self.state.stream_tails.get_mut(&tail_id) {
                    if !self.layout.selection.redirect(
                        node.id(),
                        [tail_id, *wb_id],
                        &mut self.layout.skipped_views,
                        || dispatch!(DriftWritebackGate, api),
                    ) {
                        continue;
                    }
                    tail.x = *src;
                    tail.input_epilogue = Some((divisor_bits, swish));
                    self.state.fused_writeback_gates.insert(
                        *wb_id,
                        (*src, norm_channels / 4, divisor_bits, multiplier_bits),
                    );
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-fused-stream-slices count={}",
                    self.state.fused_writeback_gates.len()
                );
            }
        }
        let allow_rms_rotary = subgroup && crate::drift::builder::supports_x(device_info, 32);
        self.gate.rotary_layouts = fixed::rotary::discover(
            graph,
            &self.layout.matcher,
            allow_rms_rotary,
            &mut self.layout.selection,
            &mut self.layout.skipped_views,
            |_| enabled!(DriftRotaryLayout, api),
        );
        if graph_timer().is_some() {
            eprintln!(
                "drift-rotary-layouts total={} fused_rms={}",
                self.gate.rotary_layouts.len(),
                self.gate
                    .rotary_layouts
                    .values()
                    .filter(|op| op.scale.is_some())
                    .count()
            );
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for node in graph.nodes().values() {
                if let Some((fusion, _, slices)) = gated_candidate(
                    graph,
                    &self.layout.matcher,
                    node,
                    self.gate.permuted_gates.get(&node.id()),
                    &self.layout.skipped_views,
                ) {
                    // The smaller permuted gate remains valid until all shape
                    // checks and policy admission of its replacement succeed.
                    if !self.layout.selection.upgrade(
                        selection::Candidate::new(
                            node.id(),
                            slices.into_iter().chain([fusion.norm, fusion.sigmoid]),
                        ),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftGatedRms, api),
                    ) {
                        continue;
                    }
                    self.gate.permuted_gates.remove(&node.id());

                    self.gate.gated_norms.insert(node.id(), fusion);
                }
            }
            if graph_timer().is_some() {
                eprintln!("drift-gated-rms count={}", self.gate.gated_norms.len());
            }
        }

        Ok(())
    }
}

fn gated_candidate(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    node: &Node,
    permuted: Option<&fixed::PermutedGate>,
    skipped: &HashSet<NodeId>,
) -> Option<(GatedRms, fixed::GatedNorm, Vec<NodeId>)> {
    let mut fusion = match_gated_rms(graph, matcher, node)?;
    if skipped.contains(&node.id()) || skipped.contains(&fusion.norm) {
        return None;
    }
    let mut slices = Vec::new();
    if let Some(op) = permuted {
        let [groups, channels, width] = op.geometry(graph)?;
        let heads = groups.checked_mul(channels)?;
        if tensor(graph, fusion.input).ok()?.shape() != [1, 1, heads, width] {
            return None;
        }
        fusion.gate = op.source;
        fusion.permuted = Some([groups, channels, width]);
        // A private contiguous channel slice may be read directly from
        // the packed parent. The wire representation uses element units.
        if let Some((views, parent, offset)) = unwrap_private_channel_slice(
            graph,
            op.source,
            heads.checked_mul(width)? as usize,
            skipped,
        ) {
            slices = views;
            fusion.gate = parent;
            fusion.gate_slice_offset = offset;
        }
    } else if skipped.contains(&fusion.sigmoid) {
        return None;
    } else if let Some((source, geometry, views)) = grouped_gate_view(graph, fusion.gate)
        && views.iter().all(|id| !skipped.contains(id))
    {
        fusion.gate = source;
        fusion.permuted = Some(geometry);
        slices.extend(views);
    }
    let op = fixed::GatedNorm::from_match(graph, &fusion)?;
    Some((fusion, op, slices))
}

// Preserve larger linear-attention readouts for whole-graph compilation.
fn follows_linear_attention(g: &Graph, input: ValueId) -> bool {
    let Some(id) = g.value(input).producer() else {
        return false;
    };
    let mut n = g.node(id);
    if n.is_default_domain()
        && n.op_type == "Reshape"
        && let Some(Some(x)) = n.inputs().first()
        && let Some(p) = g.value(*x).producer()
    {
        n = g.node(p);
    }
    crate::linear_attention::matches(n, g.effective_opset(n).unwrap_or(0))
}

pub(crate) struct FuseGatedRms;
impl OptimizationPass for FuseGatedRms {
    fn name(&self) -> &str {
        "DriftGatedRmsFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.nodes().values().any(|n| n.op_type == "RMSNormalization") {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let matcher = MatchSession::new(g)?;
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = Vec::new();
        for &id in &order {
            let n = g.node(id);
            if n.op_type != "Mul" || skipped.contains(&id) {
                continue;
            }
            let permuted = permuted_sigmoid_gate(g, &matcher, n);
            let Some((m, op, mut members)) =
                gated_candidate(g, &matcher, n, permuted.as_ref().map(|p| &p.0), &skipped)
            else {
                continue;
            };
            if follows_linear_attention(g, op.input)
                || op.input == op.scale
                || op.scale == op.gate
                || op.gate == op.input
                || (!selection.exposed(op.output) && g.consumers(op.output).is_empty())
            {
                continue;
            }
            members.push(m.norm);
            if let Some((_, views)) = permuted {
                members.extend(views)
            } else {
                members.push(m.sigmoid)
            }
            if selection.commit(selection::Candidate::new(id, members), &mut skipped, || {
                true
            }) {
                calls.push((id, op.into_node()));
            }
        }
        if !calls.is_empty() {
            let next = selection
                .rewrite_specialized::<super::super::emission::private::Kind, _>(
                    [],
                    |_| calls,
                    fixed::encoded_parameter,
                )?
                .finish()?
                .into_owned();
            *g = next;
        }
        Ok(())
    }
}
