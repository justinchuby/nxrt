use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) permuted_gates: HashMap<NodeId, fixed::PermutedGate>,
    pub(super) rotary_layouts: HashMap<NodeId, crate::drift::rotary_layout::RotaryLayout>,
    pub(super) gated_norms: HashMap<NodeId, GatedRms>,
    pub(super) packed_swiglu_pairs: HashMap<NodeId, PackedSwiGluPair>,
    pub(super) rotary_rms_pairs: HashMap<
        NodeId,
        (
            crate::drift::rotary_layout::RotaryLayout,
            crate::drift::rotary_layout::RotaryLayout,
        ),
    >,
}

impl Discovery<'_> {
    pub(super) fn gates(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let subgroup = self.layout.subgroup;
        self.layout.bounded_decode_keys =
            crate::attention::bounded_decode_keys(device_info.max_workgroup_bytes);
        self.layout.parallel_mask_bounds = subgroup
            && self.layout.bounded_decode_keys > 1024
            && crate::drift::builder::supports_x(device_info, 32);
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
                    if !admit!(
                        DriftRouter,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        topk_id,
                        router.skipped,
                        [router.weights, router.indices]
                    ) {
                        continue;
                    }
                    self.expert.routers.insert(topk_id, router);
                }
            }
        }
        if subgroup {
            for node in graph.nodes().values() {
                if let Some(tail) = crate::drift::stream_writeback::projection_tail(
                    graph,
                    &self.layout.matcher,
                    node,
                ) && crate::drift::builder::supports_x(device_info, tail.threads())
                {
                    if !admit!(
                        DriftStreamTail,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        node.id(),
                        tail.skipped.iter().copied()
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
                    || !is_drift_op(node, crate::drift::stream_writeback::PROJECTION_SLICES_OP)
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
                    || !is_drift_op(wb, crate::drift::stream_writeback::OP)
                {
                    continue;
                }
                let Some(wb_out) = wb.outputs().first().copied().flatten() else {
                    continue;
                };
                let Ok(wb_tensor) = tensor(graph, wb_out) else {
                    continue;
                };
                let [1, 1, 1, _] = wb_tensor.shape() else {
                    continue;
                };
                let Ok(norm_tensor) = tensor(graph, *norm) else {
                    continue;
                };
                let [1, 1, 1, norm_channels] = norm_tensor.shape() else {
                    continue;
                };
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
        let mut fused_rms_rotary_count = 0usize;
        for node in graph
            .nodes()
            .values()
            .filter(|node| matches!(node.op_type.as_str(), "Concat" | "Add"))
        {
            if let Some(layout) = crate::drift::rotary_layout::recognize(
                graph,
                node,
                &self.layout.matcher,
                allow_rms_rotary,
            ) {
                if !admit!(
                    DriftRotaryLayout,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    node.id(),
                    layout.removed.iter().copied()
                ) {
                    continue;
                }
                if layout.rms.is_some() {
                    fused_rms_rotary_count += 1;
                }

                self.gate.rotary_layouts.insert(node.id(), layout);
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-rotary-layouts total={} fused_rms={}",
                self.gate.rotary_layouts.len(),
                fused_rms_rotary_count
            );
        }
        self.layout.fused_visibility_bound =
            self.layout.parallel_mask_bounds && crate::drift::builder::supports_x(device_info, 128);
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for node in graph.nodes().values() {
                if let Some(mut fusion) = match_gated_rms(graph, &self.layout.matcher, node) {
                    if self.layout.skipped_views.contains(&node.id())
                        || self.layout.skipped_views.contains(&fusion.norm)
                    {
                        continue;
                    }
                    let mut slices = Vec::new();
                    if let Some(op) = self.gate.permuted_gates.get(&node.id()) {
                        let source = op.source;
                        let Some([groups, channels, width]) = op.geometry(graph) else {
                            continue;
                        };
                        let Some(heads) = groups.checked_mul(channels) else {
                            continue;
                        };
                        if tensor(graph, fusion.input)?.shape() != [1, 1, heads, width] {
                            continue;
                        }

                        fusion.gate = source;
                        fusion.permuted = Some([groups, channels, width]);
                        // If `source` comes from a private channel Slice (with optional
                        // private Reshape) of a flat `[1, 1, full]` tensor (e.g. GDN
                        // `Z = ssm_in[8192..12288]`), read it directly at a float4 offset.
                        if let Some((to_skip, parent, offset_slices)) = unwrap_private_channel_slice(
                            graph,
                            source,
                            (heads as usize) * (width as usize),
                            &self.layout.skipped_views,
                        ) {
                            slices = to_skip;
                            fusion.gate = parent;
                            fusion.gate_slice_offset = offset_slices;
                        }
                    } else if self.layout.skipped_views.contains(&fusion.sigmoid) {
                        continue;
                    }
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
