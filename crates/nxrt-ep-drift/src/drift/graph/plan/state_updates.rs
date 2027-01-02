use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) stream_tails: HashMap<NodeId, crate::drift::stream_writeback::ProjectionTail>,
    pub(super) fused_writeback_gates: HashMap<NodeId, (ValueId, i32, u32, u32)>,
    pub(super) wb_combined_block: HashMap<NodeId, ValueId>,
    pub(super) fused_wb_rms: HashMap<NodeId, FlatStreamRms>,
}

impl Discovery<'_> {
    pub(super) fn state_updates(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        let subgroup = self.layout.subgroup;
        let mut la_valid_where_consumers: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
        let mut valid_mask_candidates: Vec<(ValueId, Vec<NodeId>)> = Vec::new();
        for node in graph.nodes().values() {
            let Some(pair) =
                match_la_valid_where_pair(graph, node, Some(&self.layout.skipped_views))
            else {
                continue;
            };
            let mut candidate =
                selection::Candidate::new(node.id(), [pair.decay_where, pair.beta_where]);
            for reader in [pair.decay_where, pair.beta_where] {
                candidate = candidate.bypass_producer(reader, pair.mask_nodes[0]);
            }
            for edge in pair.mask_nodes.windows(2) {
                candidate = candidate.bypass_producer(edge[0], edge[1]);
            }
            if !self
                .layout
                .selection
                .upgrade(candidate, &mut self.layout.skipped_views, || {
                    dispatch!(DriftValidWherePair, api)
                })
            {
                continue;
            }
            self.sequence
                .la_valid_tokens
                .insert(node.id(), (pair.vt_id, pair.decay_inner, pair.beta_inner));
            la_valid_where_consumers.insert(node.id(), (pair.decay_where, pair.beta_where));
            valid_mask_candidates.push((pair.mask_id, pair.mask_nodes));
        }
        for (mask_id, mask_nodes) in valid_mask_candidates {
            if !graph.outputs().contains(&mask_id)
                && graph
                    .uses(mask_id)
                    .iter()
                    .all(|(cid, _)| self.layout.skipped_views.contains(cid))
            {
                for nid in mask_nodes {
                    self.layout
                        .selection
                        .prune(nid, &mut self.layout.skipped_views);
                }
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 128) {
            for node in graph.nodes().values() {
                let opset = graph.effective_opset(node).unwrap_or(0);
                if !crate::linear_attention::matches(node, opset) {
                    continue;
                }
                let override_gates = self
                    .sequence
                    .la_valid_tokens
                    .get(&node.id())
                    .zip(la_valid_where_consumers.get(&node.id()))
                    .map(|(&(_, d_inner, b_inner), &(d_where, b_where))| {
                        ((d_inner, d_where, 1u32), (b_inner, b_where, 1u32))
                    });
                if let Some(fused) =
                    match_recurrent_gates(graph, node, &self.layout.skipped_views, override_gates)
                {
                    if !upgrade!(
                        DriftRecurrentGates,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        node.id(),
                        fused.skipped.iter().copied()
                    ) {
                        continue;
                    }

                    self.sequence.fused_recurrent_gates.insert(node.id(), fused);
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-fused-recurrent-gates count={}",
                    self.sequence.fused_recurrent_gates.len()
                );
            }
        }
        let mut conv_valid_add_candidates: Vec<NodeId> = Vec::new();
        for node in graph.nodes().values() {
            let opset = graph.effective_opset(node).unwrap_or(0);
            if self.layout.skipped_views.contains(&node.id())
                || !crate::causal_conv::matches(node, opset)
                || !node.overload.is_empty()
                || node.has_runtime_artifact()
            {
                continue;
            }
            let Ok(spec) = crate::causal_conv::Spec::parse(node, opset) else {
                continue;
            };
            if node
                .input_values()
                .chain(node.output_values())
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            {
                continue;
            }
            let (Some(Some(x_id)), Some(Some(w_id)), Some(Some(y_id))) = (
                node.inputs().first(),
                node.inputs().get(1),
                node.outputs().first(),
            ) else {
                continue;
            };
            let Ok(x_shape) = logical_shape(graph, *x_id) else {
                continue;
            };
            let Ok(w_shape) = logical_shape(graph, *w_id) else {
                continue;
            };
            let ([1, channels, length], [wc, 1, 4]) = (x_shape.as_slice(), w_shape.as_slice())
            else {
                continue;
            };
            if *wc != *channels
                || *length < 2
                || *channels % 4 != 0
                || !spec.supports_single_token_prefix(4)
                || spec
                    .geometry(
                        &x_shape,
                        &w_shape,
                        None,
                        node.inputs()
                            .get(3)
                            .and_then(|s| s.and_then(|id| logical_shape(graph, id).ok()))
                            .as_deref(),
                    )
                    .ok()
                    .is_none_or(|[b, _, _, k, h, d]| b != 1 || k != 4 || h != 3 || d != 1)
            {
                continue;
            }
            let valid_gather = node
                .inputs()
                .get(3)
                .copied()
                .flatten()
                .and_then(|past_id| match_conv_valid_gather(graph, node, *x_id, past_id, 3))
                .filter(|(vt_id, ..)| graph.value(*vt_id).name.as_deref() == Some("valid_tokens"));
            if graph.outputs().contains(x_id) || graph.outputs().contains(y_id) {
                continue;
            }
            if valid_gather.is_none() && graph.uses(*x_id).as_slice() != [(node.id(), 0)] {
                continue;
            }
            let Some(in_tid) = graph.value(*x_id).producer() else {
                continue;
            };
            let y_uses = graph.uses(*y_id);
            let &[(out_tid, 0)] = y_uses.as_slice() else {
                continue;
            };
            if self.layout.skipped_views.contains(&in_tid)
                || self.layout.skipped_views.contains(&out_tid)
            {
                continue;
            }
            let in_t = graph.node(in_tid);
            let out_t = graph.node(out_tid);
            let is_perm_021 = |n: &Node| {
                n.is_default_domain()
                    && n.op_type == "Transpose"
                    && n.overload.is_empty()
                    && !n.has_runtime_artifact()
                    && n.attributes.len() == 1
                    && n.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1])
            };
            if !is_perm_021(in_t) || !is_perm_021(out_t) {
                continue;
            }
            let ([Some(src_val)], [Some(out_val)]) = (in_t.inputs(), out_t.outputs()) else {
                continue;
            };
            let expected_tm = [1, *length, *channels];
            if logical_shape(graph, *src_val).ok().as_deref() != Some(expected_tm.as_slice())
                || logical_shape(graph, *out_val).ok().as_deref() != Some(expected_tm.as_slice())
            {
                continue;
            }
            let extra = valid_gather
                .map(|(_, _, concat, gather, _)| [concat, gather])
                .into_iter()
                .flatten();
            let members = [in_tid, out_tid].into_iter().chain(extra);
            let outputs = [*out_val]
                .into_iter()
                .chain(valid_gather.map(|(_, v, ..)| v));
            let mut proposal = selection::Candidate::new(node.id(), members).publish(outputs);
            if let Some((_, _, _, gather, add)) = valid_gather {
                proposal = proposal.bypass_producer(gather, add);
            }
            if !self
                .layout
                .selection
                .commit(proposal, &mut self.layout.skipped_views, || {
                    enabled!(DriftTokenMajorConv, api)
                        && (valid_gather.is_none() || enabled!(DriftConvValidGather, api))
                })
            {
                continue;
            }
            committed!(DriftTokenMajorConv, api);
            if valid_gather.is_some() {
                committed!(DriftConvValidGather, api);
            }
            let valid_pair = if let Some((vt_id, gather_out, _, _, add_id)) = valid_gather {
                conv_valid_add_candidates.push(add_id);
                Some((vt_id, gather_out))
            } else {
                None
            };
            // Short tiles save three dispatches. On larger prefill tiles
            // the extra destination selection lost to separate copies.
            // Count the optional valid length and live history ports.
            let state_output = valid_pair.is_some()
                || node
                    .outputs()
                    .get(1)
                    .copied()
                    .flatten()
                    .is_some_and(|v| graph.outputs().contains(&v) || !graph.uses(v).is_empty());
            let ports = node.input_values().count()
                + usize::from(valid_pair.is_some())
                + 3
                + usize::from(state_output);
            let parts = if *length <= 4
                && ports <= device_info.max_buffer_arguments as usize
                && !self.layout.selection.exposed(*out_val)
                && let Some(slots) = token_channel_parts::<3>(graph, *out_val, *length, *channels)
                && upgrade!(
                    DriftConvChannelParts,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    node.id(),
                    slots.map(|s| s.0),
                    slots.map(|s| s.1)
                ) {
                Some(slots.map(|s| s.1))
            } else {
                None
            };
            self.sequence.token_major_convs.insert(
                node.id(),
                TokenMajorConv {
                    parts,
                    src: *src_val,
                    out: *out_val,
                    valid_present: valid_pair,
                },
            );
        }
        for add_id in conv_valid_add_candidates {
            self.layout
                .selection
                .prune(add_id, &mut self.layout.skipped_views);
        }

        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            let supports_128 = crate::drift::builder::supports_x(device_info, 128);
            for node in graph.nodes().values() {
                if let Some(fusion) = match_flat_stream_rms(graph, &self.layout.matcher, node)
                    && (fusion.tokens == 1 || supports_128)
                    && !self.layout.skipped_views.contains(&node.id())
                    && !self.layout.skipped_views.contains(&fusion.norm)
                {
                    if !self.layout.selection.commit(
                        selection::Candidate::new(
                            node.id(),
                            fusion.private_input_view.into_iter().chain([fusion.norm]),
                        ),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftFlatStreamRms, api),
                    ) {
                        continue;
                    }
                    self.terminal.flat_norms.insert(node.id(), fusion);
                }
            }
            // Fuse `StreamWriteback` with an immediately following `flat_grouped_rms`
            // consuming its updated 4-stream residual (`[1, 1, tokens, 4 * width]`, `width <= 2048`).
            if supports_128 {
                let mut matched_flats = Vec::new();
                for (&flat_id, fusion) in &self.terminal.flat_norms {
                    if fusion.streams != 4 || fusion.width % 4 != 0 || fusion.width > 2048 {
                        continue;
                    }
                    let Some(wb_id) = graph.value(fusion.input).producer() else {
                        continue;
                    };
                    let Some(&wb_pos) = order_pos.get(&wb_id) else {
                        continue;
                    };
                    if self.layout.skipped_views.contains(&wb_id)
                        || self.state.fused_wb_rms.contains_key(&wb_id)
                    {
                        continue;
                    }
                    let wb = graph.node(wb_id);
                    if !dense_call(graph, wb, crate::drift::stream_writeback::OP)
                        || wb.outputs() != [Some(fusion.input)]
                    {
                        continue;
                    }
                    let Ok(wb_tensor) = tensor(graph, fusion.input) else {
                        continue;
                    };
                    if wb_tensor.shape() != [1, 1, fusion.tokens, fusion.streams * fusion.width] {
                        continue;
                    }
                    let Ok(norm_tensor) = tensor(graph, fusion.output) else {
                        continue;
                    };
                    if norm_tensor.shape() != wb_tensor.shape() {
                        continue;
                    }
                    if wb
                        .input_values()
                        .any(|vid| graph.value(vid).dtype() != DataType::Float32)
                    {
                        continue;
                    }
                    // Ensure `scale` is available before `wb_id`: either already ready in
                    // topological order, or a constant-shape Reshape of an already-ready
                    // flat/grouped weight (whose storage_view emit_with_grouped_rms reads directly).
                    let scale_ready = |vid: ValueId| -> bool {
                        match graph.value(vid).producer() {
                            None => true,
                            Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < wb_pos),
                        }
                    };
                    let (effective_scale, skip_scale_reshape) = if scale_ready(fusion.scale) {
                        (fusion.scale, None)
                    } else if let Some(spid) = graph.value(fusion.scale).producer()
                        && !self.layout.skipped_views.contains(&spid)
                    {
                        let sn = graph.node(spid);
                        if sn.is_default_domain()
                            && sn.op_type == "Reshape"
                            && sn.overload.is_empty()
                            && !sn.has_runtime_artifact()
                            && let [Some(raw_scale), Some(sh)] = sn.inputs()
                            && graph.is_constant_initializer(*sh)
                            && graph.value(*raw_scale).dtype() == DataType::Float32
                            && scale_ready(*raw_scale)
                            && let Ok(rt) = tensor(graph, *raw_scale)
                            && (rt.shape() == [1, 1, 1, fusion.streams * fusion.width]
                                || rt.shape() == [1, 1, fusion.streams, fusion.width])
                        {
                            let private_scale = !graph.outputs().contains(&fusion.scale)
                                && graph.uses(fusion.scale).as_slice() == [(fusion.norm, 1)];
                            (*raw_scale, private_scale.then_some(spid))
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    };
                    matched_flats.push((flat_id, wb_id, effective_scale, skip_scale_reshape));
                }
                for (flat_id, wb_id, effective_scale, skip_scale_reshape) in matched_flats {
                    if !upgrade!(
                        DriftWritebackRms,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        wb_id,
                        skip_scale_reshape.into_iter().chain([flat_id]),
                        [self.terminal.flat_norms[&flat_id].output]
                    ) {
                        continue;
                    }
                    if let Some(mut fusion) = self.terminal.flat_norms.remove(&flat_id) {
                        fusion.scale = effective_scale;
                        self.state.fused_wb_rms.insert(wb_id, fusion);
                    }
                }
            }
        }

        Ok(())
    }
}
