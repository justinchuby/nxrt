use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) resize_convs: HashMap<NodeId, Node>,
    pub(super) group_swishes: HashMap<NodeId, group::Activation>,
    pub(super) flat_norms: HashMap<NodeId, FlatStreamRms>,
    pub(super) fused_ngram_gates: HashMap<NodeId, fixed::Ngram>,
    pub(super) fused_residual_add_rms:
        HashMap<NodeId, crate::drift::prologue_fusion::FusedResidualAddRms>,
    pub(super) fused_ngram_hashes: HashMap<NodeId, fixed::NgramIndex>,
    pub(super) scatter_pairs: HashMap<NodeId, fixed::ElementsPair>,
    pub(super) tensor_scatter_pairs: HashMap<NodeId, fixed::TensorPair>,
    pub(super) sparse_attention_indices: HashMap<NodeId, (ValueId, usize)>,
    pub(super) flat_pairs: HashMap<NodeId, fixed::Dense>,
    pub(super) split_gates: HashMap<NodeId, math29::split::Gate>,
    pub(super) biased_projections: HashMap<NodeId, fixed::Rounded>,
}

impl Discovery<'_> {
    pub(super) fn terminal_regions(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        let subgroup = self.layout.subgroup;
        {
            if subgroup && fixed::StreamGeometry::supports_group(device_info) {
                for (anchor, spec) in crate::drift::prologue_fusion::match_conditioned_ngram_gate(
                    graph,
                    &self.layout.matcher,
                    &self.terminal.flat_norms,
                    &order_pos,
                    &self.layout.skipped_views,
                ) {
                    let Some(raw) = spec.op.raw_out else { continue };
                    if !spec.op.supports_group(device_info)
                        || spec.op.width(graph).is_none()
                        || !self.layout.selection.upgrade(
                            selection::Candidate::new(anchor, spec.skipped.iter().copied())
                                .publish([raw, spec.op.norm_out]),
                            &mut self.layout.skipped_views,
                            || enabled!(DriftConditionedNgramGate, api),
                        )
                    {
                        continue;
                    }
                    for &fid in &spec.consumed_flat_norms {
                        self.terminal.flat_norms.remove(&fid);
                    }

                    self.terminal.fused_ngram_gates.insert(anchor, spec.op);
                }
                for (anchor, spec) in crate::drift::prologue_fusion::match_residual_add_rms(
                    graph,
                    &self.layout.matcher,
                    &self.terminal.flat_norms,
                    &order_pos,
                    &self.layout.skipped_views,
                ) {
                    if fixed::Residual::from_match(&spec).geometry(graph).is_none()
                        || !self.layout.selection.upgrade(
                            selection::Candidate::new(anchor, spec.skipped.iter().copied())
                                .publish([spec.sum_out, spec.norm_out]),
                            &mut self.layout.skipped_views,
                            || enabled!(DriftResidualAddRms, api),
                        )
                    {
                        continue;
                    }
                    self.terminal.flat_norms.remove(&spec.flat_id);

                    self.terminal.fused_residual_add_rms.insert(anchor, spec);
                }
            }
            for (anchor, spec) in crate::drift::prologue_fusion::match_ngram_hash(
                graph,
                &self.order,
                &order_pos,
                &self.layout.skipped_views,
            ) {
                let Some(present) = spec.op.present_tokens else {
                    continue;
                };
                if !self.layout.selection.commit(
                    selection::Candidate::new(anchor, spec.skipped)
                        .publish([present, spec.op.indices]),
                    &mut self.layout.skipped_views,
                    || enabled!(DriftNgramHash, api),
                ) {
                    continue;
                }

                self.terminal.fused_ngram_hashes.insert(anchor, spec.op);
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-flat-stream-rms standalone={} fused_with_writeback={} ngram_gate={} residual_add_rms={} ngram_hash={}",
                    self.terminal.flat_norms.len(),
                    self.state.fused_wb_rms.len(),
                    self.terminal.fused_ngram_gates.len(),
                    self.terminal.fused_residual_add_rms.len(),
                    self.terminal.fused_ngram_hashes.len(),
                );
            }
        }
        {
            for pair in scatter_pairs::discover(
                graph,
                &self.order,
                &self.layout.skipped_views,
                &self.layout.packed_update_casts,
                &self.layout.in_place_scatter_outputs,
            ) {
                let (a, b) = (pair.first, pair.anchor);
                match pair.kind {
                    scatter_pairs::Kind::Elements => {
                        if let Some((op, region)) = fixed::ElementsPair::candidate(
                            graph,
                            a,
                            b,
                            &self.layout.packed_update_casts,
                        ) && self.layout.selection.commit(
                            region,
                            &mut self.layout.skipped_views,
                            || enabled!(DriftScatterPair, api),
                        ) {
                            self.terminal.scatter_pairs.insert(b, op);
                        }
                    }
                    scatter_pairs::Kind::Tensor => {
                        if let Some((op, region)) = fixed::TensorPair::candidate(
                            graph,
                            a,
                            b,
                            &self.layout.packed_update_casts,
                        ) && self.layout.selection.commit(
                            region,
                            &mut self.layout.skipped_views,
                            || enabled!(DriftTensorScatterPair, api),
                        ) {
                            self.terminal.tensor_scatter_pairs.insert(b, op);
                        }
                    }
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-scatter-pairs count={}",
                    self.terminal.scatter_pairs.len() + self.terminal.tensor_scatter_pairs.len()
                );
            }
        }
        // Fuse private `pkg.nxrt._private.drift::IndexVisibility(indices [1, S, W]) -> Unsqueeze -> Attention`
        // directly into compact sparse-indexed Attention, skipping the O(S * ctx) bool mask.
        if subgroup && crate::drift::builder::supports_x(device_info, 128) {
            for matched in self
                .layout
                .matcher
                .find_matches(&SPARSE_INDEXED_ATTENTION_PATTERN, closed_options())
                .map_err(|error| invalid(format!("matching sparse-indexed Attention: {error}")))?
            {
                if !no_artifacts_or_overload(graph, &matched) {
                    continue;
                }
                let (Ok(vis_id), Ok(unsq_id), Ok(attn_id)) = (
                    capture_node(&matched, "vis"),
                    capture_node(&matched, "mask"),
                    capture_node(&matched, "out"),
                ) else {
                    continue;
                };
                let (Ok(src_indices), Ok(vis_out), Ok(attn_mask)) = (
                    capture_value(&matched, "indices"),
                    capture_value(&matched, "vis"),
                    capture_value(&matched, "mask"),
                ) else {
                    continue;
                };
                let vis = graph.node(vis_id);
                let attn = graph.node(attn_id);
                if !dense_call(graph, vis, crate::drift::visibility::OP)
                    || graph.value(src_indices).dtype() != DataType::Int64
                    || graph.value(vis_out).dtype() != DataType::Bool
                {
                    continue;
                }
                let (Ok(src_shape), Ok(vis_shape)) = (
                    logical_shape(graph, src_indices),
                    logical_shape(graph, vis_out),
                ) else {
                    continue;
                };
                let ([1, s_rows, count], [1, v_rows, width]) =
                    (src_shape.as_slice(), vis_shape.as_slice())
                else {
                    continue;
                };
                if *s_rows == 0
                    || s_rows != v_rows
                    || !(1..=crate::drift::visibility::MAX_COMPACT_COUNT).contains(count)
                    || !(1..=1_048_576).contains(width)
                    || logical_shape(graph, attn_mask).ok().as_deref()
                        != Some(&[1, 1, *v_rows, *width])
                {
                    continue;
                }
                let attn_opset = graph.effective_opset(attn).unwrap_or(0);
                let Some(spec) = crate::attention::AttentionSpec::parse(attn, attn_opset) else {
                    continue;
                };
                if attn.outputs().len() != 1 || attn.inputs().get(4).is_some_and(Option::is_some) {
                    continue;
                }
                let Ok(attn_shapes) = attn
                    .inputs()
                    .iter()
                    .map(|id| id.map_or(Ok(Vec::new()), |id| logical_shape(graph, id)))
                    .collect::<Result<Vec<_>>>()
                else {
                    continue;
                };
                if spec.supports_sparse_indexed(&attn_shapes, *v_rows, *width) {
                    if !admit!(
                        DriftSparseIndices,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        attn_id,
                        [vis_id, unsq_id]
                    ) {
                        continue;
                    }

                    self.terminal
                        .sparse_attention_indices
                        .insert(attn_id, (src_indices, *width));
                }
            }
            if graph_timer().is_some() && !self.terminal.sparse_attention_indices.is_empty() {
                eprintln!(
                    "drift-sparse-indexed-attention count={}",
                    self.terminal.sparse_attention_indices.len()
                );
            }
        }
        if !self.layout.ordered_weight_layouts.is_empty()
            && subgroup
            && crate::drift::builder::supports_x(device_info, 32)
        {
            for &id in &self.order {
                if let Some(pair) = flat_swiglu::recognize(
                    graph,
                    &self.layout.matcher,
                    graph.node(id),
                    Some(&self.layout.ordered_weight_layouts),
                    &self.layout.skipped_views,
                ) {
                    if !self.layout.selection.commit(
                        selection::Candidate::new(id, pair.private.into_iter().chain(pair.swish)),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftFlatPair, api),
                    ) {
                        continue;
                    }
                    self.terminal.flat_pairs.insert(id, pair.op);
                }
            }
            if graph_timer().is_some() && !self.terminal.flat_pairs.is_empty() {
                eprintln!("drift-flat-swiglu count={}", self.terminal.flat_pairs.len());
            }
        }
        let projection_scratch = half_projection::projection_scratch(device_info);
        self.terminal.split_gates = math29::split::schedule(
            graph,
            &mut self.layout.skipped_views,
            projection_scratch,
            &mut self.layout.selection,
            |_| enabled!(DriftSplitGate, api),
        );
        self.projection.affine = affine_projection::Plan::find(graph);
        // Packed word inputs cannot fall back to plain FP32. Validate ownership
        // here too, and decline the whole candidate on conflicting decoders.
        for (anchor, decoded) in self
            .projection
            .affine
            .embeddings
            .iter()
            .map(|(&id, e)| (id, e.decoded.as_slice()))
            .chain(
                self.projection
                    .affine
                    .products
                    .iter()
                    .map(|(&id, p)| (id, p.decoded.as_slice())),
            )
        {
            if !admit!(
                DriftAffineDecode,
                api,
                self.layout.selection,
                self.layout.skipped_views,
                anchor,
                decoded.iter().copied()
            ) {
                return Err(unsupported(
                    graph.node(anchor),
                    "affine decoder overlaps another selected region or crosses a live use",
                ));
            }
        }
        self.terminal.biased_projections = if projection_scratch > 0 {
            half_projection::biased_projections(
                graph,
                &self.layout.matcher,
                &mut self.layout.skipped_views,
                &self.projection.affine,
                projection_scratch,
                &mut self.layout.selection,
                |_| enabled!(DriftHalfBias, api),
            )
        } else {
            HashMap::new()
        };
        if !self.terminal.biased_projections.is_empty() && graph_timer().is_some() {
            eprintln!(
                "drift-half-biased count={}",
                self.terminal.biased_projections.len()
            );
        }

        if subgroup {
            for &id in &self.order {
                if let Some((anchor, call)) = resize_call(graph, graph.node(id), device_info)
                    && admit!(
                        DriftResizeConv,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        anchor,
                        [id]
                    )
                {
                    self.terminal.resize_convs.insert(anchor, call);
                }
                if let Some(activation) = group::candidate(graph, graph.node(id))
                    && admit!(
                        DriftGroupSwish,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        id,
                        [activation.id],
                        [activation.output]
                    )
                {
                    self.terminal.group_swishes.insert(id, activation);
                }
            }
        }
        Ok(())
    }
}
