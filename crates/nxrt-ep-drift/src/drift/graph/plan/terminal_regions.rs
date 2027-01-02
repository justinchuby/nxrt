use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) padded_topk: HashMap<NodeId, fixed::banks::PaddedTopK>,
    pub(super) resize_convs: HashMap<NodeId, Node>,
    pub(super) group_swishes: HashMap<NodeId, group::Activation>,
    pub(super) flat_norms: HashMap<NodeId, FlatStreamRms>,
    pub(super) fused_ngram_gates: HashMap<NodeId, fixed::Ngram>,
    pub(super) fused_residual_add_rms:
        HashMap<NodeId, crate::drift::prologue_fusion::FusedResidualAddRms>,
    pub(super) fused_ngram_hashes: HashMap<NodeId, fixed::NgramIndex>,
    pub(super) scatter_pairs: HashMap<NodeId, fixed::ElementsPair>,
    pub(super) tensor_scatter_pairs: HashMap<NodeId, fixed::TensorPair>,
    pub(super) sparse_attention_indices: HashMap<NodeId, fixed::compound::SparseSource>,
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
                    let private = |id: &NodeId| {
                        !self.layout.skipped_views.contains(id)
                            && graph
                                .node(*id)
                                .output_values()
                                .all(|v| self.layout.selection.private_edge(v))
                    };
                    let mut grouped = grouped_source(graph, src_indices, *s_rows, *count, *width)
                        .filter(|(_, members)| members.iter().all(private));
                    // Absorb the invalid-group sentinel only when both
                    // intermediate tensors are private to this expansion.
                    let mut mask = None;
                    if let Some((source, _)) = &mut grouped
                        && let Some((indices, scores, members)) =
                            masked_groups(graph, source.indices)
                        && members.iter().all(private)
                    {
                        source.indices = indices;
                        source.scores = Some(scores);
                        mask = Some(members);
                    }
                    let extra = grouped
                        .iter()
                        .flat_map(|(_, members)| members.iter().copied())
                        .chain(mask.into_iter().flatten());
                    if !admit!(
                        DriftSparseIndices,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        attn_id,
                        [vis_id, unsq_id].into_iter().chain(extra)
                    ) {
                        continue;
                    }
                    let source = grouped.map(|(source, _)| source).unwrap_or(
                        fixed::compound::SparseSource {
                            indices: src_indices,
                            width: *width,
                            grouped: None,
                            scores: None,
                        },
                    );
                    self.terminal
                        .sparse_attention_indices
                        .insert(attn_id, source);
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
                if let Some((pad, call)) = views::padded_topk(graph, graph.node(id))
                    && call.threads(device_info).is_some()
                    && admit!(
                        DriftPaddedTopK,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        id,
                        [pad]
                    )
                {
                    self.terminal.padded_topk.insert(id, call);
                }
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

// Where(Equal(scores, -inf), -1, indices) discards a whole group
// before expanding it. Only scalar constants may broadcast here.
fn masked_groups(g: &Graph, output: ValueId) -> Option<(ValueId, ValueId, [NodeId; 2])> {
    let producer = |value: ValueId, op: &str| {
        let node = g.node(g.value(value).producer()?);
        (node.is_default_domain()
            && node.op_type == op
            && node.overload.is_empty()
            && node.attributes.is_empty()
            && !node.has_runtime_artifact()
            && g.effective_opset(node) == Some(29)
            && node.outputs() == [Some(value)]
            && nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, node))
        .then_some(node)
    };
    let select = producer(output, "Where")?;
    let [Some(mask), Some(_), Some(indices)] = *select.inputs() else {
        return None;
    };
    let equal = producer(mask, "Equal")?;
    let [Some(scores), Some(fill)] = *equal.inputs() else {
        return None;
    };
    let shape = logical_shape(g, output).ok()?;
    if g.value(mask).dtype() != DataType::Bool
        || g.value(indices).dtype() != DataType::Int64
        || g.value(scores).dtype() != DataType::Float32
        || ![mask, scores, indices]
            .into_iter()
            .all(|v| logical_shape(g, v).ok().as_ref() == Some(&shape))
        || views::constant_i64_tensor(g, select, 1, 0).ok()? != [-1]
        || crate::drift::packed_rhs_matmul::immutable_f32(g, fill)? != f32::NEG_INFINITY
    {
        return None;
    }
    Some((indices, scores, [select.id(), equal.id()]))
}

// Recognize a closed expansion of consecutive keys plus a dynamic tail.
// Keep the original sparse path when any intermediate escapes the region.
fn grouped_source(
    g: &Graph,
    output: ValueId,
    rows: usize,
    count: usize,
    width: usize,
) -> Option<(fixed::compound::SparseSource, [NodeId; 6])> {
    let step = |v: ValueId, op: &str| {
        let id = g.value(v).producer()?;
        let n = g.node(id);
        let [Some(x), Some(y)] = *n.inputs() else {
            return None;
        };
        (n.is_default_domain()
            && n.op_type == op
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
            && g.effective_opset(n) == Some(29)
            && n.outputs() == [Some(v)]
            && n.attributes.len() == usize::from(op == "Concat")
            && nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(g, n)
            && [v, x, y]
                .into_iter()
                .all(|a| g.value(a).dtype() == DataType::Int64))
        .then_some((id, x, y))
    };
    let (concat, flat, tail) = step(output, "Concat")?;
    let (reshape, clamped, _) = step(flat, "Reshape")?;
    let (max, expanded, _) = step(clamped, "Max")?;
    let (add, base, _) = step(expanded, "Add")?;
    let (mul, single, _) = step(base, "Mul")?;
    let (unsqueeze, indices, _) = step(single, "Unsqueeze")?;
    let [1, r, k] = *logical_shape(g, indices).ok()?.as_slice() else {
        return None;
    };
    let [1, t, len] = *logical_shape(g, tail).ok()?.as_slice() else {
        return None;
    };
    let scalar = |id| views::constant_i64_tensor(g, g.node(id), 1, 0).ok();
    let [factor] = *scalar(mul)?.as_slice() else {
        return None;
    };
    let size = usize::try_from(factor).ok()?;
    let total = crate::drift::visibility::grouped_count(k, size, len, width)?;
    let extent = total - len;
    let param = |id| views::constant_i64(g, g.node(id), 1).ok();
    if r != rows
        || t != rows
        || total != count
        || !matches!(g.node(concat).attr("axis")?.as_int()?, -1 | 2)
        || param(unsqueeze)? != [-1]
        || scalar(max)? != [-1]
        || param(reshape)? != [0, 0, extent as i64]
        || param(add)?.into_iter().ne(0..factor)
        || logical_shape(g, flat).ok()? != [1, rows, extent]
        || logical_shape(g, expanded).ok()? != [1, rows, k, size]
        || logical_shape(g, clamped).ok()? != [1, rows, k, size]
        || logical_shape(g, single).ok()? != [1, rows, k, 1]
        || logical_shape(g, base).ok()? != [1, rows, k, 1]
    {
        return None;
    }
    Some((
        fixed::compound::SparseSource {
            indices,
            width,
            grouped: Some((tail, size)),
            scores: None,
        },
        [concat, reshape, max, add, mul, unsqueeze],
    ))
}

#[test]
fn masked_groups_requires_exact_sentinels_and_matching_shapes() {
    use nxrt_ir::{TensorData, WeightRef, static_shape};
    for (fill, invalid, width, expected) in [
        (f32::NEG_INFINITY, -1_i64, 3, true),
        (-2.0, -1, 3, false),
        (f32::NEG_INFINITY, 0, 3, false),
        (f32::NEG_INFINITY, -1, 1, false),
    ] {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 29);
        let mut constant = |dtype, bytes| {
            let id = g.create_value(dtype, static_shape([]));
            g.set_initializer(
                id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    dtype,
                    vec![],
                    bytes,
                ))),
            );
            id
        };
        let infinity = constant(DataType::Float32, fill.to_le_bytes().to_vec());
        let sentinel = constant(DataType::Int64, invalid.to_le_bytes().to_vec());
        let scores = g.create_value(DataType::Float32, static_shape([1, 2, width]));
        let indices = g.create_value(DataType::Int64, static_shape([1, 2, 3]));
        g.add_input(scores);
        g.add_input(indices);
        let mask = g.create_value(DataType::Bool, static_shape([1, 2, width]));
        let out = g.create_value(DataType::Int64, static_shape([1, 2, 3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Equal",
            vec![Some(scores), Some(infinity)],
            vec![mask],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "Where",
            vec![Some(mask), Some(sentinel), Some(indices)],
            vec![out],
        ));
        assert_eq!(masked_groups(&g, out).is_some(), expected);
    }
}
