use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) direct_filters: HashMap<NodeId, ValueId>,

    pub(super) selected_dots: HashMap<NodeId, selected_dot::SelectedRowDot>,
    pub(super) finite_checks: HashMap<NodeId, Node>,
    pub(super) snakes: HashMap<NodeId, snake::Snake>,
    pub(super) l2_normalizations: HashMap<NodeId, fixed::SumSquares>,
    pub(super) direct_matmuls: HashMap<NodeId, ValueId>,
    pub(super) packed_rhs_matmuls: HashMap<
        NodeId,
        (
            crate::drift::packed_rhs_matmul::Match,
            Option<ValueId>,
            Option<crate::drift::packed_rhs_matmul::MaskedScores>,
        ),
    >,
    pub(super) paired_matmuls: HashMap<NodeId, [ProjectionPort; 2]>,
    pub(super) affine: affine_projection::Plan,
}

impl Discovery<'_> {
    pub(super) fn projections(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let subgroup = self.layout.subgroup;
        if selected_dot::supports(device_info, subgroup)
            && graph.nodes().values().any(|n| n.op_type == "Gather")
        {
            for matched in self
                .layout
                .matcher
                .find_matches(&selected_dot::PATTERN, closed_options())
                .map_err(|e| invalid(format!("matching selected row dot: {e}")))?
            {
                let Some((root, op)) = selected_dot::recognize(graph, &matched) else {
                    continue;
                };
                if admit!(
                    DriftSelectedRowDot,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    root,
                    matched.nodes().iter().copied().filter(|&id| id != root)
                ) {
                    self.projection.selected_dots.insert(root, op);
                }
            }
        }
        if subgroup
            && crate::drift::builder::supports_x(device_info, 32)
            && graph.nodes().values().any(|n| n.op_type == "ReduceMax")
        {
            for matched in self
                .layout
                .matcher
                .find_matches(&finite::PATTERN, closed_options())
                .map_err(|e| invalid(format!("matching finite checks: {e}")))?
            {
                let Some((root, op)) = finite::recognize(graph, &matched) else {
                    continue;
                };
                if finite::supports_pair(device_info, subgroup)
                    && let Some((arg, joint)) = finite::paired(graph, &op)
                    && admit!(
                        DriftArgMaxWithNonFinite,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        root,
                        matched.nodes().iter().copied().chain([arg]),
                        [joint.output, joint.index]
                    )
                {
                    self.projection
                        .finite_checks
                        .insert(root, joint.into_node());
                    continue;
                }
                if admit!(
                    DriftAnyNonFinite,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    root,
                    matched.nodes().iter().copied().filter(|&id| id != root)
                ) {
                    self.projection.finite_checks.insert(root, op.into_node());
                }
            }
        }
        if graph.nodes().values().any(|n| n.op_type == "Sin") {
            for matched in self
                .layout
                .matcher
                .find_matches(&snake::PATTERN, closed_options())
                .map_err(|e| invalid(format!("matching Snake activations: {e}")))?
            {
                if let Some(fusion) = snake::Snake::recognize(graph, &matched) {
                    let root = capture_node(&matched, "out")
                        .map_err(|e| invalid(format!("missing Snake output: {e}")))?;
                    if !admit!(
                        DriftSnake,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        root,
                        matched.nodes().iter().copied().filter(|&id| id != root)
                    ) {
                        continue;
                    }
                    self.projection.snakes.insert(root, fusion);
                }
            }
        }
        let mut l2_divides = HashMap::new();
        for conv in graph.nodes().values() {
            if let Some((view, source)) = channels_last_filter(graph, conv) {
                if !admit!(
                    DriftChannelsLastFilter,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    conv.id(),
                    [view]
                ) {
                    continue;
                }
                self.projection.direct_filters.insert(conv.id(), source);
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for node in graph.nodes().values() {
                if let Some(pattern) = crate::drift::packed_rhs_matmul::Match::recognize(
                    graph,
                    &self.layout.matcher,
                    node,
                ) {
                    let sum = pattern.relu.and_then(|(_, activated)| {
                        crate::drift::packed_rhs_matmul::private_head_sum(graph, activated)
                    });
                    let sum = if let Some(sum) = sum
                        && let [1, _, heads, _] = tensor(graph, pattern.left)?.shape()
                        && crate::drift::builder::supports_x(device_info, heads as u32 * 32)
                    {
                        Some(sum)
                    } else {
                        None
                    };
                    let masked = sum.and_then(|(_, output)| {
                        crate::drift::packed_rhs_matmul::masked_scores(
                            graph,
                            &self.layout.matcher,
                            output,
                        )
                    });
                    let queries = logical_shape(graph, pattern.left)?
                        .get(1)
                        .copied()
                        .unwrap_or(0);
                    // Wide queries (> 16) only use packed_rhs_matmul when the full
                    // masked head-sum lightning indexer matches so unmasked GEMMs keep
                    // their tiled matmul path.
                    if (queries > 16 && masked.is_none())
                        || (pattern.right_dtype == DataType::Float32
                            && (queries > 16 || masked.is_none()))
                    {
                        continue;
                    }
                    let dispatch = masked.as_ref().map_or(node.id(), |m| m.select);
                    let nodes = pattern
                        .views
                        .into_iter()
                        .flatten()
                        .chain(pattern.relu.map(|v| v.0))
                        .chain(sum.map(|v| v.0))
                        .chain(masked.as_ref().map(|m| m.divide))
                        .chain([node.id()]);
                    let published = masked
                        .as_ref()
                        .map(|m| m.output)
                        .or_else(|| sum.map(|s| s.1))
                        .or_else(|| pattern.relu.map(|r| r.1));
                    if !admit!(
                        DriftPackedRhsMatMul,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        dispatch,
                        nodes,
                        published
                    ) {
                        continue;
                    }
                    self.projection
                        .packed_rhs_matmuls
                        .insert(dispatch, (pattern, sum.map(|(_, out)| out), masked));
                }
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-packed-f16-cache attention_reads={} rhs_matmuls={} scatter_updates={} rhs_relu={} rhs_head_sums={} rhs_masked={}",
                self.layout.packed_cache_casts.len(),
                self.projection.packed_rhs_matmuls.len(),
                self.layout.packed_update_casts.len(),
                self.projection
                    .packed_rhs_matmuls
                    .values()
                    .filter(|(pattern, _, _)| pattern.relu.is_some())
                    .count(),
                self.projection
                    .packed_rhs_matmuls
                    .values()
                    .filter(|(_, sum, _)| sum.is_some())
                    .count(),
                self.projection
                    .packed_rhs_matmuls
                    .values()
                    .filter(|(_, _, masked)| masked.is_some())
                    .count()
            );
        }
        let mut prefill_transposes = Vec::new();
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for matched in self
                .layout
                .matcher
                .find_matches(&L2_NORMALIZATION_PATTERN, closed_options())
                .map_err(|error| invalid(format!("matching L2 normalization patterns: {error}")))?
            {
                if let Some(norm) = l2_square_reduction(graph, &matched) {
                    let n = graph.node(norm.reduce);
                    let op = fixed::SumSquares {
                        x: norm.input,
                        axes: n.inputs()[1].expect("admitted reduction axis"),
                        sum: n.outputs()[0].expect("admitted reduction result"),
                    };
                    if !op.admitted(graph) {
                        continue;
                    }
                    if !admit!(
                        DriftL2Square,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        norm.reduce,
                        [norm.square]
                    ) {
                        continue;
                    }
                    self.projection.l2_normalizations.insert(norm.reduce, op);
                    l2_divides.insert(norm.divide, norm);
                }
            }
            for transpose in graph.nodes().values() {
                if let Some((matmul, right, rows)) = direct_matmul_source(graph, transpose) {
                    // This is only a source for pairing. A multi-row singleton
                    // falls back without applying or skipping a direct kernel.
                    self.projection.direct_matmuls.insert(matmul, right);
                    prefill_transposes.push((matmul, transpose.id(), rows));
                }
            }
        }
        let conv_normalization = subgroup
            && crate::drift::builder::supports_x(
                device_info,
                crate::causal_conv::NORMALIZATION_WORKGROUP,
            );
        self.sequence.paired_recurrent_l2 = graph
            .nodes()
            .values()
            .filter_map(|node| {
                if !crate::linear_attention::matches(node, graph.effective_opset(node)?)
                    || !node.overload.is_empty()
                    || node.has_runtime_artifact()
                {
                    return None;
                }
                let pair = |slot: u32| {
                    let output = node.inputs().get(slot as usize).copied().flatten()?;
                    let reshape = graph.node(graph.value(output).producer()?);
                    let [Some(divided), Some(shape)] = reshape.inputs() else {
                        return None;
                    };
                    if !reshape.is_default_domain()
                        || reshape.op_type != "Reshape"
                        || !reshape.overload.is_empty()
                        || reshape.has_runtime_artifact()
                        || !reshape.attributes.is_empty()
                        || !graph.is_constant_initializer(*shape)
                        || graph.outputs().contains(&output)
                        || graph.uses(output).as_slice() != [(node.id(), slot)]
                        || graph.outputs().contains(divided)
                        || graph.uses(*divided).as_slice() != [(reshape.id(), 0)]
                    {
                        return None;
                    }
                    let norm = l2_divides.get(&graph.value(*divided).producer()?)?;
                    Some((norm, reshape.id(), output))
                };
                let (q, q_view, q_output) = pair(0)?;
                let (k, k_view, k_output) = pair(1)?;
                if logical_shape(graph, q.input).ok()? != logical_shape(graph, k.input).ok()?
                    || device_info.max_buffer_arguments < 6
                {
                    return None;
                }
                let members = [(q, q_view), (k, k_view)]
                    .into_iter()
                    .flat_map(|(n, v)| [n.reduce, n.shift, n.root, n.divide, v]);
                if !upgrade!(
                    DriftConvNorm,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    node.id(),
                    members
                ) {
                    return None;
                }
                // Convolution may replace these values only when the L2 expression
                // consumes every use of the unnormalized tensor.
                let private_input = |norm: &L2Normalization| {
                    let uses = graph.uses(norm.input);
                    !graph.outputs().contains(&norm.input)
                        && uses.len() == 3
                        && uses.iter().all(|&(consumer, _)| {
                            consumer == norm.square || consumer == norm.divide
                        })
                };
                if conv_normalization
                    && logical_shape(graph, q.input).ok()?[1] == 1
                    && private_input(q)
                    && private_input(k)
                {
                    self.sequence.conv_norm_pairs.insert([q.input, k.input]);
                }
                let q = (q.input, q.epsilon_bits, q_output);
                let k = (k.input, k.epsilon_bits, k_output);
                Some((node.id(), [q, k]))
            })
            .collect();
        self.projection.paired_matmuls = pair_ordered_matmuls(
            &mut self.layout.selection,
            |_| enabled!(DriftOrderedMatMuls, api),
            graph,
            &self.order,
            &mut self.projection.direct_matmuls,
            &mut self.layout.skipped_views,
        )?;
        // Keep unmatched prefill projections on the native matrix path.
        for (matmul, transpose, rows) in prefill_transposes {
            if self.projection.direct_matmuls.contains_key(&matmul)
                && (rows != 1
                    || !admit!(
                        DriftDirectMatMul,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        matmul,
                        [transpose]
                    ))
            {
                self.projection.direct_matmuls.remove(&matmul);
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for &w in graph.inputs() {
                if graph.value(w).dtype() != DataType::Float32 || graph.outputs().contains(&w) {
                    continue;
                }
                if let [(consumer, slot)] = graph.uses(w)[..] {
                    let op = graph.node(consumer);
                    let gather = slot == 0
                        && op.op_type == "Gather"
                        && op.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) == 0;
                    let cache = matches!(slot, 4 | 5)
                        && op.op_type == "Attention"
                        && op.outputs().len() == 1;
                    if op.is_default_domain()
                        && (gather || cache)
                        && let Ok(s) = logical_shape(graph, w)
                        && ((gather && s.len() == 2) || (cache && s.len() == 4))
                        && s.last().is_some_and(|n| n % 4 == 0)
                        && let Some(words) = s
                            .into_iter()
                            .try_fold(1usize, usize::checked_mul)
                            .and_then(|n| i32::try_from(n).ok())
                            .filter(|n| *n > 0)
                    {
                        self.layout
                            .ordered_weight_layouts
                            .insert(w, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                        continue;
                    }
                }
                let [(id, 1)] = graph.uses(w)[..] else {
                    continue;
                };
                let node = graph.node(id);
                if !node.is_default_domain() || node.op_type != "MatMul" {
                    continue;
                }
                let Some(x) = node.inputs()[0] else { continue };
                let Ok([1, 1, 1, k]) = tensor(graph, x).map(|t| t.shape()) else {
                    continue;
                };
                let Ok([1, 1, rows, n]) = tensor(graph, w).map(|t| t.shape()) else {
                    continue;
                };
                if k == rows
                    && k >= 256
                    && k % 64 == 0
                    && n >= 128
                    && n % 128 == 0
                    && let Some(words) = k.checked_mul(n)
                {
                    self.layout
                        .ordered_weight_layouts
                        .insert(w, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        }
        for &ports in self.projection.paired_matmuls.values() {
            self.layout.pair_layout(ports)?;
        }
        Ok(())
    }
}

impl Layout<'_> {
    pub(super) fn pair_layout(&mut self, [wide, gate]: [ProjectionPort; 2]) -> Result<()> {
        let graph = self.graph;
        // A direct column is private by construction. Bind its backing as a
        // single channel row so the shader needs no physical reshape.
        if matches!(gate.rhs, ProjectionRhs::Column)
            && graph.inputs().contains(&gate.weights)
            && graph.uses(gate.weights).len() == 1
            && !graph.outputs().contains(&gate.weights)
        {
            self.ordered_weight_layouts
                .insert(gate.weights, gate.layout);
        }
        let [1, 1, _, inner] = wide.layout.shape() else {
            return Ok(());
        };
        // The SIMD kernel can read a flat bank when each weight row is
        // vector-aligned and the transpose is its only logical consumer.
        if graph.inputs().contains(&wide.weights)
            && inner % 4 == 0
            && !graph.outputs().contains(&wide.weights)
            && let ProjectionRhs::Transposed(rhs) = wide.rhs
            && !graph.outputs().contains(&rhs)
            && graph.uses(wide.weights).len() == 1
            && graph.uses(rhs).len() == 1
            && let Ok(words) = i32::try_from(wide.layout.bytes / 4)
        {
            self.ordered_weight_layouts
                .insert(wide.weights, Tensor::new([1, 1, 1, words], Scalar::F32)?);
        }

        Ok(())
    }
}
