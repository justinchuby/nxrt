//! Closed decisions for one immutable graph revision. No input ports or
//! shaders are created here. Decisions requiring concrete builder values
//! stay in emission and must still pass the same ownership checks.
use super::*;
use std::collections::HashSet;
pub(super) struct FusedConvLa {
    pub(super) conv_id: NodeId,
    pub(super) conv_x: ValueId,
    pub(super) conv_w: ValueId,
    pub(super) conv_past: ValueId,
    pub(super) conv_present: ValueId,
    pub(super) channels: i32,
    pub(super) q_eps_bits: u32,
    pub(super) k_eps_bits: u32,
    pub(super) value_view: Option<([i32; 3], bool)>,
}
pub(super) struct TokenMajorConv {
    pub(super) src: ValueId,
    pub(super) out: ValueId,
    pub(super) valid_present: Option<(ValueId, ValueId)>,
}
type PermutedGate = (ValueId, ValueId, ValueId, [i32; 3], Vec<NodeId>);

pub(super) struct LoweringPlan<'g> {
    pub(super) order: Vec<NodeId>,
    pub(super) matcher: MatchSession<'g>,
    pub(super) recurrent_layouts: HashMap<ValueId, Tensor>,
    pub(super) flat_cache_layouts: HashMap<ValueId, Tensor>,
    pub(super) tail_layouts: crate::drift::tail_state::TailLayouts,
    pub(super) packed_cache_casts: HashMap<ValueId, ValueId>,
    pub(super) packed_update_casts: HashMap<ValueId, ValueId>,
    pub(super) half_conv_casts: HashMap<ValueId, ValueId>,
    pub(super) in_place_scatter_outputs: HashSet<ValueId>,
    pub(super) gate_views: HashMap<ValueId, (ValueId, [i32; 2])>,
    pub(super) skipped_views: HashSet<NodeId>,
    pub(super) selection: selection::Selection<'g>,
    pub(super) snakes: HashMap<NodeId, snake::Snake>,
    pub(super) l2_normalizations: HashMap<NodeId, ValueId>,
    pub(super) direct_matmuls: HashMap<NodeId, ValueId>,
    pub(super) direct_filters: HashMap<NodeId, ValueId>,
    pub(super) packed_rhs_matmuls: HashMap<
        NodeId,
        (
            crate::drift::packed_rhs_matmul::Match,
            Option<ValueId>,
            Option<crate::drift::packed_rhs_matmul::MaskedScores>,
        ),
    >,
    pub(super) conv_norm_pairs: HashMap<[ValueId; 2], ([u32; 2], [ValueId; 2])>,
    pub(super) paired_recurrent_l2: HashMap<NodeId, [(ValueId, u32, ValueId); 2]>,
    pub(super) paired_matmuls: HashMap<NodeId, [ProjectionPort; 2]>,
    pub(super) ordered_weight_layouts: HashMap<ValueId, Tensor>,
    pub(super) bounded_decode_keys: usize,
    pub(super) parallel_mask_bounds: bool,
    pub(super) permuted_gates: HashMap<NodeId, PermutedGate>,
    pub(super) routers: HashMap<NodeId, RouterProjection>,
    pub(super) stream_tails: HashMap<NodeId, crate::drift::stream_writeback::ProjectionTail>,
    pub(super) fused_writeback_gates: HashMap<NodeId, (ValueId, i32, u32, u32)>,
    pub(super) rotary_layouts: HashMap<NodeId, crate::drift::rotary_layout::RotaryLayout>,
    pub(super) fused_visibility_bound: bool,
    pub(super) gated_norms: HashMap<NodeId, GatedRms>,
    pub(super) packed_swiglu_pairs: HashMap<NodeId, PackedSwiGluPair>,
    pub(super) q8_gated_projs: HashMap<NodeId, Q8ScalarGate>,
    pub(super) q8_split_gates: HashMap<NodeId, Q8SplitGate>,
    pub(super) q8_kv_pairs: HashMap<NodeId, Q8KvPair>,
    pub(super) q8_qkv_gates: HashMap<NodeId, (Q8SplitGate, Q8KvPair, NodeId)>,
    pub(super) q8_swiglu_routers: HashMap<NodeId, (PackedSwiGluPair, [ProjectionPort; 2])>,
    pub(super) fused_grouped_shared_downs: HashMap<NodeId, (Q8ScalarGate, usize)>,
    pub(super) fused_router_grouped: HashMap<NodeId, RouterProjection>,
    pub(super) wb_combined_block: HashMap<NodeId, ValueId>,
    pub(super) rotary_rms_pairs: HashMap<
        NodeId,
        (
            crate::drift::rotary_layout::RotaryLayout,
            crate::drift::rotary_layout::RotaryLayout,
        ),
    >,
    pub(super) q8_half_pairs: HashMap<NodeId, Q8HalfPair>,
    pub(super) q8_input_gated_projs: HashMap<NodeId, Q8VectorInputGate>,
    pub(super) fused_la_gated_rms: HashMap<NodeId, GatedRms>,
    pub(super) fused_conv_la: HashMap<NodeId, FusedConvLa>,
    pub(super) la_valid_tokens: HashMap<NodeId, (ValueId, ValueId, ValueId)>,
    pub(super) fused_recurrent_gates: HashMap<NodeId, FusedRecurrentGatePlan>,
    pub(super) token_major_convs: HashMap<NodeId, TokenMajorConv>,
    pub(super) flat_norms: HashMap<NodeId, FlatStreamRms>,
    pub(super) fused_wb_rms: HashMap<NodeId, FlatStreamRms>,
    pub(super) fused_ngram_gates:
        HashMap<NodeId, crate::drift::prologue_fusion::FusedConditionedNgramGate>,
    pub(super) fused_residual_add_rms:
        HashMap<NodeId, crate::drift::prologue_fusion::FusedResidualAddRms>,
    pub(super) fused_ngram_hashes: HashMap<NodeId, crate::drift::prologue_fusion::FusedNgramHash>,
    pub(super) scatter_pairs: HashMap<NodeId, (NodeId, NodeId)>,
    pub(super) tensor_scatter_pairs: HashMap<NodeId, (NodeId, NodeId)>,
    pub(super) sparse_attention_indices: HashMap<NodeId, (ValueId, usize)>,
    pub(super) flat_pairs: HashMap<NodeId, flat_swiglu::Pair>,
    pub(super) split_gates: HashMap<NodeId, math29::split::Gate>,
    pub(super) affine: affine_projection::Plan,
    pub(super) biased_projections: HashMap<NodeId, half_projection::Biased>,
    pub(super) aliased_inputs: HashSet<ValueId>,
    pub(super) graph: &'g Graph,
    pub(super) subgroup: bool,
}
pub(super) fn discover<'g>(
    graph: &'g Graph,
    device_info: &ffi::NxrtDriftDeviceInfo,
    subgroup: bool,
    aliased_outputs: &[bool],
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<LoweringPlan<'g>> {
    if graph
        .outputs()
        .iter()
        .any(|&id| graph.value(id).dtype() == DataType::Bool)
    {
        return Err(invalid(
            "whole graph BOOL results cannot expose internal word storage",
        ));
    }
    let order = graph
        .topological_order()
        .map_err(|error| invalid(format!("ONNX graph order: {error:?}")))?;
    let matcher = MatchSession::new(graph)
        .map_err(|error| invalid(format!("indexing Drift whole-graph IR patterns: {error}")))?;
    let recurrent_layouts = recurrent_boundary_layouts(graph, subgroup)?;
    let flat_cache_layouts = flat_scatter_cache_layouts(graph)?;
    let tail_layouts = crate::drift::tail_state::TailLayouts::recognize(graph)?;

    let packed_cache_casts = packed_attention_casts(graph);
    let packed_update_casts = packed_scatter_casts(graph, aliased_outputs);
    let half_conv_casts = half_conv_weight_casts(graph);
    // Identify single-row fixed-KV ScatterElements whose input and output alias
    // the exact same live MetalSharedTensor so we can omit the input port and
    // update only the single target row in place (O(head_dim) instead of O(ctx)).
    let mut aliased_inputs: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    let mut in_place_scatter_outputs: std::collections::HashSet<ValueId> =
        std::collections::HashSet::new();
    for (out_slot, &out_id) in graph.outputs().iter().enumerate() {
        if !aliased_outputs.get(out_slot).copied().unwrap_or(false) {
            continue;
        }
        let Some(prod_id) = graph.value(out_id).producer() else {
            continue;
        };
        let prod = graph.node(prod_id);
        let opset = graph.effective_opset(prod).unwrap_or(0);
        if !prod.overload.is_empty() || prod.has_runtime_artifact() {
            continue;
        }
        let is_tensor_scatter = crate::scatter::is_tensor_scatter(prod, opset);
        let is_elements = crate::scatter::is_scatter_elements(prod, opset)
            && !prod
                .attr("reduction")
                .and_then(|v| v.as_str())
                .is_some_and(|r| r != "none");
        if !is_tensor_scatter && !is_elements {
            continue;
        }
        let (data, updates, indices_opt) = if is_tensor_scatter {
            match prod.inputs() {
                [Some(data), Some(updates)] => (*data, *updates, None),
                [Some(data), Some(updates), opt_idx] => (*data, *updates, *opt_idx),
                _ => continue,
            }
        } else {
            let [Some(data), Some(indices), Some(updates)] = prod.inputs() else {
                continue;
            };
            (*data, *updates, Some(*indices))
        };
        if !graph.inputs().contains(&data)
            || graph.outputs().contains(&data)
            || graph.uses(data).as_slice() != [(prod_id, 0)]
        {
            continue;
        }
        let dtype = graph.value(data).dtype();
        let narrow = packed_update_casts.contains_key(&updates);
        let dtype_ok = if is_tensor_scatter {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, _)
                    | (DataType::Float32 | DataType::BFloat16, false)
            )
        } else {
            matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, true) | (DataType::Float32, false)
            )
        };
        if !dtype_ok {
            continue;
        }
        let (Ok(shape), Ok(upd_shape)) =
            (logical_shape(graph, data), logical_shape(graph, updates))
        else {
            continue;
        };
        let axis = if is_tensor_scatter {
            let Some((axis, _)) = crate::scatter::tensor_scatter_axis_mode(prod, shape.len())
            else {
                continue;
            };
            axis
        } else {
            let Some(axis) = crate::scatter::elements_axis(prod, shape.len()) else {
                continue;
            };
            axis
        };
        let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
        let index_ok = if is_tensor_scatter {
            upd_rows >= 1
                && upd_rows <= shape[axis]
                && indices_opt.is_none_or(|idx| {
                    graph.value(idx).dtype() == DataType::Int64
                        && logical_shape(graph, idx).is_ok_and(|s| s == [shape[0]])
                })
        } else {
            let indices = indices_opt.expect("ScatterElements indices");
            let idx_src = graph
                .value(indices)
                .producer()
                .and_then(|pid| {
                    let pn = graph.node(pid);
                    scatter_index_expand(graph, pn, graph.effective_opset(pn).unwrap_or(0))
                        .map(|(src, _, _)| src)
                })
                .unwrap_or(indices);
            let Ok(idx_shape) = logical_shape(graph, idx_src) else {
                continue;
            };
            upd_rows >= 1 && nxrt_ir::checked_numel(&idx_shape) == Some(upd_rows)
        };
        let direct_metal_unified = cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && device_info.capabilities
                & u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                )
                == u64::from(
                    ffi::NXRT_DRIFT_FFI_HOST_VISIBLE
                        | ffi::NXRT_DRIFT_FFI_IMPORT_HOST
                        | ffi::NXRT_DRIFT_FFI_THREAD_TRANSFER,
                );
        let lowered_output = flat_cache_layouts
            .get(&out_id)
            .copied()
            .or_else(|| tensor(graph, out_id).ok());
        let flat_output = lowered_output.is_some_and(|t| matches!(t.shape(), [1, 1, 1, _]));
        if direct_metal_unified
            && flat_output
            && index_ok
            && shape == logical_shape(graph, out_id).unwrap_or_default()
        {
            aliased_inputs.insert(data);
            in_place_scatter_outputs.insert(out_id);
        }
    }
    let gate_views = recurrent_gate_transposes(graph)?;
    let skipped_views = std::collections::HashSet::new();
    let selection = selection::Selection::new(graph, &order);
    let mut plan = LoweringPlan {
        order,
        matcher,
        recurrent_layouts,
        flat_cache_layouts,
        tail_layouts,
        packed_cache_casts,
        packed_update_casts,
        half_conv_casts,
        in_place_scatter_outputs,
        gate_views,
        skipped_views,
        selection,
        snakes: Default::default(),
        l2_normalizations: Default::default(),
        direct_matmuls: Default::default(),
        direct_filters: Default::default(),
        packed_rhs_matmuls: Default::default(),
        conv_norm_pairs: Default::default(),
        paired_recurrent_l2: Default::default(),
        paired_matmuls: Default::default(),
        ordered_weight_layouts: Default::default(),
        bounded_decode_keys: Default::default(),
        parallel_mask_bounds: Default::default(),
        permuted_gates: Default::default(),
        routers: Default::default(),
        stream_tails: Default::default(),
        fused_writeback_gates: Default::default(),
        rotary_layouts: Default::default(),
        fused_visibility_bound: Default::default(),
        gated_norms: Default::default(),
        packed_swiglu_pairs: Default::default(),
        q8_gated_projs: Default::default(),
        q8_split_gates: Default::default(),
        q8_kv_pairs: Default::default(),
        q8_qkv_gates: Default::default(),
        q8_swiglu_routers: Default::default(),
        fused_grouped_shared_downs: Default::default(),
        fused_router_grouped: Default::default(),
        wb_combined_block: Default::default(),
        rotary_rms_pairs: Default::default(),
        q8_half_pairs: Default::default(),
        q8_input_gated_projs: Default::default(),
        fused_la_gated_rms: Default::default(),
        fused_conv_la: Default::default(),
        la_valid_tokens: Default::default(),
        fused_recurrent_gates: Default::default(),
        token_major_convs: Default::default(),
        flat_norms: Default::default(),
        fused_wb_rms: Default::default(),
        fused_ngram_gates: Default::default(),
        fused_residual_add_rms: Default::default(),
        fused_ngram_hashes: Default::default(),
        scatter_pairs: Default::default(),
        tensor_scatter_pairs: Default::default(),
        sparse_attention_indices: Default::default(),
        flat_pairs: Default::default(),
        split_gates: Default::default(),
        affine: Default::default(),
        biased_projections: Default::default(),
        aliased_inputs,
        graph,
        subgroup,
    };
    plan.projections(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    plan.gates(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    if subgroup && crate::drift::builder::supports_x(device_info, 32) {
        plan.pair_quantized(
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        plan.linear_attention(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        plan.combine_projections(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
        plan.routed_experts(
            device_info,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?;
    }
    plan.state_updates(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    plan.terminal_regions(
        device_info,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    Ok(plan)
}
impl LoweringPlan<'_> {
    fn projections(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let subgroup = self.subgroup;
        if graph.nodes().values().any(|n| n.op_type == "Sin") {
            for matched in self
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
                        self.selection,
                        self.skipped_views,
                        root,
                        matched.nodes().iter().copied().filter(|&id| id != root)
                    ) {
                        continue;
                    }
                    self.snakes.insert(root, fusion);
                }
            }
        }
        let mut l2_divides = HashMap::new();
        for conv in graph.nodes().values() {
            if let Some((view, source)) = channels_last_filter(graph, conv) {
                if !admit!(
                    DriftChannelsLastFilter,
                    api,
                    self.selection,
                    self.skipped_views,
                    conv.id(),
                    [view]
                ) {
                    continue;
                }
                self.direct_filters.insert(conv.id(), source);
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for node in graph.nodes().values() {
                if let Some(pattern) =
                    crate::drift::packed_rhs_matmul::Match::recognize(graph, &self.matcher, node)
                {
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
                        crate::drift::packed_rhs_matmul::masked_scores(graph, &self.matcher, output)
                    });
                    let queries = logical_shape(graph, pattern.left)?
                        .get(1)
                        .copied()
                        .unwrap_or(0);
                    // Wide queries (> 16) only use packed_rhs_matmul when the full
                    // masked head-sum lightning indexer matches so unmasked GEMMs keep
                    // their tiled matmul path.
                    if queries > 16 && masked.is_none() {
                        continue;
                    }
                    let dispatch = masked.as_ref().map_or(node.id(), |m| m.select);
                    let nodes = pattern
                        .views
                        .into_iter()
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
                        self.selection,
                        self.skipped_views,
                        dispatch,
                        nodes,
                        published
                    ) {
                        continue;
                    }
                    self.packed_rhs_matmuls
                        .insert(dispatch, (pattern, sum.map(|(_, out)| out), masked));
                }
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-packed-f16-cache attention_reads={} rhs_matmuls={} scatter_updates={} rhs_relu={} rhs_head_sums={} rhs_masked={}",
                self.packed_cache_casts.len(),
                self.packed_rhs_matmuls.len(),
                self.packed_update_casts.len(),
                self.packed_rhs_matmuls
                    .values()
                    .filter(|(pattern, _, _)| pattern.relu.is_some())
                    .count(),
                self.packed_rhs_matmuls
                    .values()
                    .filter(|(_, sum, _)| sum.is_some())
                    .count(),
                self.packed_rhs_matmuls
                    .values()
                    .filter(|(_, _, masked)| masked.is_some())
                    .count()
            );
        }
        let mut prefill_transposes = Vec::new();
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for matched in self
                .matcher
                .find_matches(&L2_NORMALIZATION_PATTERN, closed_options())
                .map_err(|error| invalid(format!("matching L2 normalization patterns: {error}")))?
            {
                if let Some(norm) = l2_square_reduction(graph, &matched) {
                    if !admit!(
                        DriftL2Square,
                        api,
                        self.selection,
                        self.skipped_views,
                        norm.reduce,
                        [norm.square]
                    ) {
                        continue;
                    }
                    self.l2_normalizations.insert(norm.reduce, norm.input);
                    l2_divides.insert(norm.divide, norm);
                }
            }
            for transpose in graph.nodes().values() {
                if let Some((matmul, right, rows)) = direct_matmul_source(graph, transpose) {
                    // This is only a source for pairing. A multi-row singleton
                    // falls back without applying or skipping a direct kernel.
                    self.direct_matmuls.insert(matmul, right);
                    prefill_transposes.push((matmul, transpose.id(), rows));
                }
            }
        }
        let conv_normalization = subgroup
            && crate::drift::builder::supports_x(
                device_info,
                crate::causal_conv::NORMALIZATION_WORKGROUP,
            );
        self.paired_recurrent_l2 = graph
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
                    self.selection,
                    self.skipped_views,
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
                if conv_normalization && private_input(q) && private_input(k) {
                    self.conv_norm_pairs.insert(
                        [q.input, k.input],
                        ([q.epsilon_bits, k.epsilon_bits], [q_output, k_output]),
                    );
                }
                let q = (q.input, q.epsilon_bits, q_output);
                let k = (k.input, k.epsilon_bits, k_output);
                Some((node.id(), [q, k]))
            })
            .collect();
        self.paired_matmuls = pair_ordered_matmuls(
            |first, second, sigmoid, wide, gate, skipped| {
                let transposes = [first, second].into_iter().filter_map(|id| {
                    let rhs = graph.node(id).inputs()[1]?;
                    graph
                        .value(rhs)
                        .producer()
                        .filter(|&id| graph.node(id).op_type == "Transpose")
                });
                self.selection.commit(
                    selection::Candidate::new(
                        first,
                        [second, sigmoid].into_iter().chain(transposes),
                    )
                    .publish([wide, gate]),
                    skipped,
                    || dispatch!(DriftOrderedMatMuls, api),
                )
            },
            graph,
            &self.order,
            &mut self.direct_matmuls,
            &mut self.skipped_views,
        )?;
        // Keep unmatched prefill projections on the native matrix path.
        for (matmul, transpose, rows) in prefill_transposes {
            if self.direct_matmuls.contains_key(&matmul)
                && (rows != 1
                    || !admit!(
                        DriftDirectMatMul,
                        api,
                        self.selection,
                        self.skipped_views,
                        matmul,
                        [transpose]
                    ))
            {
                self.direct_matmuls.remove(&matmul);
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
                        self.ordered_weight_layouts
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
                    self.ordered_weight_layouts
                        .insert(w, Tensor::new([1, 1, 1, words], Scalar::F32)?);
                }
            }
        }
        for [wide, gate] in self.paired_matmuls.values() {
            // A direct column is private by construction. Bind its backing as a
            // single channel row so the shader needs no physical reshape.
            if matches!(gate.rhs, ProjectionRhs::Column) {
                self.ordered_weight_layouts
                    .insert(gate.weights, gate.layout);
            }
            let [1, 1, _, inner] = wide.layout.shape() else {
                continue;
            };
            // The SIMD kernel can read a flat bank when each weight row is
            // vector-aligned and the transpose is its only logical consumer.
            if inner % 4 == 0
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
        }

        Ok(())
    }
    fn gates(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let subgroup = self.subgroup;
        self.bounded_decode_keys =
            crate::attention::bounded_decode_keys(device_info.max_workgroup_bytes);
        self.parallel_mask_bounds = subgroup
            && self.bounded_decode_keys > 1024
            && crate::drift::builder::supports_x(device_info, 32);
        for node in graph.nodes().values() {
            if let Some(pattern) = permuted_sigmoid_gate(graph, &self.matcher, node) {
                if !admit!(
                    DriftPermutedGate,
                    api,
                    self.selection,
                    self.skipped_views,
                    node.id(),
                    pattern.4.iter().copied()
                ) {
                    continue;
                }

                self.permuted_gates.insert(node.id(), pattern);
            }
        }
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for matched in self
                .matcher
                .find_matches(&ROUTER_PROJECTION_PATTERN, closed_options())
                .map_err(|error| invalid(format!("matching router projection patterns: {error}")))?
            {
                if let Some((topk_id, router)) = router_projection(graph, &matched) {
                    if !admit!(
                        DriftRouter,
                        api,
                        self.selection,
                        self.skipped_views,
                        topk_id,
                        router.skipped,
                        [router.weights, router.indices]
                    ) {
                        continue;
                    }
                    self.routers.insert(topk_id, router);
                }
            }
        }
        if subgroup {
            for node in graph.nodes().values() {
                if let Some(tail) =
                    crate::drift::stream_writeback::projection_tail(graph, &self.matcher, node)
                    && crate::drift::builder::supports_x(device_info, tail.threads())
                {
                    if !admit!(
                        DriftStreamTail,
                        api,
                        self.selection,
                        self.skipped_views,
                        node.id(),
                        tail.skipped.iter().copied()
                    ) {
                        continue;
                    }
                    self.stream_tails.insert(node.id(), tail);
                }
            }
            // Fuse `StreamProjectionSlices` directly into its sole
            // `ProjectionTail` (`normalized` input) and `StreamWriteback`
            // (`gate` input) consumers when neither output is observable.
            let mut tail_by_x: HashMap<ValueId, NodeId> = HashMap::new();
            for (&tail_id, tail) in &self.stream_tails {
                tail_by_x.insert(tail.x, tail_id);
            }
            for node in graph.nodes().values() {
                if self.skipped_views.contains(&node.id())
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
                if self.skipped_views.contains(wb_id)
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
                if let Some(tail) = self.stream_tails.get_mut(&tail_id) {
                    if !self.selection.redirect(
                        node.id(),
                        [tail_id, *wb_id],
                        &mut self.skipped_views,
                        || dispatch!(DriftWritebackGate, api),
                    ) {
                        continue;
                    }
                    tail.x = *src;
                    tail.input_epilogue = Some((divisor_bits, swish));
                    self.fused_writeback_gates.insert(
                        *wb_id,
                        (*src, norm_channels / 4, divisor_bits, multiplier_bits),
                    );
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-fused-stream-slices count={}",
                    self.fused_writeback_gates.len()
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
            if let Some(layout) =
                crate::drift::rotary_layout::recognize(graph, node, &self.matcher, allow_rms_rotary)
            {
                if !admit!(
                    DriftRotaryLayout,
                    api,
                    self.selection,
                    self.skipped_views,
                    node.id(),
                    layout.removed.iter().copied()
                ) {
                    continue;
                }
                if layout.rms.is_some() {
                    fused_rms_rotary_count += 1;
                }

                self.rotary_layouts.insert(node.id(), layout);
            }
        }
        if graph_timer().is_some() {
            eprintln!(
                "drift-rotary-layouts total={} fused_rms={}",
                self.rotary_layouts.len(),
                fused_rms_rotary_count
            );
        }
        self.fused_visibility_bound =
            self.parallel_mask_bounds && crate::drift::builder::supports_x(device_info, 128);
        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            for node in graph.nodes().values() {
                if let Some(mut fusion) = match_gated_rms(graph, &self.matcher, node) {
                    if self.skipped_views.contains(&node.id())
                        || self.skipped_views.contains(&fusion.norm)
                    {
                        continue;
                    }
                    let mut slices = Vec::new();
                    if let Some(&(source, _, _, [groups, channels, width], _)) =
                        self.permuted_gates.get(&node.id())
                    {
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
                            &self.skipped_views,
                        ) {
                            slices = to_skip;
                            fusion.gate = parent;
                            fusion.gate_slice_offset = offset_slices;
                        }
                    } else if self.skipped_views.contains(&fusion.sigmoid) {
                        continue;
                    }
                    // The smaller permuted gate remains valid until all shape
                    // checks and policy admission of its replacement succeed.
                    if !upgrade!(
                        DriftGatedRms,
                        api,
                        self.selection,
                        self.skipped_views,
                        node.id(),
                        slices.into_iter().chain([fusion.norm, fusion.sigmoid])
                    ) {
                        continue;
                    }
                    self.permuted_gates.remove(&node.id());

                    self.gated_norms.insert(node.id(), fusion);
                }
            }
            if graph_timer().is_some() {
                eprintln!("drift-gated-rms count={}", self.gated_norms.len());
            }
        }

        Ok(())
    }
    fn pair_quantized(&mut self, #[cfg(feature = "fusion-ablation")] api: &Api) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        for node in graph.nodes().values() {
            if self.skipped_views.contains(&node.id()) || self.gated_norms.contains_key(&node.id())
            {
                continue;
            }

            if let Some(pair) =
                match_packed_swiglu_pair(graph, &self.matcher, node, &self.skipped_views)
            {
                if !admit!(
                    DriftPackedSwiGlu,
                    api,
                    self.selection,
                    self.skipped_views,
                    node.id(),
                    [pair.gate_proj, pair.up_proj].into_iter().chain(pair.swish)
                ) {
                    continue;
                }
                self.packed_swiglu_pairs.insert(node.id(), pair);
            }
        }
        for node in graph.nodes().values() {
            if self.skipped_views.contains(&node.id())
                || self.gated_norms.contains_key(&node.id())
                || self.packed_swiglu_pairs.contains_key(&node.id())
            {
                continue;
            }
            if let Some(gated) =
                match_q8_scalar_gate(graph, &self.matcher, node, &self.skipped_views)
            {
                if !admit!(
                    DriftQ8ScalarGate,
                    api,
                    self.selection,
                    self.skipped_views,
                    node.id(),
                    [gated.proj]
                ) {
                    continue;
                }
                self.q8_gated_projs.insert(node.id(), gated);
            }
        }
        // Match QSA Q+gate: single-row Q8_0 PackedMatMul -> Reshape([..., G, 2*W])
        // -> Slice(0..W) & Slice(W..2*W) [+ optional Reshape + optional Sigmoid].
        for node in graph.nodes().values() {
            if self.skipped_views.contains(&node.id()) {
                continue;
            }
            if let Some(sg) = match_q8_split_gate(graph, node, &self.skipped_views) {
                if !admit!(
                    DriftQ8SplitGate,
                    api,
                    self.selection,
                    self.skipped_views,
                    node.id(),
                    sg.skipped.iter().copied(),
                    [sg.out0, sg.out1]
                ) {
                    continue;
                }
                self.q8_split_gates.insert(node.id(), sg);
            }
        }
        // Match QSA K + V: two single-row Q8_0 PackedMatMul nodes sharing one
        // activation with identical [n, k] (n <= 1024, n % 4 == 0).
        let mut by_act_nk: HashMap<(ValueId, usize, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &self.order {
            if self.skipped_views.contains(&nid) || self.q8_split_gates.contains_key(&nid) {
                continue;
            }
            let node = graph.node(nid);
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN
                || node.op_type != nxrt_ir::packed_matmul::OP
                || node.version != Some(1)
            {
                continue;
            }
            let Ok(meta) = nxrt_ir::dequantize_packed::Metadata::from_node(node) else {
                continue;
            };
            let &[n, k] = meta.shape() else { continue };
            if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
                || meta.dtype() != DataType::Float32
                || n == 0
                || n > 1024
                || !n.is_multiple_of(4)
                || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
            {
                continue;
            }
            let ([Some(x), Some(w)], [Some(_)]) = (node.inputs(), node.outputs()) else {
                continue;
            };
            if graph.value(*w).dtype() != DataType::Uint8 {
                continue;
            }
            let Ok(in_shape) = logical_shape(graph, *x) else {
                continue;
            };
            let Some((&depth, prefix)) = in_shape.split_last() else {
                continue;
            };
            if depth != k || nxrt_ir::checked_numel(prefix) != Some(1) {
                continue;
            }
            by_act_nk.entry((*x, n, k)).or_default().push(nid);
        }
        for ((act, _, _), ids) in by_act_nk {
            if let [first, second] = ids.as_slice() {
                let n1 = graph.node(*first);
                let n2 = graph.node(*second);
                let w1 = n1.inputs()[1].unwrap();
                let w2 = n2.inputs()[1].unwrap();
                let o1 = n1.outputs()[0].unwrap();
                let o2 = n2.outputs()[0].unwrap();
                if !admit!(
                    DriftParallelPacked,
                    api,
                    self.selection,
                    self.skipped_views,
                    *first,
                    [*second],
                    [o2]
                ) {
                    continue;
                }
                self.q8_kv_pairs.insert(
                    *first,
                    Q8KvPair {
                        activation: act,
                        proj_a: *first,
                        proj_b: *second,
                        weights_a: w1,
                        weights_b: w2,
                        out_a: o1,
                        out_b: o2,
                    },
                );
            }
        }
        for &nid in &self.order {
            let proj = graph.node(nid);
            if self.q8_split_gates.contains_key(&nid) || self.q8_kv_pairs.contains_key(&nid) {
                continue;
            }
            if let Some(ig) = match_q8_vector_input_gate(graph, proj, &self.skipped_views) {
                if ig.skipped.iter().any(|s| {
                    self.packed_swiglu_pairs.contains_key(s)
                        || self.gated_norms.contains_key(s)
                        || self.q8_gated_projs.contains_key(s)
                }) {
                    continue;
                }
                if !admit!(
                    DriftQ8VectorGate,
                    api,
                    self.selection,
                    self.skipped_views,
                    nid,
                    ig.skipped.iter().copied()
                ) {
                    continue;
                }
                self.q8_input_gated_projs.insert(nid, ig);
            }
        }
        // Match GDN `in_proj_qkvz` (Q8_0, N >= 2048) + `in_proj_ba` (BF16/F16, N <= 512)
        // sharing the exact same single-row activation into one 2-output shader.
        let mut q8_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        let mut half_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &self.order {
            if self.skipped_views.contains(&nid)
                || self.q8_split_gates.contains_key(&nid)
                || self.q8_kv_pairs.contains_key(&nid)
                || self.q8_input_gated_projs.contains_key(&nid)
                || self.stream_tails.contains_key(&nid)
            {
                continue;
            }
            let node = graph.node(nid);
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN || node.version != Some(1) {
                continue;
            }
            let ([Some(x), Some(w)], [Some(out)]) = (node.inputs(), node.outputs()) else {
                continue;
            };
            if graph.value(*x).dtype() != DataType::Float32
                || graph.value(*out).dtype() != DataType::Float32
                || graph.value(*w).producer().is_some()
            {
                continue;
            }
            let Ok(in_shape) = logical_shape(graph, *x) else {
                continue;
            };
            let Some((&depth, prefix)) = in_shape.split_last() else {
                continue;
            };
            if nxrt_ir::checked_numel(prefix) != Some(1)
                || !depth.is_multiple_of(32)
                || depth / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
            {
                continue;
            }
            if node.op_type == nxrt_ir::packed_matmul::OP
                && graph.value(*w).dtype() == DataType::Uint8
                && let Ok(meta) = nxrt_ir::dequantize_packed::Metadata::from_node(node)
                && meta.format() == nxrt_ir::dequantize_packed::Format::Q8_0
                && meta.dtype() == DataType::Float32
                && let &[n, k] = meta.shape()
                && k == depth
                && n >= 2048
                && n.is_multiple_of(4)
            {
                q8_by_act.entry((*x, depth)).or_default().push(nid);
            } else if node.op_type == nxrt_ir::packed_matmul::HALF_OP
                && matches!(
                    graph.value(*w).dtype(),
                    DataType::BFloat16 | DataType::Float16
                )
                && let Ok(([n, k], _)) = nxrt_ir::packed_matmul::half_metadata(node)
                && k == depth
                && n > 0
                && n <= 512
                && n.is_multiple_of(4)
            {
                half_by_act.entry((*x, depth)).or_default().push(nid);
            }
        }
        for ((act, _depth), q8_ids) in q8_by_act {
            if let ([q8_id], Some(half_ids)) = (q8_ids.as_slice(), half_by_act.get(&(act, _depth)))
                && let [half_id] = half_ids.as_slice()
            {
                let (anchor, other) = if order_pos[q8_id] < order_pos[half_id] {
                    (*q8_id, *half_id)
                } else {
                    (*half_id, *q8_id)
                };
                let nq = graph.node(*q8_id);
                let nh = graph.node(*half_id);
                if !admit!(
                    DriftQ8HalfPair,
                    api,
                    self.selection,
                    self.skipped_views,
                    anchor,
                    [other],
                    [graph.node(other).outputs()[0].unwrap()]
                ) {
                    continue;
                }
                self.q8_half_pairs.insert(
                    anchor,
                    Q8HalfPair {
                        activation: act,
                        q8_proj: *q8_id,
                        half_proj: *half_id,
                        q8_weights: nq.inputs()[1].unwrap(),
                        half_weights: nh.inputs()[1].unwrap(),
                        out_q8: nq.outputs()[0].unwrap(),
                        out_half: nh.outputs()[0].unwrap(),
                    },
                );
            }
        }

        Ok(())
    }
    fn linear_attention(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        // Fuse GDN `LinearAttention` single-step tiled readout with its immediately
        // following `GatedRms` (`RMSNorm(out) * sigmoid(Z)`) into one 512-thread WG
        // (keeping TILED_KEY_PARTS=16, key_tiles=8 = 32 float regs/thread).
        if crate::drift::builder::supports_x(device_info, 512) {
            let mut matched_gn = Vec::new();
            for (&gn_id, fusion) in &self.gated_norms {
                // Unwrap optional private Reshape between LinearAttention output and RMSNorm input.
                let (la_out, private_reshape) = if let Some(pid) =
                    graph.value(fusion.input).producer()
                    && !self.skipped_views.contains(&pid)
                    && !graph.outputs().contains(&fusion.input)
                    && graph.uses(fusion.input).as_slice() == [(fusion.norm, 0)]
                    && graph.node(pid).is_default_domain()
                    && graph.node(pid).op_type == "Reshape"
                    && graph.node(pid).overload.is_empty()
                    && !graph.node(pid).has_runtime_artifact()
                    && let [Some(src), Some(sh)] = graph.node(pid).inputs()
                    && graph.is_constant_initializer(*sh)
                {
                    (*src, Some(pid))
                } else {
                    (fusion.input, None)
                };
                let expected_use = match private_reshape {
                    Some(rid) => (rid, 0u32),
                    None => (fusion.norm, 0u32),
                };
                if graph.outputs().contains(&la_out)
                    || graph.uses(la_out).as_slice() != [expected_use]
                {
                    continue;
                }
                let Some(la_id) = graph.value(la_out).producer() else {
                    continue;
                };
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                if self.skipped_views.contains(&la_id)
                    || self.fused_la_gated_rms.contains_key(&la_id)
                {
                    continue;
                }
                let la = graph.node(la_id);
                let la_opset = graph.effective_opset(la).unwrap_or(0);
                if !crate::linear_attention::matches(la, la_opset) {
                    continue;
                }
                if la.outputs().first().copied().flatten() != Some(la_out) {
                    continue;
                }
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(fusion.scale) || !ready(fusion.gate) {
                    continue;
                }
                // Check single-step decode geometry compatible with 256-thread tiled shader.
                let Ok(gn_shape) = logical_shape(graph, fusion.input) else {
                    continue;
                };
                let Some(&value_width) = gn_shape.last() else {
                    continue;
                };
                let Ok(v_shape) = logical_shape(graph, la.inputs()[2].unwrap()) else {
                    continue;
                };
                let Ok(k_shape) = logical_shape(graph, la.inputs()[1].unwrap()) else {
                    continue;
                };
                let Ok(q_shape) = logical_shape(graph, la.inputs()[0].unwrap()) else {
                    continue;
                };
                let ([1, 1, _], [1, 1, _], [1, 1, _]) =
                    (q_shape.as_slice(), k_shape.as_slice(), v_shape.as_slice())
                else {
                    continue;
                };
                let Ok(la_spec) = crate::linear_attention::Spec::parse(la, la_opset) else {
                    continue;
                };
                let _ = la_spec;
                let Ok(in_t) = tensor(graph, fusion.input) else {
                    continue;
                };
                let [1, 1, heads, width] = in_t.shape() else {
                    continue;
                };
                if width as usize != value_width
                    || value_width == 0
                    || !value_width.is_multiple_of(4)
                    || value_width > 128
                    || heads <= 0
                    || la.inputs().get(3).and_then(|s| *s).is_none()
                    || la.outputs().get(1).and_then(|s| *s).is_none()
                    || la.outputs().len() > 2
                {
                    continue;
                }
                let Ok(past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *past_shape.as_slice() else {
                    continue;
                };
                let q_heads = if dk > 0 && q_shape[2].is_multiple_of(dk) {
                    q_shape[2] / dk
                } else {
                    0
                };
                if sh != heads as usize
                    || dv != value_width
                    || dv < 32
                    || dk < 64
                    || !dk.is_multiple_of(8)
                    || dk / 8 > 16
                    || q_heads == 0
                    || !sh.is_multiple_of(q_heads)
                {
                    continue;
                }
                matched_gn.push((gn_id, la_id, private_reshape));
            }
            for (gn_id, la_id, private_reshape) in matched_gn {
                if !upgrade!(
                    DriftLaGatedRms,
                    api,
                    self.selection,
                    self.skipped_views,
                    la_id,
                    private_reshape.into_iter().chain([gn_id]),
                    [self.gated_norms[&gn_id].output]
                ) {
                    continue;
                }
                if let Some(fusion) = self.gated_norms.remove(&gn_id) {
                    self.fused_la_gated_rms.insert(la_id, fusion);
                }
            }
        }
        // Fuse single-step CausalConvWithState + SiLU + Q/K L2 norm directly into
        // single-step tiled LinearAttention + GatedRms (-30 dispatches on Qwen4).
        if device_info.max_buffer_arguments >= 13 {
            let mut matched_conv_la = Vec::new();
            for &la_id in self.fused_la_gated_rms.keys() {
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                let la = graph.node(la_id);
                let Some(&[(q_in, q_eps, q_out), (k_in, k_eps, k_out)]) =
                    self.paired_recurrent_l2.get(&la_id)
                else {
                    continue;
                };
                if !self.conv_norm_pairs.contains_key(&[q_in, k_in]) {
                    continue;
                }
                if la.inputs().first().copied().flatten() != Some(q_out)
                    || la.inputs().get(1).copied().flatten() != Some(k_out)
                {
                    continue;
                }
                let Some(la_v_in) = la.inputs().get(2).copied().flatten() else {
                    continue;
                };
                // Trace q_in back: q_reshape <- slice0 <- transpose <- conv_out <- conv_id
                let Some(q_reshape_id) = graph.value(q_in).producer() else {
                    continue;
                };
                let q_reshape = graph.node(q_reshape_id);
                let Some(q_slice_out) = q_reshape.inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(q_slice_id) = graph.value(q_slice_out).producer() else {
                    continue;
                };
                let Some(tp_out) = graph.node(q_slice_id).inputs().first().copied().flatten()
                else {
                    continue;
                };
                let Some(tp_id) = graph.value(tp_out).producer() else {
                    continue;
                };
                let Some(conv_out) = graph.node(tp_id).inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(conv_id) = graph.value(conv_out).producer() else {
                    continue;
                };
                if self.skipped_views.contains(&conv_id) {
                    continue;
                }
                let conv_node = graph.node(conv_id);
                let conv_opset = graph.effective_opset(conv_node).unwrap_or(0);
                if !crate::causal_conv::matches(conv_node, conv_opset)
                    || !conv_node.overload.is_empty()
                    || conv_node.has_runtime_artifact()
                    || conv_node
                        .input_values()
                        .chain(conv_node.output_values())
                        .any(|vid| graph.value(vid).dtype() != DataType::Float32)
                {
                    continue;
                }
                let Ok(conv_spec) = crate::causal_conv::Spec::parse(conv_node, conv_opset) else {
                    continue;
                };
                if !conv_spec.silu || !conv_spec.present {
                    continue;
                }
                let [Some(conv_x), Some(conv_w), None, Some(conv_past)] = conv_node.inputs() else {
                    continue;
                };
                let [Some(conv_y), Some(conv_present)] = conv_node.outputs() else {
                    continue;
                };
                if *conv_y != conv_out {
                    continue;
                }
                let (Ok(sx), Ok(sw), Ok(sp)) = (
                    logical_shape(graph, *conv_x),
                    logical_shape(graph, *conv_w),
                    logical_shape(graph, *conv_past),
                ) else {
                    continue;
                };
                let Ok([batch, channels, length, taps, history, dilation]) =
                    conv_spec.geometry(&sx, &sw, None, Some(&sp))
                else {
                    continue;
                };
                if batch != 1 || length != 1 || taps != 4 || history != 3 || dilation != 1 {
                    continue;
                }
                let Some((tp_check, [(s0, v0, w0), (s1, v1, w1), (s2, v2, w2)])) =
                    conv_channel_parts(graph, conv_out)
                else {
                    continue;
                };
                if tp_check != tp_id || s0 != q_slice_id || v0 != q_slice_out {
                    continue;
                }
                let Some((qr_id, qr_out, [qh, qw])) = conv_part_reshape(graph, v0, w0) else {
                    continue;
                };
                let Some((kr_id, kr_out, [kh, kw])) = conv_part_reshape(graph, v1, w1) else {
                    continue;
                };
                let head_dim = crate::causal_conv::NORMALIZATION_HEAD_WIDTH;
                if qr_id != q_reshape_id
                    || qr_out != q_in
                    || kr_out != k_in
                    || qw != head_dim
                    || kw != head_dim
                {
                    continue;
                }
                // Verify LA geometry matches head_dim=128 and total channels.
                let Ok(la_past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *la_past_shape.as_slice() else {
                    continue;
                };
                if dk != head_dim as usize
                    || dv != head_dim as usize
                    || qh * head_dim != w0
                    || kh * head_dim != w1
                    || (sh as i32) * head_dim != w2
                    || (w0 + w1 + w2) as usize != channels
                {
                    continue;
                }
                // Match V path: either direct `la_v_in == v2` or `packed_head_view`
                // (`v2 -> [optional Reshape] -> Transpose([0,1,3,2,4]) -> Reshape -> la_v_in`).
                let mut extra_skip = vec![conv_id, tp_id, s0, s1, s2, qr_id, kr_id];
                let value_view = if la_v_in == v2 {
                    if graph.outputs().contains(&v2) || graph.uses(v2).as_slice() != [(la_id, 2)] {
                        continue;
                    }
                    None
                } else if let Some((v_src, [vg, vc, vw])) = packed_head_view(graph, la_v_in)
                    && vw == head_dim
                    && vg * vc == sh as i32
                    && !graph.outputs().contains(&la_v_in)
                    && graph.uses(la_v_in).as_slice() == [(la_id, 2)]
                {
                    let la_opset = graph.effective_opset(la).unwrap_or(0);
                    if !crate::linear_attention::Spec::parse(la, la_opset)
                        .is_ok_and(|spec| spec.admits_value_head_view(vg, vc))
                    {
                        continue;
                    }
                    let v_out_reshape = graph.value(la_v_in).producer().unwrap();
                    let v_perm_val = graph.node(v_out_reshape).inputs()[0].unwrap();
                    let v_perm_node = graph.value(v_perm_val).producer().unwrap();
                    if graph.outputs().contains(&v_perm_val)
                        || graph.uses(v_perm_val).as_slice() != [(v_out_reshape, 0)]
                    {
                        continue;
                    }
                    extra_skip.push(v_out_reshape);
                    extra_skip.push(v_perm_node);
                    if v_src == v2 {
                        if graph.outputs().contains(&v2)
                            || graph.uses(v2).as_slice() != [(v_perm_node, 0)]
                        {
                            continue;
                        }
                    } else if let Some(v_in_reshape) = graph.value(v_src).producer()
                        && graph.node(v_in_reshape).is_default_domain()
                        && graph.node(v_in_reshape).op_type == "Reshape"
                        && graph.node(v_in_reshape).inputs().first().copied().flatten() == Some(v2)
                        && !graph.outputs().contains(&v_src)
                        && graph.uses(v_src).as_slice() == [(v_perm_node, 0)]
                        && !graph.outputs().contains(&v2)
                        && graph.uses(v2).as_slice() == [(v_in_reshape, 0)]
                    {
                        extra_skip.push(v_in_reshape);
                    } else {
                        continue;
                    }
                    Some(([vg, vc, vw], true))
                } else {
                    continue;
                };
                // Ensure conv_present is not consumed before la_pos and all conv inputs are ready before la_pos.
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(*conv_x) || !ready(*conv_w) || !ready(*conv_past) {
                    continue;
                }
                if graph
                    .uses(*conv_present)
                    .iter()
                    .any(|&(consumer, _)| order_pos.get(&consumer).is_some_and(|&p| p <= la_pos))
                {
                    continue;
                }
                matched_conv_la.push((
                    la_id,
                    FusedConvLa {
                        conv_id,
                        conv_x: *conv_x,
                        conv_w: *conv_w,
                        conv_past: *conv_past,
                        conv_present: *conv_present,
                        channels: channels as i32,
                        q_eps_bits: q_eps,
                        k_eps_bits: k_eps,
                        value_view,
                    },
                    extra_skip,
                ));
            }
            for (la_id, fusion, skips) in matched_conv_la {
                if !upgrade!(
                    DriftConvLa,
                    api,
                    self.selection,
                    self.skipped_views,
                    la_id,
                    skips,
                    [fusion.conv_present]
                ) {
                    continue;
                }

                self.fused_conv_la.insert(la_id, fusion);
            }
        }

        Ok(())
    }
    fn combine_projections(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        // Merge Q8SplitGate + Q8KvPair sharing the same activation into one 4-output shader.
        {
            let mut kv_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&kv_id, kv) in &self.q8_kv_pairs {
                kv_by_act
                    .entry(kv.activation)
                    .and_modify(|prev| {
                        if order_pos[&kv_id] < order_pos[prev] {
                            *prev = kv_id;
                        }
                    })
                    .or_insert(kv_id);
            }
            let mut matched = Vec::new();
            for (&sg_id, sg) in &self.q8_split_gates {
                if let Some(&kv_id) = kv_by_act.get(&sg.activation) {
                    let kv = &self.q8_kv_pairs[&kv_id];
                    if graph.value(sg.weights).producer().is_none()
                        && graph.value(kv.weights_a).producer().is_none()
                        && graph.value(kv.weights_b).producer().is_none()
                    {
                        matched.push((sg_id, kv_id));
                    }
                }
            }
            matched.sort_unstable_by_key(|&(a, b)| (order_pos[&a], order_pos[&b]));
            for (sg_id, kv_id) in matched {
                let (anchor, other) = if order_pos[&sg_id] < order_pos[&kv_id] {
                    (sg_id, kv_id)
                } else {
                    (kv_id, sg_id)
                };
                if let Some((sg, kv)) = selection::combine(
                    &mut self.q8_split_gates,
                    sg_id,
                    &mut self.q8_kv_pairs,
                    kv_id,
                    || {
                        upgrade!(
                            DriftQkv,
                            api,
                            self.selection,
                            self.skipped_views,
                            anchor,
                            [other],
                            graph.node(other).output_values()
                        )
                    },
                ) {
                    self.q8_qkv_gates.insert(anchor, (sg, kv, sg_id));
                }
            }
        }
        // Merge PackedSwiGluPair (`shared_expert`) + single-row paired FP32 MatMul
        // (`MoE router [256, 2048]` + `shared_expert_gate [1, 2048]`) sharing the
        // exact same activation into one 3-output shader (`-40` dispatches).
        if crate::drift::builder::supports_x(device_info, 64) {
            let mut sw_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&sw_id, sw) in &self.packed_swiglu_pairs {
                if sw.format == nxrt_ir::dequantize_packed::Format::Q8_0
                    && let Ok(in_s) = logical_shape(graph, sw.activation)
                    && let Ok(out_s) = logical_shape(graph, sw.output)
                    && let Some((&depth, in_p)) = in_s.split_last()
                    && let Some((&cols, out_p)) = out_s.split_last()
                    && nxrt_ir::checked_numel(in_p) == Some(1)
                    && in_p == out_p
                    && depth.is_multiple_of(32)
                    && depth / 32 >= 32
                    && cols.is_multiple_of(4)
                    && graph.value(sw.gate_weights).producer().is_none()
                    && graph.value(sw.up_weights).producer().is_none()
                {
                    sw_by_act
                        .entry(sw.activation)
                        .and_modify(|prev| {
                            if order_pos[&sw_id] < order_pos[prev] {
                                *prev = sw_id;
                            }
                        })
                        .or_insert(sw_id);
                }
            }
            let mut matched = Vec::new();
            for (&pm_id, &[wide, gate]) in &self.paired_matmuls {
                if self.skipped_views.contains(&pm_id)
                    || graph.value(wide.weights).producer().is_some()
                    || graph.value(gate.weights).producer().is_some()
                {
                    continue;
                }
                let pm = graph.node(pm_id);
                let Some(left) = pm.inputs().first().copied().flatten() else {
                    continue;
                };
                let Ok(wide_out_t) = tensor(graph, wide.output) else {
                    continue;
                };
                let Ok(gate_out_t) = tensor(graph, gate.output) else {
                    continue;
                };
                if wide_out_t.shape()[0] != 1
                    || wide_out_t.shape()[1] != 1
                    || wide_out_t.shape()[2] != 1
                    || wide_out_t.shape()[3] % 4 != 0
                    || gate_out_t.shape() != [1, 1, 1, 1]
                {
                    continue;
                }
                let Some(&sw_id) = sw_by_act.get(&left) else {
                    continue;
                };
                matched.push((pm_id, sw_id));
            }
            matched.sort_unstable_by_key(|&(a, b)| (order_pos[&a], order_pos[&b]));
            for (pm_id, sw_id) in matched {
                let (anchor, other) = if order_pos[&pm_id] < order_pos[&sw_id] {
                    (pm_id, sw_id)
                } else {
                    (sw_id, pm_id)
                };
                if let Some((pair_ports, sw)) = selection::combine(
                    &mut self.paired_matmuls,
                    pm_id,
                    &mut self.packed_swiglu_pairs,
                    sw_id,
                    || {
                        upgrade!(
                            DriftSwiGluRouter,
                            api,
                            self.selection,
                            self.skipped_views,
                            anchor,
                            [other],
                            graph.node(other).output_values()
                        )
                    },
                ) {
                    self.q8_swiglu_routers.insert(anchor, (sw, pair_ports));
                }
            }
        }
        // Merge paired single-row QSA `RMSNorm+RoPE` layouts sharing (cos, sin, width, rotary).
        {
            let mut by_key: HashMap<(ValueId, ValueId, i32, usize), Vec<NodeId>> = HashMap::new();
            for &nid in &self.order {
                if let Some(layout) = self.rotary_layouts.get(&nid)
                    && layout.rms.is_some()
                    && let Ok(out_t) = tensor(graph, layout.output)
                    && let [1, 1, _, width] = out_t.shape()
                {
                    by_key
                        .entry((layout.cos, layout.sin, width, layout.rotary))
                        .or_default()
                        .push(nid);
                }
            }
            for (_, ids) in by_key {
                for chunk in ids.chunks_exact(2) {
                    let (a_id, b_id) = (chunk[0], chunk[1]);
                    let out_a = self.rotary_layouts[&a_id].output;
                    let a_used_before_b = graph
                        .consumers(out_a)
                        .into_iter()
                        .any(|cid| order_pos.get(&cid).is_some_and(|&p| p < order_pos[&b_id]));
                    if a_used_before_b {
                        continue;
                    }
                    if !upgrade!(
                        DriftRotaryRms,
                        api,
                        self.selection,
                        self.skipped_views,
                        b_id,
                        [a_id],
                        [out_a]
                    ) {
                        continue;
                    }
                    if let (Some(la), Some(lb)) = (
                        self.rotary_layouts.remove(&a_id),
                        self.rotary_layouts.remove(&b_id),
                    ) {
                        self.rotary_rms_pairs.insert(b_id, (la, lb));
                    }
                }
            }
        }

        Ok(())
    }
    fn routed_experts(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        let subgroup = self.subgroup;
        // Fuse FFN `shared_expert down + scalar gate` (`q8_gated_projs`) directly
        // into `expert_weighted_down` (`PackedGroupedMatMul` Q4_K down mixture) when
        // both feed the same 4-input `DriftStreamWriteback` (`-40` dispatches,
        // overlapping 44 MB shared_down with MoE down and dropping `second_block`).
        if crate::drift::builder::supports_x(device_info, 96) {
            // Map each output produced by `q8_swiglu_routers` to its anchor position.
            let mut anchor_pos_by_val: HashMap<ValueId, usize> = HashMap::new();
            for (&anchor_id, (sw, [wide, gate])) in &self.q8_swiglu_routers {
                if let Some(&pos) = order_pos.get(&anchor_id) {
                    anchor_pos_by_val.insert(sw.output, pos);
                    anchor_pos_by_val.insert(wide.output, pos);
                    anchor_pos_by_val.insert(gate.output, pos);
                }
            }
            let ready_before = |vid: ValueId, position: usize| {
                if let Some(&anchor) = anchor_pos_by_val.get(&vid) {
                    return anchor < position;
                }
                // Inputs and initializers are available even to the first node.
                graph.value(vid).producer().is_none_or(|pid| {
                    order_pos
                        .get(&pid)
                        .is_some_and(|&producer| producer < position)
                })
            };
            let mut matched_sd = Vec::new();
            for &wb_id in &self.order {
                let wb = graph.node(wb_id);
                if !is_drift_op(wb, crate::drift::stream_writeback::OP) {
                    continue;
                }
                let [Some(_orig), Some(b0), Some(_gates), Some(b1)] = wb.inputs() else {
                    continue;
                };
                for &(moe_val, sh_val) in &[(*b0, *b1), (*b1, *b0)] {
                    let Some(sh_id) = graph.value(sh_val).producer() else {
                        continue;
                    };
                    let Some(sh_gated) = self.q8_gated_projs.get(&sh_id) else {
                        continue;
                    };
                    if sh_val != sh_gated.output || !self.selection.private_edge(sh_val) {
                        continue;
                    }
                    // Unwrap optional private Reshape on MoE down mixture output.
                    let pg_out = if let Some(pid) = graph.value(moe_val).producer()
                        && self.selection.private_edge(moe_val)
                        && graph.node(pid).is_default_domain()
                        && graph.node(pid).op_type == "Reshape"
                        && graph.node(pid).overload.is_empty()
                        && !graph.node(pid).has_runtime_artifact()
                        && let [Some(src), Some(sh)] = graph.node(pid).inputs()
                        && graph.is_constant_initializer(*sh)
                    {
                        *src
                    } else {
                        moe_val
                    };
                    if !self.selection.private_edge(pg_out) {
                        continue;
                    }
                    let Some(pg_id) = graph.value(pg_out).producer() else {
                        continue;
                    };
                    let Some(&pg_pos) = order_pos.get(&pg_id) else {
                        continue;
                    };
                    if self.skipped_views.contains(&pg_id)
                        || self.fused_grouped_shared_downs.contains_key(&pg_id)
                    {
                        continue;
                    }
                    let pg = graph.node(pg_id);
                    if !crate::packed_grouped::accepts_graph(pg) || pg.inputs().len() != 6 {
                        continue;
                    }
                    let Ok(act_shape) = logical_shape(graph, pg.inputs()[0].unwrap()) else {
                        continue;
                    };
                    let Ok(out_shape) = logical_shape(graph, pg_out) else {
                        continue;
                    };
                    if act_shape.first().copied() != Some(1) {
                        continue;
                    }
                    let Some(&width) = out_shape.last() else {
                        continue;
                    };
                    let Ok(sh_in_shape) = logical_shape(graph, sh_gated.activation) else {
                        continue;
                    };
                    let Ok(sh_out_shape) = logical_shape(graph, sh_gated.output) else {
                        continue;
                    };
                    let Some((&sh_k, sh_in_p)) = sh_in_shape.split_last() else {
                        continue;
                    };
                    if sh_out_shape.last().copied() != Some(width)
                        || nxrt_ir::checked_numel(sh_in_p) != Some(1)
                        || sh_k == 0
                        || !sh_k.is_multiple_of(32)
                    {
                        continue;
                    }
                    // Verify down bank is Q4_K and selections <= 8 and all shared inputs are ready before pg_id.
                    let Ok(down_meta) = nxrt_ir::dequantize_packed::Metadata::from_node(pg) else {
                        continue;
                    };
                    if down_meta.format() != nxrt_ir::dequantize_packed::Format::Q4K {
                        continue;
                    }
                    if pg.attr("down_format").and_then(|v| v.as_str())
                        != Some(nxrt_ir::dequantize_packed::Format::Q4K.name())
                    {
                        continue;
                    }
                    let Some(sel) = pg.attr("mixture_selections").and_then(|v| v.as_int()) else {
                        continue;
                    };
                    if !(1..=8).contains(&sel) {
                        continue;
                    }
                    if ![sh_gated.activation, sh_gated.weights, sh_gated.gate_scalar]
                        .into_iter()
                        .all(|value| ready_before(value, pg_pos))
                    {
                        continue;
                    }
                    matched_sd.push((wb_id, pg_id, sh_id, moe_val, sh_k));
                    break;
                }
            }
            matched_sd.sort_unstable_by_key(|&(wb, pg, sh, _, _)| (wb, pg, sh));
            for (wb_id, pg_id, sh_id, moe_val, sh_k) in matched_sd {
                if !self.q8_gated_projs.contains_key(&sh_id)
                    || self.fused_grouped_shared_downs.contains_key(&pg_id)
                    || self.wb_combined_block.contains_key(&wb_id)
                    || !upgrade!(
                        DriftGroupedSharedDown,
                        api,
                        self.selection,
                        self.skipped_views,
                        pg_id,
                        [sh_id],
                        [self.q8_gated_projs[&sh_id].output]
                    )
                {
                    continue;
                }
                if let Some(sh_gated) = self.q8_gated_projs.remove(&sh_id) {
                    self.fused_grouped_shared_downs
                        .insert(pg_id, (sh_gated, sh_k));
                    self.wb_combined_block.insert(wb_id, moe_val);
                }
            }
        }
        // Fuse single-token `TopK` router (`Softmax + TopK + normalize`) directly
        // into `fast_q4k_swiglu` when its weights and indices feed only one
        // `PackedGrouped` Q4_K SwiGLU + down mixture node.
        {
            let mut matched_rg = Vec::new();
            for (&topk_id, router) in &self.routers {
                if graph.outputs().contains(&router.weights)
                    || graph.outputs().contains(&router.indices)
                {
                    continue;
                }
                let Ok(score_shape) = logical_shape(graph, router.scores) else {
                    continue;
                };
                if score_shape != [1, router.channels] {
                    continue;
                }
                let [(pg_id, 2)] = *graph.uses(router.indices).as_slice() else {
                    continue;
                };
                let [(pg_id_w, 5)] = *graph.uses(router.weights).as_slice() else {
                    continue;
                };
                if pg_id != pg_id_w
                    || self.skipped_views.contains(&pg_id)
                    || self.fused_router_grouped.contains_key(&pg_id)
                {
                    continue;
                }
                let pg_node = graph.node(pg_id);
                if !crate::packed_grouped::accepts_graph(pg_node)
                    || pg_node.inputs().len() != 6
                    || pg_node.outputs().len() != 1
                {
                    continue;
                }
                let Some(pg_out) = pg_node.outputs()[0] else {
                    continue;
                };
                if graph.value(pg_out).dtype() != DataType::Float32 {
                    continue;
                }
                let Some(act_id) = pg_node.inputs()[0] else {
                    continue;
                };
                let Ok(act_shape) = logical_shape(graph, act_id) else {
                    continue;
                };
                if act_shape.first().copied() != Some(1) {
                    continue;
                }
                if !crate::packed_grouped::can_fuse_router(
                    pg_node,
                    1,
                    router.channels,
                    router.k,
                    subgroup,
                ) {
                    continue;
                }
                matched_rg.push((topk_id, pg_id));
            }
            matched_rg.sort_unstable();
            for (topk_id, pg_id) in matched_rg {
                if !self.routers.contains_key(&topk_id)
                    || self.fused_router_grouped.contains_key(&pg_id)
                    || !upgrade!(
                        DriftRouterGrouped,
                        api,
                        self.selection,
                        self.skipped_views,
                        pg_id,
                        [topk_id]
                    )
                {
                    continue;
                }
                if let Some(router) = self.routers.remove(&topk_id) {
                    self.fused_router_grouped.insert(pg_id, router);
                }
            }
        }
        if graph_timer().is_some() {
            let q4_pairs = self
                .packed_swiglu_pairs
                .values()
                .filter(|pair| pair.format == nxrt_ir::dequantize_packed::Format::Q4_0)
                .count();
            eprintln!("drift-q4_0-fusions swiglu={q4_pairs}");
            eprintln!(
                "drift-q8-fusions swiglu={} scalar_gated={} split_gate={} kv_pair={} qkv_gate={} swiglu_router={} rotary_pair={} input_gated={} q8_half_pair={} la_gated_rms={} conv_la={} grouped_shared_down={} router_grouped={}",
                self.packed_swiglu_pairs.len() - q4_pairs,
                self.q8_gated_projs.len(),
                self.q8_split_gates.len(),
                self.q8_kv_pairs.len(),
                self.q8_qkv_gates.len(),
                self.q8_swiglu_routers.len(),
                self.rotary_rms_pairs.len(),
                self.q8_input_gated_projs.len(),
                self.q8_half_pairs.len(),
                self.fused_la_gated_rms.len(),
                self.fused_conv_la.len(),
                self.fused_grouped_shared_downs.len(),
                self.fused_router_grouped.len(),
            );
        }

        Ok(())
    }
    fn state_updates(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        let subgroup = self.subgroup;
        let mut la_valid_where_consumers: HashMap<NodeId, (NodeId, NodeId)> = HashMap::new();
        let mut valid_mask_candidates: Vec<(ValueId, Vec<NodeId>)> = Vec::new();
        for node in graph.nodes().values() {
            let Some(pair) = match_la_valid_where_pair(graph, node, Some(&self.skipped_views))
            else {
                continue;
            };
            if !upgrade!(
                DriftValidWherePair,
                api,
                self.selection,
                self.skipped_views,
                node.id(),
                [pair.decay_where, pair.beta_where]
            ) {
                continue;
            }

            self.la_valid_tokens
                .insert(node.id(), (pair.vt_id, pair.decay_inner, pair.beta_inner));
            la_valid_where_consumers.insert(node.id(), (pair.decay_where, pair.beta_where));
            valid_mask_candidates.push((pair.mask_id, pair.mask_nodes));
        }
        for (mask_id, mask_nodes) in valid_mask_candidates {
            if !graph.outputs().contains(&mask_id)
                && graph
                    .uses(mask_id)
                    .iter()
                    .all(|(cid, _)| self.skipped_views.contains(cid))
            {
                for nid in mask_nodes {
                    self.selection.prune(nid, &mut self.skipped_views);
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
                    .la_valid_tokens
                    .get(&node.id())
                    .zip(la_valid_where_consumers.get(&node.id()))
                    .map(|(&(_, d_inner, b_inner), &(d_where, b_where))| {
                        ((d_inner, d_where, 1u32), (b_inner, b_where, 1u32))
                    });
                if let Some(fused) =
                    match_recurrent_gates(graph, node, &self.skipped_views, override_gates)
                {
                    if !upgrade!(
                        DriftRecurrentGates,
                        api,
                        self.selection,
                        self.skipped_views,
                        node.id(),
                        fused.skipped.iter().copied()
                    ) {
                        continue;
                    }

                    self.fused_recurrent_gates.insert(node.id(), fused);
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-fused-recurrent-gates count={}",
                    self.fused_recurrent_gates.len()
                );
            }
        }
        let mut conv_valid_add_candidates: Vec<NodeId> = Vec::new();
        for node in graph.nodes().values() {
            let opset = graph.effective_opset(node).unwrap_or(0);
            if self.skipped_views.contains(&node.id())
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
            if self.skipped_views.contains(&in_tid) || self.skipped_views.contains(&out_tid) {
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
                proposal = proposal.inline_offsets(gather, add);
            }
            if !self
                .selection
                .commit(proposal, &mut self.skipped_views, || {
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
            self.token_major_convs.insert(
                node.id(),
                TokenMajorConv {
                    src: *src_val,
                    out: *out_val,
                    valid_present: valid_pair,
                },
            );
        }
        for add_id in conv_valid_add_candidates {
            self.selection.prune(add_id, &mut self.skipped_views);
        }

        if subgroup && crate::drift::builder::supports_x(device_info, 32) {
            let supports_128 = crate::drift::builder::supports_x(device_info, 128);
            for node in graph.nodes().values() {
                if let Some(fusion) = match_flat_stream_rms(graph, &self.matcher, node)
                    && (fusion.tokens == 1 || supports_128)
                    && !self.skipped_views.contains(&node.id())
                    && !self.skipped_views.contains(&fusion.norm)
                {
                    if !admit!(
                        DriftFlatStreamRms,
                        api,
                        self.selection,
                        self.skipped_views,
                        node.id(),
                        fusion.private_input_view.into_iter().chain([fusion.norm])
                    ) {
                        continue;
                    }
                    self.flat_norms.insert(node.id(), fusion);
                }
            }
            // Fuse `StreamWriteback` with an immediately following `flat_grouped_rms`
            // consuming its updated 4-stream residual (`[1, 1, tokens, 4 * width]`, `width <= 2048`).
            if supports_128 {
                let mut matched_flats = Vec::new();
                for (&flat_id, fusion) in &self.flat_norms {
                    if fusion.streams != 4 || fusion.width % 4 != 0 || fusion.width > 2048 {
                        continue;
                    }
                    let Some(wb_id) = graph.value(fusion.input).producer() else {
                        continue;
                    };
                    let Some(&wb_pos) = order_pos.get(&wb_id) else {
                        continue;
                    };
                    if self.skipped_views.contains(&wb_id) || self.fused_wb_rms.contains_key(&wb_id)
                    {
                        continue;
                    }
                    let wb = graph.node(wb_id);
                    if !is_drift_op(wb, crate::drift::stream_writeback::OP)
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
                        && !self.skipped_views.contains(&spid)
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
                        self.selection,
                        self.skipped_views,
                        wb_id,
                        skip_scale_reshape.into_iter().chain([flat_id]),
                        [self.flat_norms[&flat_id].output]
                    ) {
                        continue;
                    }
                    if let Some(mut fusion) = self.flat_norms.remove(&flat_id) {
                        fusion.scale = effective_scale;
                        self.fused_wb_rms.insert(wb_id, fusion);
                    }
                }
            }
        }

        Ok(())
    }
    fn terminal_regions(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.graph;
        let order_pos = self.selection.schedule();
        let subgroup = self.subgroup;
        {
            if subgroup && crate::drift::builder::supports_x(device_info, 128) {
                for (anchor, spec) in crate::drift::prologue_fusion::match_conditioned_ngram_gate(
                    graph,
                    &self.matcher,
                    &self.flat_norms,
                    &order_pos,
                    &self.skipped_views,
                ) {
                    if !upgrade!(
                        DriftConditionedNgramGate,
                        api,
                        self.selection,
                        self.skipped_views,
                        anchor,
                        spec.skipped.iter().copied(),
                        [spec.raw_out, spec.norm_out]
                    ) {
                        continue;
                    }
                    for &fid in &spec.consumed_flat_norms {
                        self.flat_norms.remove(&fid);
                    }

                    self.fused_ngram_gates.insert(anchor, spec);
                }
                for (anchor, spec) in crate::drift::prologue_fusion::match_residual_add_rms(
                    graph,
                    &self.matcher,
                    &self.flat_norms,
                    &order_pos,
                    &self.skipped_views,
                ) {
                    if !upgrade!(
                        DriftResidualAddRms,
                        api,
                        self.selection,
                        self.skipped_views,
                        anchor,
                        spec.skipped.iter().copied(),
                        [spec.sum_out, spec.norm_out]
                    ) {
                        continue;
                    }
                    self.flat_norms.remove(&spec.flat_id);

                    self.fused_residual_add_rms.insert(anchor, spec);
                }
            }
            for (anchor, spec) in crate::drift::prologue_fusion::match_ngram_hash(
                graph,
                &self.order,
                &order_pos,
                &self.skipped_views,
            ) {
                if !admit!(
                    DriftNgramHash,
                    api,
                    self.selection,
                    self.skipped_views,
                    anchor,
                    spec.skipped.iter().copied(),
                    [spec.present_tokens, spec.indices]
                ) {
                    continue;
                }

                self.fused_ngram_hashes.insert(anchor, spec);
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-flat-stream-rms standalone={} fused_with_writeback={} ngram_gate={} residual_add_rms={} ngram_hash={}",
                    self.flat_norms.len(),
                    self.fused_wb_rms.len(),
                    self.fused_ngram_gates.len(),
                    self.fused_residual_add_rms.len(),
                    self.fused_ngram_hashes.len(),
                );
            }
        }
        {
            for pair in scatter_pairs::discover(
                graph,
                &self.order,
                &self.skipped_views,
                &self.packed_update_casts,
                &self.in_place_scatter_outputs,
            ) {
                let (a, b) = (pair.first, pair.anchor);
                let out_a = graph.node(a).outputs()[0].unwrap();
                // Delaying a write to b is legal only if no earlier reader needs it.
                match pair.kind {
                    scatter_pairs::Kind::Elements
                        if admit!(
                            DriftScatterPair,
                            api,
                            self.selection,
                            self.skipped_views,
                            b,
                            [a],
                            [out_a]
                        ) =>
                    {
                        self.scatter_pairs.insert(b, (a, b));
                    }
                    scatter_pairs::Kind::Tensor
                        if admit!(
                            DriftTensorScatterPair,
                            api,
                            self.selection,
                            self.skipped_views,
                            b,
                            [a],
                            [out_a]
                        ) =>
                    {
                        self.tensor_scatter_pairs.insert(b, (a, b));
                    }
                    _ => {}
                }
            }
            if graph_timer().is_some() {
                eprintln!(
                    "drift-scatter-pairs count={}",
                    self.scatter_pairs.len() + self.tensor_scatter_pairs.len()
                );
            }
        }
        // Fuse private `pkg.nxrt._private.drift::IndexVisibility(indices [1, S, W]) -> Unsqueeze -> Attention`
        // directly into compact sparse-indexed Attention, skipping the O(S * ctx) bool mask.
        if subgroup && crate::drift::builder::supports_x(device_info, 128) {
            for matched in self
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
                if !is_drift_op(vis, crate::drift::visibility::OP)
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
                        self.selection,
                        self.skipped_views,
                        attn_id,
                        [vis_id, unsq_id]
                    ) {
                        continue;
                    }

                    self.sparse_attention_indices
                        .insert(attn_id, (src_indices, *width));
                }
            }
            if graph_timer().is_some() && !self.sparse_attention_indices.is_empty() {
                eprintln!(
                    "drift-sparse-indexed-attention count={}",
                    self.sparse_attention_indices.len()
                );
            }
        }
        if !self.ordered_weight_layouts.is_empty()
            && subgroup
            && crate::drift::builder::supports_x(device_info, 32)
        {
            for &id in &self.order {
                if let Some(pair) = flat_swiglu::recognize(
                    graph,
                    &self.matcher,
                    graph.node(id),
                    &self.ordered_weight_layouts,
                    &self.skipped_views,
                ) {
                    if !admit!(
                        DriftFlatPair,
                        api,
                        self.selection,
                        self.skipped_views,
                        id,
                        pair.private.into_iter().chain(pair.swish)
                    ) {
                        continue;
                    }
                    self.flat_pairs.insert(id, pair);
                }
            }
            if graph_timer().is_some() && !self.flat_pairs.is_empty() {
                eprintln!("drift-flat-swiglu count={}", self.flat_pairs.len());
            }
        }
        let projection_scratch =
            if device_info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) != 0
                && device_info.max_threads_per_group >= 128
                && device_info.max_group_size[0] >= 128
            {
                device_info.max_workgroup_bytes as usize
            } else {
                0
            };
        self.split_gates = math29::split::schedule(
            graph,
            &mut self.skipped_views,
            projection_scratch,
            &mut self.selection,
            || dispatch!(DriftSplitGate, api),
        );
        self.affine = affine_projection::Plan::find(graph);
        // Packed word inputs cannot fall back to plain FP32. Validate ownership
        // here too, and decline the whole candidate on conflicting decoders.
        for (anchor, decoded) in self
            .affine
            .embeddings
            .iter()
            .map(|(&id, e)| (id, e.decoded.as_slice()))
            .chain(
                self.affine
                    .products
                    .iter()
                    .map(|(&id, p)| (id, p.decoded.as_slice())),
            )
        {
            if !admit!(
                DriftAffineDecode,
                api,
                self.selection,
                self.skipped_views,
                anchor,
                decoded.iter().copied()
            ) {
                return Err(unsupported(
                    graph.node(anchor),
                    "affine decoder overlaps another selected region or crosses a live use",
                ));
            }
        }
        self.biased_projections = if projection_scratch > 0 {
            half_projection::biased_projections(
                graph,
                &self.matcher,
                &mut self.skipped_views,
                &self.affine,
                projection_scratch,
                &mut self.selection,
                || dispatch!(DriftHalfBias, api),
            )
        } else {
            HashMap::new()
        };
        if !self.biased_projections.is_empty() && graph_timer().is_some() {
            eprintln!("drift-half-biased count={}", self.biased_projections.len());
        }

        Ok(())
    }
}
