use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) fused_grouped_shared_downs: HashMap<NodeId, (Q8ScalarGate, usize)>,

    pub(super) routers: HashMap<NodeId, RouterProjection>,
    pub(super) fused_router_grouped: HashMap<NodeId, RouterProjection>,
}

impl Discovery<'_> {
    pub(super) fn routed_experts(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        let subgroup = self.layout.subgroup;
        // Fuse FFN `shared_expert down + scalar gate` (`q8_gated_projs`) directly
        // into `expert_weighted_down` (`PackedGroupedMatMul` Q4_K down mixture) when
        // both feed the same 4-input `DriftStreamWriteback` (`-40` dispatches,
        // overlapping 44 MB shared_down with MoE down and dropping `second_block`).
        if subgroup {
            // Map each output produced by `q8_swiglu_routers` to its anchor position.
            let mut anchor_pos_by_val: HashMap<ValueId, usize> = HashMap::new();
            for (&anchor_id, (sw, [wide, gate])) in &self.quantized.q8_swiglu_routers {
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
                if !dense_call(graph, wb, crate::drift::stream_writeback::OP) {
                    continue;
                }
                let [Some(_orig), Some(b0), Some(_gates), Some(b1)] = wb.inputs() else {
                    continue;
                };
                for &(moe_val, sh_val) in &[(*b0, *b1), (*b1, *b0)] {
                    let Some(sh_id) = graph.value(sh_val).producer() else {
                        continue;
                    };
                    let Some(sh_gated) = self.quantized.q8_gated_projs.get(&sh_id) else {
                        continue;
                    };
                    if sh_val != sh_gated.output || !self.layout.selection.private_edge(sh_val) {
                        continue;
                    }
                    // Unwrap optional private Reshape on MoE down mixture output.
                    let pg_out = if let Some(pid) = graph.value(moe_val).producer()
                        && self.layout.selection.private_edge(moe_val)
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
                    if !self.layout.selection.private_edge(pg_out) {
                        continue;
                    }
                    let Some(pg_id) = graph.value(pg_out).producer() else {
                        continue;
                    };
                    let Some(&pg_pos) = order_pos.get(&pg_id) else {
                        continue;
                    };
                    if self.layout.skipped_views.contains(&pg_id)
                        || self.expert.fused_grouped_shared_downs.contains_key(&pg_id)
                    {
                        continue;
                    }
                    let pg = graph.node(pg_id);
                    if !crate::packed_grouped::accepts_graph_at(
                        pg,
                        graph.effective_opset(pg).unwrap_or_default(),
                    ) || pg.inputs().len() != 6
                    {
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
                    if !crate::packed_grouped::supports_shared(device_info, sel) {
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
                if !self.quantized.q8_gated_projs.contains_key(&sh_id)
                    || self.expert.fused_grouped_shared_downs.contains_key(&pg_id)
                    || self.state.wb_combined_block.contains_key(&wb_id)
                    || !upgrade!(
                        DriftGroupedSharedDown,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        pg_id,
                        [sh_id],
                        [self.quantized.q8_gated_projs[&sh_id].output]
                    )
                {
                    continue;
                }
                if let Some(sh_gated) = self.quantized.q8_gated_projs.remove(&sh_id) {
                    self.expert
                        .fused_grouped_shared_downs
                        .insert(pg_id, (sh_gated, sh_k));
                    self.state.wb_combined_block.insert(wb_id, moe_val);
                }
            }
        }
        // Fuse short-row `TopK` router (`Softmax + TopK + normalize`) directly
        // into `fast_q4k_swiglu` when its weights and indices feed only one
        // `PackedGrouped` Q4_K SwiGLU + down mixture node.
        {
            let mut matched_rg = Vec::new();
            for (&topk_id, router) in &self.expert.routers {
                if graph.outputs().contains(&router.weights)
                    || graph.outputs().contains(&router.indices)
                {
                    continue;
                }
                let Ok(score_shape) = logical_shape(graph, router.scores) else {
                    continue;
                };
                let [tokens, channels] = *score_shape.as_slice() else {
                    continue;
                };
                if channels != router.channels {
                    continue;
                }
                let [(pg_id, 2)] = *graph.uses(router.indices).as_slice() else {
                    continue;
                };
                let [(pg_id_w, 5)] = *graph.uses(router.weights).as_slice() else {
                    continue;
                };
                if pg_id != pg_id_w
                    || self.layout.skipped_views.contains(&pg_id)
                    || self.expert.fused_router_grouped.contains_key(&pg_id)
                {
                    continue;
                }
                let pg_node = graph.node(pg_id);
                if !crate::packed_grouped::accepts_graph_at(
                    pg_node,
                    graph.effective_opset(pg_node).unwrap_or_default(),
                ) || pg_node.inputs().len() != 6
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
                if act_shape.first().copied() != Some(tokens) {
                    continue;
                }
                if !crate::packed_grouped::supports_router(device_info, tokens)
                    || !crate::packed_grouped::can_fuse_router(
                        pg_node,
                        tokens,
                        router.channels,
                        router.k,
                        subgroup,
                    )
                {
                    continue;
                }
                matched_rg.push((topk_id, pg_id));
            }
            matched_rg.sort_unstable();
            for (topk_id, pg_id) in matched_rg {
                if !self.expert.routers.contains_key(&topk_id)
                    || self.expert.fused_router_grouped.contains_key(&pg_id)
                    || !upgrade!(
                        DriftRouterGrouped,
                        api,
                        self.layout.selection,
                        self.layout.skipped_views,
                        pg_id,
                        [topk_id]
                    )
                {
                    continue;
                }
                if let Some(router) = self.expert.routers.remove(&topk_id) {
                    self.expert.fused_router_grouped.insert(pg_id, router);
                }
            }
        }
        if graph_timer().is_some() {
            let q4_pairs = self
                .gate
                .packed_swiglu_pairs
                .values()
                .filter(|pair| pair.format == nxrt_ir::dequantize_packed::Format::Q4_0)
                .count();
            eprintln!("drift-q4_0-fusions swiglu={q4_pairs}");
            eprintln!(
                "drift-q8-fusions swiglu={} scalar_gated={} split_gate={} kv_pair={} qkv_gate={} swiglu_router={} rotary_pair={} input_gated={} q8_half_pair={} la_gated_rms={} conv_la={} grouped_shared_down={} router_grouped={}",
                self.gate.packed_swiglu_pairs.len() - q4_pairs,
                self.quantized.q8_gated_projs.len(),
                self.quantized.q8_split_gates.len(),
                self.quantized.q8_kv_pairs.len(),
                self.quantized.q8_qkv_gates.len(),
                self.quantized.q8_swiglu_routers.len(),
                self.gate.rotary_rms_pairs.len(),
                self.quantized.q8_input_gated_projs.len(),
                self.quantized.q8_half_pairs.len(),
                self.sequence.fused_la_gated_rms.len(),
                self.sequence.fused_conv_la.len(),
                self.expert.fused_grouped_shared_downs.len(),
                self.expert.fused_router_grouped.len(),
            );
        }

        Ok(())
    }
}
