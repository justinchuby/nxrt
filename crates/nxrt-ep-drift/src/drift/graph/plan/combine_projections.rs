use super::*;
impl Discovery<'_> {
    pub(super) fn combine_projections(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        // Merge Q8SplitGate + Q8KvPair sharing the same activation into one 4-output shader.
        {
            let mut kv_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&kv_id, kv) in &self.quantized.q8_kv_pairs {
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
            for (&sg_id, sg) in &self.quantized.q8_split_gates {
                if let Some(&kv_id) = kv_by_act.get(&sg.activation) {
                    let kv = &self.quantized.q8_kv_pairs[&kv_id];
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
                    &mut self.quantized.q8_split_gates,
                    sg_id,
                    &mut self.quantized.q8_kv_pairs,
                    kv_id,
                    || {
                        upgrade!(
                            DriftQkv,
                            api,
                            self.layout.selection,
                            self.layout.skipped_views,
                            anchor,
                            [other],
                            graph.node(other).output_values()
                        )
                    },
                ) {
                    self.quantized.q8_qkv_gates.insert(anchor, (sg, kv, sg_id));
                }
            }
        }
        // Merge PackedSwiGluPair (`shared_expert`) + single-row paired FP32 MatMul
        // (`MoE router [256, 2048]` + `shared_expert_gate [1, 2048]`) sharing the
        // exact same activation into one 3-output shader (`-40` dispatches).
        if crate::drift::builder::supports_x(device_info, 64) {
            let mut sw_by_act: HashMap<ValueId, NodeId> = HashMap::new();
            for (&sw_id, sw) in &self.gate.packed_swiglu_pairs {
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
            for (&pm_id, &[wide, gate]) in &self.projection.paired_matmuls {
                if self.layout.skipped_views.contains(&pm_id)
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
                    &mut self.projection.paired_matmuls,
                    pm_id,
                    &mut self.gate.packed_swiglu_pairs,
                    sw_id,
                    || {
                        upgrade!(
                            DriftSwiGluRouter,
                            api,
                            self.layout.selection,
                            self.layout.skipped_views,
                            anchor,
                            [other],
                            graph.node(other).output_values()
                        )
                    },
                ) {
                    self.quantized
                        .q8_swiglu_routers
                        .insert(anchor, (sw, pair_ports));
                }
            }
        }
        // Merge paired single-row QSA `RMSNorm+RoPE` layouts sharing (cos, sin, width, rotary).
        {
            let mut by_key: HashMap<(ValueId, ValueId, i32, usize), Vec<NodeId>> = HashMap::new();
            for &nid in &self.order {
                if let Some(layout) = self.gate.rotary_layouts.get(&nid)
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
                    let out_a = self.gate.rotary_layouts[&a_id].output;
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
                        self.layout.selection,
                        self.layout.skipped_views,
                        b_id,
                        [a_id],
                        [out_a]
                    ) {
                        continue;
                    }
                    if let (Some(la), Some(lb)) = (
                        self.gate.rotary_layouts.remove(&a_id),
                        self.gate.rotary_layouts.remove(&b_id),
                    ) {
                        self.gate.rotary_rms_pairs.insert(b_id, (la, lb));
                    }
                }
            }
        }

        Ok(())
    }
}
