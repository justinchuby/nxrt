use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) q8_gated_projs: HashMap<NodeId, Q8ScalarGate>,
    pub(super) q8_split_gates: HashMap<NodeId, Q8SplitGate>,
    pub(super) q8_kv_pairs: HashMap<NodeId, Q8KvPair>,
    pub(super) q8_qkv_gates: HashMap<NodeId, (Q8SplitGate, Q8KvPair, NodeId)>,
    pub(super) q8_swiglu_routers: HashMap<NodeId, (PackedSwiGluPair, [ProjectionPort; 2])>,
    pub(super) q8_half_pairs: HashMap<NodeId, Q8HalfPair>,
    pub(super) q8_input_gated_projs: HashMap<NodeId, Q8VectorInputGate>,
}

impl Discovery<'_> {
    pub(super) fn pair_quantized(
        &mut self,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        for node in graph.nodes().values() {
            if self.layout.skipped_views.contains(&node.id())
                || self.gate.gated_norms.contains_key(&node.id())
            {
                continue;
            }

            if let Some(pair) = match_packed_swiglu_pair(
                graph,
                &self.layout.matcher,
                node,
                &self.layout.skipped_views,
            ) {
                if fixed::Packed::from_match(&pair).matrix(graph).is_none()
                    || !self.layout.selection.commit(
                        selection::Candidate::new(
                            node.id(),
                            [pair.gate_proj, pair.up_proj].into_iter().chain(pair.swish),
                        ),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftPackedSwiGlu, api),
                    )
                {
                    continue;
                }
                self.gate.packed_swiglu_pairs.insert(node.id(), pair);
            }
        }
        for node in graph.nodes().values() {
            if self.layout.skipped_views.contains(&node.id())
                || self.gate.gated_norms.contains_key(&node.id())
                || self.gate.packed_swiglu_pairs.contains_key(&node.id())
            {
                continue;
            }
            if let Some(gated) = match_q8_scalar_gate(
                graph,
                &self.layout.matcher,
                node,
                &self.layout.skipped_views,
            ) {
                if !self.layout.selection.commit(
                    selection::Candidate::new(node.id(), [gated.proj]),
                    &mut self.layout.skipped_views,
                    || enabled!(DriftQ8ScalarGate, api),
                ) {
                    continue;
                }
                self.quantized.q8_gated_projs.insert(node.id(), gated);
            }
        }
        // Match QSA Q+gate: single-row Q8_0 PackedMatMul -> Reshape([..., G, 2*W])
        // -> Slice(0..W) & Slice(W..2*W) [+ optional Reshape + optional Sigmoid].
        for node in graph.nodes().values() {
            if self.layout.skipped_views.contains(&node.id()) {
                continue;
            }
            if let Some(sg) = match_q8_split_gate(graph, node, &self.layout.skipped_views) {
                if !admit!(
                    DriftQ8SplitGate,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    node.id(),
                    sg.skipped.iter().copied(),
                    [sg.out0, sg.out1]
                ) {
                    continue;
                }
                self.quantized.q8_split_gates.insert(node.id(), sg);
            }
        }
        // Match QSA K + V: two single-row Q8_0 PackedMatMul nodes sharing one
        // activation with identical [n, k] (n <= 1024, n % 4 == 0).
        let mut by_act_nk: HashMap<(ValueId, usize, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &self.order {
            if self.layout.skipped_views.contains(&nid)
                || self.quantized.q8_split_gates.contains_key(&nid)
            {
                continue;
            }
            let node = graph.node(nid);
            if node.domain() != nxrt_ir::RUNTIME_DOMAIN
                || node.op_type != nxrt_ir::packed_matmul::OP
            {
                continue;
            }
            let Some(meta) = fp32_bank(graph, node) else {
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
                let op = Q8KvPair {
                    activation: act,
                    weights_a: w1,
                    weights_b: w2,
                    out_a: o1,
                    out_b: o2,
                    bias_a: None,
                    bias_b: None,
                };
                if op.matrix(graph).is_none()
                    || [o1, o2]
                        .into_iter()
                        .any(|v| !self.layout.selection.exposed(v) && graph.consumers(v).is_empty())
                    || !self.layout.selection.commit(
                        selection::Candidate::new(*first, [*second]).publish([o2]),
                        &mut self.layout.skipped_views,
                        || enabled!(DriftParallelPacked, api),
                    )
                {
                    continue;
                }
                self.quantized.q8_kv_pairs.insert(*first, op);
            }
        }
        for &nid in &self.order {
            let proj = graph.node(nid);
            if self.quantized.q8_split_gates.contains_key(&nid)
                || self.quantized.q8_kv_pairs.contains_key(&nid)
            {
                continue;
            }
            if let Some(ig) = match_q8_vector_input_gate(graph, proj, &self.layout.skipped_views) {
                if ig.skipped.iter().any(|s| {
                    self.gate.packed_swiglu_pairs.contains_key(s)
                        || self.gate.gated_norms.contains_key(s)
                        || self.quantized.q8_gated_projs.contains_key(s)
                }) {
                    continue;
                }
                if !self.layout.selection.commit(
                    selection::Candidate::new(nid, ig.skipped.iter().copied()),
                    &mut self.layout.skipped_views,
                    || enabled!(DriftQ8VectorGate, api),
                ) {
                    continue;
                }
                self.quantized.q8_input_gated_projs.insert(nid, ig);
            }
        }
        // Match GDN `in_proj_qkvz` (Q8_0, N >= 2048) + `in_proj_ba` (BF16/F16, N <= 512)
        // sharing the exact same single-row activation into one 2-output shader.
        let mut q8_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        let mut half_by_act: HashMap<(ValueId, usize), Vec<NodeId>> = HashMap::new();
        for &nid in &self.order {
            if self.layout.skipped_views.contains(&nid)
                || self.quantized.q8_split_gates.contains_key(&nid)
                || self.quantized.q8_kv_pairs.contains_key(&nid)
                || self.quantized.q8_input_gated_projs.contains_key(&nid)
                || self.state.stream_tails.contains_key(&nid)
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
                    self.layout.selection,
                    self.layout.skipped_views,
                    anchor,
                    [other],
                    [graph.node(other).outputs()[0].unwrap()]
                ) {
                    continue;
                }
                self.quantized.q8_half_pairs.insert(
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
}
