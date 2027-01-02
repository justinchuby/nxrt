use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) partitions: HashMap<NodeId, fixed::partition::Partition>,
    pub(super) q8_gated_projs: HashMap<NodeId, Q8ScalarGate>,
    pub(super) q8_split_gates: HashMap<NodeId, fixed::Split>,
    pub(super) q8_kv_pairs: HashMap<NodeId, Q8KvPair>,
    pub(super) q8_qkv_gates: HashMap<NodeId, (fixed::Split, Q8KvPair)>,
    pub(super) q8_swiglu_routers: HashMap<NodeId, (PackedSwiGluPair, [ProjectionPort; 2])>,
    pub(super) q8_half_pairs: HashMap<NodeId, fixed::Mixed>,
    pub(super) q8_input_gated_projs: HashMap<NodeId, Q8VectorInputGate>,
}

impl Discovery<'_> {
    pub(super) fn pair_quantized(
        &mut self,
        info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;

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
        for node in graph.nodes().values() {
            if self.layout.skipped_views.contains(&node.id()) {
                continue;
            }
            if info.max_buffer_arguments >= 4
                && let Some((op, body)) = fixed::partition::recognize(graph, node)
                && admit!(
                    DriftQ8Partition,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    node.id(),
                    body,
                    [op.left, op.right]
                )
            {
                self.quantized.partitions.insert(node.id(), op);
                continue;
            }
            // Match QSA Q+gate: single-row Q8_0 PackedMatMul -> Reshape([..., G, 2*W])
            // -> Slice(0..W) & Slice(W..2*W) [+ optional Reshape + optional Sigmoid].
            if let Some((sg, body)) = match_q8_split_gate(graph, node, &self.layout.skipped_views) {
                if !self.layout.selection.commit(
                    selection::Candidate::new(node.id(), body).publish([sg.out0, sg.out1]),
                    &mut self.layout.skipped_views,
                    || enabled!(DriftQ8SplitGate, api),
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
        let pairs = fixed::mixed_pairs(graph, &self.order, |id| {
            !self.layout.skipped_views.contains(&id)
                && !self.quantized.q8_split_gates.contains_key(&id)
                && !self.quantized.q8_kv_pairs.contains_key(&id)
                && !self.quantized.q8_input_gated_projs.contains_key(&id)
                && !self.state.stream_tails.contains_key(&id)
        });
        for (anchor, other, mut op) in pairs {
            if self.layout.selection.commit(
                selection::Candidate::new(anchor, [other])
                    .publish(graph.node(other).output_values()),
                &mut self.layout.skipped_views,
                || enabled!(DriftQ8HalfPair, api),
            ) {
                op.absorb_bias(
                    graph,
                    anchor,
                    &mut self.layout.selection,
                    &mut self.layout.skipped_views,
                    || enabled!(DriftPackedBias, api),
                );
                self.quantized.q8_half_pairs.insert(anchor, op);
            }
        }
        Ok(())
    }
}
