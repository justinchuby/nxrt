use super::*;
impl Emitter<'_, '_> {
    pub(super) fn split_projection(&mut self, id: NodeId, sg: Q8SplitGate) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let input_shape = logical_shape(graph, sg.activation)?;
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.activation,
        )?;
        let weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.weights,
        )?;
        let out0_shape = tensor(graph, sg.out0)?.shape();
        let out1_shape = tensor(graph, sg.out1)?.shape();
        let (v0, v1) = crate::packed_matmul::emit_graph_q8_split_gate(
            &mut self.builder,
            node,
            &activation,
            &weights,
            &input_shape,
            sg.groups,
            sg.half_width,
            out0_shape,
            out1_shape,
            sg.out1_flat,
            sg.apply_sigmoid,
        )?;
        self.inputs.values.insert(sg.out0, v0);
        self.inputs.values.insert(sg.out1, v1);
        Ok(())
    }

    pub(super) fn kv_pair(&mut self, id: NodeId, kv: Q8KvPair) -> Result<()> {
        let graph = self.plan.graph;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let input_shape = logical_shape(graph, kv.activation)?;
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            kv.activation,
        )?;
        let weights_a = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            kv.weights_a,
        )?;
        let weights_b = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            kv.weights_b,
        )?;
        let out_a_shape = tensor(graph, kv.out_a)?.shape();
        let out_b_shape = tensor(graph, kv.out_b)?.shape();
        let ([a, b], biases) = bind_packed_bias(
            |add, result, skipped| {
                self.plan.selection.upgrade(
                    selection::Candidate::new(id, [add]).publish([result]),
                    skipped,
                    || dispatch!(DriftPackedBias, api),
                )
            },
            graph,
            &self.plan.matcher,
            &mut self.builder,
            &mut self.plan.skipped_views,
            &mut self.inputs.values,
            [kv.out_a, kv.out_b],
        )?;
        let (va, vb) = crate::packed_matmul::emit_graph_q8_kv_pair(
            &mut self.builder,
            graph.node(kv.proj_a),
            graph.node(kv.proj_b),
            &activation,
            &weights_a,
            &weights_b,
            &input_shape,
            out_a_shape,
            out_b_shape,
            biases.each_ref().map(Option::as_ref),
        )?;
        self.inputs.values.insert(a, va);
        self.inputs.values.insert(b, vb);
        Ok(())
    }

    pub(super) fn half_pair(&mut self, id: NodeId, qh: Q8HalfPair) -> Result<()> {
        let graph = self.plan.graph;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let input_shape = logical_shape(graph, qh.activation)?;
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            qh.activation,
        )?;
        let q8_weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            qh.q8_weights,
        )?;
        let half_weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            qh.half_weights,
        )?;
        let out_q8_shape = tensor(graph, qh.out_q8)?.shape();
        let out_half_shape = tensor(graph, qh.out_half)?.shape();
        let ([a, b], biases) = bind_packed_bias(
            |add, result, skipped| {
                self.plan.selection.upgrade(
                    selection::Candidate::new(id, [add]).publish([result]),
                    skipped,
                    || dispatch!(DriftPackedBias, api),
                )
            },
            graph,
            &self.plan.matcher,
            &mut self.builder,
            &mut self.plan.skipped_views,
            &mut self.inputs.values,
            [qh.out_q8, qh.out_half],
        )?;
        let (vq, vh) = crate::packed_matmul::emit_graph_q8_half_pair(
            &mut self.builder,
            graph.node(qh.q8_proj),
            graph.node(qh.half_proj),
            &activation,
            &q8_weights,
            &half_weights,
            &input_shape,
            out_q8_shape,
            out_half_shape,
            biases.each_ref().map(Option::as_ref),
        )?;
        self.inputs.values.insert(a, vq);
        self.inputs.values.insert(b, vh);
        Ok(())
    }
}
