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

    pub(super) fn kv_pair(&mut self, kv: Q8KvPair, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let matrix = kv.matrix(g).ok_or_else(|| {
            invalid("Q8ProjectionPair needs matching Q8_0 banks and channel biases")
        })?;
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let x = bind(kv.activation)?;
        let weights = [bind(kv.weights_a)?, bind(kv.weights_b)?];
        let biases = [
            kv.bias_a.map(&mut bind).transpose()?,
            kv.bias_b.map(bind).transpose()?,
        ];
        let input = logical_shape(g, kv.activation)?;
        let output = logical_shape(g, kv.out_a)?;
        let wire = tensor(g, kv.out_a)?.shape();
        let paired = self.plan.subgroup
            && crate::drift::builder::supports_x(self.device_info, 32)
            && (selected || enabled!(DriftParallelPacked, api));
        let fused = std::array::from_fn(|i| {
            biases[i]
                .as_ref()
                .filter(|_| paired && (selected || enabled!(DriftPackedBias, api)))
        });
        let values = if paired {
            let (a, b) = crate::packed_matmul::emit_graph_q8_kv_pair(
                &mut self.builder,
                &matrix,
                &x,
                &weights[0],
                &weights[1],
                &input,
                wire,
                wire,
                fused,
            )?;
            committed!(DriftParallelPacked, api);
            [a, b]
        } else {
            let shape = logical_shape(g, kv.weights_a)?;
            let mut project = |w| {
                crate::packed_matmul::emit_matrix(
                    &mut self.builder,
                    &matrix,
                    &x,
                    w,
                    &input,
                    (DataType::Uint8, &shape),
                    &output,
                    self.plan.subgroup,
                    false,
                    None,
                    None,
                    None,
                )
            };
            [project(&weights[0])?, project(&weights[1])?]
        };
        for (i, mut value) in values.into_iter().enumerate() {
            if fused[i].is_some() {
                committed!(DriftPackedBias, api);
            } else if let Some(bias) = &biases[i] {
                value = self.builder.binary(Binary::Add, &value, bias)?;
            }
            self.inputs.values.insert([kv.out_a, kv.out_b][i], value);
        }
        Ok(())
    }

    pub(super) fn half_pair(&mut self, id: NodeId, qh: Q8HalfPair) -> Result<()> {
        let graph = self.plan.graph;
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
        let ([a, b], biases) = self.packed_bias(id, [qh.out_q8, qh.out_half])?;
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
