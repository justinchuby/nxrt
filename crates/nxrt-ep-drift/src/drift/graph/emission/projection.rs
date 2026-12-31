use super::*;
impl Emitter<'_, '_> {
    pub(super) fn embedding(
        &mut self,
        id: NodeId,
        plan: nxrt_ir::affine_projection::AffineEmbedding,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let (value, status) = affine_projection::emit_embedding(
            graph,
            node,
            plan,
            &mut self.builder,
            &mut self.inputs.values,
        )?;
        self.scratch.failed.push(status);
        self.inputs.values.insert(plan.output, value);
        Ok(())
    }

    pub(super) fn affine(
        &mut self,
        id: NodeId,
        plan: nxrt_ir::affine_projection::AffineProjection,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let value = affine_projection::emit(
            graph,
            node,
            plan,
            &mut self.builder,
            &mut self.inputs.values,
            self.plan.subgroup,
        )?;
        self.inputs.values.insert(plan.output, value);
        Ok(())
    }

    pub(super) fn writeback(
        &mut self,
        id: NodeId,
        Writeback {
            gate: wb_gate_fusion,
            rms: wb_rms_fusion,
            combined: wb_combined,
        }: Writeback,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let output = node
            .outputs()
            .first()
            .copied()
            .flatten()
            .ok_or_else(|| unsupported(node, "stream writeback missing output"))?;
        let order = node
            .attr("order")
            .and_then(|value| value.as_int())
            .ok_or_else(|| {
                unsupported(node, "stream writeback requires the original operand order")
            })?;
        let expected = tensor(graph, output)?;
        let original = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            node.inputs()[0].expect("stream writeback original"),
        )?;
        let (block, second_block) = if let Some(combined_id) = wb_combined {
            (
                bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    combined_id,
                )?,
                None,
            )
        } else {
            let block = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                node.inputs()[1].expect("stream writeback block"),
            )?;
            let second_block = node
                .inputs()
                .get(3)
                .copied()
                .flatten()
                .map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                .transpose()?;
            (block, second_block)
        };
        let (gates, gate_slice_opt) = match wb_gate_fusion {
            Some((gate_src, gate_slice, divisor_bits, multiplier_bits)) => (
                bind_value(graph, &mut self.builder, &mut self.inputs.values, gate_src)?,
                Some((gate_slice, divisor_bits, multiplier_bits)),
            ),
            None => (
                bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    node.inputs()[2].expect("stream writeback gates"),
                )?,
                None,
            ),
        };
        if let Some(rms) = wb_rms_fusion {
            let norm_node = graph.node(rms.norm);
            let rank = logical_shape(graph, norm_node.inputs()[0].unwrap())?.len();
            let spec = crate::layer_normalization::Spec::rms(
                norm_node,
                graph.effective_opset(norm_node).unwrap_or(0),
                rank,
            )
            .expect("matched grouped RMSNormalization");
            let scale = bind_value(graph, &mut self.builder, &mut self.inputs.values, rms.scale)?;
            let norm_expected = tensor(graph, rms.output)?;
            let (raw_val, rms_val) = crate::drift::stream_writeback::emit_with_grouped_rms(
                &mut self.builder,
                &original,
                &block,
                &gates,
                second_block.as_ref(),
                &scale,
                expected,
                norm_expected,
                order,
                gate_slice_opt,
                rms.streams,
                rms.width,
                spec.epsilon_value(),
            )?;
            self.inputs.values.insert(output, raw_val);
            self.inputs.values.insert(rms.output, rms_val);
        } else {
            let result = crate::drift::stream_writeback::emit(
                &mut self.builder,
                &original,
                &block,
                &gates,
                second_block.as_ref(),
                expected,
                order,
                gate_slice_opt,
            )?;
            self.inputs.values.insert(output, result);
        }
        Ok(())
    }

    pub(super) fn stream_tail(
        &mut self,
        id: NodeId,
        tail: crate::drift::stream_writeback::ProjectionTail,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, tail.x)?;
        let weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            tail.weights,
        )?;
        let residual = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            tail.residual,
        )?;
        let output = tensor(graph, tail.output)?;
        let value = tail
            .emit(&mut self.builder, &x, &weights, &residual, output)
            .map_err(|error| unsupported(node, error))?;
        self.inputs.values.insert(tail.output, value);
        Ok(())
    }

    pub(super) fn rotary_rms(
        &mut self,
        id: NodeId,
        (la, lb): (
            crate::drift::rotary_layout::RotaryLayout,
            crate::drift::rotary_layout::RotaryLayout,
        ),
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let in_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.input)?;
        let in_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, lb.input)?;
        let sc_a = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            la.rms.as_ref().unwrap().scale,
        )?;
        let sc_b = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            lb.rms.as_ref().unwrap().scale,
        )?;
        let cos = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.cos)?;
        let sin = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.sin)?;
        let out_a = tensor(graph, la.output)?;
        let out_b = tensor(graph, lb.output)?;
        let (va, vb) = crate::drift::rotary_layout::emit_pair(
            &mut self.builder,
            &la,
            &lb,
            &in_a,
            &in_b,
            &sc_a,
            &sc_b,
            &cos,
            &sin,
            out_a,
            out_b,
            self.plan.subgroup,
        )
        .map_err(|error| unsupported(node, error))?;
        self.inputs.values.insert(la.output, va);
        self.inputs.values.insert(lb.output, vb);
        Ok(())
    }

    pub(super) fn qkv_gate(
        &mut self,
        id: NodeId,
        (sg, kv, q_proj_id): (Q8SplitGate, Q8KvPair, NodeId),
    ) -> Result<()> {
        let graph = self.plan.graph;
        let input_shape = logical_shape(graph, sg.activation)?;
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.activation,
        )?;
        let w_q = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.weights,
        )?;
        let w_k = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            kv.weights_a,
        )?;
        let w_v = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            kv.weights_b,
        )?;
        let out_q_shape = tensor(graph, sg.out0)?.shape();
        let out_g_shape = tensor(graph, sg.out1)?.shape();
        let out_k_shape = tensor(graph, kv.out_a)?.shape();
        let out_v_shape = tensor(graph, kv.out_b)?.shape();
        let ([a, b], biases) = self.packed_bias(id, [kv.out_a, kv.out_b])?;
        let (vq, vg, vk, vv) = crate::packed_matmul::emit_graph_q8_qkv_gate(
            &mut self.builder,
            graph.node(q_proj_id),
            &kv.matrix(graph)
                .ok_or_else(|| invalid("QKV requires matching Q8_0 key and value banks"))?,
            &activation,
            &w_q,
            &w_k,
            &w_v,
            &input_shape,
            sg.groups,
            sg.half_width,
            out_q_shape,
            out_g_shape,
            out_k_shape,
            out_v_shape,
            sg.out1_flat,
            sg.apply_sigmoid,
            biases.each_ref().map(Option::as_ref),
        )?;
        self.inputs.values.insert(sg.out0, vq);
        self.inputs.values.insert(sg.out1, vg);
        self.inputs.values.insert(a, vk);
        self.inputs.values.insert(b, vv);
        Ok(())
    }

    pub(super) fn swi_glu_router(
        &mut self,
        id: NodeId,
        op: fixed::Routed,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 64)
            || !(selected || enabled!(DriftSwiGluRouter, api))
        {
            self.packed_swi_glu(op.packed(), false)?;
            return self.paired_projection(id, op.projection(), false);
        }
        committed!(DriftSwiGluRouter, api);
        let graph = self.revision.graph();
        let pair = op.packed();
        let matrix = pair
            .matrix(graph)
            .ok_or_else(|| invalid("Q8 SwiGLU router requires two matching Q8_0 banks"))?;
        let [wide, gate] = op.projection().ports(graph)?;
        let input_shape = logical_shape(graph, pair.activation)?;
        let swiglu_out_shape = logical_shape(graph, pair.output)?;
        let router_out_shape = tensor(graph, wide.output)?.shape();
        let scalar_out_shape = tensor(graph, gate.output)?.shape();
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pair.activation,
        )?;
        let gate_weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pair.gate_weights,
        )?;
        let up_weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pair.up_weights,
        )?;
        let right_raw = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            wide.weights,
        )?;
        let flat_router_weights = self.plan.ordered_weight_layouts.contains_key(&wide.weights);
        let router_weights = if flat_router_weights {
            right_raw.storage_view()?
        } else {
            self.builder.reshape(&right_raw, wide.layout.shape())?
        };
        let scalar_raw = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            gate.weights,
        )?;
        let scalar_weights = self.builder.reshape(&scalar_raw, gate.layout.shape())?;
        let (v_sw, v_rt, v_sc) = crate::packed_matmul::emit_graph_q8_swiglu_router(
            &mut self.builder,
            &matrix,
            &activation,
            &gate_weights,
            &up_weights,
            &router_weights,
            &scalar_weights,
            flat_router_weights,
            matches!(gate.rhs, ProjectionRhs::Column),
            &input_shape,
            &swiglu_out_shape,
            router_out_shape,
            scalar_out_shape,
        )?;
        self.inputs.values.insert(pair.output, v_sw);
        self.inputs.values.insert(wide.output, v_rt);
        self.inputs.values.insert(gate.output, v_sc);
        Ok(())
    }
}
