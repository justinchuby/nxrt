use super::*;
impl Emitter<'_, '_> {
    pub(super) fn selected_dot(
        &mut self,
        op: selected_dot::SelectedRowDot,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let parallel = selected_dot::supports(self.device_info, self.plan.subgroup)
            && (selected || dispatch!(DriftSelectedRowDot, api));
        let status = selected_dot::emit(
            self.revision.graph(),
            op,
            &mut self.builder,
            &mut self.inputs.values,
            parallel,
        )?;
        self.scratch.failed.push(status);
        Ok(())
    }

    pub(super) fn embedding(&mut self, id: NodeId, plan: fixed::banks::Table) -> Result<()> {
        let graph = self.revision.graph();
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

    pub(super) fn affine(&mut self, id: NodeId, plan: fixed::banks::Table) -> Result<()> {
        let graph = self.revision.graph();
        let node = graph.node(id);
        let value = affine_projection::emit(
            graph,
            node,
            plan,
            &mut self.builder,
            &mut self.inputs.values,
            self.device_info,
            self.plan.subgroup,
        )?;
        self.inputs.values.insert(plan.output, value);
        Ok(())
    }

    pub(super) fn writeback(&mut self, op: fixed::streams::Write, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let (scale, other) = op.blocks();
        let mut bind = |v| bind_value(graph, &mut self.builder, &mut self.inputs.values, v);
        let original = bind(op.original)?;
        let block = bind(op.block)?;
        let gates = bind(op.gates)?;
        let second_block = other.map(&mut bind).transpose()?;
        let gate_slice_opt = (op.gate_offset >= 0).then_some((
            (op.gate_offset / 4) as i32,
            op.divisor_bits as u32,
            op.multiplier_bits as u32,
        ));
        let order = op.order;
        let output = op.output;
        let expected = tensor(graph, output)?;
        let scale = scale.map(bind).transpose()?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if let Some(ref scale) = scale
            && self.plan.subgroup
            && fixed::StreamGeometry::supports_group(self.device_info)
            && (selected || dispatch!(DriftWritebackRms, api))
        {
            let norm_expected = expected;
            let (raw_val, rms_val) = crate::drift::stream_writeback::emit_with_grouped_rms(
                &mut self.builder,
                &original,
                &block,
                &gates,
                second_block.as_ref(),
                scale,
                expected,
                norm_expected,
                order,
                gate_slice_opt,
                4,
                expected.shape()[3] / 4,
                op.epsilon,
            )?;
            if let Some(v) = op.raw {
                self.inputs.values.insert(v, raw_val);
            }
            self.inputs.values.insert(output, rms_val);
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
            let result = if let Some(scale) = scale {
                let [_, _, tokens, total] = expected.shape();
                let geo = fixed::StreamGeometry {
                    tokens,
                    streams: 4,
                    width: total / 4,
                    norm: crate::layer_normalization::Spec::last_axis_fp32_rms(4, op.epsilon)
                        .ok_or_else(|| invalid("invalid writeback RMS epsilon"))?,
                };
                let y = self.stream_norm(&geo, &result, &scale, false)?;
                if let Some(v) = op.raw {
                    self.inputs.values.insert(v, result);
                }
                y
            } else {
                result
            };
            self.inputs.values.insert(output, result);
        }
        Ok(())
    }

    pub(super) fn stream_tail(
        &mut self,
        id: NodeId,
        tail: crate::drift::stream_writeback::ProjectionTail,
    ) -> Result<()> {
        let graph = self.revision.graph();
        if !self.plan.subgroup || !crate::drift::builder::supports_x(self.device_info, 32) {
            return Err(unsupported(
                graph.node(id),
                "unsupported stream projection geometry",
            ));
        }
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
            .emit(
                &mut self.builder,
                self.device_info,
                &x,
                &weights,
                &residual,
                output,
            )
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
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || enabled!(DriftRotaryRms, api))
        {
            self.rotary(id, la, false)?;
            return self.rotary(id, lb, false);
        }
        let graph = self.revision.graph();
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
        committed!(DriftRotaryRms, api);
        self.inputs.values.insert(la.output, va);
        self.inputs.values.insert(lb.output, vb);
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
