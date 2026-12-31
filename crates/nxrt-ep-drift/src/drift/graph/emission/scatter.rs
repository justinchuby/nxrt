use super::*;
impl Emitter<'_, '_> {
    pub(super) fn scatter_pair(
        &mut self,
        call: NodeId,
        op: fixed::ElementsPair,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(call);
        let (da, db, ua_src, ub_src, idx_src, out_a, out_b) = (
            op.past_a,
            op.past_b,
            op.update_a,
            op.update_b,
            op.positions,
            op.present_a,
            op.present_b,
        );
        let dtype = graph.value(da).dtype();
        let narrow = graph.value(ua_src).dtype() != dtype;
        let mut descriptor = Node::new(NodeId(0), "ScatterElements", vec![], vec![]);
        descriptor
            .attributes
            .insert("axis".into(), nxrt_ir::Attribute::Int(op.axis));
        let in_place = self.plan.in_place_scatter_outputs.contains(&out_a)
            && self.plan.in_place_scatter_outputs.contains(&out_b);
        let data_a = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                da,
            )?)
        };
        let data_b = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                db,
            )?)
        };
        let idx_val = bind_value(graph, &mut self.builder, &mut self.inputs.values, idx_src)?;
        let upd_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, ua_src)?;
        let upd_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, ub_src)?;
        let shape = logical_shape(graph, da)?;
        let idx_shape = logical_shape(graph, idx_src)?;
        let upd_shape = logical_shape(graph, ua_src)?;
        let axis = op.axis as usize;
        let report_invalid = self.scratch.checked_scatter_indices.insert((
            idx_src,
            axis,
            shape.clone(),
            upd_shape.clone(),
        ));
        let exp_a = match self.plan.flat_cache_layouts.get(&out_a) {
            Some(wire) => *wire,
            None => tensor(graph, out_a)?,
        };
        let exp_b = match self.plan.flat_cache_layouts.get(&out_b) {
            Some(wire) => *wire,
            None => tensor(graph, out_b)?,
        };
        let shapes = [shape, idx_shape, upd_shape];
        let (va, vb, status) = if selected || enabled!(DriftScatterPair, api) {
            let result = crate::scatter::emit_checked_pair(
                &mut self.builder,
                &descriptor,
                18,
                data_a.as_ref(),
                data_b.as_ref(),
                &idx_val,
                &upd_a,
                &upd_b,
                &shapes,
                dtype,
                exp_a,
                exp_b,
                report_invalid,
                narrow,
            )
            .map_err(|e| unsupported(node, e))?;
            committed!(DriftScatterPair, api);
            result
        } else {
            let mut single = |data: Option<Value>, upd, expected, report| {
                if let Some(past) = data {
                    crate::scatter::emit_checked(
                        &mut self.builder,
                        &descriptor,
                        18,
                        &[past, idx_val.clone(), upd],
                        &shapes,
                        dtype,
                        expected,
                        report,
                        narrow,
                    )
                } else {
                    crate::scatter::emit_checked_in_place(
                        &mut self.builder,
                        &descriptor,
                        18,
                        &idx_val,
                        &upd,
                        &shapes,
                        dtype,
                        expected,
                        report,
                        narrow,
                    )
                }
                .map_err(|e| unsupported(node, e))
            };
            let (va, status) = single(data_a, upd_a, exp_a, report_invalid)?;
            let (vb, _) = single(data_b, upd_b, exp_b, false)?;
            (va, vb, status)
        };
        if let Some(status) = status {
            self.scratch.failed.push(status);
        }
        self.inputs.values.insert(out_a, va);
        self.inputs.values.insert(out_b, vb);
        Ok(())
    }

    pub(super) fn tensor_scatter_pair(
        &mut self,
        call: NodeId,
        op: fixed::TensorPair,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(call);
        let (da, db, ua_src, ub_src, idx_opt, out_a, out_b) = (
            op.past_a,
            op.past_b,
            op.update_a,
            op.update_b,
            op.starts,
            op.present_a,
            op.present_b,
        );
        let dtype = graph.value(da).dtype();
        let narrow = graph.value(ua_src).dtype() != dtype;
        let descriptor = op.descriptor();
        let in_place = self.plan.in_place_scatter_outputs.contains(&out_a)
            && self.plan.in_place_scatter_outputs.contains(&out_b);
        let data_a = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                da,
            )?)
        };
        let data_b = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                db,
            )?)
        };
        let idx_val = idx_opt
            .map(|i| bind_value(graph, &mut self.builder, &mut self.inputs.values, i))
            .transpose()?;
        let upd_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, ua_src)?;
        let upd_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, ub_src)?;
        let shape = logical_shape(graph, da)?;
        let idx_shape = idx_opt.map(|i| logical_shape(graph, i)).transpose()?;
        let upd_shape = logical_shape(graph, ua_src)?;
        let axis = op.axis as usize;
        let circular = op.circular == 1;
        let report_invalid = idx_opt.is_some_and(|idx_id| {
            self.scratch.checked_tensor_scatter_indices.insert((
                idx_id,
                TensorScatterBounds {
                    capacity: shape[axis],
                    sequence: upd_shape[axis],
                    circular,
                },
            ))
        });
        let exp_a = match self.plan.flat_cache_layouts.get(&out_a) {
            Some(wire) => *wire,
            None => tensor(graph, out_a)?,
        };
        let exp_b = match self.plan.flat_cache_layouts.get(&out_b) {
            Some(wire) => *wire,
            None => tensor(graph, out_b)?,
        };
        let (va, vb, status) = if selected || enabled!(DriftTensorScatterPair, api) {
            let result = crate::scatter::emit_tensor_scatter_checked_pair(
                &mut self.builder,
                &descriptor,
                data_a.as_ref(),
                data_b.as_ref(),
                idx_val.as_ref(),
                &upd_a,
                &upd_b,
                &shape,
                &upd_shape,
                idx_shape.as_deref(),
                dtype,
                exp_a,
                exp_b,
                report_invalid,
                narrow,
            )
            .map_err(|err| unsupported(node, err))?;
            committed!(DriftTensorScatterPair, api);
            result
        } else {
            // Both writers have identical bounds. Only the first needs to
            // produce a status word, including in the independent kernels.
            let mut single = |past: Option<&Value>, update: &Value, expected, report| {
                if let Some(past) = past {
                    crate::scatter::emit_tensor_scatter_checked(
                        &mut self.builder,
                        &descriptor,
                        past,
                        update,
                        idx_val.as_ref(),
                        &shape,
                        &upd_shape,
                        idx_shape.as_deref(),
                        dtype,
                        expected,
                        report,
                        narrow,
                    )
                } else {
                    crate::scatter::emit_tensor_scatter_checked_in_place(
                        &mut self.builder,
                        &descriptor,
                        update,
                        idx_val.as_ref(),
                        &shape,
                        &upd_shape,
                        idx_shape.as_deref(),
                        dtype,
                        expected,
                        report,
                        narrow,
                    )
                }
                .map_err(|err| unsupported(node, err))
            };
            let (a, status) = single(data_a.as_ref(), &upd_a, exp_a, report_invalid)?;
            let (b, _) = single(data_b.as_ref(), &upd_b, exp_b, false)?;
            (a, b, status)
        };
        if let Some(status) = status {
            self.scratch.failed.push(status);
        }
        self.inputs.values.insert(out_a, va);
        self.inputs.values.insert(out_b, vb);
        Ok(())
    }
}
