use super::*;
impl Emitter<'_, '_> {
    pub(super) fn scatter_pair(&mut self, (sa_id, sb_id): (NodeId, NodeId)) -> Result<()> {
        let graph = self.plan.graph;
        let na = graph.node(sa_id);
        let nb = graph.node(sb_id);
        let [Some(da), Some(ia), Some(ua)] = na.inputs() else {
            return Err(unsupported(na, "paired ScatterElements missing inputs"));
        };
        let [Some(db), Some(_ib), Some(ub)] = nb.inputs() else {
            return Err(unsupported(nb, "paired ScatterElements missing inputs"));
        };
        let out_a = na.outputs()[0].expect("paired scatter output a");
        let out_b = nb.outputs()[0].expect("paired scatter output b");
        let idx_src = self
            .scratch
            .broadcast_indices
            .get(ia)
            .copied()
            .unwrap_or(*ia);
        let ua_src = self
            .plan
            .packed_update_casts
            .get(ua)
            .copied()
            .unwrap_or(*ua);
        let ub_src = self
            .plan
            .packed_update_casts
            .get(ub)
            .copied()
            .unwrap_or(*ub);
        let in_place = self.plan.in_place_scatter_outputs.contains(&out_a)
            && self.plan.in_place_scatter_outputs.contains(&out_b);
        let data_a = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                *da,
            )?)
        };
        let data_b = if in_place {
            None
        } else {
            Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                *db,
            )?)
        };
        let idx_val = bind_value(graph, &mut self.builder, &mut self.inputs.values, idx_src)?;
        let upd_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, ua_src)?;
        let upd_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, ub_src)?;
        let shape = logical_shape(graph, *da)?;
        let idx_shape = logical_shape(graph, idx_src)?;
        let upd_shape = logical_shape(graph, *ua)?;
        let axis = crate::scatter::elements_axis(na, shape.len())
            .ok_or_else(|| unsupported(na, "invalid ScatterElements axis"))?;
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
        let (va, vb, status) = crate::scatter::emit_checked_pair(
            &mut self.builder,
            na,
            graph.effective_opset(na).unwrap_or(0),
            data_a.as_ref(),
            data_b.as_ref(),
            &idx_val,
            &upd_a,
            &upd_b,
            &[shape, idx_shape, upd_shape],
            graph.value(*da).dtype(),
            exp_a,
            exp_b,
            report_invalid,
            self.plan.packed_update_casts.contains_key(ua),
        )
        .map_err(|error| unsupported(nb, error))?;
        if let Some(status) = status {
            self.scratch.failed.push(status);
        }
        self.inputs.values.insert(out_a, va);
        self.inputs.values.insert(out_b, vb);
        Ok(())
    }

    pub(super) fn tensor_scatter_pair(&mut self, (sa_id, sb_id): (NodeId, NodeId)) -> Result<()> {
        let graph = self.plan.graph;
        let na = graph.node(sa_id);
        let nb = graph.node(sb_id);
        let (da, ua, idx_opt) = match na.inputs() {
            [Some(d), Some(u)] => (*d, *u, None),
            [Some(d), Some(u), opt] => (*d, *u, *opt),
            _ => return Err(unsupported(na, "paired TensorScatter missing inputs")),
        };
        let (db, ub) = match nb.inputs() {
            [Some(d), Some(u)] | [Some(d), Some(u), _] => (*d, *u),
            _ => return Err(unsupported(nb, "paired TensorScatter missing inputs")),
        };
        let out_a = na.outputs()[0].expect("paired tensor_scatter output a");
        let out_b = nb.outputs()[0].expect("paired tensor_scatter output b");
        let ua_src = self
            .plan
            .packed_update_casts
            .get(&ua)
            .copied()
            .unwrap_or(ua);
        let ub_src = self
            .plan
            .packed_update_casts
            .get(&ub)
            .copied()
            .unwrap_or(ub);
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
        let upd_shape = logical_shape(graph, ua)?;
        let (axis, circular) = crate::scatter::tensor_scatter_axis_mode(na, shape.len())
            .ok_or_else(|| unsupported(na, "invalid TensorScatter axis or mode"))?;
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
        let (va, vb, status) = crate::scatter::emit_tensor_scatter_checked_pair(
            &mut self.builder,
            na,
            data_a.as_ref(),
            data_b.as_ref(),
            idx_val.as_ref(),
            &upd_a,
            &upd_b,
            &shape,
            &upd_shape,
            idx_shape.as_deref(),
            graph.value(da).dtype(),
            exp_a,
            exp_b,
            report_invalid,
            self.plan.packed_update_casts.contains_key(&ua),
        )
        .map_err(|error| unsupported(nb, error))?;
        if let Some(status) = status {
            self.scratch.failed.push(status);
        }
        self.inputs.values.insert(out_a, va);
        self.inputs.values.insert(out_b, vb);
        Ok(())
    }
}
