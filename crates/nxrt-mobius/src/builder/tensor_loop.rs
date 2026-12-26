use super::*;

/// Final carried tensors followed by any stacked per-iteration results.
pub struct LoopOutputs {
    pub carried: Vec<Value>,
    pub scans: Vec<Value>,
}

impl OpBuilder<'_> {
    /// Attach a closed ONNX Loop. The body takes iteration, condition, then
    /// one formal per initial tensor. Return condition, all updated tensors
    /// in order and optional fixed-shape scan rows. For a zero-trip loop the
    /// initial values are returned and every scan has length zero.
    ///
    /// Keep opaque reads and replacements outside. This profile accepts
    /// fixed tensor carries and inline constants without lexical captures.
    pub fn tensor_loop(
        &mut self,
        trips: &Value,
        condition: &Value,
        initial: &[&Value],
        body: GraphBuilder,
    ) -> Result<LoopOutputs> {
        if !body.parameters.is_empty() || !body.graph.model_metadata_props.is_empty() {
            return Err(invalid(
                "a closed Loop body needs inline constants and no model metadata, supply external tensors explicitly as carries",
            ));
        }
        let bytes = body.inline_bytes;
        self.check_inline_budget(bytes)?;
        let mut body = body.finish()?;
        nxrt_ir::state::validate_tensor_loop_body(&body).map_err(invalid)?;
        let room = self
            .builder
            .limits
            .max_nodes
            .saturating_sub(body.num_nodes());
        if room <= self.builder.graph.num_nodes() {
            return Err(invalid(
                "Loop body and owner exceed max_nodes, reduce the body or increase the graph limit",
            ));
        }
        if body.inputs().len() - 2 != initial.len() {
            return Err(invalid(format!(
                "Loop needs {} initial tensors, received {}",
                body.inputs().len() - 2,
                initial.len()
            )));
        }
        let mut inputs = Vec::with_capacity(body.inputs().len());
        for (index, (value, &id)) in [trips, condition]
            .into_iter()
            .chain(initial.iter().copied())
            .zip(body.inputs())
            .enumerate()
        {
            let formal = body.value(id);
            if !self.type_info(value)?.is_some_and(|ty| {
                ty.dtype == formal.dtype()
                    && ty.shape.iter().cloned().eq(formal
                        .shape()
                        .iter()
                        .copied()
                        .map(DimExpr::from))
            }) {
                return Err(invalid(format!(
                    "Loop input {index} must match the body formal {:?} with {:?} {:?}",
                    formal.name,
                    formal.dtype(),
                    formal.shape()
                )));
            }
            inputs.push(Some(value.id));
        }
        let mut outputs = Vec::with_capacity(body.outputs().len() - 1);
        let scan = if body.outputs().len() - 1 > initial.len() {
            // Anonymous dimensions are independent unknowns after an ONNX
            // round trip. Name the common scan axis without reusing a user
            // symbol or tying it to the requested upper bound.
            let before = self.builder.graph.symbol_constraints.len();
            let mut index = before;
            let axis = loop {
                let candidate = self.builder.symbol(&format!("_mobius_executed_{index}"))?;
                if self.builder.graph.symbol_constraints.len() != before {
                    break candidate;
                }
                index += 1;
            };
            Some(axis)
        } else {
            None
        };
        // Closed scopes have no external references. Give every body value
        // a fresh name to prevent shadowing during ONNX serialization.
        for mut value in body.values_mut() {
            value.set_name(Some(self.builder.fresh_name()));
        }
        for (i, &id) in body.outputs()[1..].iter().enumerate() {
            let result = body.value(id);
            let mut shape: Vec<_> = result.shape().iter().copied().map(DimExpr::from).collect();
            if i >= initial.len() {
                shape.insert(
                    0,
                    scan.expect("scan outputs share one leading dimension")
                        .into(),
                );
            }
            let port = self.builder.auto_value();
            self.builder
                .facts
                .insert(port, NodeIo::typed(TypeInfo::new(result.dtype(), shape)));
            outputs.push(port);
        }
        self.builder.limits.max_nodes = room;
        self.builder.inline_bytes += bytes;
        let mut carried: Vec<_> = outputs.iter().map(|&id| self.builder.handle(id)).collect();
        let scans = carried.split_off(initial.len());
        let mut node = Node::new(NodeId(0), "Loop", inputs, outputs);
        node.name = self.next_node_name("Loop");
        let owner = self.builder.graph.insert_node(node);
        self.builder.graph.set_subgraph(owner, "body", body);
        Ok(LoopOutputs { carried, scans })
    }
}
