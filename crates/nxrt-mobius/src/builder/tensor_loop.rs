use super::*;
use nxrt_ir::scan::ScanSpec;

/// Final carried tensors followed by any stacked per-iteration results.
pub struct LoopOutputs {
    pub carried: Vec<Value>,
    pub scans: Vec<Value>,
}

// Scope attachment and construction limits are the same for Loop and
// Scan. Only their positional contracts and time dimensions differ.
struct Body {
    graph: Graph,
    bytes: usize,
    room: usize,
}

impl Body {
    fn prepare(op: &OpBuilder<'_>, kind: &str, builder: GraphBuilder) -> Result<Self> {
        if !builder.parameters.is_empty() || !builder.graph.model_metadata_props.is_empty() {
            return Err(invalid(format!(
                "a closed {kind} body needs inline constants and no model metadata, supply external tensors explicitly as carries"
            )));
        }
        let bytes = builder.inline_bytes;
        op.check_inline_budget(bytes)?;
        let graph = builder.finish()?;
        let room = op
            .builder
            .limits
            .max_nodes
            .saturating_sub(body_nodes(&graph));
        if room <= op.builder.graph.num_nodes() {
            return Err(invalid(format!(
                "{kind} body and owner exceed max_nodes, reduce the body or increase the graph limit"
            )));
        }
        Ok(Self { graph, bytes, room })
    }

    fn attach(
        mut self,
        op: &mut OpBuilder<'_>,
        inputs: Vec<Option<ValueId>>,
        results: Vec<(DataType, Vec<DimExpr>)>,
        carries: usize,
        scan: Option<&ScanSpec>,
    ) -> LoopOutputs {
        op.builder.rename_body(&mut self.graph, &HashMap::new());
        let mut outputs = Vec::with_capacity(results.len());
        for (dtype, shape) in results {
            let port = op.builder.auto_value();
            op.builder
                .facts
                .insert(port, NodeIo::typed(TypeInfo::new(dtype, shape)));
            outputs.push(port);
        }
        op.builder.limits.max_nodes = self.room;
        op.builder.inline_bytes += self.bytes;
        let mut carried: Vec<_> = outputs.iter().map(|&id| op.builder.handle(id)).collect();
        let scans = carried.split_off(carries);
        let kind = if scan.is_some() { "Scan" } else { "Loop" };
        let mut node = Node::new(NodeId(0), kind, inputs, outputs);
        if let Some(spec) = scan {
            node.attributes.insert(
                "num_scan_inputs".into(),
                Attribute::Int(spec.inputs.len() as i64),
            );
            for (name, axes) in [("input", &spec.inputs), ("output", &spec.outputs)] {
                if axes.iter().any(|a| a.axis() != 0) {
                    node.attributes.insert(
                        format!("scan_{name}_axes"),
                        Attribute::Ints(axes.iter().map(|a| a.axis()).collect()),
                    );
                }
                if axes.iter().any(|a| a.reversed()) {
                    node.attributes.insert(
                        format!("scan_{name}_directions"),
                        Attribute::Ints(axes.iter().map(|a| i64::from(a.reversed())).collect()),
                    );
                }
            }
        }
        node.name = op.next_node_name(kind);
        let owner = op.builder.graph.insert_node(node);
        op.builder.graph.set_subgraph(owner, "body", self.graph);
        LoopOutputs { carried, scans }
    }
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
        let scope = Body::prepare(self, "Loop", body)?;
        let body = &scope.graph;
        nxrt_ir::state::validate_tensor_loop_body(body).map_err(invalid)?;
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
        let mut results = Vec::with_capacity(body.outputs().len() - 1);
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
            results.push((result.dtype(), shape));
        }
        Ok(scope.attach(self, inputs, results, initial.len(), None))
    }

    /// Iterate over equally long tensors. Each axis is relative to its full
    /// sequence. The closed body takes carries then slices and returns their
    /// successors then the rows to stack. An empty sequence preserves all
    /// initial tensors. Omit output axes for a final-state-only reduction.
    pub fn tensor_scan(
        &mut self,
        initial: &[&Value],
        sequences: &[(&Value, ScanAxis)],
        output_axes: &[ScanAxis],
        body: GraphBuilder,
    ) -> Result<LoopOutputs> {
        let scope = Body::prepare(self, "Scan", body)?;
        let spec = ScanSpec {
            carries: initial.len(),
            inputs: sequences.iter().map(|&(_, axis)| axis).collect(),
            outputs: output_axes.to_vec(),
        };
        let mut inputs = Vec::new();
        let mut types = Vec::new();
        for (i, value) in initial
            .iter()
            .copied()
            .chain(sequences.iter().map(|&(v, _)| v))
            .enumerate()
        {
            let ty = self
                .type_info(value)?
                .ok_or_else(|| invalid(format!("Scan input {i} needs a tensor dtype and shape")))?;
            types.push((ty.dtype, ty.shape.as_slice()));
            inputs.push(Some(value.id));
        }
        let results =
            nxrt_ir::state::tensor_scan_outputs(&scope.graph, &spec, &types).map_err(invalid)?;
        Ok(scope.attach(self, inputs, results, initial.len(), Some(&spec)))
    }
}
