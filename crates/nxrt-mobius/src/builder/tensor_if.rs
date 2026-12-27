use super::*;

struct Arm {
    graph: Graph,
    bindings: HashMap<ValueId, ValueId>,
}

impl Arm {
    fn bind(parent: &GraphBuilder, (body, args): (GraphBuilder, &[&Value])) -> Result<Self> {
        if !body.parameters.is_empty() || !body.graph.model_metadata_props.is_empty() {
            return Err(invalid(
                "If branches need inline constants and no model metadata, pass parameters as captures",
            ));
        }
        let mut graph = body.finish()?;
        if graph.inputs().len() != args.len() {
            return Err(invalid(format!(
                "If branch needs {} tensor captures in input order, received {}",
                graph.inputs().len(),
                args.len()
            )));
        }
        let mut bindings = HashMap::new();
        let mut used = HashSet::new();
        let mut symbols = HashMap::new();
        for (&id, actual) in graph.inputs().iter().zip(args) {
            let formal = graph.value(id);
            if !parent.tensor_type(actual)?.is_some_and(|ty| {
                formal.tensor_dtype() == Some(ty.dtype)
                    && formal.tensor_shape().is_some_and(|shape| {
                        shape.len() == ty.rank()
                            && shape
                                .iter()
                                .zip(&ty.shape)
                                .all(|(formal, actual)| match formal {
                                    Dim::Static(_) => *actual == DimExpr::from(*formal),
                                    Dim::Symbolic(id) => symbols
                                        .insert(*id, actual)
                                        .is_none_or(|prior| prior == actual),
                                })
                    })
            }) {
                return Err(invalid(format!(
                    "If capture {:?} needs matching tensor {:?} {:?}",
                    formal.name,
                    formal.tensor_dtype(),
                    formal.tensor_shape()
                )));
            }
            if !used.insert(actual.id) {
                return Err(invalid(
                    "If branch binds the same tensor twice, reuse one formal for all uses",
                ));
            }
            bindings.insert(id, actual.id);
        }
        graph.set_inputs(Vec::new());
        Ok(Self { graph, bindings })
    }

    fn attach(mut self, parent: &mut GraphBuilder, owner: NodeId, key: &str) {
        // A fresh child builder starts its own name counter at zero. Give
        // locals distinct names before a capture can alias one after export.
        let ids: Vec<_> = self.graph.values().iter().map(|(id, _)| id).collect();
        for id in ids {
            let name = if let Some(&actual) = self.bindings.get(&id) {
                parent.captured.insert(actual);
                parent.graph.value(actual).name.clone()
            } else {
                Some(parent.fresh_name())
            };
            self.graph.value_mut(id).set_name(name);
        }
        parent.graph.set_subgraph(owner, key, self.graph);
    }
}

impl OpBuilder<'_> {
    /// Select one tensor computation. Supply each branch's captures in its
    /// input order. Only the selected branch runs. Both return the same
    /// nonempty list of fixed tensor types. Keep state effects in the caller.
    pub fn tensor_if(
        &mut self,
        condition: &Value,
        then_branch: (GraphBuilder, &[&Value]),
        else_branch: (GraphBuilder, &[&Value]),
    ) -> Result<Vec<Value>> {
        if !self
            .type_info(condition)?
            .is_some_and(|ty| ty.dtype == DataType::Bool && ty.shape.is_empty())
        {
            return Err(invalid("If condition must be a scalar BOOL tensor"));
        }
        let bytes = then_branch
            .0
            .inline_bytes
            .checked_add(else_branch.0.inline_bytes)
            .ok_or_else(|| invalid("If inline bytes overflow, reduce branch constants"))?;
        self.check_inline_budget(bytes)?;
        let yes = Arm::bind(self.builder, then_branch)?;
        let no = Arm::bind(self.builder, else_branch)?;
        nxrt_ir::state::validate_tensor_if_branches(&yes.graph, &no.graph).map_err(invalid)?;
        let room = self
            .builder
            .limits
            .max_nodes
            .saturating_sub(yes.graph.num_nodes())
            .saturating_sub(no.graph.num_nodes());
        if room <= self.builder.graph.num_nodes() {
            return Err(invalid(
                "If branches and owner exceed max_nodes, reduce branch size or increase the graph limit",
            ));
        }
        let mut outputs = Vec::new();
        for &id in yes.graph.outputs() {
            let result = yes.graph.value(id);
            let port = self.builder.auto_value();
            let shape = result.shape().iter().copied().map(DimExpr::from).collect();
            self.builder
                .facts
                .insert(port, NodeIo::typed(TypeInfo::new(result.dtype(), shape)));
            outputs.push(port);
        }
        self.builder.limits.max_nodes = room;
        self.builder.inline_bytes += bytes;
        let values = outputs.iter().map(|&id| self.builder.handle(id)).collect();
        let mut node = Node::new(NodeId(0), "If", vec![Some(condition.id)], outputs);
        node.name = self.next_node_name("If");
        let owner = self.builder.graph.insert_node(node);
        yes.attach(self.builder, owner, "then_branch");
        no.attach(self.builder, owner, "else_branch");
        Ok(values)
    }
}
