//! Graph-owned opaque bundles with ordinary tensors at each math operation.
use super::*;
pub use nxrt_ir::state::{BundleField, BundleSpec};
use nxrt_ir::state::{DOMAIN, VERSION, bundle_type};

/// An immutable SSA edge. Clones name the same state version.
#[derive(Clone, Debug)]
pub struct StateBundle {
    edge: Value,
    spec: Arc<BundleSpec>,
}

impl GraphBuilder {
    pub fn bundle_input(&mut self, name: &str, spec: BundleSpec) -> Result<StateBundle> {
        spec.validate().map_err(invalid)?;
        for field in &spec.fields {
            self.check_source_shape(&field.name, &field.shape)?;
        }
        let edge = self.opaque_input(name, bundle_type())?;
        Ok(StateBundle {
            edge,
            spec: Arc::new(spec),
        })
    }

    /// Publish the result of Concat(StateRead(input), step) as a
    /// single-field successor. The IR checks direct origins, public step,
    /// axis and invariant dimensions at finish. Supply the same tensor
    /// to any readers to avoid a second concatenation.
    pub fn bundle_append_output(
        &mut self,
        name: &str,
        input: &StateBundle,
        axis: usize,
        joined: &Value,
    ) -> Result<()> {
        let [field] = input.spec.fields.as_slice() else {
            return Err(invalid("bundle append requires exactly one field"));
        };
        if !matches!(field.shape.get(axis), Some(Dim::Symbolic(_))) {
            return Err(invalid(format!(
                "bundle append axis {axis} must be symbolic in field {field:?}"
            )));
        }
        let id = self.check(joined)?;
        let prior = input.check(&self.ops())?;
        let next = self.auto_value();
        self.graph
            .value_mut(next)
            .set_declared_type(Some(bundle_type()));
        input.emit(
            &mut self.ops(),
            "StateReplace",
            vec![Some(prior), Some(id)],
            vec![next],
            Some(axis),
        );
        self.output(name, &self.handle(next))
    }

    pub fn bundle_output(&mut self, name: &str, state: &StateBundle) -> Result<()> {
        self.require_state_output(&state.edge)?;
        self.output(name, &state.edge)
    }
}

impl StateBundle {
    pub fn spec(&self) -> &BundleSpec {
        &self.spec
    }

    fn check(&self, op: &OpBuilder<'_>) -> Result<ValueId> {
        let id = op.builder.check(&self.edge)?;
        if op.builder.graph.num_nodes() >= op.builder.limits.max_nodes {
            return Err(invalid(format!(
                "bundle {:?} exceeds node construction limit, reduce graph expansion",
                self.spec.schema
            )));
        }
        Ok(id)
    }

    fn emit(
        &self,
        op: &mut OpBuilder<'_>,
        name: &str,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<ValueId>,
        append_axis: Option<usize>,
    ) {
        let mut n = Node::new(NodeId(0), name, inputs, outputs).with_domain(DOMAIN);
        n.attributes.extend(self.spec.attributes());
        if let Some(axis) = append_axis {
            n.attributes
                .insert("append_axis".into(), Attribute::Int(axis as i64));
        }
        n.name = op.next_node_name(name);
        n.version = Some(VERSION as i64);
        op.builder.graph.insert_node(n);
    }

    /// Read all fields in schema order. The input can have other readers.
    pub fn read(&self, op: &mut OpBuilder<'_>) -> Result<Vec<Value>> {
        let state = self.check(op)?;
        let mut outputs = Vec::with_capacity(self.spec.fields.len());
        for field in &self.spec.fields {
            let id = op.builder.auto_value();
            let dims = field.shape.iter().copied().map(DimExpr::from).collect();
            op.builder
                .facts
                .insert(id, NodeIo::typed(TypeInfo::new(field.dtype, dims)));
            outputs.push(id);
        }
        let values = outputs.iter().map(|&id| op.builder.handle(id)).collect();
        self.emit(op, "StateRead", vec![Some(state)], outputs, None);
        Ok(values)
    }

    /// Define one successor. Check the entire tuple before spending the node
    /// budget, including equal-shaped fields with distinct names.
    pub fn replace(&self, op: &mut OpBuilder<'_>, fields: &[(&str, &Value)]) -> Result<Self> {
        let state = self.check(op)?;
        if fields.len() != self.spec.fields.len() {
            return Err(invalid(format!(
                "bundle {:?} requires all {} fields, received {}",
                self.spec.schema,
                self.spec.fields.len(),
                fields.len()
            )));
        }
        let mut inputs = vec![Some(state)];
        for ((name, value), expected) in fields.iter().zip(&self.spec.fields) {
            let id = op.builder.check(value)?;
            let ty = op.type_info(value)?;
            if *name != expected.name
                || !ty.is_some_and(|ty| {
                    ty.dtype == expected.dtype
                        && ty.shape.iter().cloned().eq(expected
                            .shape
                            .iter()
                            .copied()
                            .map(DimExpr::from))
                })
            {
                return Err(invalid(format!(
                    "bundle {:?} expected field {expected:?}, received {name:?} with type {ty:?}",
                    self.spec.schema
                )));
            }
            inputs.push(Some(id));
        }
        let next = op.builder.auto_value();
        op.builder
            .graph
            .value_mut(next)
            .set_declared_type(Some(bundle_type()));
        self.emit(op, "StateReplace", inputs, vec![next], None);
        Ok(Self {
            edge: op.builder.handle(next),
            spec: self.spec.clone(),
        })
    }
}
