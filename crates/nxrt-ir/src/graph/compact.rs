//! Dense arena projection for closed flat programs. Use isolate_region
//! when source node IDs, captures or graph-valued attributes must survive.
use super::*;
use crate::IrError;

impl Graph {
    /// Assign fresh local IDs. Only the ordered boundary maps back to source
    /// values. Retain the original symbol namespace and immutable byte owners.
    pub(crate) fn compact_flat_region(
        &self,
        nodes: &[NodeId],
        inputs: &[ValueId],
        weights: &[ValueId],
        outputs: &[ValueId],
    ) -> crate::Result<Graph> {
        let fail = |reason| IrError::GraphExtraction { reason };
        if nodes.is_empty()
            || !self.subgraphs.is_empty()
            || !self.model_functions.is_empty()
            || !self.sparse_initializers.is_empty()
        {
            return Err(fail(
                "compact extraction requires a nonempty flat region with dense weights and no local functions".into(),
            ));
        }
        let mut graph = Graph {
            name: self.name.clone(),
            ir_version: self.ir_version,
            model_metadata_props: self.model_metadata_props.clone(),
            symbol_constraints: self.symbol_constraints.clone(),
            symbol_unifications: self.symbol_unifications.clone(),
            symbol_derivations: self.symbol_derivations.clone(),
            symbol_opaque: self.symbol_opaque.clone(),
            varying_boundary_extents: self.varying_boundary_extents.clone(),
            inference_symbol_floor: self.inference_symbol_floor,
            opset_imports: self.opset_imports.clone(),
            next_symbol: self.next_symbol,
            symbol_names: self.symbol_names.clone(),
            ..Graph::default()
        };
        let mut ids = HashMap::new();
        let mut declare = |id: ValueId, graph: &mut Graph| {
            let value = self
                .try_value(id)
                .ok_or_else(|| fail(format!("missing region value {id:?}")))?;
            let local = graph.values.insert_with(|local| value.detached(local));
            if ids.insert(id, local).is_some() {
                return Err(fail(format!("region defines {id:?} more than once")));
            }
            Ok(local)
        };
        for &id in inputs {
            let local = declare(id, &mut graph)?;
            graph.add_input(local);
        }
        for &id in weights {
            let local = declare(id, &mut graph)?;
            let weight = self
                .initializer(id)
                .ok_or_else(|| fail(format!("missing dense initializer {id:?}")))?;
            graph.set_initializer(local, weight.clone());
        }
        // Node IDs need not follow topological order. Declare every result
        // first, including unconsumed outputs of multi-output operators.
        for &id in nodes {
            let node = self
                .try_node(id)
                .ok_or_else(|| fail(format!("missing region node {id:?}")))?;
            if node.has_runtime_artifact() {
                return Err(fail(format!("cannot relocate runtime artifact on {id:?}")));
            }
            for output in node.output_values() {
                declare(output, &mut graph)?;
            }
        }
        let local = |id: ValueId| {
            ids.get(&id)
                .copied()
                .ok_or_else(|| fail(format!("region boundary omits value {id:?}")))
        };
        for &id in nodes {
            let mut node = self.node(id).clone();
            for slot in node.inputs.iter_mut().chain(&mut node.outputs).flatten() {
                *slot = local(*slot)?;
            }
            graph.insert_node(node);
        }
        for &id in outputs {
            graph.add_output(local(id)?);
        }
        graph.validate().map_err(IrError::GraphInvalid)?;
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_slots_preserve_symbols_optional_operands_and_edge_multiplicity() {
        let mut src = Graph::new();
        src.set_opset_import("", 29);
        let t = src.intern_symbol("frames");
        let mut value =
            |name| src.create_named_value(name, DataType::Float32, vec![Dim::Symbolic(t)]);
        let z = value("z");
        let y = value("y");
        let x = value("x");
        src.add_input(x);
        src.declare_varying_boundary_extent("x", 0);
        let double = src.insert_node(Node::new(NodeId(0), "Add", vec![Some(y), Some(y)], vec![z]));
        let clip = src.insert_node(Node::new_with_output_slots(
            NodeId(0),
            "Clip",
            vec![Some(x), None, None],
            vec![Some(y)],
        ));
        src.add_output(z);
        let mut g = src
            .compact_flat_region(&[double, clip], &[x], &[], &[z, y])
            .unwrap();
        assert_eq!(g.topological_order().unwrap(), [NodeId(1), NodeId(0)]);
        assert_eq!(
            g.node(NodeId(1)).inputs(),
            [Some(g.inputs()[0]), None, None]
        );
        assert_eq!(
            g.value(g.outputs()[1]).consumers().uses(),
            [(NodeId(0), 0), (NodeId(0), 1)]
        );
        assert_ne!(g.inputs()[0], x);
        assert_eq!(g.intern_symbol("frames"), t);
        assert_eq!(g.varying_extent_symbols().collect::<Vec<_>>(), [t]);
        assert_ne!(g.intern_symbol("other"), t);
        assert_eq!(g.opset_import(""), Some(29));
        assert!(!src.value(y).is_graph_output());
        let err = src
            .compact_flat_region(&[double], &[x], &[], &[z])
            .unwrap_err();
        assert!(err.to_string().contains("omits value"), "{err}");
        let err = src
            .compact_flat_region(&[clip], &[x, y], &[], &[y])
            .unwrap_err();
        assert!(err.to_string().contains("more than once"), "{err}");
        src.node_mut(clip).set_runtime_artifact(Arc::new(8u32));
        let err = src
            .compact_flat_region(&[clip], &[x], &[], &[y])
            .unwrap_err();
        assert!(err.to_string().contains("runtime artifact"), "{err}");
    }
}
