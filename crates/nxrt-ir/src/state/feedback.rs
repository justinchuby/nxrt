//! Optional whole-graph feedback for fixed opaque tuples.
use super::*;

/// A tensor projection with one (input index, output index) per state field,
/// in source input order and then schema field order. The projection retains
/// the source version identities, including ordinary reads of prior versions.
pub struct FixedBundleFeedback {
    pub projection: StateTensorGraph,
    pub links: Vec<(usize, usize)>,
}

impl NativeStateGraph {
    /// Explicitly feed back every bundle's sole exported terminal successor.
    /// No pairing by shape, schema name, or relative output order. A caller
    /// choosing between branches or updating only some slots needs explicit
    /// bindings instead. This operation does not choose a store or publish.
    pub fn lower_fixed_feedback(self) -> Result<FixedBundleFeedback, String> {
        let schema = self.plan().schema();
        if self.plan().kv().is_some() {
            return Err("fixed bundle feedback cannot validate KVCache history, use a guarded state invocation".into());
        }
        let mut successors = HashMap::new();
        for &output in self.graph().outputs() {
            let Some(version) = schema.version(output) else {
                continue;
            };
            let root = version.root;
            if output == root || version.updated {
                return Err(format!(
                    "output {output:?} is a pass-through or intermediate version of {root:?}, export its final StateReplace for feedback"
                ));
            }
            if let Some(other) = successors.insert(root, output) {
                return Err(format!(
                    "ambiguous feedback for input {root:?} with outputs {other:?} and {output:?}. Bind branches explicitly"
                ));
            }
        }
        let mut pairs = Vec::new();
        for &input in self.graph().inputs() {
            let Some(spec) = schema.bundle_spec(input) else {
                continue;
            };
            let &output = successors.get(&input).ok_or_else(|| format!(
                "missing feedback successor for bundle input {input:?}, export its final StateReplace or bind slots explicitly"
            ))?;
            if !spec.has_static_shapes() || schema.bundle_spec(output) != Some(spec) {
                return Err(format!(
                    "bundle input {input:?} requires identical static fields across feedback, use a dynamic state invocation for changing extents"
                ));
            }
            pairs.push((input, output));
        }
        if pairs.is_empty() {
            return Err(
                "fixed feedback requires at least one TensorBundle input and successor".into(),
            );
        }
        let projection = self.lower()?;
        let positions = |ports: &[ValueId]| {
            ports
                .iter()
                .copied()
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect::<HashMap<_, _>>()
        };
        let inputs = positions(projection.graph.inputs());
        let outputs = positions(projection.graph.outputs());
        let mut links = Vec::new();
        for (input, output) in pairs {
            let prior = &projection.bundle_ports[&input];
            let next = &projection.bundle_ports[&output];
            links.extend(prior.iter().zip(next).map(|(x, y)| (inputs[x], outputs[y])));
        }
        Ok(FixedBundleFeedback { projection, links })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(symbolic: bool) -> Graph {
        let mut g = Graph::new();
        g.ir_version = Some(14);
        g.set_opset_import("", 29);
        g.set_opset_import(DOMAIN, VERSION);
        let f = DataType::Float32;
        let [a, b, next_a, next_b, branch] = ["a", "b", "a1", "b1", "fork"].map(|name| {
            let id = g.create_named_value(name, f, vec![]);
            g.value_mut(id).set_declared_type(Some(bundle_type()));
            id
        });
        let shape = vec![if symbolic {
            Dim::Symbolic(g.create_symbol(None))
        } else {
            Dim::Static(8)
        }];
        let x = g.create_named_value("x", f, shape.clone());
        let y = g.create_named_value("y", f, shape.clone());
        let spec = BundleSpec {
            schema: "pair.v1".into(),
            fields: ["left", "right"]
                .map(|name| BundleField {
                    name: name.into(),
                    dtype: f,
                    shape: shape.clone(),
                })
                .into(),
        };
        // Equal schemas, distinct roots. One root also has a private branch.
        for (root, next) in [(a, next_a), (b, next_b), (b, branch)] {
            let v = g.create_value(f, shape.clone());
            let w = g.create_value(f, shape.clone());
            let mut read =
                Node::new(NodeId(0), "StateRead", vec![Some(root)], vec![v, w]).with_domain(DOMAIN);
            read.attributes.extend(spec.attributes());
            g.insert_node(read);
            let mut write = Node::new(
                NodeId(0),
                "StateReplace",
                vec![Some(root), Some(w), Some(x)],
                vec![next],
            )
            .with_domain(DOMAIN);
            write.attributes.extend(spec.attributes());
            g.insert_node(write);
            if root == a {
                g.insert_node(Node::new(NodeId(0), "Add", vec![Some(v), Some(x)], vec![y]));
            }
        }
        g.set_inputs(vec![a, x, b]);
        g.set_outputs(vec![next_b, y, next_a, branch]);
        g
    }

    fn lower(g: Graph) -> Result<FixedBundleFeedback, String> {
        NativeStateGraph::new(g, &[])
            .unwrap()
            .lower_fixed_feedback()
    }

    #[test]
    fn feedback_uses_lineage_and_preserves_interleaved_tensor_ports() {
        let mut g = graph(false);
        g.set_outputs(g.outputs()[..3].to_vec());
        let (x, y) = (g.inputs()[1], g.outputs()[1]);
        let fixed = lower(g).unwrap();
        assert_eq!(fixed.links, [(0, 3), (1, 4), (3, 0), (4, 1)]);
        let t = fixed.projection.graph;
        assert_eq!((t.inputs()[2], t.outputs()[2]), (x, y));
        assert!(!uses_state_domain(&t));
    }

    #[test]
    fn fixed_bundles_cannot_bypass_an_independent_kv_guard() {
        let mut g = graph(false);
        g.set_outputs(g.outputs()[..3].to_vec());
        let input = g.create_named_value("cache", DataType::Float32, vec![]);
        g.value_mut(input).set_declared_type(Some(kv_cache_type()));
        g.add_input(input);
        let n = Dim::Symbolic(g.create_symbol(None));
        let fields = ["key", "value"].map(|name| {
            let id = g.create_named_value(
                name,
                DataType::Float32,
                vec![Dim::Static(1), Dim::Static(1), n, Dim::Static(16)],
            );
            g.add_output(id);
            id
        });
        g.insert_node(
            Node::new(NodeId(0), "KVRead", vec![Some(input)], fields.to_vec()).with_domain(DOMAIN),
        );
        let source = NativeStateGraph::new(
            g,
            &[NativeKvInput {
                input,
                capacity: 16.try_into().unwrap(),
            }],
        )
        .unwrap();
        assert!(
            source
                .clone()
                .lower_fixed_feedback()
                .err()
                .unwrap()
                .contains("KVCache")
        );
        assert!(source.lower().unwrap().plan.kv().is_some());
    }

    #[test]
    fn feedback_rejects_ambiguous_missing_and_dynamic_successors() {
        let g = graph(false);
        assert!(lower(g.clone()).err().unwrap().contains("ambiguous"));
        let mut missing = g.clone();
        missing.set_outputs(g.outputs()[..2].to_vec());
        assert!(lower(missing).err().unwrap().contains("missing feedback"));
        let mut passthrough = g.clone();
        passthrough.set_outputs(vec![g.inputs()[1], g.inputs()[0], g.outputs()[0]]);
        assert!(lower(passthrough).err().unwrap().contains("pass-through"));
        let mut dynamic = graph(true);
        dynamic.set_outputs(dynamic.outputs()[..3].to_vec());
        assert!(lower(dynamic).err().unwrap().contains("static fields"));
    }
}
