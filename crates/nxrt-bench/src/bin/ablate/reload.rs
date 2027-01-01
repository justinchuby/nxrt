//! Qualify the serialized graph separately from the source and timed arms.
use super::*;
use nxrt_ir::{Graph, ValueId};
use nxrt_loader::{Model, encode_model, load_model_bytes_with_weights};

#[derive(Debug, PartialEq)]
struct Call {
    domain: String,
    op: String,
    overload: String,
    revision: u64,
    inputs: Vec<Option<usize>>,
    outputs: Vec<Option<usize>>,
}

#[derive(Debug, PartialEq)]
struct Boundary {
    edge: usize,
    dtype: Option<nxrt_ir::DataType>,
    shape: Option<Vec<Option<usize>>>,
}

#[derive(Default)]
struct Signature {
    inputs: Vec<Boundary>,
    outputs: Vec<Boundary>,
    calls: Vec<Call>,
    edges: Vec<(Option<String>, bool)>,
}

impl Signature {
    fn capture(graph: &Graph) -> Result<Self> {
        // Arena IDs can change on reload. Number each live edge on first
        // encounter so repeated operands and anonymous fanout remain visible.
        let mut ids = std::collections::HashMap::new();
        let mut signature = Self::default();
        let mut edge = |id: ValueId| {
            *ids.entry(id).or_insert_with(|| {
                let index = signature.edges.len();
                let name = graph.value(id).name.clone().filter(|n| !n.is_empty());
                signature
                    .edges
                    .push((name, graph.initializer(id).is_some()));
                index
            })
        };
        let mut boundary = |&id: &ValueId| -> Result<Boundary> {
            let v = graph.value(id);
            ensure!(
                v.name.as_ref().is_some_and(|n| !n.is_empty()),
                "unnamed model boundary {id:?} prevents replay"
            );
            Ok(Boundary {
                edge: edge(id),
                dtype: v.tensor_dtype(),
                shape: v
                    .tensor_shape()
                    .map(|shape| shape.iter().map(|d| d.as_static()).collect()),
            })
        };
        signature.inputs = graph
            .inputs()
            .iter()
            .map(&mut boundary)
            .collect::<Result<_>>()?;
        signature.outputs = graph
            .outputs()
            .iter()
            .map(boundary)
            .collect::<Result<_>>()?;
        for id in graph
            .topological_order()
            .map_err(|e| anyhow::anyhow!("invalid reload plan {e:?}"))?
        {
            let n = graph.node(id);
            signature.calls.push(Call {
                domain: n.domain().to_owned(),
                op: n.op_type.clone(),
                overload: n.overload.clone(),
                revision: graph.effective_opset(n).with_context(|| {
                    format!(
                        "missing effective opset for {}::{} at {id:?}",
                        n.domain(),
                        n.op_type
                    )
                })?,
                inputs: n.inputs().iter().map(|id| id.map(&mut edge)).collect(),
                outputs: n.outputs().iter().map(|id| id.map(&mut edge)).collect(),
            });
        }
        Ok(signature)
    }

    fn check(&self, graph: &Graph) -> Result<()> {
        let other = Self::capture(graph)?;
        for (kind, a, b) in [
            ("input", &self.inputs, &other.inputs),
            ("output", &self.outputs, &other.outputs),
        ] {
            ensure!(
                a.len() == b.len(),
                "model {kind} count changed from {} to {}",
                a.len(),
                b.len()
            );
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                ensure!(a == b, "model {kind} {i} changed from {a:?} to {b:?}");
            }
        }
        ensure!(
            self.calls.len() == other.calls.len(),
            "call count changed from {} to {}",
            self.calls.len(),
            other.calls.len()
        );
        for (i, (a, b)) in self.calls.iter().zip(&other.calls).enumerate() {
            ensure!(
                a == b,
                "call {i} or its ordered ports changed from {a:?} to {b:?}"
            );
        }
        ensure!(
            self.edges.len() == other.edges.len(),
            "live edge count changed"
        );
        for (i, ((name, weight), (new_name, new_weight))) in
            self.edges.iter().zip(&other.edges).enumerate()
        {
            // Export assigns names to previously anonymous intermediates.
            ensure!(
                weight == new_weight && (name.is_none() || name == new_name),
                "edge {i} changed name or initializer status from {name:?}/{weight} to {new_name:?}/{new_weight}"
            );
        }
        Ok(())
    }
}

impl Args {
    pub(super) fn verify_reload(
        &self,
        catalog: &Catalog,
        source: InferenceSession,
        inputs: &[(&str, &Tensor)],
        expected: Vec<Tensor>,
        original: &[String],
        trajectory: Option<&feedback::Trajectory>,
    ) -> Result<()> {
        let signature = Signature::capture(source.graph())?;
        let bytes =
            encode_model(&Model::new(source.graph()).with_weights(source.initializer_store()))
                .context("cannot serialize the final graph for --verify-reload")?;
        // Retain only plain host values across destruction of the original provider.
        let baseline = expected
            .iter()
            .map(|t| Ok((t.dtype, t.shape.clone(), t.try_as_host_bytes()?.to_vec())))
            .collect::<Result<Vec<_>>>()?;
        drop(expected);
        drop(source);

        let dir = std::path::Path::new(".");
        let (graph, weights) = load_model_bytes_with_weights(&bytes, dir, &Default::default())
            .context("reloading serialized ONNX from --verify-reload")?;
        let size = bytes.len();
        drop(bytes);
        signature
            .check(&graph)
            .context("checking serialized ONNX replay contract")?;
        let off = Ablation::default()
            .without_exact(
                catalog
                    .rules
                    .iter()
                    .filter(|r| r.optional() && r.descriptor().2 != "compiler")
                    .cloned(),
            )
            .observed();
        let id = discovery::instance_id();
        let provider = self.provider(off.clone(), catalog, id)?;
        let mut replay =
            InferenceSession::from_graph_with_provider(graph, weights, dir, provider, None)
                .context(
                    "building a fresh session with optional rewrites disabled for --verify-reload",
                )?;
        ensure!(
            replay.execution_provider_fallback_report().is_none(),
            "reload used a fallback provider"
        );
        let actual = replay.run(inputs)?;
        if let Some(t) = trajectory {
            t.follow(&mut replay, inputs, Some(&actual))
                .context("reloaded feedback")?;
        }
        catalog.import(&off, id)?;
        signature
            .check(replay.graph())
            .context("checking fresh session replay contract")?;
        let reloaded = plan(&replay, &off)?;
        ensure!(
            reloaded == original,
            "reloaded execution plan differs from the qualified plan: {reloaded:?} versus {original:?}"
        );
        for (rule, counts) in off.snapshot() {
            ensure!(
                !rule.optional() || rule.descriptor().2 == "compiler" || counts.changed == 0,
                "optional rule {:?} committed during reload",
                rule.key()
            );
        }
        ensure!(
            !baseline.is_empty() && baseline.len() == actual.len(),
            "reload changed output count or returned no outputs"
        );
        for (i, ((dtype, shape, data), tensor)) in baseline.iter().zip(&actual).enumerate() {
            ensure!(
                *dtype == tensor.dtype
                    && *shape == tensor.shape
                    && data == tensor.try_as_host_bytes()?,
                "reload output {i} differs in dtype, shape or bytes from the original execution"
            );
        }
        let mut record = json!({"status":"reloaded", "bytes":size, "outputs":actual.len(),
            "plan":reloaded, "stats":report(&off)});
        if let Some(t) = trajectory {
            record["feedback_steps"] = json!(t.len());
        }
        println!("{record}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Node, NodeId};

    #[test]
    fn reload_preserves_slots_despite_renumbering_and_generated_names() -> Result<()> {
        let fixture = |padding, slots: [Option<usize>; 4]| {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            for _ in 0..padding {
                g.create_value(DataType::Float32, vec![]);
            }
            let inputs = ["a", "b"].map(|name| {
                let id = g.create_named_value(name, DataType::Float32, vec![]);
                g.add_input(id);
                id
            });
            let x = g.create_value(DataType::Float32, vec![]);
            let out = g.create_named_value("out", DataType::Float32, vec![]);
            g.insert_node(Node::new(
                NodeId(0),
                "Fixture",
                slots.map(|i| i.map(|v| inputs[v])).to_vec(),
                vec![x],
            ));
            g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![out]));
            g.add_output(out);
            g
        };
        let [a, b] = [Some(0), Some(1)];
        let slots = [a, None, b, a];
        let graph = fixture(3, slots);
        let contract = Signature::capture(&graph)?;
        let bytes = encode_model(&Model::new(&graph))?;
        drop(graph);
        contract.check(&nxrt_loader::load_model_ir_bytes(
            &bytes,
            &Default::default(),
        )?)?;
        for changed in [[b, None, a, a], [a, b, None, a], [a, None, b, b]] {
            assert!(contract.check(&fixture(0, changed)).is_err());
        }
        let mut changed = fixture(0, slots);
        let out = changed.outputs()[0];
        changed.value_mut(out).set_shape(vec![1.into()]);
        assert!(contract.check(&changed).is_err());
        changed.value_mut(out).set_shape(vec![]);
        changed.value_mut(out).set_dtype(DataType::Float16);
        assert!(contract.check(&changed).is_err());
        changed.value_mut(out).set_dtype(DataType::Float32);
        contract.check(&changed)?;
        changed.value_mut(out).set_name(Some("different".into()));
        assert!(contract.check(&changed).is_err());
        Ok(())
    }
}
