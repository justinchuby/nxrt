use super::*;
use nxrt_ir::{DataType, Node, TensorData, WeightRef, static_shape};

fn chain(ops: &[&str]) -> (Graph, Vec<NodeId>) {
    let mut g = Graph::new();
    g.set_opset_import("", 11);
    let mut current = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
    g.add_input(current);
    let mut ids = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let out = g.create_named_value(format!("y{i}"), DataType::Float32, static_shape([2, 3, 4]));
        ids.push(g.insert_node(Node::new(NodeId(0), *op, vec![Some(current)], vec![out])));
        current = out;
    }
    g.add_output(current);
    (g, ids)
}

#[test]
fn legacy_softmax_is_indivisible_and_claims_only_the_original_node() {
    let (source, ids) = chain(&["Softmax", "Relu"]);
    let ready = GraphPipeline::new(&source)
        .convert(&VersionConverter::for_runtime(), OpsetDomain::Standard, 29)
        .unwrap()
        .canonicalize(Canonicalization::ALL)
        .infer_shapes()
        .unwrap()
        .finish()
        .unwrap();
    let helpers = ready
        .graph()
        .nodes()
        .keys()
        .filter(|&id| id != ids[1])
        .collect::<Vec<_>>();
    assert!(helpers.len() > 1);
    assert!(
        ready
            .claim(&helpers[..1])
            .unwrap_err()
            .to_string()
            .contains("decomposition")
    );
    let claim = ready.claim(&helpers).unwrap();
    assert_eq!(claim.nodes, BTreeSet::from([ids[0]]));
    assert_eq!(claim.inputs, BTreeSet::from([source.inputs()[0]]));
    assert_eq!(
        claim.outputs,
        BTreeSet::from([source.node(ids[0]).outputs()[0].unwrap()])
    );
    assert_eq!(source.num_nodes(), 2);
    assert_eq!(source.opset_import(""), Some(11));
    assert!(source.node(ids[0]).attributes.is_empty());
}

#[test]
fn fusion_preserves_both_origins_and_rejects_exposed_intermediates() {
    let (mut g, ids) = chain(&["Neg", "Relu"]);
    let fused = ClosedReplacement {
        source_nodes: ids.clone(),
        replacement: Node::new(
            NodeId(0),
            "Fused",
            vec![Some(g.inputs()[0])],
            g.outputs().to_vec(),
        )
        .with_domain("local"),
    };
    let ready = GraphPipeline::new(&g)
        .fuse(ClosedReplacement {
            source_nodes: ids.clone(),
            replacement: fused.replacement.clone(),
        })
        .unwrap()
        .finish()
        .unwrap();
    let id = ready.graph().nodes().keys().next().unwrap();
    assert_eq!(
        ready.claim(&[id]).unwrap().nodes,
        ids.iter().copied().collect()
    );
    assert!(ready.claim(&[id, id]).is_err());
    g.add_output(g.node(ids[0]).outputs()[0].unwrap());
    assert!(GraphPipeline::new(&g).fuse(fused).is_err());
    assert_eq!(g.num_nodes(), 2);
}

#[test]
fn reject_cycle_and_failed_conversion_without_mutating_source() {
    let (g, ids) = chain(&["Neg", "Relu", "Abs"]);
    let ready = GraphPipeline::new(&g).finish().unwrap();
    assert!(std::ptr::eq(ready.graph(), &g));
    assert!(
        ready
            .claim(&[ids[0], ids[2]])
            .unwrap_err()
            .to_string()
            .contains("cycle")
    );
    assert!(
        GraphPipeline::new(&g)
            .convert(&VersionConverter::new(), OpsetDomain::Standard, 10)
            .is_err()
    );
    assert_eq!(g.opset_import(""), Some(11));
}

#[test]
fn provider_upgrades_ir_even_at_current_opset_without_touching_source() {
    let (mut g, _) = chain(&["Neg"]);
    g.set_opset_import("", u64::from(OpsetDomain::Standard.latest()));
    let k = g.inputs()[0];
    let data = TensorData::from_raw(DataType::Float32, vec![2, 3, 4], vec![0; 96]);
    g.set_initializer(k, WeightRef::Inline(data.into()));
    assert!(current_opset(&g).unwrap().is_none());
    for version in [3, 4] {
        g.ir_version = Some(version);
        let candidate = current_opset(&g).unwrap().unwrap();
        assert_eq!(
            candidate.graph.ir_version,
            Some(nxrt_loader::DEFAULT_IR_VERSION)
        );
        assert_eq!(candidate.graph.is_constant_initializer(k), version == 3);
        assert_eq!(candidate.graph.inputs().contains(&k), version >= 4);
        assert_eq!(g.ir_version, Some(version));
        assert_eq!(g.inputs(), &[k]);
        assert!(candidate.origins.is_empty());
        assert!(current_opset(&candidate.graph).unwrap().is_none());
    }
}

#[test]
fn conflicting_nested_ir_does_not_publish_an_opset_upgrade() {
    let (mut g, ids) = chain(&["Neg"]);
    g.ir_version = Some(8);
    let (mut child, _) = chain(&["Relu"]);
    child.ir_version = Some(7);
    g.set_subgraph(ids[0], "body", child);
    let error = require_current_opset(&mut g).unwrap_err();
    assert!(error.to_string().contains("nested IR"), "{error}");
    assert_eq!(g.ir_version, Some(8));
    assert_eq!(g.opset_import(""), Some(11));
}

#[test]
fn old_constant_inputs_do_not_become_overridable() {
    let (mut g, _) = chain(&["Neg"]);
    let k = g.inputs()[0];
    let data = TensorData::from_raw(DataType::Float32, vec![2, 3, 4], vec![0; 96]);
    g.set_initializer(k, WeightRef::Inline(data.into()));
    assert!(GraphPipeline::new(&g).upgrade_ir(14).is_err());
    g.ir_version = Some(3);
    let ready = GraphPipeline::new(&g)
        .upgrade_ir(14)
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(ready.graph().ir_version, Some(14));
    assert!(ready.graph().inputs().is_empty());
    assert!(ready.graph().is_constant_initializer(k));
    assert_eq!(g.inputs(), &[k]);
    g.ir_version = Some(4);
    let modern = GraphPipeline::new(&g)
        .upgrade_ir(14)
        .unwrap()
        .finish()
        .unwrap();
    assert!(!modern.graph().is_constant_initializer(k));
    assert_eq!(modern.graph().inputs(), &[k]);
    assert!(GraphPipeline::new(&g).upgrade_ir(3).is_err());
    assert!(GraphPipeline::new(&g).upgrade_ir(15).is_err());
}

struct Opaque;
impl OptimizationPass for Opaque {
    fn name(&self) -> &str {
        "opaque"
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        Ok(())
    }
}

#[test]
fn unreported_rewrites_require_a_whole_region() {
    let (g, ids) = chain(&["Relu", "Neg"]);
    let ready = GraphPipeline::new(&g)
        .pass(&Opaque, &PassContext::new())
        .unwrap()
        .finish()
        .unwrap();
    assert!(ready.claim(&ids[..1]).is_err());
    assert_eq!(ready.claim(&ids).unwrap().nodes.len(), 2);
}

#[test]
fn capture_exposes_an_intermediate_even_without_explicit_users() {
    let (mut g, ids) = chain(&["Neg", "Relu", "Abs"]);
    let mut body = Graph::new();
    let capture = body.create_named_value("y0", DataType::Float32, static_shape([2, 3, 4]));
    let out = body.create_named_value("result", DataType::Float32, static_shape([2, 3, 4]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(capture)],
        vec![out],
    ));
    body.add_output(out);
    g.node_mut(ids[2])
        .attributes_mut()
        .insert("body".into(), Attribute::Graph(Box::new(body.clone())));
    let candidate = GraphPipeline::new(&g).finish().unwrap();
    assert!(
        candidate
            .claim(&ids[..2])
            .unwrap_err()
            .to_string()
            .contains("index inline")
    );
    g.set_subgraph(ids[2], "body", body);
    let ready = GraphPipeline::new(&g).finish().unwrap();
    let claim = ready.claim(&ids[..2]).unwrap();
    assert_eq!(claim.outputs.len(), 2);
    assert_eq!(ready.claim(&ids[2..]).unwrap().inputs, claim.outputs);
}
