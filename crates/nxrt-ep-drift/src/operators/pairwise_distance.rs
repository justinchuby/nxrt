//! Keep subtraction and square together. Device float reductions may
//! otherwise flush a representable subnormal square to zero.
use super::matrix_ops::Spec;
use crate::drift::{DRIFT_DOMAIN, rewrite};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef, graph_rewrite};

pub(super) const OP: &str = "PairwiseDistance";
pub(super) struct PairwiseDistance;

impl graph_rewrite::OptimizationPass for PairwiseDistance {
    fn name(&self) -> &str {
        "DriftPairwiseDistance"
    }
    fn run(&self, g: &mut Graph, _: &graph_rewrite::PassContext) -> graph_rewrite::Result<()> {
        let groups = g
            .nodes()
            .values()
            .filter_map(|n| recognize(g, n))
            .collect::<Vec<_>>();
        if !groups.is_empty() {
            rewrite::install(g, groups)?;
        }
        Ok(())
    }
}

fn recognize(g: &Graph, n: &Node) -> Option<(Vec<NodeId>, Node)> {
    let euclidean = match n.op_type.as_str() {
        "ReduceL2" => 1,
        "ReduceSumSquare" => 0,
        _ => return None,
    };
    let plain = |n: &Node| {
        n.is_default_domain()
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
            && n.outputs().len() == 1
    };
    let axis = |v: ValueId, want: i64| {
        let WeightRef::Inline(t) = g.initializer(v)? else {
            return None;
        };
        (g.is_constant_initializer(v)
            && t.dtype == DataType::Int64
            && t.dims == [1]
            && t.data.as_slice() == want.to_le_bytes())
        .then_some(())
    };
    let [Some(diff), Some(dim)] = *n.inputs() else {
        return None;
    };
    if !plain(n)
        || g.effective_opset(n)? < 18
        || n.attributes.len() != 1
        || n.attr("keepdims")?.as_int()? != 0
    {
        return None;
    }
    axis(dim, 2)?;
    let sub = g.node(g.value(diff).producer()?);
    if !plain(sub) || sub.op_type != "Sub" || !sub.attributes.is_empty() {
        return None;
    }
    let [Some(lhs), Some(rhs)] = *sub.inputs() else {
        return None;
    };
    let expand = |v, expected| {
        let unsq = g.node(g.value(v).producer()?);
        let [Some(src), Some(dim)] = *unsq.inputs() else {
            return None;
        };
        if !plain(unsq)
            || unsq.op_type != "Unsqueeze"
            || g.effective_opset(unsq)? < 13
            || !unsq.attributes.is_empty()
        {
            return None;
        }
        axis(dim, expected)?;
        Some((unsq.id(), src))
    };
    let (left, a) = expand(lhs, 1)?;
    let (right, b) = expand(rhs, 0)?;
    let mut fused = Node::new(n.id(), OP, vec![Some(a), Some(b)], vec![n.outputs()[0]?]);
    fused.set_domain(DRIFT_DOMAIN);
    fused.version = Some(1);
    fused
        .attributes
        .insert("euclidean".into(), Attribute::Int(euclidean));
    decode(g, &fused, 1)?;
    Some((vec![left, right, sub.id(), n.id()], fused))
}

pub(super) fn decode(g: &Graph, node: &Node, opset: u64) -> Option<Spec> {
    let ([Some(a), Some(b)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if opset != 1
        || !rewrite::dense_call(g, node, OP)
        || node.attributes.len() != 1
        || [*a, *b, *y]
            .iter()
            .any(|&v| g.value(v).dtype() != DataType::Float32)
    {
        return None;
    }
    let ([m, d], [k, e]) = (g.value(*a).shape(), g.value(*b).shape()) else {
        return None;
    };
    // Unequal feature widths may broadcast under Sub. The kernel requires equality.
    if d != e || g.value(*y).shape() != [*m, *k] {
        return None;
    }
    Some(Spec::distance(match node.attr("euclidean")?.as_int()? {
        0 => false,
        1 => true,
        _ => return None,
    }))
}

#[test]
fn closed_pairwise_distances_keep_the_metric_after_reload() {
    use nxrt_ir::{
        graph_rewrite::{OptimizationPass, PassContext},
        static_shape,
    };
    for metric in ["sqeuclidean", "euclidean"] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        g.set_opset_import("com.microsoft", 1);
        let a = g.create_named_value("a", DataType::Float32, static_shape([2, 4]));
        let b = g.create_named_value("b", DataType::Float32, static_shape([3, 4]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([2, 3]));
        g.add_input(a);
        g.add_input(b);
        g.add_output(y);
        let mut n = Node::new(NodeId(0), "CDist", vec![Some(a), Some(b)], vec![y]);
        n.set_domain("com.microsoft");
        n.attributes
            .insert("metric".into(), Attribute::String(metric.into()));
        g.insert_node(n);
        nxrt_optimizer::MicrosoftDomainLowering::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        let mut escaped = g.clone();
        let sub = escaped
            .nodes()
            .values()
            .find(|n| n.op_type == "Sub")
            .unwrap()
            .outputs()[0]
            .unwrap();
        escaped.add_output(sub);
        PairwiseDistance
            .run(&mut escaped, &PassContext::new())
            .unwrap();
        assert!(escaped.nodes().values().all(|n| n.op_type != OP));
        rewrite::controlled(&PairwiseDistance, &mut g);
        assert_eq!(g.nodes().len(), 1);
        let replay = rewrite::reload(g);
        let n = replay.nodes().values().next().unwrap();
        assert!(decode(&replay, n, 1).is_some());
        assert_eq!(
            n.attr("euclidean").unwrap().as_int(),
            Some(i64::from(metric == "euclidean"))
        );
        assert!(decode(&replay, n, 2).is_none());
    }
}
