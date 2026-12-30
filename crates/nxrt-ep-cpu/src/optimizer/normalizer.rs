//! Fold only the private score matrix. Keep both externally observable
//! results in their original graph slots, including any downstream sink gate.
use super::*;
use nxrt_ir::{RUNTIME_DOMAIN, state::KvScoreMode, storage_attention::WITH_LOG_NORMALIZER};

pub(super) struct Fusion;

impl OptimizationPass for Fusion {
    fn name(&self) -> &str {
        "CpuAttentionLogNormalizerFusion"
    }

    fn run(&self, g: &mut Graph, _ctx: &PassContext) -> OptimizerResult<()> {
        let groups = replacements(g);
        if !groups.is_empty() {
            g.ensure_opset_import(RUNTIME_DOMAIN, 1);
            g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
            g.validate().map_err(OptimizerError::from)?;
        }
        Ok(())
    }
}

fn replacements(g: &Graph) -> Vec<(Vec<NodeId>, Node)> {
    let mut groups = Vec::new();
    use nxrt_optimizer::selection::{Candidate, Selection};
    let mut reservations = None;
    let mut skipped = std::collections::HashSet::new();
    for (id, node) in g.nodes().iter() {
        if !node.is_default_domain()
            || node.op_type != "Attention"
            || !matches!(g.effective_opset(node), Some(25..=29))
            || nxrt_ir::storage_attention::validate_f32_softmax(node).is_err()
            || node
                .attr("qk_matmul_output_mode")
                .and_then(Attribute::as_int)
                != Some(KvScoreMode::Masked as i64)
        {
            continue;
        }
        let [Some(y), key, value, Some(scores)] = node.outputs() else {
            continue;
        };
        let Some((z, _)) = KvScoreMode::Masked.log_normalizer(g, *scores) else {
            continue;
        };
        let Some(reduce) = g.value(z).producer() else {
            continue;
        };
        if !matches!(g.effective_opset(g.node(reduce)), Some(18..=29))
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_), ..])
            || crate::kernels::input_dtype_constraints_for_op(WITH_LOG_NORMALIZER, RUNTIME_DOMAIN)
                .iter()
                .any(|&(i, types)| {
                    node.inputs().get(i).copied().flatten().is_some_and(|v| {
                        g.value(v)
                            .tensor_dtype()
                            .is_none_or(|ty| !types.contains(&ty))
                    })
                })
            || [*y, *scores, z]
                .iter()
                .any(|&v| g.value(v).tensor_dtype() != Some(DataType::Float32))
            || [*key, *value].into_iter().flatten().any(|v| g.has_uses(v))
        {
            continue;
        }
        // The anchor retains Y and replaces the private score port. Prove
        // that no other reader (including nested captures) needs that port.
        if reservations.is_none() {
            let Ok(order) = g.topological_order() else {
                return Vec::new();
            };
            reservations = Some(Selection::new(g, &order));
        }
        let selection = reservations.as_mut().expect("initialized above");
        if !selection.private_edge(*scores)
            || [*key, *value]
                .into_iter()
                .flatten()
                .any(|v| selection.exposed(v))
            || !selection.commit(
                Candidate::new(id, [reduce]).publish([z]),
                &mut skipped,
                || true,
            )
        {
            continue;
        }
        let mut fused = node.clone();
        fused.op_type = WITH_LOG_NORMALIZER.into();
        fused.set_domain(RUNTIME_DOMAIN);
        fused.version = Some(1);
        fused.attributes.remove("qk_matmul_output_mode");
        fused.set_outputs(vec![Some(*y), Some(z)]);
        groups.push((vec![reduce, id], fused));
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizer_requires_private_masked_scores_and_unused_present_ports() {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [q, k, v, y, pk, pv, scores] = ["q", "k", "v", "y", "pk", "pv", "scores"]
            .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 2, 2])));
        g.set_inputs(vec![q, k, v]);
        let mut n = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v)],
            vec![y, pk, pv, scores],
        );
        let mode = "qk_matmul_output_mode";
        n.attributes.insert(mode.into(), Attribute::Int(2));
        let attention = g.insert_node(n);
        let axis = g.create_value(DataType::Int64, static_shape([1]));
        let axes = |x: i64| {
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], x.to_le_bytes().to_vec()).into(),
            )
        };
        g.set_initializer(axis, axes(3));
        let z = g.create_value(DataType::Float32, static_shape([1, 1, 2, 1]));
        g.insert_node(Node::new(
            NodeId(0),
            "ReduceLogSumExp",
            vec![Some(scores), Some(axis)],
            vec![z],
        ));
        g.set_outputs(vec![z, y]);

        for visible in [pk, pv, scores] {
            let mut observed = g.clone();
            observed.add_output(visible);
            assert!(replacements(&observed).is_empty());
        }
        let mut exact = g.clone();
        Fusion.run(&mut exact, &PassContext::new()).unwrap();
        assert_eq!(exact.num_nodes(), 1);
        let op = exact.nodes().values().next().unwrap();
        assert_eq!(op.op_type, WITH_LOG_NORMALIZER);
        assert_eq!(op.outputs(), [Some(y), Some(z)]);
        assert_eq!(exact.outputs(), [z, y]);
        assert!(exact.try_value(scores).is_none());
        let mut other = g.clone();
        other.set_initializer(axis, axes(2));
        assert!(replacements(&other).is_empty());
        for stage in [0, 1, 3] {
            let mut other = g.clone();
            let mut node = other.node(attention).clone();
            node.attributes.insert(mode.into(), Attribute::Int(stage));
            other.replace_node(attention, node);
            assert!(replacements(&other).is_empty());
        }
        for precision in [1, 10] {
            let mut explicit = g.clone();
            explicit
                .node_mut(attention)
                .attributes_mut()
                .insert("softmax_precision".into(), Attribute::Int(precision));
            assert_eq!(replacements(&explicit).len(), usize::from(precision == 1));
        }
        let mut narrow = g.clone();
        narrow.value_mut(v).set_dtype(DataType::Float16);
        assert!(replacements(&narrow).is_empty());

        // A nested use does not appear among the direct consumers.
        let condition = g.create_named_value("choose", DataType::Bool, vec![]);
        g.add_input(condition);
        let shape = g.create_value(DataType::Int64, static_shape([4]));
        let owner = g.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![shape],
        ));
        g.add_output(shape);
        for name in ["then_branch", "else_branch"] {
            let mut body = Graph::new();
            let input =
                body.create_named_value("scores", DataType::Float32, static_shape([1, 1, 2, 2]));
            let out = body.create_value(DataType::Int64, static_shape([4]));
            body.insert_node(Node::new(NodeId(0), "Shape", vec![Some(input)], vec![out]));
            body.add_output(out);
            g.set_subgraph(owner, name, body);
        }
        assert!(replacements(&g).is_empty());
    }
}
