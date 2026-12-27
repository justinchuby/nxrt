//! Move shape-preserving conversions to the stored side of a broadcast.

use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, ValueId, pattern::MatchSession};

use crate::{OptimizationPass, PassContext, Result};

/// Opt in when Expand can be represented as a read-only view.
pub struct CompactExpand;

struct Candidate {
    expand: NodeId,
    pointwise: NodeId,
    source: ValueId,
    expanded: ValueId,
    output: ValueId,
}

fn standard(graph: &Graph, node: &Node) -> bool {
    node.is_default_domain()
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && node.verified_function_specialization().is_none()
        && node.exec_order.is_none()
        && node
            .version
            .is_none_or(|version| (13..=29).contains(&version))
        && matches!(graph.effective_opset(node), Some(13..=29))
}

fn recognize(graph: &Graph, op: &Node) -> Option<Candidate> {
    if !matches!(op.op_type.as_str(), "Cast" | "Where") || !standard(graph, op) {
        return None;
    }
    let [Some(output)] = op.outputs() else {
        return None;
    };
    let target = graph.value(*output).tensor_dtype()?;
    if !matches!(
        target,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return None;
    }
    let expanded = op.inputs().first().copied().flatten()?;
    let intermediate = graph.value(expanded);
    let expand = graph.node(intermediate.producer()?);
    let [Some(source), Some(shape)] = expand.inputs() else {
        return None;
    };
    if expand.op_type != "Expand"
        || !standard(graph, expand)
        || !expand.attributes.is_empty()
        || expand.outputs() != [Some(expanded)]
        || graph.value(*shape).tensor_dtype()? != DataType::Int64
        || expand.device != op.device
        || intermediate.device != expand.device
        || intermediate.layout != Default::default()
    {
        return None;
    }
    let input = graph.value(*source);
    let dtype = input.tensor_dtype()?;
    let extents = intermediate.tensor_shape()?;
    let original = input.tensor_shape()?;
    // A rank promotion by singleton axes alone saves no conversions.
    let can_repeat = extents
        .iter()
        .rev()
        .zip(
            original
                .iter()
                .rev()
                .copied()
                .chain(std::iter::repeat(Dim::Static(1))),
        )
        .any(|(&to, from)| {
            from != to && from.as_static().is_none_or(|n| n == 1) && to != Dim::Static(1)
        });
    if intermediate.tensor_dtype()? != dtype || !can_repeat || extents.contains(&Dim::Static(0)) {
        return None;
    }
    match (op.op_type.as_str(), op.inputs()) {
        ("Cast", [_])
            if op.attributes.len() == 1
                && op.attr("to")?.as_int()? == i64::from(target.to_onnx())
                && matches!(
                    dtype,
                    DataType::Bool
                        | DataType::Int32
                        | DataType::Int64
                        | DataType::Float32
                        | DataType::Float16
                        | DataType::BFloat16
                ) => {}
        // Both alternatives must be scalars. A vector could introduce an
        // axis before Expand, changing the result or hiding a shape error.
        ("Where", [_, Some(t), Some(f)])
            if op.attributes.is_empty()
                && dtype == DataType::Bool
                && [t, f].iter().all(|&&v| {
                    graph.value(v).rank() == Some(0)
                        && graph.value(v).tensor_dtype() == Some(target)
                }) => {}
        _ => return None,
    }
    Some(Candidate {
        expand: expand.id(),
        pointwise: op.id(),
        source: *source,
        expanded,
        output: *output,
    })
}

impl OptimizationPass for CompactExpand {
    fn name(&self) -> &str {
        "CompactExpand"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        if ctx.required_only() || ctx.folding_only() {
            return Ok(());
        }
        let mut candidates: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|node| recognize(graph, node))
            .collect();
        if candidates.is_empty() {
            return Ok(());
        }
        let matcher = MatchSession::new(graph)?;
        candidates.retain(|c| {
            matcher
                .first_escaping_use(&[c.expand, c.pointwise], &[c.output])
                .is_none()
        });
        for c in candidates {
            // Preserve the external value, dynamic shape input and op attributes.
            // The temporary has different tensor facts and no exported identity.
            let compact = graph.create_value(
                graph.value(c.output).dtype(),
                graph.value(c.source).shape().to_vec(),
            );
            let mut convert = graph.node(c.pointwise).clone();
            let mut expand = graph.node(c.expand).clone();
            graph.value_mut(compact).set_device(convert.device);
            convert.set_input(0, Some(c.source));
            convert.set_output(0, Some(compact));
            expand.set_input(0, Some(compact));
            expand.set_output(0, Some(c.output));
            graph.replace_node(c.expand, convert);
            graph.replace_node(c.pointwise, expand);
            graph.gc_value_if_orphan(c.expanded);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    fn example() -> (Graph, ValueId, ValueId, ValueId, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let dim = graph.create_symbol(Some("queries".into()));
        let row = graph.create_named_value("row", DataType::Bool, static_shape([4]));
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([2]));
        graph.add_input(row);
        graph.add_input(shape);
        let grid = vec![Dim::Symbolic(dim), Dim::Static(4)];
        let expanded = graph.create_named_value("expanded", DataType::Bool, grid.clone());
        let output = graph.create_named_value("bias", DataType::Float32, grid);
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(row), Some(shape)],
            vec![expanded],
        ));
        let mut cast = Node::new(NodeId(1), "Cast", vec![Some(expanded)], vec![output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        let op = graph.insert_node(cast);
        graph.add_output(output);
        (graph, row, expanded, output, op)
    }

    #[test]
    fn dynamic_shape_and_result_survive_a_single_reordering() {
        let (mut graph, row, _, output, _) = example();
        let shape = graph.inputs()[1];
        let facts = graph.value(output).shape().to_vec();
        for _ in 0..2 {
            CompactExpand.run(&mut graph, &PassContext::new()).unwrap();
            graph.validate().unwrap();
            let expand = graph.node(graph.value(output).producer().unwrap());
            assert_eq!(expand.op_type, "Expand");
            assert_eq!(expand.inputs()[1], Some(shape));
            assert_eq!(graph.value(output).shape(), facts);
            let compact = graph.value(expand.inputs()[0].unwrap());
            assert_eq!(compact.dtype(), DataType::Float32);
            assert_eq!(compact.shape(), graph.value(row).shape());
            let cast = graph.node(compact.producer().unwrap());
            assert_eq!(cast.op_type, "Cast");
            assert_eq!(cast.inputs(), [Some(row)]);
        }
    }

    #[test]
    fn preserves_other_uses_and_declines_unproven_conversions() {
        let (graph, _, expanded, output, op) = example();
        let unchanged = |mut g: Graph, ctx: PassContext| {
            CompactExpand.run(&mut g, &ctx).unwrap();
            assert_eq!(g.node(op).inputs()[0], Some(expanded));
            assert_eq!(g.value(output).producer(), Some(op));
        };
        unchanged(graph.clone(), PassContext::new().with_required_only());
        unchanged(graph.clone(), PassContext::new().with_folding_only());
        let mut exposed = graph.clone();
        exposed.add_output(expanded);
        unchanged(exposed, PassContext::new());
        let mut shared = graph.clone();
        let other = shared.create_value(DataType::Bool, shared.value(expanded).shape().to_vec());
        shared.insert_node(Node::new(
            NodeId(2),
            "Identity",
            vec![Some(expanded)],
            vec![other],
        ));
        shared.add_output(other);
        unchanged(shared, PassContext::new());
        let mut custom = graph.clone();
        custom.node_mut(op).set_domain("custom");
        unchanged(custom, PassContext::new());
        let mut attrs = graph.clone();
        attrs
            .node_mut(op)
            .attributes_mut()
            .insert("saturate".into(), Attribute::Int(1));
        unchanged(attrs, PassContext::new());
        let mut vector = graph;
        let values = vector.create_named_value("values", DataType::Float32, static_shape([4]));
        vector.add_input(values);
        vector.replace_node(
            op,
            Node::new(
                op,
                "Where",
                vec![Some(expanded), Some(values), Some(values)],
                vec![output],
            ),
        );
        unchanged(vector, PassContext::new());
    }
}
