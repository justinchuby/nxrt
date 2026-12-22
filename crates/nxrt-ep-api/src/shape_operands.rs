//! Proof of shape operands known before a provider compiles a private region.

use std::sync::Arc;

use nxrt_ir::{DataType, Graph, Node, TensorData, ValueId, WeightRef};

/// One binding to immutable, inline, rank-one Int64 data. The graph-side
/// proof compares the exact initializer owner, not just its name or shape.
pub struct ImmutableI64Operand {
    slot: usize,
    value: ValueId,
    literal: Arc<TensorData>,
    values: Vec<i64>,
}

impl ImmutableI64Operand {
    pub fn from_graph(graph: &Graph, node: &Node, slot: usize) -> Option<Self> {
        let value = node.inputs().get(slot).copied().flatten()?;
        let WeightRef::Inline(literal) = graph.initializers().get(&value)? else {
            return None;
        };
        if !graph.is_constant_initializer(value)
            || literal.dtype != DataType::Int64
            || literal.dims.len() != 1
            || literal.checked_expected_bytes() != Some(literal.data.len())
        {
            return None;
        }
        let values = literal
            .data
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("one Int64 element")))
            .collect();
        Some(Self {
            slot,
            value,
            literal: Arc::clone(literal),
            values,
        })
    }

    fn matches_node(&self, node: &Node, slot: usize) -> bool {
        self.slot == slot && node.inputs().get(slot).copied().flatten() == Some(self.value)
    }

    pub fn for_node(&self, node: &Node, slot: usize) -> Option<&[i64]> {
        self.matches_node(node, slot)
            .then_some(self.values.as_slice())
    }

    pub fn for_graph(&self, graph: &Graph, node: &Node, slot: usize) -> Option<&[i64]> {
        (self.slot == slot && self.still_bound_in(graph, node)).then_some(self.values.as_slice())
    }

    pub fn still_bound_in(&self, graph: &Graph, node: &Node) -> bool {
        self.matches_node(node, self.slot)
            && graph.is_constant_initializer(self.value)
            && matches!(graph.initializers().get(&self.value), Some(WeightRef::Inline(literal))
                if Arc::ptr_eq(literal, &self.literal))
    }
}

/// The first standard ONNX schema taking a reduction's axes as input[1].
pub fn reduction_axes_input_since(op: &str) -> Option<i64> {
    match op {
        "ReduceSum" => Some(13),
        "ReduceMean" | "ReduceProd" | "ReduceMax" | "ReduceMin" | "ReduceL1" | "ReduceL2"
        | "ReduceLogSum" | "ReduceLogSumExp" | "ReduceSumSquare" => Some(18),
        _ => None,
    }
}

pub fn reduction_axes_are_input(op: &str, opset: i64) -> bool {
    reduction_axes_input_since(op).is_some_and(|since| opset >= since)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, static_shape};

    #[test]
    fn rejects_replaced_and_overridable_axes() {
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        let data = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
        let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
        let out = graph.create_named_value("out", DataType::Float32, static_shape([2]));
        let weights = |axis: i64| {
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                axis.to_le_bytes().to_vec(),
            )))
        };
        graph.set_initializer(axes, weights(1));
        let id = graph.insert_node(Node::new(
            NodeId(0),
            "ReduceMean",
            vec![Some(data), Some(axes)],
            vec![out],
        ));
        let proof = ImmutableI64Operand::from_graph(&graph, graph.node(id), 1).unwrap();
        assert_eq!(proof.for_graph(&graph, graph.node(id), 1), Some(&[1][..]));
        graph.set_initializer(axes, weights(1));
        assert!(proof.for_graph(&graph, graph.node(id), 1).is_none());
        graph.add_input(axes);
        assert!(ImmutableI64Operand::from_graph(&graph, graph.node(id), 1).is_none());
    }
}
