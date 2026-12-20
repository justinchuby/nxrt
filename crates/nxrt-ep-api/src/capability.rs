//! Shared leaf capability checks for provider rewrites and placement.
use crate::{ExecutionProvider, KernelMatch};
use nxrt_ir::{DataType, Graph, Node, Shape, TensorLayout};

pub const MANAGED_STRING_DEVICE_DECLINE: &str =
    "managed tensor(string) values have no device representation; use a string-aware host provider";

pub fn uses_managed_strings(graph: &Graph, node: &Node) -> bool {
    node.inputs()
        .iter()
        .chain(node.outputs())
        .flatten()
        .any(|&value| graph.value(value).tensor_dtype() == Some(DataType::String))
}

/// Build shapes/dtypes/layouts for `node` from the graph, mirroring the
/// capability probe in `reject_unsupported_operators`.
pub fn node_capability_inputs(
    graph: &Graph,
    node: &Node,
) -> (Vec<Shape>, Vec<DataType>, Vec<TensorLayout>) {
    let shapes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|value| graph.value(value).shape().to_vec())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    let dtypes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|value| graph.value(value).dtype())
                .unwrap_or(DataType::Undefined)
        })
        .collect::<Vec<_>>();
    let layouts = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|value| graph.value(value).layout.clone())
                .unwrap_or_else(TensorLayout::contiguous)
        })
        .collect::<Vec<_>>();
    (shapes, dtypes, layouts)
}

pub fn node_capability(
    graph: &Graph,
    node: &Node,
    provider: &dyn ExecutionProvider,
) -> KernelMatch {
    let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
    node_capability_at_opset(graph, node, opset, provider)
}

/// Query the provider with the graph's input metadata at a resolved opset.
/// A caller walking lexical subgraphs can supply an inherited opset.
pub fn node_capability_at_opset(
    graph: &Graph,
    node: &Node,
    opset: u64,
    provider: &dyn ExecutionProvider,
) -> KernelMatch {
    if !provider.device_id().is_host_accessible() && uses_managed_strings(graph, node) {
        return KernelMatch::unsupported(MANAGED_STRING_DEVICE_DECLINE);
    }
    let (shapes, dtypes, layouts) = node_capability_inputs(graph, node);
    provider.supports_op(node, opset, &shapes, &dtypes, &layouts)
}

/// Whether `(op_type, domain)` is an ONNX sequence op the executor handles
/// directly. Like control-flow ops these are handled
/// at the executor level rather than as leaf [`Kernel`](crate::Kernel)s
/// because a `Kernel` sees only tensor views, never a sequence
/// runtime value. Kept as a small self-contained routing predicate (mirroring
/// [`is_control_flow_op`]) so it never collides with the EP kernel registry.
pub fn is_sequence_op(op_type: &str, domain: &str) -> bool {
    is_zip_map(op_type, domain)
        || domain.is_empty()
            && matches!(
                op_type,
                "SequenceEmpty"
                    | "SequenceConstruct"
                    | "SequenceInsert"
                    | "SequenceErase"
                    | "SequenceAt"
                    | "SequenceLength"
                    | "SplitToSequence"
                    | "ConcatFromSequence"
            )
}

pub fn is_zip_map(op_type: &str, domain: &str) -> bool {
    use nxrt_ir::ml_maps::MapOperator;
    MapOperator::from_tag(op_type, domain) == Some(MapOperator::ZipMap)
}

pub fn is_dict_vectorizer(op_type: &str, domain: &str) -> bool {
    use nxrt_ir::ml_maps::MapOperator;
    MapOperator::from_tag(op_type, domain) == Some(MapOperator::DictVectorizer)
}

pub fn is_cast_map(op_type: &str, domain: &str) -> bool {
    use nxrt_ir::ml_maps::MapOperator;
    MapOperator::from_tag(op_type, domain) == Some(MapOperator::CastMap)
}

pub fn is_container_op(op_type: &str, domain: &str) -> bool {
    is_sequence_op(op_type, domain)
        || is_dict_vectorizer(op_type, domain)
        || is_cast_map(op_type, domain)
        || is_optional_op(op_type, domain)
}

pub fn is_optional_op(op: &str, domain: &str) -> bool {
    domain.is_empty() && matches!(op, "Optional" | "OptionalHasElement" | "OptionalGetElement")
}

/// Whether the node is a standard ONNX operator with executable graph bodies.
pub fn is_control_flow_op(op_type: &str, domain: &str) -> bool {
    domain.is_empty() && matches!(op_type, "If" | "Loop" | "Scan")
}
