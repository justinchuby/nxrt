//! The current standard ONNX form of one source node, for providers that
//! select a kernel per node. The host hands such a provider the source node
//! and its authored opset; the provider converts privately and looks up only
//! kernels for the current revision, so the host never learns which versions
//! it implements.
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use nxrt_ep_api::capability;
use nxrt_ir::{Attribute, DataType, Graph, Node};
use onnx_std::{OpsetDomain, VersionConverter};

/// The only standard ONNX revision per-node providers implement.
pub const CURRENT_OPSET: u64 = nxrt_ir::TARGET_ONNX_OPSET;

/// How a per-node provider should treat one source node.
#[derive(Clone, Debug)]
pub enum CurrentNode {
    /// Already current, or outside the standard domain's operator versions.
    Unchanged,
    /// The equivalent node at [`CURRENT_OPSET`]. It keeps the source node's
    /// identity and operand slots, so the host binds it exactly as before.
    Converted(Box<Node>),
    /// No single-node equivalent exists. The reason is actionable.
    Unavailable(String),
}

#[derive(Clone)]
enum Outcome {
    Converted {
        op_type: String,
        attributes: HashMap<String, Attribute>,
    },
    Unavailable(String),
}

/// Resolve `node`, authored at `opset`, to the form `provider` executes.
///
/// Conversion uses only the node's operator, attributes and operand arity,
/// so admission and kernel creation agree even though only admission sees
/// operand facts. A version change that adds nodes or constant operands is
/// unavailable: a per-node kernel cannot receive operands the host never
/// binds, so another provider must run that node.
pub fn current_node(node: &Node, opset: u64, provider: &str) -> CurrentNode {
    if !node.is_default_domain()
        // ORT also exports this contrib op in the default domain. It has
        // no standard version adapter. Keep the original provider checks,
        // including the optional inverse-RMS output.
        || node.op_type == "SimplifiedLayerNormalization"
        || opset >= CURRENT_OPSET
        || capability::is_control_flow_op(&node.op_type, node.domain())
        || capability::is_container_op(&node.op_type, node.domain())
    {
        return CurrentNode::Unchanged;
    }
    let key = cache_key(node, opset);
    let cached = key
        .as_ref()
        .and_then(|key| CACHE.lock().ok()?.get(key).cloned());
    let outcome = cached.unwrap_or_else(|| {
        let outcome = convert(node, opset);
        if let (Some(key), Ok(mut cache)) = (key, CACHE.lock()) {
            cache.insert(key, outcome.clone());
        }
        outcome
    });
    match outcome {
        Outcome::Converted {
            op_type,
            attributes,
        } => {
            let mut converted = node.clone();
            converted.op_type = op_type;
            converted.attributes = attributes;
            converted.version = None;
            CurrentNode::Converted(Box::new(converted))
        }
        Outcome::Unavailable(reason) => CurrentNode::Unavailable(format!(
            "{provider} implements standard ONNX only at opset {CURRENT_OPSET}, and {}-{opset} node '{}' has no single-node equivalent there: {reason}. Place this node on a provider that converts it, or convert the model to opset {CURRENT_OPSET}",
            node.op_type, node.name
        )),
    }
}

/// Run `current` with the node `provider` executes in place of `node`.
/// Return `None` when the source node is already current, so the caller
/// continues with it; report an unavailable conversion with `unavailable`.
pub fn route<R>(
    node: &Node,
    opset: u64,
    provider: &str,
    current: impl FnOnce(&Node, u64) -> R,
    unavailable: impl FnOnce(String) -> R,
) -> Option<R> {
    match current_node(node, opset, provider) {
        CurrentNode::Unchanged => None,
        CurrentNode::Converted(node) => Some(current(&node, CURRENT_OPSET)),
        CurrentNode::Unavailable(reason) => Some(unavailable(reason)),
    }
}

static CACHE: LazyLock<Mutex<HashMap<String, Outcome>>> = LazyLock::new(Default::default);

/// Small attribute sets determine the conversion; payload-bearing nodes are
/// converted each time rather than retained.
fn cache_key(node: &Node, opset: u64) -> Option<String> {
    let mut attributes = Vec::with_capacity(node.attributes.len());
    for (name, attribute) in &node.attributes {
        match attribute {
            Attribute::Int(_)
            | Attribute::Float(_)
            | Attribute::String(_)
            | Attribute::Ints(_)
            | Attribute::Floats(_)
            | Attribute::Strings(_) => attributes.push((name, attribute)),
            _ => return None,
        }
    }
    attributes.sort_by(|a, b| a.0.cmp(b.0));
    let present = |slots: &[Option<nxrt_ir::ValueId>]| {
        slots.iter().map(|slot| slot.is_some()).collect::<Vec<_>>()
    };
    Some(format!(
        "{}|{opset}|{:?}|{:?}|{attributes:?}",
        node.op_type,
        present(node.inputs()),
        present(node.outputs()),
    ))
}

fn convert(source: &Node, opset: u64) -> Outcome {
    static CONVERTER: LazyLock<VersionConverter> = LazyLock::new(VersionConverter::for_runtime);
    let mut graph = Graph::new();
    graph.set_opset_import("", opset);
    let value = |graph: &mut Graph| {
        let id = graph.create_value(DataType::Undefined, Vec::new());
        graph.mark_value_shape_unknown(id);
        id
    };
    let inputs: Vec<_> = source
        .inputs()
        .iter()
        .map(|slot| {
            slot.map(|_| {
                let id = value(&mut graph);
                graph.add_input(id);
                id
            })
        })
        .collect();
    let outputs: Vec<_> = source
        .outputs()
        .iter()
        .map(|slot| {
            slot.map(|_| {
                let id = value(&mut graph);
                graph.add_output(id);
                id
            })
        })
        .collect();
    let mut node = Node::new_with_output_slots(
        nxrt_ir::NodeId(0),
        source.op_type.clone(),
        inputs.clone(),
        outputs.clone(),
    );
    node.name = source.name.clone();
    node.attributes = source.attributes.clone();
    graph.insert_node(node);

    let target = OpsetDomain::Standard.latest();
    let candidate = match CONVERTER.convert_graph_candidate(&graph, target) {
        Ok((_, report)) if !report.is_success() => {
            return Outcome::Unavailable(report.diagnostics());
        }
        Ok((candidate, _)) => candidate.unwrap_or(graph),
        Err(error) => return Outcome::Unavailable(error.to_string()),
    };
    let nodes: Vec<_> = candidate.nodes().values().collect();
    let [converted] = nodes.as_slice() else {
        let ops = nodes
            .iter()
            .map(|node| node.op_type.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Outcome::Unavailable(format!("it becomes {ops}"));
    };
    if !candidate.initializers().is_empty()
        || trimmed(converted.inputs()) != trimmed(&inputs)
        || trimmed(converted.outputs()) != trimmed(&outputs)
    {
        return Outcome::Unavailable(format!(
            "{} at opset {target} takes different operands",
            converted.op_type
        ));
    }
    Outcome::Converted {
        op_type: converted.op_type.clone(),
        attributes: converted.attributes.clone(),
    }
}

fn trimmed<T: PartialEq>(slots: &[Option<T>]) -> &[Option<T>] {
    let len = slots
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |last| last + 1);
    &slots[..len]
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, ValueId};

    fn node(op: &str, inputs: usize, attributes: &[(&str, Attribute)]) -> Node {
        let mut node = Node::new(
            NodeId(7),
            op,
            (0..inputs).map(|i| Some(ValueId(i as u32))).collect(),
            vec![ValueId(100)],
        );
        node.name = "n".into();
        for (name, value) in attributes {
            node.attributes.insert((*name).into(), value.clone());
        }
        node
    }

    #[test]
    fn current_and_foreign_nodes_are_unchanged() {
        let relu = node("Relu", 1, &[]);
        assert!(matches!(
            current_node(&relu, CURRENT_OPSET, "ep"),
            CurrentNode::Unchanged
        ));
        let mut simplified = node("SimplifiedLayerNormalization", 2, &[]);
        simplified.push_output(Some(ValueId(101)));
        assert!(matches!(
            current_node(&simplified, 23, "ep"),
            CurrentNode::Unchanged
        ));
        let mut contrib = relu.clone();
        contrib.set_domain("com.microsoft");
        assert!(matches!(
            current_node(&contrib, 1, "ep"),
            CurrentNode::Unchanged
        ));
    }

    #[test]
    fn version_bump_keeps_identity_and_operands() {
        let relu = node("Relu", 1, &[]);
        let CurrentNode::Converted(converted) = current_node(&relu, 11, "ep") else {
            panic!("Relu-11 is Relu-{CURRENT_OPSET}");
        };
        assert_eq!(converted.id(), relu.id());
        assert_eq!(converted.inputs(), relu.inputs());
        assert_eq!(converted.outputs(), relu.outputs());
        assert_eq!(converted.op_type, "Relu");
    }

    #[test]
    fn operand_changing_conversion_is_unavailable_with_a_remedy() {
        let unsqueeze = node("Unsqueeze", 1, &[("axes", Attribute::Ints(vec![0]))]);
        let CurrentNode::Unavailable(reason) = current_node(&unsqueeze, 11, "test_ep") else {
            panic!("Unsqueeze-11 moves axes into an operand");
        };
        assert!(reason.contains("test_ep"), "{reason}");
        assert!(reason.contains("Unsqueeze-11"), "{reason}");
        assert!(reason.contains("convert the model"), "{reason}");
    }

    #[test]
    fn route_reaches_the_current_node_once() {
        let relu = node("Relu", 1, &[]);
        let seen = route(
            &relu,
            13,
            "ep",
            |node, opset| (node.op_type.clone(), opset),
            |_| unreachable!(),
        );
        assert_eq!(seen, Some(("Relu".to_string(), CURRENT_OPSET)));
        assert!(route(&relu, CURRENT_OPSET, "ep", |_, _| (), |_| ()).is_none());
    }
}
