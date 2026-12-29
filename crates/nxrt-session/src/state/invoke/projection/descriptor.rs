//! Replace descriptor-only reads on the private tensor projection. Derive
//! dimensions from the bound snapshot on every call, never from value_info.
use super::*;
use nxrt_ir::shape_transform::{element_count, is_descriptor_query, shape_axes, shape_bounds};
use nxrt_ir::{Node, NodeId, state::StateTensorGraph, static_shape};
use std::ops::Range;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Query {
    Shape(Range<usize>),
    Size,
}

impl Query {
    fn parse(graph: &Graph, node: &Node) -> Option<Self> {
        let opset = graph.effective_opset(node)?;
        if opset > nxrt_ir::TARGET_ONNX_OPSET
            || !ordinary(node)
            || !is_descriptor_query(node, opset)
        {
            return None;
        }
        let query = match node.op_type.as_str() {
            "Shape" => {
                let (start, end) = shape_bounds(node).ok()?;
                Self::Shape(shape_axes(4, start, end).ok()?)
            }
            "Size" => Self::Size,
            _ => return None,
        };
        let output = graph.value(node.outputs()[0]?);
        if output
            .tensor_dtype()
            .is_some_and(|ty| ty != DataType::Int64)
            || output.tensor_shape().is_some_and(|shape| {
                let expected = query.output_shape();
                shape.len() != expected.len()
                    || shape
                        .iter()
                        .zip(expected)
                        .any(|(axis, n)| axis.as_static().is_some_and(|declared| declared != n))
            })
        {
            return None;
        }
        Some(query)
    }

    fn output_shape(&self) -> Vec<usize> {
        match self {
            Self::Shape(range) => vec![range.len()],
            Self::Size => vec![],
        }
    }
}

fn ordinary(node: &Node) -> bool {
    node.is_default_domain()
        && node.overload.is_empty()
        && node.device.is_none()
        && !node.requires_runtime_artifact()
        && !node.has_runtime_artifact()
        && node.verified_function_specialization().is_none()
}

pub(super) struct Feed {
    pub name: String,
    root: ValueId,
    index: usize,
    query: Query,
}

impl Feed {
    pub fn bind(
        &self,
        states: &HashMap<ValueId, &StateValue>,
        staging: Option<&crate::HostTensorAllocator>,
    ) -> Result<Tensor> {
        let state = states[&self.root];
        let h = state.history()?;
        let width = [h.key_width, h.value_width][self.index];
        let dims = [h.batch, h.heads, h.length, width];
        let allocator = staging.ok_or_else(|| {
            rejected(
                "KV descriptor needs a Host input, supply InvocationSession::set_state_allocator"
                    .into(),
            )
        })?;
        Ok(match &self.query {
            Query::Shape(range) => {
                let mut values = [0; 4];
                for (dest, &dim) in values.iter_mut().zip(&dims[range.clone()]) {
                    *dest = i64::try_from(dim).map_err(|_| {
                        rejected(format!(
                            "KV Shape dimension {dim} exceeds Int64, reduce the history dimensions"
                        ))
                    })?;
                }
                allocator.from_i64(&[range.len()], &values[..range.len()])?
            }
            Query::Size => {
                let n = element_count(&dims).map_err(rejected)?;
                allocator.from_i64(&[], &[n])?
            }
        })
    }
}

struct Readers {
    aliases: Vec<NodeId>,
    queries: Vec<(NodeId, Query)>,
}

// The entire field must be private and descriptor-only. If any consumer
// needs data, keep the original tensor path and avoid an extra Host feed.
fn readers(graph: &Graph, field: ValueId) -> Option<Readers> {
    let input = graph.value(field);
    if !input.is_graph_input() || input.is_graph_output() {
        return None;
    }
    let aliases = graph.consumers(field);
    let mut queries = Vec::new();
    for &alias in &aliases {
        let node = graph.node(alias);
        let [Some(result)] = node.outputs() else {
            return None;
        };
        if node.op_type != "Identity"
            || !ordinary(node)
            || !node.attributes.is_empty()
            || node.inputs() != [Some(field)]
            || graph.value(*result).is_graph_output()
        {
            return None;
        }
        for consumer in graph.consumers(*result) {
            queries.push((consumer, Query::parse(graph, graph.node(consumer))?));
        }
    }
    (!queries.is_empty()).then_some(Readers { aliases, queries })
}

pub(super) fn prepare(projected: &mut StateTensorGraph) -> Vec<Feed> {
    let graph = &mut projected.graph;
    let mut feeds = Vec::new();
    if !graph.subgraphs().is_empty()
        || !projected.plan.kv().is_some_and(|plan| {
            plan.operations()
                .iter()
                .any(|op| matches!(op, state::KvOp::Read { .. }))
        })
    {
        return feeds;
    }
    let mut names = None;
    let mut serial = 0;
    // Preserve deterministic private input order across hash seeds.
    let mut roots = projected
        .kv_ports
        .iter()
        .filter(|(_, fields)| graph.value(fields[0]).is_graph_input())
        .collect::<Vec<_>>();
    roots.sort_unstable_by_key(|(_, fields)| fields[0]);
    for (&root, fields) in roots {
        for (index, &field) in fields.iter().enumerate() {
            let Some(readers) = readers(graph, field) else {
                continue;
            };
            let names = names.get_or_insert_with(|| {
                graph
                    .values()
                    .values()
                    .filter_map(|v| v.name.clone())
                    .collect::<HashSet<_>>()
            });
            let mut inputs = HashMap::new();
            for (consumer, query) in readers.queries {
                let input = *inputs.entry(query.clone()).or_insert_with(|| {
                    let name = loop {
                        let candidate = format!("kv_descriptor_{serial}");
                        serial += 1;
                        if names.insert(candidate.clone()) {
                            break candidate;
                        }
                    };
                    let input = graph.create_named_value(
                        name.clone(),
                        DataType::Int64,
                        static_shape(query.output_shape()),
                    );
                    graph.add_input(input);
                    feeds.push(Feed {
                        name,
                        root,
                        index,
                        query,
                    });
                    input
                });
                let output = graph.node(consumer).outputs()[0].expect("checked query");
                graph.replace_node(
                    consumer,
                    Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]),
                );
            }
            graph.remove_nodes(&readers.aliases);
        }
    }
    feeds
}
