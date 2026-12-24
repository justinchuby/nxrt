//! Explicit tensor export or fallback after placement. Never invoked by loading.
use super::*;

/// Exact port projection back to the original graph's state identities. The
/// caller retains the native guards, including capacity and mask validity.
pub struct KvTensorGraph {
    pub graph: Graph,
    pub ports: HashMap<ValueId, Pair>,
    pub plan: KvPlan,
}

/// Lower an admitted native graph. Ordinary operands keep their IDs. Each
/// independent append gets two distinct projections shared by all its readers.
pub fn lower_kv(graph: Graph, inputs: &[NativeKvInput]) -> Result<KvTensorGraph, String> {
    NativeKvGraph::new(graph, inputs)?.lower()
}

/// Own an admitted graph and its exact plan together. Callers can resolve
/// source names and constraints before consuming the graph for tensor export.
pub struct NativeKvGraph {
    graph: Graph,
    plan: KvPlan,
}

impl NativeKvGraph {
    pub fn new(graph: Graph, inputs: &[NativeKvInput]) -> Result<Self, String> {
        let plan = inspect_kv(&graph, inputs)?;
        Ok(Self { graph, plan })
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn plan(&self) -> &KvPlan {
        &self.plan
    }
    pub fn lower(self) -> Result<KvTensorGraph, String> {
        project(self.graph, self.plan)
    }
}

fn project(mut graph: Graph, plan: KvPlan) -> Result<KvTensorGraph, String> {
    let mut names: HashSet<_> = graph
        .values()
        .iter()
        .filter_map(|(_, v)| v.name.clone())
        .collect();
    let mut ports: HashMap<ValueId, Pair> = HashMap::new();
    let mut next_name = 0usize;
    let mut project = |graph: &mut Graph, dims: [Dim; 4]| {
        let length = Dim::Symbolic(graph.create_symbol(None));
        [dims[2], dims[3]].map(|width| {
            let name = loop {
                let name = format!("kv_tensor_{next_name}");
                next_name += 1;
                if names.insert(name.clone()) {
                    break name;
                }
            };
            graph.create_named_value(
                name,
                DataType::Float32,
                vec![dims[0], dims[1], length, width],
            )
        })
    };
    let mut shapes = HashMap::new();
    for op in plan.source_operations() {
        match op {
            KvOp::Import {
                state: KvSource::Native(id),
                ..
            } => {
                let dims = plan
                    .requirements(id)
                    .expect("native input")
                    .dimensions()
                    .map(|d| {
                        d.map_or_else(|| Dim::Symbolic(graph.create_symbol(None)), Dim::Static)
                    });
                shapes.insert(id, dims);
                ports.insert(id, project(&mut graph, dims));
            }
            KvOp::Update {
                past: KvSource::Native(past),
                next: KvSource::Native(next),
                step,
                write: KvWrite::Append,
            } => {
                let node = graph
                    .value(next)
                    .producer()
                    .ok_or_else(|| error(format!("missing KVAppend for {next:?}")))?;
                let dims = shapes[&past];
                let pair = project(&mut graph, dims);
                let concat = |i: usize| {
                    let mut n = Node::new(
                        NodeId(0),
                        "Concat",
                        vec![Some(ports[&past][i]), Some(step[i])],
                        vec![pair[i]],
                    );
                    n.attributes.insert("axis".into(), Attribute::Int(2));
                    n
                };
                graph.replace_node(node, concat(0));
                graph.insert_node(concat(1));
                shapes.insert(next, dims);
                ports.insert(next, pair);
            }
            KvOp::Attention {
                state: KvSource::Native(state),
                query,
                mask,
                output,
            } => {
                let node = graph
                    .value(output)
                    .producer()
                    .ok_or_else(|| error(format!("missing KVAttention for {output:?}")))?;
                let [key, value] = ports[&state];
                let mut read = Node::new(
                    NodeId(0),
                    "Attention",
                    vec![Some(query), Some(key), Some(value), mask],
                    vec![output],
                );
                read.attributes
                    .insert("is_causal".into(), Attribute::Int(0));
                graph.replace_node(node, read);
            }
            _ => {
                return Err(error(
                    "expected native KVAppend and KVAttention during tensor export",
                ));
            }
        }
    }
    let expand = |ids: &[ValueId]| {
        let mut result = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(pair) = ports.get(&id) {
                result.extend_from_slice(pair);
            } else {
                result.push(id);
            }
        }
        result
    };
    graph.set_inputs(expand(graph.inputs()));
    graph.set_outputs(expand(graph.outputs()));
    for &id in ports.keys() {
        graph.gc_value_if_orphan(id);
    }
    graph.remove_opset_import(DOMAIN);
    graph
        .validate()
        .map_err(|e| error(format!("invalid KV tensor export: {e:?}")))?;
    Ok(KvTensorGraph { graph, ports, plan })
}
