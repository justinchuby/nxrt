//! Explicit tensor export or fallback after placement. Never invoked by loading.
use super::*;
use std::sync::Arc;

/// Exact port projection back to the original graph's state identities. The
/// caller retains the native guards, including capacity and mask validity.
pub struct KvTensorGraph {
    pub graph: Graph,
    pub ports: HashMap<ValueId, Pair>,
    pub plan: Arc<KvPlan>,
}

/// Lower an admitted native graph. Ordinary operands keep their IDs. Each
/// independent append gets two distinct projections shared by all its readers.
pub fn lower_kv(graph: Graph, inputs: &[NativeKvInput]) -> Result<KvTensorGraph, String> {
    let plan = inspect_kv(&graph, inputs)?;
    let mut graph = graph;
    let mut names = used_names(&graph);
    let ports = project_kv(&mut graph, &plan, &mut names)?;
    finish(&mut graph, &ports, &HashMap::new())?;
    Ok(KvTensorGraph { graph, ports, plan })
}

/// Keep the opaque source and the proof paired until a consumer chooses
/// the exact tensor fallback. Both operation families use source IDs.
#[derive(Clone)]
pub struct NativeStateGraph {
    graph: Graph,
    plan: NativeStatePlan,
}

pub struct StateTensorGraph {
    pub graph: Graph,
    pub plan: NativeStatePlan,
    pub kv_ports: HashMap<ValueId, Pair>,
    pub bundle_ports: HashMap<ValueId, Vec<ValueId>>,
}

impl NativeStateGraph {
    pub fn new(graph: Graph, inputs: &[NativeKvInput]) -> Result<Self, String> {
        let plan = inspect_native(&graph, inputs)?;
        Ok(Self { graph, plan })
    }
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn plan(&self) -> &NativeStatePlan {
        &self.plan
    }

    /// A whole-graph claim must account for every original state effect.
    /// A miss leaves this same admitted graph available for tensor lowering.
    pub fn kv_row_region(&self) -> Option<KvRowRegion> {
        KvRowRegion::admitted(&self.graph, &self.plan)
    }

    pub fn lower(self) -> Result<StateTensorGraph, String> {
        let Self { mut graph, plan } = self;
        let mut names = used_names(&graph);
        let kv_ports = match plan.kv() {
            Some(kv) => project_kv(&mut graph, kv, &mut names)?,
            None => HashMap::new(),
        };
        let bundle_ports = if plan.bundle_ops().is_empty() {
            HashMap::new()
        } else {
            bundle::project(&mut graph, &plan, &mut names)
        };
        finish(&mut graph, &kv_ports, &bundle_ports)?;
        Ok(StateTensorGraph {
            graph,
            plan,
            kv_ports,
            bundle_ports,
        })
    }
}

fn used_names(graph: &Graph) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut pending = vec![graph];
    while let Some(g) = pending.pop() {
        names.extend(g.values().values().filter_map(|v| v.name.clone()));
        names.extend(g.symbol_constraints.values().filter_map(|s| s.name.clone()));
        pending.extend(g.subgraphs().values());
    }
    names
}

/// The projected K contains the whole history, not just the new block.
/// Attention-29 needs its external-cache lengths to position query i at
/// L - Q + i. Shape slices and Expand produce only a [B] vector.
fn external_lengths(graph: &mut Graph, key: ValueId) -> ValueId {
    let mut extent = |axis: i64| {
        let result = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
        let mut shape = Node::new(NodeId(0), "Shape", vec![Some(key)], vec![result]);
        shape
            .attributes
            .insert("start".into(), Attribute::Int(axis));
        shape
            .attributes
            .insert("end".into(), Attribute::Int(axis + 1));
        graph.insert_node(shape);
        result
    };
    let length = extent(2);
    let batch = extent(0);
    let batch_dim = graph
        .value(key)
        .tensor_shape()
        .expect("projected rank-four K")[0];
    let lengths = graph.create_value(DataType::Int64, vec![batch_dim]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(length), Some(batch)],
        vec![lengths],
    ));
    lengths
}

fn fresh_name(used: &mut HashSet<String>, prefix: &str, counter: &mut usize) -> String {
    loop {
        let name = format!("{prefix}_{counter}");
        *counter += 1;
        if used.insert(name.clone()) {
            return name;
        }
    }
}

fn project_kv(
    graph: &mut Graph,
    plan: &KvPlan,
    names: &mut HashSet<String>,
) -> Result<HashMap<ValueId, Pair>, String> {
    let mut ports: HashMap<ValueId, Pair> = HashMap::new();
    let mut next_name = 0usize;
    // Anonymous dimensions lose their equality on ONNX round-trip. Keep
    // every pair's shared length and each lineage's unknown geometry named,
    // with a fresh length for every successor.
    let mut next_dim = 0usize;
    let mut dimension = |graph: &mut Graph, names: &mut HashSet<String>| {
        let name = fresh_name(names, "kv_dim", &mut next_dim);
        Dim::Symbolic(graph.create_symbol(Some(name)))
    };
    let mut project =
        |graph: &mut Graph, dims: [Dim; 4], length: Dim, names: &mut HashSet<String>| {
            [dims[2], dims[3]].map(|width| {
                let name = fresh_name(names, "kv_tensor", &mut next_name);
                graph.create_named_value(
                    name,
                    DataType::Float32,
                    vec![dims[0], dims[1], length, width],
                )
            })
        };
    let mut shapes = HashMap::new();
    let mut lengths = HashMap::new();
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
                    .map(|d| d.map_or_else(|| dimension(graph, names), Dim::Static));
                shapes.insert(id, dims);
                let length = dimension(graph, names);
                ports.insert(id, project(graph, dims, length, names));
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
                let length = dimension(graph, names);
                let pair = project(graph, dims, length, names);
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
            KvOp::Read {
                state: KvSource::Native(state),
                outputs,
            } => {
                let node = graph
                    .value(outputs[0])
                    .producer()
                    .ok_or_else(|| error(format!("missing KVRead producer for {outputs:?}")))?;
                // Keep both aliases when a nested graph might capture either
                // field. In flat graphs a one-sided reader needs one Identity.
                let live = outputs.map(|id| {
                    let value = graph.value(id);
                    !graph.subgraphs().is_empty()
                        || value.is_graph_output()
                        || !value.consumers().is_empty()
                });
                match live {
                    [true, true] => project_fields(graph, node, &ports[&state], &outputs),
                    [false, false] => graph.remove_node(node),
                    [key, _] => {
                        let keep = usize::from(!key);
                        project_fields(graph, node, &[ports[&state][keep]], &[outputs[keep]]);
                        graph.gc_value_if_orphan(outputs[1 - keep]);
                    }
                }
            }
            KvOp::Attention {
                state: KvSource::Native(state),
                query,
                mask,
                alignment: alignment @ (KvAlignment::End | KvAlignment::External(_)),
                options,
                scores,
                output,
            } => {
                let node = graph
                    .value(output)
                    .producer()
                    .ok_or_else(|| error(format!("missing KVAttention for {output:?}")))?;
                let [key, value] = ports[&state];
                let mut inputs = vec![Some(query), Some(key), Some(value), mask];
                if let Some(valid) = alignment.lengths() {
                    // Even an unrestricted read must exclude the padded suffix.
                    inputs.extend([None, None, Some(valid)]);
                } else if options.visibility != KvVisibility::default() {
                    let valid = *lengths
                        .entry(state)
                        .or_insert_with(|| external_lengths(graph, key));
                    inputs.extend([None, None, Some(valid)]);
                }
                let mut read = Node::new(NodeId(0), "Attention", inputs, vec![output]);
                read.attributes = options.attributes()?;
                if let Some((id, mode)) = scores {
                    read.set_outputs(vec![Some(output), None, None, Some(id)]);
                    read.attributes
                        .insert("qk_matmul_output_mode".into(), Attribute::Int(mode as i64));
                }
                graph.replace_node(node, read);
            }
            _ => {
                return Err(error(
                    "expected native KVAppend, KVRead or KVAttention during tensor export",
                ));
            }
        }
    }
    Ok(ports)
}

/// Expand both port kinds at their original positions. Only retire the
/// domain after every state node and every opaque port has been rewritten.
fn finish(
    graph: &mut Graph,
    kv: &HashMap<ValueId, Pair>,
    bundles: &HashMap<ValueId, Vec<ValueId>>,
) -> Result<(), String> {
    let expand = |ids: &[ValueId]| {
        let mut result = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(pair) = kv.get(id) {
                result.extend_from_slice(pair);
            } else if let Some(fields) = bundles.get(id) {
                result.extend_from_slice(fields);
            } else {
                result.push(*id);
            }
        }
        result
    };
    graph.set_inputs(expand(graph.inputs()));
    graph.set_outputs(expand(graph.outputs()));
    for &id in kv.keys().chain(bundles.keys()) {
        graph.gc_value_if_orphan(id);
    }
    graph.remove_opset_import(DOMAIN);
    graph
        .validate()
        .map_err(|e| format!("invalid state tensor export: {e:?}"))?;
    if uses_state_domain(graph) {
        return Err("incomplete state lowering, check remaining opaque ports and nodes".into());
    }
    Ok(())
}

/// Use the projected version's existing tensor edges. Keep the original
/// output IDs and names, including reads that are public graph outputs.
pub(super) fn project_fields(
    graph: &mut Graph,
    node: NodeId,
    inputs: &[ValueId],
    outputs: &[ValueId],
) {
    debug_assert_eq!(inputs.len(), outputs.len());
    for (i, (&input, &output)) in inputs.iter().zip(outputs).enumerate() {
        let identity = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
        if i == 0 {
            graph.replace_node(node, identity);
        } else {
            graph.insert_node(identity);
        }
    }
}
