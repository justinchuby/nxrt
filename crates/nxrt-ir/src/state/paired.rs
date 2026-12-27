//! Opt-in logical calling convention for a proven tensor graph. No graph
//! rewrite, opaque opset import or persistent state is implied by recognition.
use super::*;

/// One independent fixed-bank replacement. Graph-level proof only. The
/// invocation must still bind the complete plan before addressing any row.
pub struct KvReplacement {
    pub past: ValueId,
    pub next: ValueId,
    pub step: [String; 2],
    pub control: String,
    pub write: KvWrite,
}

#[derive(Clone)]
pub struct RecognizedKvGraph {
    graph: Graph,
    plan: NativeStatePlan,
    ports: HashMap<ValueId, Pair>,
}

impl RecognizedKvGraph {
    pub fn new(graph: Graph, bindings: &[KvBinding]) -> Result<Self, String> {
        let kv = recognize_kv(&graph, bindings).ok_or_else(||error(
            "cannot prove all K/V bindings, check input and successor order, capacity and operators or use the tensor interface"
        ))?;
        let plan = NativeStatePlan::recognized(&graph, kv)?;
        let mut names = HashSet::new();
        for &id in graph.outputs() {
            let name = graph.value(id).name.as_deref().unwrap_or_default();
            if name.is_empty() || !names.insert(name) {
                return Err(error(format!(
                    "give tensor output {id:?} a unique name for projection"
                )));
            }
        }
        let mut ports = HashMap::new();
        let mut outputs = HashSet::new();
        for b in bindings {
            ports.insert(b.past[0], b.past);
            if let Some(pair) = b.present {
                outputs.extend(pair);
                ports.insert(pair[0], pair);
            }
        }
        // An extra tensor consumer remains executable in the original graph.
        // A direct export of an undeclared version has no logical port here.
        if let Some(id) = graph
            .outputs()
            .iter()
            .find(|&&id| plan.schema().version(id).is_some() && !outputs.contains(&id))
        {
            return Err(error(format!(
                "unbound state projection {id:?}, expose a complete successor or use tensor feedback"
            )));
        }
        Ok(Self { graph, plan, ports })
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn plan(&self) -> &NativeStatePlan {
        &self.plan
    }

    /// A store may implement the entire call if every result is a guarded
    /// replacement of an input bank. No tensor result, dead operation, or
    /// computed update may disappear when eliding tensor execution.
    /// Writes follow logical output order (the position of each key).
    pub fn replacements(&self) -> Option<Vec<KvReplacement>> {
        let g = &self.graph;
        let mut roots = HashSet::new();
        let mut outputs = HashSet::new();
        let mut writes = HashMap::new();
        let feed = |id| {
            let v = g.value(id);
            (v.is_graph_input()
                && !g.is_initializer(id)
                && v.producer().is_none()
                && self.plan.schema().version(id).is_none())
            .then(|| v.name.clone())
            .flatten()
        };
        for op in self.plan.kv()?.source_operations() {
            match op {
                KvOp::Import {
                    state: KvSource::Tensors(pair),
                    ..
                } => {
                    if pair.iter().any(|&id| {
                        !g.value(id).is_graph_input()
                            || g.is_initializer(id)
                            || g.value(id).producer().is_some()
                    }) {
                        return None;
                    }
                    roots.insert(pair);
                }
                KvOp::Update {
                    past: KvSource::Tensors(past),
                    next: KvSource::Tensors(next),
                    step: [key, value],
                    write,
                } => {
                    if !roots.remove(&past) || self.ports.get(&next[0]) != Some(&next) {
                        return None;
                    }
                    writes.insert(
                        next[0],
                        KvReplacement {
                            past: past[0],
                            next: next[0],
                            step: [feed(key)?, feed(value)?],
                            control: feed(write.control()?)?,
                            write,
                        },
                    );
                    outputs.extend(next);
                }
                _ => return None,
            }
        }
        if !roots.is_empty()
            || writes.is_empty()
            || outputs.len() != g.outputs().len()
            || !g.outputs().iter().all(|id| outputs.contains(id))
        {
            return None;
        }
        // Recognition proved the scatter and any private index grid. Its
        // only leaves may be graph feeds and immutable axes constants.
        let mut stack = g.outputs().to_vec();
        let mut nodes = HashSet::new();
        while let Some(id) = stack.pop() {
            let v = g.value(id);
            if let Some(producer) = v.producer() {
                if nodes.insert(producer) {
                    stack.extend(g.node(producer).inputs().iter().flatten().copied());
                }
            } else if !v.is_graph_input() && !g.is_constant_initializer(id) {
                return None;
            }
        }
        (nodes.len() == g.num_nodes()).then(|| {
            g.outputs()
                .iter()
                .filter_map(|id| writes.remove(id))
                .collect()
        })
    }

    pub fn partition_kv_rows(&self) -> Option<KvRowPartition<'_>> {
        KvRowPartition::prepare(&self.graph, &self.plan)
    }

    /// The projection ABI expands each logical output at its key position
    /// into K followed by V, even when the source interleaves or reverses them.
    pub fn into_tensor(self) -> StateTensorGraph {
        let Self {
            mut graph,
            plan,
            ports,
        } = self;
        let mut outputs = Vec::with_capacity(graph.outputs().len());
        for &id in graph.outputs() {
            if let Some(pair) = ports.get(&id) {
                outputs.extend(pair);
            } else if plan.schema().version(id).is_none() {
                outputs.push(id);
            }
        }
        graph.set_outputs(outputs);
        StateTensorGraph {
            graph,
            plan,
            kv_ports: ports,
            bundle_ports: HashMap::new(),
        }
    }
}
