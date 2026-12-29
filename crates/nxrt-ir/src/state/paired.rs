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
    /// Read by the residual graph even if publication is not requested.
    pub observed: bool,
}

/// Disjoint store writes followed by an optional read-only graph. The
/// reader retains the original value IDs. Both plans must be admitted.
pub struct KvReplacements {
    pub writes: Vec<KvReplacement>,
    pub readers: Option<RecognizedKvGraph>,
    /// Every residual read has the same state, direct operands and semantics
    /// in the source plan. Its row counts can be used without a second bind.
    pub readers_bound_by_source: bool,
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

    /// Split independent fixed-bank writes from their consumers. Keep
    /// every other computation in a closed read-only graph, including
    /// consumers of the original versions. No implicit storage order.
    /// Writes follow logical output order (the position of each key).
    pub fn replacements(&self) -> Option<KvReplacements> {
        let g = &self.graph;
        let mut roots = HashMap::new();
        let mut banks = Vec::new();
        let mut outputs = HashSet::new();
        let mut writes = HashMap::new();
        let mut reads = HashMap::new();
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
                    capacity,
                } => {
                    if pair.iter().any(|&id| {
                        !g.value(id).is_graph_input()
                            || g.is_initializer(id)
                            || g.value(id).producer().is_some()
                    }) {
                        return None;
                    }
                    let capacity = std::num::NonZeroUsize::new(capacity)?;
                    roots.insert(pair, capacity);
                    banks.push(KvBinding {
                        past: pair,
                        present: None,
                        capacity,
                    });
                }
                KvOp::Update {
                    past: KvSource::Tensors(past),
                    next: KvSource::Tensors(next),
                    step: [key, value],
                    write,
                } => {
                    if self.ports.get(&next[0]) != Some(&next) {
                        return None;
                    }
                    banks.push(KvBinding {
                        past: next,
                        present: None,
                        capacity: roots.remove(&past)?,
                    });
                    writes.insert(
                        next[0],
                        KvReplacement {
                            past: past[0],
                            next: next[0],
                            step: [feed(key)?, feed(value)?],
                            control: feed(write.control()?)?,
                            write,
                            observed: false,
                        },
                    );
                    outputs.extend(next);
                }
                KvOp::Attention { output, .. } => {
                    reads.insert(output, op);
                }
                _ => return None,
            }
        }
        if writes.is_empty() {
            return None;
        }
        // Recognition proved the scatter and any private index grid. Its
        // only leaves may be graph feeds and immutable axes constants.
        let mut stack = outputs.iter().copied().collect::<Vec<_>>();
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
        let results = g
            .outputs()
            .iter()
            .copied()
            .filter(|id| !outputs.contains(id))
            .collect::<Vec<_>>();
        let readers = if nodes.len() == g.num_nodes() {
            if !results.is_empty() {
                return None;
            }
            None
        } else {
            // Reuse the ordinary paired reader proof. An exposed index grid,
            // unpaired K/V tap or unsupported mask must keep tensor execution.
            let residual = g
                .nodes()
                .keys()
                .filter(|id| !nodes.contains(id))
                .collect::<Vec<_>>();
            if results.is_empty() || !residual.iter().any(|&id| g.node(id).op_type == "Attention") {
                return None;
            }
            let uses = residual
                .iter()
                .flat_map(|&id| g.node(id).input_values())
                .collect::<HashSet<_>>();
            let mut boundary = g
                .inputs()
                .iter()
                .copied()
                .filter(|id| uses.contains(id))
                .collect::<Vec<_>>();
            banks.retain(|b| b.past.iter().any(|id| uses.contains(id)));
            for bank in &banks {
                if !bank.past.iter().all(|id| uses.contains(id)) {
                    return None;
                }
                if let Some(write) = writes.get_mut(&bank.past[0]) {
                    write.observed = true;
                    boundary.extend(bank.past);
                }
            }
            boundary.extend(
                g.initializers()
                    .keys()
                    .copied()
                    .filter(|id| g.is_constant_initializer(*id) && uses.contains(id)),
            );
            let mut graph = g.isolate_region(&residual, &boundary, &results).ok()?;
            graph.retain_inputs(|id| !g.is_constant_initializer(id));
            Some(Self::new(graph, &banks).ok()?)
        };
        let writes = g
            .outputs()
            .iter()
            .filter_map(|id| writes.remove(id))
            .collect();
        // isolate_region preserves graph-local IDs. Compare by output,
        // independent of reader order and the residual plan's version IDs.
        // Derived operand proofs can change when a write becomes an input.
        let readers_bound_by_source = readers.as_ref().is_some_and(|r| {
            r.plan.kv().is_some_and(|kv| {
                kv.source_operations().all(|op| match op {
                    KvOp::Import { .. } => true,
                    KvOp::Attention { output, .. } => {
                        reads.get(&output) == Some(&op) && op.direct_reader(g)
                    }
                    _ => false,
                })
            })
        });
        Some(KvReplacements {
            writes,
            readers,
            readers_bound_by_source,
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
