//! Keep operand computation, input tuple reads and terminal replacements
//! outside the row kernel. Every source node must have exactly one owner.
use super::*;

/// Source IDs for the host operations around a complete KV row region.
pub struct KvRowWiring {
    pub history: ValueId,
    pub successor: ValueId,
    /// In kernel result order, including rows only consumed by a replacement.
    pub contexts: Vec<ValueId>,
    /// Bind only the operands consumed by this reader group.
    pub feeds: Vec<String>,
    pub projections: Vec<(String, usize)>,
}

/// Where to fetch a replacement field after a successful dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRowOperand {
    Feed(String),
    Field {
        root: ValueId,
        index: usize,
    },
    /// Index in the checked tensor producer's ordered outputs.
    Projection(usize),
    Context(ValueId),
}

/// A read of one immutable incoming field used as a row operand.
pub struct KvRowField {
    pub root: ValueId,
    pub index: usize,
    pub name: String,
}

/// All row programs in one graph share a single guard and publication boundary.
pub struct KvRowPartition {
    pub plan: Arc<KvPlan>,
    pub regions: Vec<(KvRowRegion, KvRowWiring)>,
    /// Each public tuple successor maps to its ordered tensor operands.
    pub replacements: HashMap<ValueId, Vec<KvRowOperand>>,
    /// Execute shared producers once before staging the first append.
    pub projections: Option<Graph>,
}

impl NativeStateGraph {
    /// Partition without materializing a KV tensor. Execute any tensor
    /// producers before staging and validate all replacements before commit.
    pub fn partition_kv_rows(&self) -> Option<KvRowPartition> {
        let g = self.graph();
        let plan = self.plan();
        let kv = plan.kv.clone()?;
        let projected = kv.projected_rows();
        let groups = independent::Independent::split(&kv)?;
        let mut names = g
            .inputs()
            .iter()
            .filter_map(|&id| g.value(id).name.as_deref())
            .collect::<HashSet<_>>();
        let mut sources = HashMap::new();
        let public = g.outputs().iter().copied().collect::<HashSet<_>>();
        let mut results = HashSet::new();
        for group in &groups {
            if !public.contains(&group.successor) {
                return None;
            }
            results.insert(group.successor);
            for &id in &group.contexts {
                sources.insert(id, KvRowOperand::Context(id));
                results.insert(id);
            }
        }
        let mut read = HashSet::new();
        let mut replacements = HashMap::new();
        let mut claimed = HashSet::new();
        // Only the existing geometry proof can authorize a projected
        // operand. Follow its actual producers, never its name or rank.
        let prefix = g.nodes_between(g.inputs(), &projected);
        let mut source_inputs = HashSet::new();
        let mut weights = HashSet::new();
        for &id in &prefix {
            let node = g.node(id);
            if !node.is_default_domain() {
                return None;
            }
            claimed.insert(id);
            for value in node.input_values() {
                if g.value(value).is_graph_input() {
                    source_inputs.insert(value);
                } else if g.is_initializer(value) {
                    weights.insert(value);
                }
            }
        }
        if weights.len() != g.initializers().len() {
            return None;
        }
        for &id in g.inputs() {
            if plan.schema().version(id).is_some() {
                continue;
            }
            if !source_inputs.contains(&id) && !kv.reads_feed(id) {
                return None;
            }
            sources.insert(id, KvRowOperand::Feed(g.value(id).name.clone()?));
        }
        for (index, &id) in projected.iter().enumerate() {
            let name = g.value(id).name.as_deref()?;
            if name.is_empty() || !names.insert(name) {
                return None;
            }
            sources.insert(id, KvRowOperand::Projection(index));
        }
        for op in plan.bundle_ops() {
            match op {
                BundleOp::Read {
                    node,
                    state,
                    outputs,
                } => {
                    if !g.inputs().contains(state) || !read.insert(*state) {
                        return None;
                    }
                    claimed.insert(*node);
                    for (index, &operand) in outputs.iter().enumerate() {
                        sources.insert(
                            operand,
                            KvRowOperand::Field {
                                root: *state,
                                index,
                            },
                        );
                        if !kv.reads_field(operand) {
                            continue;
                        }
                        let name = g.value(operand).name.as_deref()?;
                        if name.is_empty() || !names.insert(name) {
                            return None;
                        }
                    }
                }
                BundleOp::Replace {
                    node,
                    state,
                    next,
                    values,
                } => {
                    if !g.inputs().contains(state) || !public.contains(next) {
                        return None;
                    }
                    claimed.insert(*node);
                    results.insert(*next);
                    replacements.insert(
                        *next,
                        values
                            .iter()
                            .map(|id| sources.get(id).cloned())
                            .collect::<Option<Vec<_>>>()?,
                    );
                }
            }
        }
        // All other computation, even an unobserved node, defeats the proof.
        // Forwarding may reuse an operand or a context more than once.
        if !public.is_subset(&results) {
            return None;
        }
        let regions = groups
            .into_iter()
            .map(|group| group.prove(g, &kv, &mut claimed, &sources))
            .collect::<Option<_>>()?;
        if claimed.len() != g.num_nodes() {
            return None;
        }
        let projections = if projected.is_empty() {
            None
        } else {
            Some(Self::extract(g, &prefix, &source_inputs, projected)?)
        };
        Some(KvRowPartition {
            plan: kv,
            regions,
            projections,
            replacements,
        })
    }

    fn extract(
        g: &Graph,
        prefix: &[NodeId],
        inputs: &HashSet<ValueId>,
        outputs: Vec<ValueId>,
    ) -> Option<Graph> {
        // Preserve symbols, metadata and shared weight identities. Remove
        // consumers first so the old state edges are collected as orphans.
        let keep: HashSet<_> = prefix.iter().copied().collect();
        let mut graph = g.clone();
        graph.set_outputs(outputs);
        graph.retain_inputs(|id| inputs.contains(&id));
        for id in g.topological_order().ok()?.into_iter().rev() {
            if !keep.contains(&id) {
                graph.remove_node(id);
            }
        }
        for &id in g.inputs() {
            graph.gc_value_if_orphan(id);
        }
        graph.remove_opset_import(DOMAIN);
        if uses_state_domain(&graph) || graph.validate().is_err() {
            return None;
        }
        Some(graph)
    }
}
