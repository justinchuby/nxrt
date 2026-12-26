//! Keep operand computation, input tuple reads and terminal replacements
//! outside the row kernel. Every source node must have exactly one owner.
use super::*;

/// Source IDs for the host operations around a complete KV row region.
pub struct KvRowWiring {
    pub history: ValueId,
    pub successor: ValueId,
    /// In kernel result order, including rows only consumed by a replacement.
    pub contexts: Vec<ValueId>,
    /// Each public tuple successor maps to its ordered tensor operands.
    pub replacements: HashMap<ValueId, Vec<KvRowOperand>>,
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

/// The tensor producer and tuple wiring remain outside the complete EP
/// claim. The source and row boundary use the same validated effect plan.
pub struct KvRowPartition {
    pub region: KvRowRegion,
    pub wiring: KvRowWiring,
    pub projections: Option<KvRowProjections>,
}

pub struct KvRowProjections {
    /// Ordinary tensor program returning each projected operand once.
    pub graph: Graph,
    /// Inputs consumed solely by this program. A feed used by both an Add
    /// and a direct reader must also reach the row kernel.
    pub private_inputs: HashSet<String>,
}

impl NativeStateGraph {
    /// Partition without materializing a KV tensor. Execute any tensor
    /// producers before staging and validate all replacements before commit.
    pub fn partition_kv_rows(&self) -> Option<KvRowPartition> {
        let g = self.graph();
        let plan = self.plan();
        let kv = plan.kv.clone()?;
        let projected = kv.projected_rows();
        if plan.bundle_ops().is_empty() && projected.is_empty() {
            return None;
        }
        let mut ops = kv.source_operations();
        let KvOp::Import {
            state: KvSource::Native(history),
            ..
        } = ops.next()?
        else {
            return None;
        };
        let KvOp::Update {
            next: KvSource::Native(successor),
            ..
        } = ops.next()?
        else {
            return None;
        };
        let mut contexts = Vec::new();
        for op in ops {
            let KvOp::Attention { output, .. } = op else {
                return None;
            };
            contexts.push(output);
        }
        let mut inputs: Vec<_> = g
            .inputs()
            .iter()
            .copied()
            .filter(|&id| plan.schema().bundle_spec(id).is_none())
            .collect();
        let mut names = inputs
            .iter()
            .filter_map(|&id| g.value(id).name.as_deref())
            .collect::<HashSet<_>>();
        let mut sources = HashMap::new();
        for &id in &inputs {
            if id != history {
                sources.insert(id, KvRowOperand::Feed(g.value(id).name.clone()?));
            }
        }
        for &id in &contexts {
            sources.insert(id, KvRowOperand::Context(id));
        }
        let mut fields = Vec::new();
        let mut read = HashSet::new();
        let mut replacements = HashMap::new();
        let mut host = HashSet::new();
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
            host.insert(id);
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
        inputs.retain(|id| !source_inputs.contains(id) || kv.reads_feed(*id));
        for (index, &id) in projected.iter().enumerate() {
            let name = g.value(id).name.as_deref()?;
            if name.is_empty() || !names.insert(name) {
                return None;
            }
            sources.insert(id, KvRowOperand::Projection(index));
            inputs.push(id);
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
                    host.insert(*node);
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
                        fields.push(KvRowField {
                            root: *state,
                            index,
                            name: name.into(),
                        });
                        inputs.push(operand);
                    }
                }
                BundleOp::Replace {
                    node,
                    state,
                    next,
                    values,
                } => {
                    if !g.inputs().contains(state) || !g.outputs().contains(next) {
                        return None;
                    }
                    host.insert(*node);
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
        if !g.outputs().contains(&successor)
            || g.outputs().iter().any(|&id| {
                id != successor && !contexts.contains(&id) && !replacements.contains_key(&id)
            })
        {
            return None;
        }
        let mut outputs = contexts.clone();
        outputs.push(successor);
        let region = KvRowRegion::prove(g, kv, &inputs, &outputs, &host, fields)?;
        let projections = if projected.is_empty() {
            None
        } else {
            Some(KvRowProjections::extract(
                g,
                &prefix,
                &source_inputs,
                projected,
                region.plan(),
            )?)
        };
        Some(KvRowPartition {
            region,
            projections,
            wiring: KvRowWiring {
                history,
                successor,
                contexts,
                replacements,
            },
        })
    }
}

impl KvRowProjections {
    fn extract(
        g: &Graph,
        prefix: &[NodeId],
        inputs: &HashSet<ValueId>,
        outputs: Vec<ValueId>,
        plan: &KvPlan,
    ) -> Option<Self> {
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
        let private_inputs = inputs
            .iter()
            .filter(|&&id| !plan.reads_feed(id))
            .map(|&id| g.value(id).name.clone())
            .collect::<Option<_>>()?;
        Some(Self {
            graph,
            private_inputs,
        })
    }
}
