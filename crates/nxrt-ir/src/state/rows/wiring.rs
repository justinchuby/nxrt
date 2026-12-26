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

/// Source of an ordinary stage input or replacement field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRowOperand {
    Feed(String),
    Field {
        root: ValueId,
        index: usize,
    },
    /// Index in the checked tensor producer's ordered outputs.
    Projection(usize),
    /// Source graph value produced by a reader or a later tensor stage.
    Computed(ValueId),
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
    pub projections: Option<KvTensorStage>,
    /// Tensor results and replacement fields computed from private contexts.
    pub consumers: Option<KvTensorStage>,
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
        if !g.subgraphs().is_empty() || !g.model_functions.is_empty() {
            return None;
        }
        let mut claimed = HashSet::new();
        for &id in g.inputs() {
            if plan.schema().version(id).is_none() {
                sources.insert(id, KvRowOperand::Feed(g.value(id).name.clone()?));
            }
        }
        // Only a validated row proof can project data before an append.
        let projections = if projected.is_empty() {
            None
        } else {
            Some(KvTensorStage::extract(
                g,
                &sources,
                &projected,
                &mut claimed,
            )?)
        };
        let mut results = HashSet::new();
        for group in &groups {
            if !public.contains(&group.successor) {
                return None;
            }
            results.insert(group.successor);
            for &id in &group.contexts {
                sources.insert(id, KvRowOperand::Computed(id));
                results.insert(id);
            }
        }
        let mut read = HashSet::new();
        let mut replacements = HashMap::new();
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
                    replacements.insert(*next, values.as_slice());
                }
            }
        }
        let regions = groups
            .into_iter()
            .map(|group| group.prove(g, &kv, &mut claimed, &sources))
            .collect::<Option<_>>()?;

        // A result may be public, forwarded into several tuples, or both.
        // Request it once and retain it until the last such use.
        let mut pending = public.difference(&results).copied().collect::<Vec<_>>();
        pending.extend(
            replacements
                .values()
                .flat_map(|values| values.iter().copied())
                .filter(|id| !sources.contains_key(id)),
        );
        pending.sort_unstable_by_key(|id| id.0);
        pending.dedup();
        let consumers = if pending.is_empty() {
            None
        } else {
            let stage = KvTensorStage::extract(g, &sources, &pending, &mut claimed)?;
            for id in pending {
                sources.insert(id, KvRowOperand::Computed(id));
            }
            Some(stage)
        };
        let replacements = replacements
            .into_iter()
            .map(|(id, values)| {
                let operands = values
                    .iter()
                    .map(|v| sources.get(v).cloned())
                    .collect::<Option<_>>()?;
                Some((id, operands))
            })
            .collect::<Option<_>>()?;

        let stages = [projections.as_ref(), consumers.as_ref()];
        if claimed.len() != g.num_nodes()
            || g.initializers()
                .keys()
                .any(|id| !stages.iter().flatten().any(|s| s.graph.is_initializer(*id)))
            || g.inputs().iter().any(|&id| {
                plan.schema().version(id).is_none()
                    && !kv.reads_feed(id)
                    && !stages
                        .iter()
                        .flatten()
                        .any(|s| s.graph.try_value(id).is_some_and(|v| v.is_graph_input()))
            })
        {
            return None;
        }
        Some(KvRowPartition {
            plan: kv,
            regions,
            projections,
            consumers,
            replacements,
        })
    }
}
