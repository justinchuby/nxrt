//! Keep operand computation, input tuple reads and terminal replacements
//! outside the row kernel. Every source node must have exactly one owner.
use super::*;

/// Source IDs for the host operations around a complete KV row region.
pub struct KvRowWiring {
    pub history: ValueId,
    /// Absent for a borrow of an incoming version.
    pub successor: Option<ValueId>,
    /// Each context followed by its optional log normalizer, in kernel order.
    pub outputs: Vec<ValueId>,
    /// Bind only the operands consumed by this reader group.
    pub feeds: Vec<String>,
    pub projections: Vec<(String, ValueId)>,
}

/// Source of an ordinary stage input or replacement field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRowOperand {
    Feed(String),
    Field {
        root: ValueId,
        index: usize,
    },
    /// Original source ID of a row, a context or an intermediate tensor.
    Computed(ValueId),
}

/// A read of one immutable incoming field used as a row operand.
pub struct KvRowField {
    pub root: ValueId,
    pub index: usize,
    pub name: String,
}

/// All row programs in one graph share a single guard and publication boundary.
pub struct KvRowPartition<'g> {
    pub plan: Arc<KvPlan>,
    pub regions: Vec<(KvRowRegion, KvRowWiring)>,
    /// Each public tuple successor maps to its ordered tensor operands.
    pub replacements: HashMap<ValueId, Vec<KvRowOperand>>,
    /// Ordered batches of regions whose row inputs are ready together.
    pub waves: Vec<KvRowWave<'g>>,
    /// Tensor results and replacement fields computed from private contexts.
    pub consumers: Option<KvTensorStage<'g>>,
}

impl NativeStateGraph {
    /// Partition without materializing a KV tensor. Execute any tensor
    /// producers before staging and validate all replacements before commit.
    pub fn partition_kv_rows(&self) -> Option<KvRowPartition<'_>> {
        KvRowPartition::prepare(self.graph(), self.plan())
    }
}

impl<'g> KvRowPartition<'g> {
    pub(in crate::state) fn prepare(g: &'g Graph, plan: &NativeStatePlan) -> Option<Self> {
        let kv = plan.kv.clone()?;
        let groups = group::RowGroup::split(g, &kv)?;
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
        let mut results = HashSet::new();
        for group in &groups {
            for &id in group.successor.iter().flat_map(KvSource::ports) {
                if !public.contains(&id) {
                    return None;
                }
                results.insert(id);
            }
            for &id in &group.outputs {
                results.insert(id);
            }
        }
        let mut read = HashSet::new();
        let mut replacements = HashMap::new();
        for id in kv.projected_rows() {
            let name = g.value(id).name.as_deref()?;
            if name.is_empty() || !names.insert(name) {
                return None;
            }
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
        let mut regions = Vec::with_capacity(groups.len());
        let mut waves = Vec::new();
        for batch in schedule::batches(g, groups, &results)? {
            let mut needed: Vec<_> = batch
                .iter()
                .flat_map(|group| group.inputs.iter().copied())
                .filter(|id| !sources.contains_key(id))
                .collect();
            needed.sort_unstable_by_key(|id| id.0);
            needed.dedup();
            let projections = if needed.is_empty() {
                None
            } else {
                let stage = KvTensorStage::extract(g, &sources, &needed, &mut claimed)?;
                for &id in stage.outputs() {
                    // A public intermediate may already be produced by
                    // a projection wave. Never extract it a second time.
                    if public.contains(&id) {
                        results.insert(id);
                    }
                    sources.insert(id, KvRowOperand::Computed(id));
                }
                Some(stage)
            };
            let start = regions.len();
            for group in batch {
                let (region, wiring) = group.prove(g, &kv, &mut claimed, &sources)?;
                for &id in &wiring.outputs {
                    sources.insert(id, KvRowOperand::Computed(id));
                }
                regions.push((region, wiring));
            }
            waves.push(KvRowWave {
                regions: start..regions.len(),
                projections,
                release: Vec::new(),
            });
        }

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

        let stages = waves
            .iter()
            .filter_map(|w| w.projections.as_ref())
            .chain(consumers.iter());
        // Account for graph boundaries once, including tied weights.
        let covered = stages
            .flat_map(|s| s.input_ids().iter().chain(s.initializers()))
            .copied()
            .chain(
                regions
                    .iter()
                    .flat_map(|(region, _)| region.nodes().iter())
                    .flat_map(|&id| g.node(id).input_values())
                    .filter(|id| g.is_initializer(*id)),
            )
            .collect::<HashSet<_>>();
        if claimed.len() != g.num_nodes()
            || g.initializers().keys().any(|id| !covered.contains(id))
            || g.inputs().iter().any(|&id| {
                plan.schema().version(id).is_none() && !kv.reads_feed(id) && !covered.contains(&id)
            })
        {
            return None;
        }
        let mut partition = KvRowPartition {
            plan: kv,
            regions,
            waves,
            consumers,
            replacements,
        };
        partition.plan_releases(&public);
        Some(partition)
    }
}
