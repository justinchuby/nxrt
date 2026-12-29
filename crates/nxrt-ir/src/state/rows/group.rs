//! Split by source SSA lineage, independent of node, input and output order.
use super::*;

pub(super) struct RowGroup {
    pub history: KvSource,
    pub successor: Option<KvSource>,
    pub outputs: Vec<ValueId>,
    pub inputs: Vec<ValueId>,
    ops: Vec<KvOp<KvSource>>,
    rules: Vec<ValueId>,
    views: Vec<ValueId>,
}

impl RowGroup {
    /// Group readers by the exact version they observe. A borrowed input
    /// and its private append may both be read, in either dependency order.
    /// Only direct appends to caller-owned inputs can be staged here.
    pub(super) fn split(g: &Graph, plan: &KvPlan) -> Option<Vec<Self>> {
        let mut roots = HashMap::new();
        let mut by_version = HashMap::new();
        let mut groups = Vec::<Self>::new();
        for op in plan.source_operations() {
            match op {
                KvOp::Import { state, .. } => {
                    roots.insert(state, op);
                }
                KvOp::Update {
                    past,
                    next,
                    write: KvWrite::Append,
                    step,
                } => {
                    by_version.insert(next, groups.len());
                    groups.push(Self {
                        history: past,
                        successor: Some(next),
                        outputs: Vec::new(),
                        rules: Vec::new(),
                        views: Vec::new(),
                        inputs: step.to_vec(),
                        ops: vec![*roots.get(&past)?, op],
                    });
                }
                KvOp::Attention { state, .. } | KvOp::Read { state, .. } => {
                    let index = if let Some(&index) = by_version.get(&state) {
                        index
                    } else {
                        let index = groups.len();
                        groups.push(Self {
                            history: state,
                            successor: None,
                            outputs: Vec::new(),
                            rules: Vec::new(),
                            views: Vec::new(),
                            inputs: Vec::new(),
                            ops: vec![*roots.get(&state)?],
                        });
                        by_version.insert(state, index);
                        index
                    };
                    let group = &mut groups[index];
                    match op {
                        KvOp::Read { outputs, .. } => group.views.extend(outputs),
                        KvOp::Attention {
                            query,
                            mask,
                            alignment,
                            scores,
                            output,
                            ..
                        } => {
                            group.inputs.push(query);
                            group.inputs.extend(alignment.lengths());
                            if let Some(id) = mask {
                                if plan.score_rule(id).is_some() {
                                    group.rules.push(id);
                                }
                                group.inputs.extend(plan.score_inputs(id));
                            }
                            group.outputs.push(output);
                            if let Some((id, mode)) = scores {
                                group.views.push(id);
                                let (z, _) = mode.log_normalizer(g, id)?;
                                group.outputs.push(z);
                            }
                        }
                        _ => unreachable!(),
                    }
                    group.ops.push(op);
                }
                _ => return None,
            }
        }
        for group in &groups {
            roots.remove(&group.history);
        }
        if groups.is_empty() || !roots.is_empty() {
            return None;
        }
        for group in &mut groups {
            group.inputs.sort_unstable_by_key(|id| id.0);
            group.inputs.dedup();
        }
        Some(groups)
    }

    pub(super) fn prove(
        self,
        g: &Graph,
        plan: &Arc<KvPlan>,
        claimed: &mut HashSet<NodeId>,
        sources: &HashMap<ValueId, KvRowOperand>,
    ) -> Option<(KvRowRegion, KvRowWiring)> {
        let mut fields = Vec::new();
        let mut feeds = Vec::new();
        let mut projections = Vec::new();
        for &id in &self.inputs {
            match sources.get(&id)? {
                KvRowOperand::Feed(name) => feeds.push(name.clone()),
                KvRowOperand::Computed(value) => {
                    projections.push((g.value(id).name.clone()?, *value))
                }
                KvRowOperand::Field { root, index } => fields.push(KvRowField {
                    root: *root,
                    index: *index,
                    name: g.value(id).name.clone()?,
                }),
            }
        }
        // Fused Attention produces the context and both successor lanes.
        // Count its producer once, but never share a node across groups.
        let mut contexts = self
            .ops
            .iter()
            .filter_map(|op| match op {
                KvOp::Attention { output, .. } => Some(*output),
                _ => None,
            })
            .collect::<Vec<_>>();
        let (mut nodes, writer) = super::row_helpers(g, &contexts, self.successor);
        // Only a proven score rule can own a KVRead. The graph-wide
        // coverage check rejects unused reads. A second stage or public
        // output needing any intermediate would claim the same nodes twice.
        let observed = writer.unwrap_or(self.history);
        let rule_nodes = g.nodes_until(&self.rules, |id| {
            observed.ports().contains(&id) || self.inputs.contains(&id)
        });
        if nodes.iter().any(|&id| !claimed.insert(id)) {
            return None;
        }
        // Only this group's own reader helpers may also serve its mask.
        let helper_count = nodes.len();
        for id in rule_nodes {
            if claimed.insert(id) {
                nodes.push(id);
            } else if !nodes[..helper_count].contains(&id) {
                return None;
            }
        }
        let rule_count = nodes.len() - helper_count;
        let exports = self.successor.as_ref().map_or(&[][..], KvSource::ports);
        for &id in writer.iter().flat_map(KvSource::ports).chain(&self.outputs) {
            let node = g.value(id).producer()?;
            if claimed.insert(node) {
                nodes.push(node);
            } else if !nodes.contains(&node) {
                return None;
            }
        }
        let lanes = |source: &KvSource| match source {
            KvSource::Tensors(pair) => Some(*pair),
            KvSource::Native(_) => None,
        };
        let local = plan.row_slice(
            self.history.anchor(),
            self.ops,
            self.inputs
                .iter()
                .chain(&contexts)
                .chain(&self.rules)
                .chain(&self.views)
                .copied()
                .chain(
                    std::iter::once(&self.history)
                        .chain(&self.successor)
                        .filter_map(lanes)
                        .flatten(),
                ),
        )?;
        let mut inputs = self.inputs;

        inputs.extend_from_slice(self.history.ports());
        contexts.extend_from_slice(exports);
        let region = KvRowRegion::prove(g, local, &inputs, &contexts, nodes, fields, rule_count)?;
        Some((
            region,
            KvRowWiring {
                history: self.history.anchor(),
                successor: self.successor.map(KvSource::anchor),
                outputs: self.outputs,
                feeds,
                projections,
            },
        ))
    }
}
