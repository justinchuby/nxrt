//! Split by source SSA lineage, independent of node, input and output order.
use super::*;

pub(super) struct RowGroup {
    pub history: KvSource,
    pub successor: Option<KvSource>,
    pub contexts: Vec<ValueId>,
    pub inputs: Vec<ValueId>,
    ops: Vec<KvOp<KvSource>>,
    biases: Vec<ValueId>,
    views: Vec<ValueId>,
}

impl RowGroup {
    /// Group readers by the exact version they observe. A borrowed input
    /// and its private append may both be read, in either dependency order.
    /// Only direct appends to caller-owned inputs can be staged here.
    pub(super) fn split(plan: &KvPlan) -> Option<Vec<Self>> {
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
                        contexts: Vec::new(),
                        biases: Vec::new(),
                        views: Vec::new(),
                        inputs: step.to_vec(),
                        ops: vec![*roots.get(&past)?, op],
                    });
                }
                KvOp::Attention {
                    state,
                    scores: None,
                    ..
                }
                | KvOp::Read { state, .. } => {
                    let index = if let Some(&index) = by_version.get(&state) {
                        index
                    } else {
                        let index = groups.len();
                        groups.push(Self {
                            history: state,
                            successor: None,
                            contexts: Vec::new(),
                            biases: Vec::new(),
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
                            output,
                            ..
                        } => {
                            group.inputs.push(query);
                            if let Some(id) = mask {
                                if plan.key_scale(id).is_some() {
                                    group.biases.push(id);
                                } else {
                                    group.inputs.push(id);
                                }
                            }
                            group.contexts.push(output);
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
        let mut nodes = super::reader_extents(g, &self.contexts);
        // Only a proven per-key recipe can own a KVRead. The graph-wide
        // coverage check rejects unused reads. A second stage or public
        // output needing any intermediate would claim the same nodes twice.
        let observed = self.successor.unwrap_or(self.history);
        let bias_nodes = g.nodes_until(&self.biases, |id| observed.ports().contains(&id));
        let bias_count = bias_nodes.len();
        nodes.extend(bias_nodes);
        if nodes.iter().any(|&id| !claimed.insert(id)) {
            return None;
        }
        let exports = self.successor.as_ref().map_or(&[][..], KvSource::ports);
        for &id in exports.iter().chain(&self.contexts) {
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
                .chain(&self.contexts)
                .chain(&self.biases)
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
        let mut outputs = self.contexts;
        let contexts = outputs.len();
        inputs.extend_from_slice(self.history.ports());
        outputs.extend_from_slice(exports);
        let region = KvRowRegion::prove(g, local, &inputs, &outputs, nodes, fields, bias_count)?;
        outputs.truncate(contexts);
        Some((
            region,
            KvRowWiring {
                history: self.history.anchor(),
                successor: self.successor.map(KvSource::anchor),
                contexts: outputs,
                feeds,
                projections,
            },
        ))
    }
}
