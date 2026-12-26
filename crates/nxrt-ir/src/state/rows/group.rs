//! Split by source SSA lineage, independent of node, input and output order.
use super::*;

pub(super) struct RowGroup {
    pub history: KvSource,
    pub successor: KvSource,
    pub contexts: Vec<ValueId>,
    pub inputs: Vec<ValueId>,
    ops: Vec<KvOp<KvSource>>,
}

impl RowGroup {
    /// Each root has exactly one append. Readers must observe that append,
    /// never the input, a sibling version or an intermediate update.
    pub(super) fn split(plan: &KvPlan) -> Option<Vec<Self>> {
        let mut roots = HashMap::new();
        let mut writers = HashMap::new();
        let mut groups = Vec::<Self>::new();
        for op in plan.source_operations() {
            match op {
                KvOp::Import { state: id, .. } => {
                    roots.insert(id, op);
                }
                KvOp::Update {
                    past: history,
                    next: successor,
                    write: KvWrite::Append,
                    step,
                } => {
                    writers.insert(successor, groups.len());
                    groups.push(Self {
                        history,
                        successor,
                        contexts: Vec::new(),
                        inputs: step.to_vec(),
                        ops: vec![roots.remove(&history)?, op],
                    });
                }
                KvOp::Attention {
                    state: id,
                    query,
                    mask,
                    output,
                } => {
                    let group = &mut groups[*writers.get(&id)?];
                    group.inputs.push(query);
                    group.inputs.extend(mask);
                    group.contexts.push(output);
                    group.ops.push(op);
                }
                _ => return None,
            }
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
        let mut nodes = Vec::new();
        for &id in self.successor.ports().iter().chain(&self.contexts) {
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
            self.inputs.iter().chain(&self.contexts).copied().chain(
                [&self.history, &self.successor]
                    .into_iter()
                    .filter_map(lanes)
                    .flatten(),
            ),
        )?;
        let mut inputs = self.inputs;
        let mut outputs = self.contexts;
        let contexts = outputs.len();
        inputs.extend_from_slice(self.history.ports());
        outputs.extend_from_slice(self.successor.ports());
        let region = KvRowRegion::prove(g, local, &inputs, &outputs, nodes, fields)?;
        outputs.truncate(contexts);
        Some((
            region,
            KvRowWiring {
                history: self.history.anchor(),
                successor: self.successor.anchor(),
                contexts: outputs,
                feeds,
                projections,
            },
        ))
    }
}
