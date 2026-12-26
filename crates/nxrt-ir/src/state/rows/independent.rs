//! Split by source SSA lineage, independent of node, input and output order.
use super::*;

pub(super) struct Independent {
    pub history: ValueId,
    pub successor: ValueId,
    pub contexts: Vec<ValueId>,
    pub inputs: Vec<ValueId>,
    ops: Vec<KvOp<KvSource>>,
}

impl Independent {
    /// Each root has exactly one append. Readers must observe that append,
    /// never the input, a sibling version or an intermediate update.
    pub(super) fn split(plan: &KvPlan) -> Option<Vec<Self>> {
        let mut roots = HashMap::new();
        let mut writers = HashMap::new();
        let mut groups = Vec::<Self>::new();
        for op in plan.source_operations() {
            match op {
                KvOp::Import {
                    state: KvSource::Native(id),
                    ..
                } => {
                    roots.insert(id, op);
                }
                KvOp::Update {
                    past: KvSource::Native(history),
                    next: KvSource::Native(successor),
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
                    state: KvSource::Native(id),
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
                KvRowOperand::Projection(index) => {
                    projections.push((g.value(id).name.clone()?, *index))
                }
                KvRowOperand::Field { root, index } => fields.push(KvRowField {
                    root: *root,
                    index: *index,
                    name: g.value(id).name.clone()?,
                }),
                KvRowOperand::Computed(_) => return None,
            }
        }
        let nodes = std::iter::once(&self.successor)
            .chain(&self.contexts)
            .map(|&id| {
                let node = g.value(id).producer()?;
                claimed.insert(node).then_some(node)
            })
            .collect::<Option<_>>()?;
        let local = plan.row_slice(
            self.history,
            self.ops,
            self.inputs.iter().chain(&self.contexts).copied(),
        )?;
        let mut inputs = self.inputs;
        inputs.push(self.history);
        let mut outputs = self.contexts;
        outputs.push(self.successor);
        let region = KvRowRegion::prove(g, local, &inputs, &outputs, nodes, fields)?;
        outputs.pop();
        Some((
            region,
            KvRowWiring {
                history: self.history,
                successor: self.successor,
                contexts: outputs,
                feeds,
                projections,
            },
        ))
    }
}
