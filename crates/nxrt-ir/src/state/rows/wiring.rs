//! Only bind a row kernel when every other operation is a proven input
//! read or a terminal tuple replacement. Keep those effects in the caller.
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
    Field { root: ValueId, index: usize },
    Context(ValueId),
}

/// A read of one immutable incoming field used as a row operand.
pub struct KvRowField {
    pub root: ValueId,
    pub index: usize,
    pub name: String,
}

impl NativeStateGraph {
    /// Partition a mixed graph without lowering either family. The returned
    /// region covers only KV nodes. The caller must execute the wiring and
    /// validate every replacement before exposing any successor.
    pub fn mixed_kv_rows(&self) -> Option<(KvRowRegion, KvRowWiring)> {
        let g = self.graph();
        let plan = self.plan();
        if plan.bundle_ops().is_empty() {
            return None;
        }
        let kv = plan.kv.clone()?;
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
        // Forwarding may reuse a feed, a field or a context more than once.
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
        Some((
            region,
            KvRowWiring {
                history,
                successor,
                contexts,
                replacements,
            },
        ))
    }
}
