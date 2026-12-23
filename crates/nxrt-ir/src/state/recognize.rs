use super::*;
use std::num::NonZeroUsize;

/// Caller-declared feedback. Port IDs are local to the given graph, in K,V
/// order. The bound comes from the caller, never from a tensor name.
#[derive(Clone, Copy, Debug)]
pub struct KvFeedback {
    pub past: Pair,
    pub present: Pair,
    pub capacity: NonZeroUsize,
}

/// Prove all requested feedback groups in one traversal. A miss on any
/// binding declines the whole request. Reader fan-out, sibling appends and
/// old-version reads are allowed. Unrelated tensor users retain their IDs.
pub fn recognize_kv(g: &Graph, feedback: &[KvFeedback]) -> Option<KvPlan> {
    if feedback.is_empty()
        || g.opset_import(DOMAIN).is_some()
        || g.nodes().values().any(|n| n.domain() == DOMAIN)
    {
        return None;
    }
    require_scope(g).ok()?;
    let mut versions = Versions::default();
    let mut ports = HashSet::new();
    for &KvFeedback {
        past,
        present,
        capacity,
    } in feedback
    {
        if capacity.get() > i64::MAX as usize
            || !past
                .iter()
                .all(|&id| g.try_value(id).is_some_and(|v| v.is_graph_input()) && ports.insert(id))
            || !present
                .iter()
                .all(|&id| g.try_value(id).is_some_and(|v| v.is_graph_output()) && ports.insert(id))
        {
            return None;
        }
        versions.roots.insert(past, past);
        versions.ops.push(KvOp::Import {
            pair: past,
            capacity: capacity.get(),
        });
    }
    // Two layers can have identical shapes. Validate the producer of each
    // declared output against its own parent, independent of declaration order.
    for id in g.topological_order().ok()? {
        let n = g.node(id);
        if n.op_type != "Attention" {
            continue;
        }
        // Attention-25 can also append through its own past and present
        // slots. Preserve the original fused node and every output ID.
        if let [Some(query), Some(k), Some(v), mask, Some(pk), Some(pv)] = n.inputs()
            && versions.resolve(g, [*pk, *pv])?
        {
            let past = [*pk, *pv];
            let [Some(output), Some(nk), Some(nv)] = n.outputs() else {
                return None;
            };
            let next = [*nk, *nv];
            if !n.overload.is_empty() || n.has_runtime_artifact() || !full_attention(n) {
                return None;
            }
            versions.append(past, [*k, *v], next)?;
            versions.ops.push(KvOp::Attention {
                state: next,
                query: *query,
                mask: *mask,
                output: *output,
            });
            continue;
        }
        let [Some(query), Some(k), Some(v), tail @ ..] = n.inputs() else {
            continue;
        };
        let state = [*k, *v];
        if !versions.resolve(g, state)? {
            continue;
        }
        let [Some(output)] = n.outputs() else {
            return None;
        };
        if tail.len() > 1 || !full_attention(n) || producer(g, *output, "Attention").ok()? != id {
            return None;
        }
        versions.ops.push(KvOp::Attention {
            state,
            query: *query,
            mask: tail.first().copied().flatten(),
            output: *output,
        });
    }
    // The public successor is an observable result in its own right. It
    // need not feed Attention in this invocation (e.g. a cache producer).
    for f in feedback {
        if !versions.resolve(g, f.present)? || versions.roots[&f.present] != f.past {
            return None;
        }
    }
    KvPlan::new(g, versions.ops).ok()
}

#[derive(Default)]
struct Versions {
    roots: HashMap<Pair, Pair>,
    projected: HashSet<ValueId>,
    ops: Vec<KvOp>,
}

impl Versions {
    fn append(&mut self, past: Pair, step: Pair, next: Pair) -> Option<()> {
        // A single tensor projection cannot belong to two logical versions.
        if !next.iter().all(|&id| self.projected.insert(id)) {
            return None;
        }
        self.roots.insert(next, self.roots[&past]);
        self.ops.push(KvOp::Append { past, step, next });
        Some(())
    }

    // Follow both lanes together to a declared parent. An unrelated tensor
    // region returns false without changing the plan. Ambiguous ownership of
    // a recognized projection declines the whole plan. The source DAG has
    // already been checked, so no recursion or separate cycle guard is needed.
    fn resolve(&mut self, g: &Graph, mut pair: Pair) -> Option<bool> {
        let mut chain = Vec::new();
        while !self.roots.contains_key(&pair) {
            let (Ok((_, pk, k)), Ok((_, pv, v))) = (concat(g, pair[0]), concat(g, pair[1])) else {
                return Some(false);
            };
            chain.push(([pk, pv], [k, v], pair));
            pair = [pk, pv];
        }
        for (past, step, next) in chain.into_iter().rev() {
            self.append(past, step, next)?;
        }
        Some(true)
    }
}

pub(super) fn concat(g: &Graph, output: ValueId) -> Result<(NodeId, ValueId, ValueId), String> {
    let id = producer(g, output, "Concat")?;
    let n = g.node(id);
    if let [Some(past), Some(step)] = n.inputs()
        && n.attributes.len() == 1
        && n.attr("axis").and_then(Attribute::as_int) == Some(2)
    {
        return Ok((id, *past, *step));
    }
    Err(error(format!(
        "{id:?} must concatenate past then update on axis 2"
    )))
}

pub(super) fn full_attention(n: &Node) -> bool {
    n.attributes
        .iter()
        .all(|(k, a)| k == "is_causal" && a.as_int() == Some(0))
}
