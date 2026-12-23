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
    let mut ops = Vec::new();
    let mut roots = HashSet::new();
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
        roots.insert(past);
        ops.push(KvOp::Import {
            pair: past,
            capacity: capacity.get(),
        });
    }
    // Two layers can have identical shapes. Validate the producer of each
    // declared output against its own parent, independent of declaration order.
    let mut successors = HashMap::new();
    let mut projected = HashSet::new();
    for id in g.topological_order().ok()? {
        let n = g.node(id);
        if n.op_type != "Attention" {
            continue;
        }
        // Attention-25 can also append through its own past and present
        // slots. Preserve the original fused node and every output ID.
        if let [Some(query), Some(k), Some(v), mask, Some(pk), Some(pv)] = n.inputs()
            && roots.contains(&[*pk, *pv])
        {
            let past = [*pk, *pv];
            let [Some(output), Some(nk), Some(nv)] = n.outputs() else {
                return None;
            };
            let next = [*nk, *nv];
            if !n.overload.is_empty()
                || n.has_runtime_artifact()
                || !full_attention(n)
                || !projected.insert(*nk)
                || !projected.insert(*nv)
            {
                return None;
            }
            successors.insert(next, past);
            ops.push(KvOp::Append {
                past,
                step: [*k, *v],
                next,
            });
            ops.push(KvOp::Attention {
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
        if !roots.contains(&state) && !successors.contains_key(&state) {
            let (Ok((_, pk, sk)), Ok((_, pv, sv))) = (concat(g, *k), concat(g, *v)) else {
                continue;
            };
            let past = [pk, pv];
            if !roots.contains(&past) {
                continue;
            }
            // Do not conflate two logical versions sharing one projected port.
            if !projected.insert(*k) || !projected.insert(*v) {
                return None;
            }
            ops.push(KvOp::Append {
                past,
                step: [sk, sv],
                next: state,
            });
            successors.insert(state, past);
        }
        let [Some(output)] = n.outputs() else {
            return None;
        };
        if tail.len() > 1 || !full_attention(n) || producer(g, *output, "Attention").ok()? != id {
            return None;
        }
        ops.push(KvOp::Attention {
            state,
            query: *query,
            mask: tail.first().copied().flatten(),
            output: *output,
        });
    }
    if feedback
        .iter()
        .any(|f| successors.get(&f.present) != Some(&f.past))
    {
        return None;
    }
    KvPlan::new(g, ops).ok()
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
