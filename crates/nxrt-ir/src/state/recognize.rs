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
/// binding declines the whole request. Reader fan-out, sibling writes and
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
    let order = g.topological_order().ok()?;
    // A masked read of the old bank may precede its first write. Establish
    // fixed bank lineage from the declared outputs before visiting readers.
    for f in feedback {
        if matches!(
            paired_write(g, f.present),
            Some((_, _, _, KvWrite::Indexed { .. } | KvWrite::Positions { .. }))
        ) {
            versions.resolve(g, f.present)?;
        }
    }
    for id in order {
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
            versions.update(past, [*k, *v], next, KvWrite::Append)?;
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
        // Indexed readers may build an arbitrary physical visibility mask.
        // Preserve the original tensor reader and every input to that mask.
        if !versions.resolve(g, state)? || versions.indexed.contains(&state) {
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
    indexed: HashSet<Pair>,
    ops: Vec<KvOp>,
}

impl Versions {
    fn update(&mut self, past: Pair, step: Pair, next: Pair, write: KvWrite) -> Option<()> {
        // A single tensor projection cannot belong to two logical versions.
        if !next.iter().all(|&id| self.projected.insert(id)) {
            return None;
        }
        self.roots.insert(next, self.roots[&past]);
        if write.control().is_some() {
            self.indexed.extend([past, next]);
        }
        self.ops.push(KvOp::Update {
            past,
            step,
            next,
            write,
        });
        Some(())
    }

    // Follow both lanes together to a declared parent. An unrelated tensor
    // region returns false without changing the plan. Ambiguous ownership of
    // a recognized projection declines the whole plan. The source DAG has
    // already been checked, so no recursion or separate cycle guard is needed.
    fn resolve(&mut self, g: &Graph, mut pair: Pair) -> Option<bool> {
        let mut chain = Vec::new();
        while !self.roots.contains_key(&pair) {
            let Some((_, past, step, write)) = paired_write(g, pair) else {
                return Some(false);
            };
            chain.push((past, step, pair, write));
            pair = past;
        }
        for (past, step, next, write) in chain.into_iter().rev() {
            self.update(past, step, next, write)?;
        }
        Some(true)
    }
}

// One rule for author provenance and structural recognition. Both lanes
// must write the same rows, including the exact start operand and mode.
pub(super) fn paired_write(g: &Graph, pair: Pair) -> Option<([NodeId; 2], Pair, Pair, KvWrite)> {
    if g.try_value(pair[0])?
        .producer()
        .is_some_and(|id| g.node(id).op_type == "ScatterElements")
    {
        return positions::paired(g, pair);
    }
    let lane = |output| {
        let n = g.node(g.try_value(output)?.producer()?);
        if !standard_output(n, output) {
            return None;
        }
        let id = n.id();
        let axis = n.attr("axis");
        let write = match (n.op_type.as_str(), n.inputs()) {
            ("Concat", [Some(past), Some(step)])
                if n.attributes.len() == 1 && axis?.as_int() == Some(2) =>
            {
                (id, *past, *step, KvWrite::Append)
            }
            ("TensorScatter", [Some(past), Some(step), Some(start)])
                if n.attributes
                    .keys()
                    .all(|k| matches!(k.as_str(), "mode" | "axis"))
                    && matches!(axis, None | Some(Attribute::Int(2 | -2))) =>
            {
                let mode = match n.attr("mode") {
                    None => IndexedMode::Linear,
                    attr => IndexedMode::parse(attr)?,
                };
                (
                    id,
                    *past,
                    *step,
                    KvWrite::Indexed {
                        start: *start,
                        mode,
                    },
                )
            }
            _ => return None,
        };
        Some(write)
    };
    let (a, pk, k, write) = lane(pair[0])?;
    let (b, pv, v, other) = lane(pair[1])?;
    (a != b && write == other).then_some(([a, b], [pk, pv], [k, v], write))
}

pub(super) fn full_attention(n: &Node) -> bool {
    n.attributes
        .iter()
        .all(|(k, a)| k == "is_causal" && a.as_int() == Some(0))
}
