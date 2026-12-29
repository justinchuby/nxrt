use super::*;
use std::num::NonZeroUsize;

/// Caller-declared tensor bank. Port IDs are graph-local, in K,V order.
/// The bound comes from the caller, never from a tensor name.
#[derive(Clone, Copy, Debug)]
pub struct KvBinding {
    pub past: Pair,
    /// None requires a proven read of this bank and no logical update.
    /// Some requires a proven successor, even for a write-only producer.
    pub present: Option<Pair>,
    pub capacity: NonZeroUsize,
}

/// Prove all requested banks in one traversal. A miss on any
/// binding declines the whole request. Reader fan-out, sibling writes and
/// old-version reads are allowed. Unrelated tensor users retain their IDs.
pub fn recognize_kv(g: &Graph, bindings: &[KvBinding]) -> Option<KvPlan> {
    with_schema(g, bindings).ok().map(|(plan, _)| plan)
}

pub(super) fn with_schema(
    g: &Graph,
    bindings: &[KvBinding],
) -> Result<(KvPlan, NativeSchema), String> {
    let mut plan = recognize_effects(g, bindings).ok_or_else(|| error(
        "cannot prove all K/V bindings, check input and successor order, capacity and operators or use the tensor interface"
    ))?;
    let mut schema = NativeSchema::default();
    native::resolve_geometry(g, &mut plan, &mut schema)?;
    Ok((plan, schema))
}

fn recognize_effects(g: &Graph, bindings: &[KvBinding]) -> Option<KvPlan> {
    if bindings.is_empty() || uses_state_domain(g) {
        return None;
    }
    require_scope(g).ok()?;
    let order = g.topological_order().ok()?;
    let mut versions = Versions::default();
    let mut ports = HashSet::new();
    let mut successors = Vec::new();
    for &KvBinding {
        past,
        present,
        capacity,
    } in bindings
    {
        if capacity.get() > i64::MAX as usize
            || !past
                .iter()
                .all(|&id| g.try_value(id).is_some_and(|v| v.is_graph_input()) && ports.insert(id))
            || !present
                .iter()
                .flatten()
                .all(|&id| g.try_value(id).is_some_and(|v| v.is_graph_output()) && ports.insert(id))
        {
            return None;
        }
        if let Some(public) = present {
            let written = history_pair(g, public, |_| {});
            // A forwarded import is not a write, even when another branch
            // appends to that same history.
            if written.iter().any(|&id| g.value(id).is_graph_input())
                || (written != public && versions.exports.insert(written, public).is_some())
            {
                return None;
            }
            successors.push((past, written));
        } else {
            versions.read_only.insert(past, false);
        }
        versions.roots.insert(past, past);
        versions.ops.push(KvOp::Import {
            state: KvSource::Tensors(past),
            capacity: capacity.get(),
        });
    }
    // A masked read of the old bank may precede its first write. Establish
    // fixed bank lineage from the declared outputs before visiting readers.
    for &(_, present) in &successors {
        if paired_write(g, present).is_some_and(|(_, _, _, write)| write.control().is_some()) {
            versions.resolve(g, present)?;
        }
    }
    // Track only the extra effects inferred for physical pairs. An
    // unrelated tensor consumer cannot invalidate the normal KV proof.
    let mut indexed_readers = HashSet::new();
    for id in order {
        let n = g.node(id);
        if n.op_type != "Attention" {
            continue;
        }
        // Normalize only the proof. ONNX permits omitted trailing ports
        // and explicit empty slots at the same positions.
        let [Some(query), Some(k), Some(v), mask, pk, pv, lengths] = attention_ports(n.inputs())?
        else {
            continue;
        };
        let [output, nk, nv, score] = attention_ports(n.outputs())?;
        // Attention-25 can also append through its own past and present
        // slots. Preserve the original fused node and every output ID.
        if let (Some(pk), Some(pv), None) = (pk, pv, lengths)
            && let past = history_pair(g, [pk, pv], |_| {})
            && versions.resolve(g, past)?
        {
            let next = [nk?, nv?];
            // Past-based ONNX aligns queries with the first step key.
            // Native attention aligns their *ends*. These agree for U=T.
            let aligned = alignment(g, query, k, KvAlignment::AfterPast)?;
            let reader = attention(
                n,
                versions.public(next),
                query,
                mask,
                output?,
                score,
                aligned,
            )?;
            versions.update(past, [k, v], next, KvWrite::Append)?;
            versions.ops.push(reader);
            continue;
        }
        let state = history_pair(g, [k, v], |_| {});
        if !versions.resolve(g, state)? {
            continue;
        }
        // A fixed bank proves physical storage, not chronological order.
        // A plain Attention on that pair has the ordinary ONNX alignment.
        // Keep other consumers (including custom ring masks) in the graph.
        let read = || {
            if pk.is_some() || pv.is_some() || nk.is_some() || nv.is_some() {
                return None;
            }
            let aligned = match lengths {
                None => alignment(g, query, k, KvAlignment::Start)?,
                Some(id) if g.value(id).is_graph_input() => KvAlignment::External(id),
                Some(_) => {
                    full_lengths(g, n, state, |_| {})?;
                    KvAlignment::End
                }
            };
            attention(
                n,
                versions.public(state),
                query,
                mask,
                output?,
                score,
                aligned,
            )
        };
        let reader = if versions.indexed.contains(&state) {
            let Some(reader) = read() else { continue };
            indexed_readers.insert(output?);
            reader
        } else {
            read()?
        };
        if let Some(seen) = versions.read_only.get_mut(&state) {
            *seen = true;
        }
        versions.ops.push(reader);
    }
    if versions.read_only.values().any(|seen| !seen) {
        return None;
    }
    // The public successor is an observable result in its own right. It
    // need not feed Attention in this invocation (e.g. a cache producer).
    for (past, next) in successors {
        if !versions.resolve(g, next)? || versions.roots[&next] != past {
            return None;
        }
    }
    if !indexed_readers.is_empty() {
        // Try all physical readers, then the directly bound ones. A custom
        // mask must not erase a sibling's proven length or mask checks.
        let physical = |op: &KvOp<KvSource>| matches!(op, KvOp::Attention { output, .. } if indexed_readers.contains(output));
        if let Ok(plan) = KvPlan::new(g, versions.ops.clone(), &HashMap::new()) {
            return Some(plan);
        }
        let total = versions.ops.len();
        versions
            .ops
            .retain(|op| !physical(op) || op.direct_reader(g));
        if versions.ops.len() < total
            && versions.ops.iter().any(physical)
            && let Ok(plan) = KvPlan::new(g, versions.ops.clone(), &HashMap::new())
        {
            return Some(plan);
        }
        versions.ops.retain(|op| !physical(op));
    }
    KvPlan::new(g, versions.ops, &HashMap::new()).ok()
}

impl KvOp<KvSource> {
    // These operands keep their entire binding proof when the two physical
    // tensors become inputs of an isolated reader. Computed masks and
    // projections can depend on producers outside that region.
    pub(super) fn direct_reader(&self, g: &Graph) -> bool {
        matches!(*self, Self::Attention {query, mask, ..}
            if g.value(query).is_graph_input() && mask.is_none_or(|m| g.value(m).is_graph_input()))
    }
}

#[derive(Default)]
struct Versions {
    roots: HashMap<Pair, Pair>,
    // Traverse the original writer IDs. Emit the caller's public pair for
    // every definition and use of that version, including internal reads.
    exports: HashMap<Pair, Pair>,
    // Membership forbids updates. The bit records a direct proven reader.
    read_only: HashMap<Pair, bool>,
    projected: HashSet<ValueId>,
    indexed: HashSet<Pair>,
    ops: Vec<KvOp<KvSource>>,
}

impl Versions {
    fn public(&self, pair: Pair) -> Pair {
        self.exports.get(&pair).copied().unwrap_or(pair)
    }

    fn update(&mut self, past: Pair, step: Pair, next: Pair, write: KvWrite) -> Option<()> {
        if self.read_only.contains_key(&past) {
            return None;
        }
        // A single tensor projection cannot belong to two logical versions.
        if !next.iter().all(|&id| self.projected.insert(id)) {
            return None;
        }
        self.roots.insert(next, self.roots[&past]);
        if write.control().is_some() {
            self.indexed.extend([past, next]);
        }
        self.ops.push(KvOp::Update {
            past: KvSource::Tensors(self.public(past)),
            step,
            next: KvSource::Tensors(self.public(next)),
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
            let past = history_pair(g, past, |_| {});
            chain.push((past, step, pair, write));
            pair = past;
        }
        for (past, step, next, write) in chain.into_iter().rev() {
            self.update(past, step, next, write)?;
        }
        Some(true)
    }
}

pub(super) fn assigns_rows(n: &Node) -> bool {
    matches!(n.attr("axis"), Some(Attribute::Int(2 | -2)))
        && n.attributes
            .keys()
            .all(|k| matches!(k.as_str(), "axis" | "reduction"))
        && n.attr("reduction")
            .is_none_or(|v| v.as_str() == Some("none"))
}

// One rule for author provenance and structural recognition. Both lanes
// must write the same rows, including the exact control operand and mode.
pub(super) fn paired_write(g: &Graph, pair: Pair) -> Option<([NodeId; 2], Pair, Pair, KvWrite)> {
    if g.try_value(pair[0])?
        .producer()
        .is_some_and(|id| g.node(id).op_type == "ScatterElements")
    {
        return position_write(g, pair);
    }
    let lane = |output| {
        let n = g.node(g.try_value(output)?.producer()?);
        if !standard_output(n, output) {
            return None;
        }
        let id = n.id();
        let write = match (n.op_type.as_str(), n.inputs()) {
            ("Concat", [Some(past), Some(step)]) if concat_axis(n, 4) == Some(2) => {
                (id, *past, *step, KvWrite::Append)
            }
            ("TensorScatter", [Some(past), Some(step), Some(start)]) => (
                id,
                *past,
                *step,
                KvWrite::Indexed {
                    start: *start,
                    mode: IndexedMode::tensor_scatter(n)?,
                },
            ),
            _ => return None,
        };
        Some(write)
    };
    let (a, pk, k, write) = lane(pair[0])?;
    let (b, pv, v, other) = lane(pair[1])?;
    (a != b && write == other).then_some(([a, b], [pk, pv], [k, v], write))
}

/// An index grid must be a broadcast of one [B,T] map over H and D.
/// Shape may come from the other lane only when its width is also proven
/// equal. Binding separately checks B, H and T on both updates.
fn position_write(g: &Graph, pair: Pair) -> Option<([NodeId; 2], Pair, Pair, KvWrite)> {
    let lane = |output| {
        let id = producer(g, output, "ScatterElements").ok()?;
        let n = g.node(id);
        let [Some(past), Some(indices), Some(step)] = n.inputs() else {
            return None;
        };
        if !assigns_rows(n) {
            return None;
        }
        let expand = g.node(producer(g, *indices, "Expand").ok()?);
        let [Some(view), Some(shape)] = expand.inputs() else {
            return None;
        };
        if [*indices, *view, *shape]
            .iter()
            .any(|&id| g.value(id).is_graph_input() || g.is_initializer(id))
        {
            return None;
        }
        let rows = fixed_prefix::position_rows(g, *view).ok()?;
        let shape = g.node(producer(g, *shape, "Shape").ok()?);
        let [Some(source)] = shape.inputs() else {
            return None;
        };
        if !expand.attributes.is_empty() || !shape.attributes.is_empty() {
            return None;
        }
        Some((id, *past, *step, rows, *source))
    };
    let (a, pk, k, positions, ks) = lane(pair[0])?;
    let (b, pv, v, other, vs) = lane(pair[1])?;
    if a == b || positions != other || ![k, v].contains(&ks) || ![k, v].contains(&vs) {
        return None;
    }
    if (ks != k || vs != v) && !same_width(g, [k, v]) {
        return None;
    }
    Some(([a, b], [pk, pv], [k, v], KvWrite::Positions { positions }))
}

fn same_width(g: &Graph, [k, v]: Pair) -> bool {
    let width = |id| g.value(id).tensor_shape()?.get(3).copied();
    width(k).is_some_and(|d| Some(d) == width(v))
}

// The destructuring pattern fixes the schema arity. Reject extra slots
// even when they are empty, and never shift a value across a missing port.
fn attention_ports<const N: usize>(slots: &[Option<ValueId>]) -> Option<[Option<ValueId>; N]> {
    let mut ports = [None; N];
    ports.get_mut(..slots.len())?.copy_from_slice(slots);
    Some(ports)
}

// A shared dimension is checked again at binding. Only then can we use
// the same end-aligned implementation as native KVAttention.
fn alignment(g: &Graph, query: ValueId, key: ValueId, origin: KvAlignment) -> Option<KvAlignment> {
    let length = |id| g.value(id).tensor_shape()?.get(2).copied();
    Some(if length(query)? == length(key)? {
        KvAlignment::End
    } else {
        origin
    })
}

fn attention(
    n: &Node,
    state: Pair,
    query: ValueId,
    mask: Option<ValueId>,
    output: ValueId,
    score: Option<ValueId>,
    aligned: KvAlignment,
) -> Option<KvOp<KvSource>> {
    if !n.is_default_domain() || !n.overload.is_empty() || n.has_runtime_artifact() {
        return None;
    }
    let (options, mode) = KvAttentionOptions::parse(n).ok()?;
    // With no window, a start offset is unobservable. An external
    // frontier still determines padding even for unrestricted reads.
    let alignment = if !aligned.end_aligned() && options.visibility == KvVisibility::default() {
        KvAlignment::End
    } else {
        aligned
    };
    // On standard Attention the validated mode only selects the optional
    // fourth output. Exporters can spell out defaults even without scores.
    let scores = score.map(|id| (id, mode));
    Some(KvOp::Attention {
        state: KvSource::Tensors(state),
        query,
        mask,
        alignment,
        options,
        output,
        scores,
    })
}

// Follow only proven history edges, never the new rows. An Identity
// cannot add a shape constraint that would be lost on the row path.
// Recognition and partitioning both run after the DAG check.
pub(super) fn history_pair(g: &Graph, pair: Pair, mut visit: impl FnMut(NodeId)) -> Pair {
    pair.map(|field| history_origin(g, field, &mut visit))
}

pub(super) fn history_origin(
    g: &Graph,
    mut field: ValueId,
    mut visit: impl FnMut(NodeId),
) -> ValueId {
    while let Some(id) = g.value(field).producer() {
        let node = g.node(id);
        let [Some(input)] = node.inputs() else { break };
        let alias = g.value(field);
        if node.op_type != "Identity"
            || !standard_output(node, field)
            || !node.attributes.is_empty()
            || alias.is_graph_input()
            || g.is_initializer(field)
            || g.is_initializer(*input)
            || alias.tensor_dtype() != Some(DataType::Float32)
            || g.value(*input).tensor_dtype() != alias.tensor_dtype()
            || alias.tensor_shape().is_none()
            || alias.tensor_shape() != g.value(*input).tensor_shape()
        {
            break;
        }
        visit(id);
        field = *input;
    }
    field
}

/// Account for helpers of an already proven tensor reader. With fused
/// append, K and V are the new rows and must remain ordinary operands.
pub(super) fn reader_helpers(g: &Graph, n: &Node, mut visit: impl FnMut(NodeId)) {
    if n.op_type != "Attention" {
        return;
    }
    match attention_ports(n.inputs()) {
        Some([_, _, _, _, Some(k), Some(v), None]) => {
            history_pair(g, [k, v], visit);
        }
        Some([_, Some(k), Some(v), _, None, None, lengths]) => {
            let state = history_pair(g, [k, v], &mut visit);
            if lengths.is_some_and(|id| !g.value(id).is_graph_input()) {
                let _ = full_lengths(g, n, state, visit);
            }
        }
        _ => {}
    }
}

/// Only the full-length vector for this version proves end alignment.
/// Binding enforces B across Q/K/V and L across K/V. Query length can differ.
fn full_lengths(g: &Graph, n: &Node, state: Pair, mut visit: impl FnMut(NodeId)) -> Option<()> {
    let [
        Some(query),
        Some(key),
        Some(_),
        _,
        None,
        None,
        Some(lengths),
    ] = n.inputs()
    else {
        return None;
    };
    let batch = *g.value(*key).tensor_shape()?.first()?;
    if g.value(*lengths).tensor_shape()?.as_slice() != [batch] {
        return None;
    }
    let mut field = |id| state.contains(&history_origin(g, id, &mut visit));
    let (length, expansion) =
        if let Some(expand) = derived_producer(g, *lengths, "Expand", DataType::Int64) {
            let [Some(l), Some(b)] = g.node(expand).inputs() else {
                return None;
            };
            let target = extent::vector(g, *b)?;
            if !g.node(expand).attributes.is_empty()
                || (target.start, target.end) != (0, 1)
                || !(target.source == *query || field(target.source))
            {
                return None;
            }
            (extent::resolve(g, *l)?, Some((target, expand)))
        } else {
            // A one-element vector already supplies every lane only at B=1.
            // A scalar still needs Expand, even for a single lane.
            (batch == Dim::Static(1)).then_some(())?;
            (extent::vector(g, *lengths)?, None)
        };
    if (length.start, length.end) != (2, 3) || !field(length.source) {
        return None;
    }
    length.nodes().for_each(&mut visit);
    if let Some((target, expand)) = expansion {
        target.nodes().for_each(&mut visit);
        visit(expand);
    }
    Some(())
}
