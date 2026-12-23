use super::*;

/// Validated portable logical operations and their binding requirements.
/// IDs refer to this plan's source graph only. It carries no mutable history.
#[derive(Debug)]
pub struct KvPlan {
    pub(super) ops: Vec<KvOp>,
    ports: HashMap<ValueId, Port>,
    offsets: HashMap<ValueId, IndexPort>,
}

#[derive(Debug)]
struct IndexPort {
    name: String,
    batch: Dim,
    rows: Option<Dim>,
}

#[derive(Debug)]
struct Port {
    shape: [Dim; 4],
    source: Source,
}

#[derive(Debug)]
enum Source {
    Feed(String, DataType),
    Projected(projection::Projection),
    Produced(Option<String>),
}

#[derive(Clone, Copy)]
enum Role {
    Input,
    Row,
    Output,
}

/// A borrowed tensor binding. Masks and write offsets require contiguous Host bytes.
pub struct Binding<'a> {
    pub dtype: DataType,
    pub shape: &'a [usize],
    pub data: Option<&'a [u8]>,
}

impl KvPlan {
    pub fn operations(&self) -> &[KvOp] {
        &self.ops
    }

    pub(super) fn new(g: &Graph, ops: Vec<KvOp>) -> Result<Self, String> {
        let mut ports = HashMap::new();
        let mut offsets = HashMap::new();
        let mut names = HashSet::new();
        for &id in g.inputs() {
            let name = g
                .value(id)
                .name
                .as_deref()
                .ok_or_else(|| error(format!("unnamed input {id:?}")))?;
            if name.is_empty() || !names.insert(name) {
                return Err(error(format!("ambiguous graph input {name:?}")));
            }
        }
        let mut add = |id: ValueId, dtype: DataType, role: Role| -> Result<(), String> {
            let v = g
                .try_value(id)
                .ok_or_else(|| error(format!("unknown KV operand {id:?}")))?;
            if v.tensor_dtype() != Some(dtype) || g.is_initializer(id) {
                return Err(error(format!(
                    "{id:?} requires a {dtype:?} tensor with no initializer"
                )));
            }
            let shape = v
                .tensor_shape()
                .and_then(|s| s.as_slice().try_into().ok())
                .ok_or_else(|| error(format!("{id:?} requires known rank 4")))?;
            let source = match (role,v.is_graph_input()) {
                (Role::Input | Role::Row, true) => Source::Feed(v.name.clone().ok_or_else(||error(format!("unnamed operand {id:?}")))?,dtype),
                (Role::Output,false) => Source::Produced(v.name.clone().filter(|_| v.is_graph_output())),
                (Role::Row,false) => Source::Projected(projection::prove(g,id,shape).ok_or_else(||error(format!(
                    "{id:?} needs a graph input or a proven FP32 Gemm projection with head split and transpose"
                )))?),
                _ => return Err(error(format!("{id:?} has the wrong graph boundary for its KV role"))),
            };
            ports.insert(id, Port { shape, source });
            Ok(())
        };
        for &op in &ops {
            match op {
                KvOp::Import { pair, .. } => {
                    for id in pair {
                        add(id, DataType::Float32, Role::Input)?;
                    }
                }
                KvOp::Update {
                    step, next, write, ..
                } => {
                    if let Some((id, mode)) = write.control() {
                        let v = g
                            .try_value(id)
                            .ok_or_else(|| error(format!("unknown KVUpdate indices {id:?}")))?;
                        let (batch, rows) = match (write, v.tensor_shape().map(Vec::as_slice)) {
                            (KvWrite::Indexed { .. }, Some([batch])) => (*batch, None),
                            (KvWrite::Positions { .. }, Some([batch, rows])) => {
                                (*batch, Some(*rows))
                            }
                            _ => {
                                return Err(error(format!(
                                    "KVUpdate {mode} indices {id:?} require Int64 [B] for starts or [B,T] for positions"
                                )));
                            }
                        };
                        if !v.is_graph_input()
                            || g.is_initializer(id)
                            || v.tensor_dtype() != Some(DataType::Int64)
                        {
                            return Err(error(format!(
                                "KVUpdate indices {id:?} must be an Int64 graph input without an initializer"
                            )));
                        }
                        let name = v
                            .name
                            .clone()
                            .ok_or_else(|| error(format!("unnamed KVUpdate indices {id:?}")))?;
                        offsets.insert(id, IndexPort { name, batch, rows });
                    }
                    for id in step {
                        add(id, DataType::Float32, Role::Row)?;
                    }
                    for id in next {
                        add(id, DataType::Float32, Role::Output)?;
                    }
                }
                KvOp::Attention {
                    query,
                    mask,
                    output,
                    ..
                } => {
                    add(query, DataType::Float32, Role::Row)?;
                    if let Some(mask) = mask {
                        add(mask, DataType::Bool, Role::Input)?;
                    }
                    add(output, DataType::Float32, Role::Output)?;
                }
            }
        }
        let plan = Self {
            ops,
            ports,
            offsets,
        };
        plan.check(|_| None, false)?;
        Ok(plan)
    }

    /// A shape-only signature cannot prove visibility or write addresses.
    pub fn has_value_guards(&self) -> bool {
        !self.offsets.is_empty()
            || self
                .ports
                .values()
                .any(|p| matches!(p.source, Source::Feed(_, DataType::Bool)))
    }

    /// Both histories and fixed banks require the full supplied tensor. An unrelated feedback slot may use separate capacity and length.
    pub fn imports_history(&self, input: &str) -> bool {
        self.ops.iter().any(|op| match op {
            KvOp::Import { pair, .. } => pair
                .iter()
                .any(|id| matches!(&self.ports[id].source, Source::Feed(name, _) if name == input)),
            _ => false,
        })
    }

    /// Check a one-to-one input -> output mapping against source identities,
    /// before using graph results as feedback. A caller can choose any one
    /// exported descendant, but both halves must come from the same update.
    /// Unrelated tensor feedback and unbound KV pairs remain legal.
    pub fn validate_feedback(&self, links: &[(&str, &str)]) -> Result<(), String> {
        let mut inputs = HashSet::new();
        let mut outputs = HashMap::new();
        for &(input, output) in links {
            if !inputs.insert(input) || outputs.insert(output, input).is_some() {
                return Err(error(format!(
                    "duplicate feedback port {input:?} -> {output:?}"
                )));
            }
        }
        let mut roots = HashMap::new();
        let mut pending = HashSet::new();
        for &op in &self.ops {
            match op {
                KvOp::Import { pair, .. } => {
                    let names = pair.map(|id| match &self.ports[&id].source {
                        Source::Feed(name, _) => name.as_str(),
                        _ => unreachable!("validated import is a graph input"),
                    });
                    roots.insert(pair, names);
                    pending.extend(names.into_iter().filter(|name| inputs.contains(name)));
                }
                KvOp::Update { past, next, .. } => {
                    let names = roots[&past];
                    roots.insert(next, names);
                    let sources = next.map(|id| match &self.ports[&id].source {
                        Source::Produced(Some(name)) => outputs.get(name.as_str()).copied(),
                        _ => None,
                    });
                    if sources != [None, None] {
                        if sources != names.map(Some) {
                            return Err(error(format!(
                                "bind both K,V outputs of {next:?} to their original inputs {names:?} in order"
                            )));
                        }
                        for name in names {
                            pending.remove(name);
                        }
                    }
                }
                KvOp::Attention { .. } => {}
            }
        }
        if let Some(name) = pending.into_iter().next() {
            return Err(error(format!(
                "KV input {name:?} needs a complete exported update pair"
            )));
        }
        Ok(())
    }

    /// Resolve dynamic lengths, GQA geometry and mask visibility before a
    /// provider sees any inputs. Never infer a request identity from its shape.
    pub fn bind<'a>(&self, inputs: impl Fn(&str) -> Option<Binding<'a>>) -> Result<(), String> {
        self.check(inputs, true)
    }

    fn check<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        bound: bool,
    ) -> Result<(), String> {
        type Shape = [Option<usize>; 4];
        let mut facts = HashMap::new();
        let mut symbols = HashMap::new();
        let mut masks = HashMap::new();
        for (&id, p) in &self.ports {
            let mut shape = p.shape.map(Dim::as_static);
            if bound {
                let (name, dtype, declared) = match &p.source {
                    Source::Feed(name, dtype) => (name, *dtype, p.shape.as_slice()),
                    Source::Projected(proj) => {
                        (&proj.input, DataType::Float32, proj.shape.as_slice())
                    }
                    Source::Produced(_) => {
                        facts.insert(id, shape);
                        continue;
                    }
                };
                let feed =
                    inputs(name).ok_or_else(|| error(format!("missing binding for {name:?}")))?;
                if feed.dtype != dtype || feed.shape.len() != declared.len() {
                    return Err(error(format!(
                        "{name:?} requires rank-{} {dtype:?}, got {:?} {:?}",
                        declared.len(),
                        feed.dtype,
                        feed.shape
                    )));
                }
                for (i, (&dim, &extent)) in declared.iter().zip(feed.shape).enumerate() {
                    let matches = match dim {
                        Dim::Static(n) => n == extent,
                        Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent) == extent,
                    };
                    if !matches {
                        return Err(error(format!(
                            "binding {name:?} axis {i} violates declared dimension {dim:?}, got {extent}"
                        )));
                    }
                }
                // A projection must have exactly the source B and T
                // symbols and static H and D. Resolve only proven axes.
                shape = p.shape.map(|dim| match dim {
                    Dim::Static(n) => Some(n),
                    Dim::Symbolic(s) => symbols.get(&s).copied(),
                });
                if shape.contains(&None) {
                    return Err(error(format!("unresolved KV geometry from {name:?}")));
                }
                if dtype == DataType::Bool {
                    masks.insert(
                        id,
                        (
                            name,
                            feed.data.ok_or_else(|| {
                                error(format!("mask {name:?} needs readable Boolean data"))
                            })?,
                        ),
                    );
                }
            }
            facts.insert(id, shape);
        }
        let agree = |a: Option<usize>, b: Option<usize>| a.is_none() || b.is_none() || a == b;
        let pair = |ids: Pair, facts: &HashMap<ValueId, Shape>| -> Result<(Shape, Shape), String> {
            let (k, v) = (facts[&ids[0]], facts[&ids[1]]);
            if !(0..3).all(|i| agree(k[i], v[i])) || [k[0], k[1], k[3], v[3]].contains(&Some(0)) {
                return Err(error(format!(
                    "K/V {ids:?} require equal B,H,L and positive B,H,D,Dv; got {k:?}, {v:?}"
                )));
            }
            Ok((k, v))
        };
        let mut caps = HashMap::new();
        for &op in &self.ops {
            match op {
                KvOp::Import {
                    pair: ids,
                    capacity,
                } => {
                    let (k, _) = pair(ids, &facts)?;
                    if ids[0] == ids[1]
                        || k[2].is_some_and(|len| len > capacity)
                        || caps.insert(ids, capacity).is_some()
                    {
                        return Err(error(format!(
                            "KVImport {ids:?} needs distinct ports, a unique version and length <= capacity {capacity}"
                        )));
                    }
                }
                KvOp::Update {
                    past,
                    step,
                    next,
                    write,
                } => {
                    let capacity = caps[&past];
                    let (k, v) = pair(past, &facts)?;
                    let (nk, nv) = pair(step, &facts)?;
                    if nk[2] == Some(0)
                        || nk[2].is_some_and(|t| t > capacity)
                        || ![0, 1, 3]
                            .iter()
                            .all(|&i| agree(k[i], nk[i]) && agree(v[i], nv[i]))
                    {
                        return Err(error(format!(
                            "KV write {step:?} must match {past:?} with 1..={capacity} new rows"
                        )));
                    }
                    let length = match write {
                        KvWrite::Indexed { start: id, .. }
                        | KvWrite::Positions { positions: id } => {
                            let index = &self.offsets[&id];
                            if !agree(k[2], Some(capacity)) || !agree(v[2], Some(capacity)) {
                                return Err(error(format!(
                                    "KVUpdate {next:?} requires a full bank of {capacity} rows"
                                )));
                            }
                            for (dim, actual) in [(Some(index.batch), k[0]), (index.rows, nk[2])] {
                                if let (Some(dim), Some(extent)) = (dim, actual) {
                                    let expected = match dim {
                                        Dim::Static(n) => n,
                                        Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent),
                                    };
                                    if extent != expected {
                                        return Err(error(format!(
                                            "KVUpdate {:?} requires one offset per lane for starts or one position per row, expected extent {extent}, declared {expected}",
                                            index.name
                                        )));
                                    }
                                }
                            }
                            if bound {
                                let (Some(batch), Some(rows)) = (k[0], nk[2]) else {
                                    return Err(error(format!(
                                        "unresolved KVUpdate geometry for {next:?}"
                                    )));
                                };
                                check_offsets(
                                    &index.name,
                                    inputs(&index.name),
                                    write,
                                    batch,
                                    rows,
                                    capacity,
                                )?;
                            }
                            Some(capacity)
                        }
                        KvWrite::Append => match (k[2], nk[2]) {
                            (Some(p), Some(t)) => {
                                let end = p.checked_add(t).filter(|&end| end <= capacity)
                                .ok_or_else(|| error(format!(
                                    "KVAppend {next:?} length {p}+{t} exceeds capacity {capacity}"
                                )))?;
                                Some(end)
                            }
                            _ => None,
                        },
                    };
                    for (id, mut expected) in [(next[0], k), (next[1], v)] {
                        expected[2] = length;
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                        facts.insert(id, expected);
                    }
                    caps.insert(next, capacity);
                }
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output,
                } => {
                    let (k, v) = pair(state, &facts)?;
                    let q = facts[&query];
                    if q.contains(&Some(0))
                        || k[2] == Some(0)
                        || !agree(q[0], k[0])
                        || !agree(q[3], k[3])
                        || matches!((q[1],k[1]),(Some(hq),Some(hk)) if hq%hk!=0)
                    {
                        return Err(error(format!(
                            "KVAttention {query:?} {q:?} requires compatible nonempty KV {k:?} and grouped heads"
                        )));
                    }
                    verify(
                        output,
                        &self.ports[&output],
                        [q[0], q[1], q[2], v[3]],
                        &mut symbols,
                    )?;
                    if let Some(id) = mask {
                        let expected = [q[0], Some(1), q[2], k[2]];
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                        if bound {
                            let (name, mask) = masks[&id];
                            let Some(width) = k[2] else {
                                return Err(error("unresolved mask extent"));
                            };
                            if !facts[&id].iter().zip(expected).all(|(&a, b)| a == b)
                                || expected
                                    .into_iter()
                                    .try_fold(1usize, |n, v| n.checked_mul(v?))
                                    != Some(mask.len())
                                || mask
                                    .chunks_exact(width)
                                    .any(|row| !row.contains(&1) || row.iter().any(|&x| x > 1))
                            {
                                return Err(error(format!(
                                    "KVAttention mask {name:?} ({id:?}) requires Boolean [B,1,U,L] with L={width}, got {} bytes. Supply 0 or 1 with at least one visible key per row",
                                    mask.len()
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn check_offsets(
    name: &str,
    feed: Option<Binding<'_>>,
    write: KvWrite,
    batch: usize,
    rows: usize,
    capacity: usize,
) -> Result<(), String> {
    let shape = [batch, rows];
    let expected = match write {
        KvWrite::Indexed { .. } => &shape[..1],
        KvWrite::Positions { .. } => &shape[..],
        KvWrite::Append => unreachable!("append has no write indices"),
    };
    let bytes = feed
        .filter(|v| v.dtype == DataType::Int64 && v.shape == expected)
        .and_then(|v| v.data)
        .filter(|data| {
            expected.iter().try_fold(8usize, |n, &d| n.checked_mul(d)) == Some(data.len())
        })
        .ok_or_else(|| {
            error(format!(
                "KVUpdate requires readable Int64 {expected:?} indices in {name:?}"
            ))
        })?;
    let words = bytes.as_chunks::<8>().0;
    let KvWrite::Indexed { mode, .. } = write else {
        // A lane owns independent slots. Bound the duplicate check by T,
        // independent of the bank capacity or the number of heads.
        let capacity = capacity as i64;
        let mut seen = HashSet::new();
        for (lane, indices) in words.chunks_exact(rows).enumerate() {
            seen.clear();
            for (row, &word) in indices.iter().enumerate() {
                let index = i64::from_ne_bytes(word);
                if !(-capacity..capacity).contains(&index) {
                    return Err(error(format!(
                        "KVUpdate {name:?} lane {lane} row {row} position {index} outside [{}, {capacity}), supply in-bounds physical slots",
                        -capacity
                    )));
                }
                let slot = if index < 0 { index + capacity } else { index };
                if rows > 1 && !seen.insert(slot) {
                    return Err(error(format!(
                        "KVUpdate {name:?} lane {lane} row {row} repeats slot {slot}, assign distinct positions within each lane"
                    )));
                }
            }
        }
        return Ok(());
    };
    // Row count was checked against the bound. Compare to the last legal
    // start so even INT64_MAX plus a multi-row chunk cannot overflow.
    for (lane, &word) in words.iter().enumerate() {
        let offset = i64::from_ne_bytes(word);
        if offset < 0 || (mode == IndexedMode::Linear && offset > (capacity - rows) as i64) {
            return Err(error(format!(
                "KVUpdate {name:?} lane {lane} offset {offset} cannot write {rows} rows in {} mode at capacity {capacity}, use nonnegative offsets and keep linear writes in bounds",
                mode.as_str()
            )));
        }
    }
    Ok(())
}

fn verify(
    id: ValueId,
    port: &Port,
    expected: [Option<usize>; 4],
    symbols: &mut HashMap<crate::SymbolId, usize>,
) -> Result<(), String> {
    for (axis, extent) in expected.into_iter().enumerate() {
        let Some(extent) = extent else { continue };
        let declared = match port.shape[axis] {
            Dim::Static(n) => n,
            Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent),
        };
        if declared != extent {
            return Err(error(format!(
                "tensor {id:?} axis {axis} requires extent {extent}, declared {declared}"
            )));
        }
    }
    Ok(())
}
