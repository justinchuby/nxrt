use super::*;
use std::sync::Arc;

/// Geometry resolved from a single binding of the source plan.
#[derive(Debug, Default)]
pub struct BoundKvTransitions {
    pub successors: HashMap<ValueId, KvHistory>,
    /// Every update and query has batch one and exactly one new row.
    /// This describes the operands, independent of their producer ranks.
    pub single_row: bool,
}

/// Validated logical operations and their binding requirements.
/// IDs refer to this plan's source graph only. It carries no mutable history.
#[derive(Debug)]
pub struct KvPlan {
    effects: KvEffects<KvSource>,
    pub(super) requirements: Box<[(ValueId, KvRequirements)]>,
    ports: HashMap<ValueId, Port>,
    offsets: HashMap<ValueId, (String, Dim)>,
}

#[derive(Debug, Clone)]
struct Port {
    shape: [Dim; 4],
    source: Source,
}

#[derive(Debug, Clone)]
enum Source {
    Feed(String, DataType),
    Projected {
        proof: projection::Projection,
        output: Option<String>,
    },
    // Only a validated read of an incoming tuple can be bound this way.
    Field {
        root: ValueId,
        index: usize,
    },
    Produced(Option<String>),
}

#[derive(Clone, Copy)]
pub(super) enum Boundary {
    Static,
    Graph,
    Rows,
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
    /// Inferred constraints on a native input, independent of placement.
    pub fn requirements(&self, input: ValueId) -> Option<KvRequirements> {
        self.requirements
            .binary_search_by_key(&input.0, |(id, _)| id.0)
            .ok()
            .map(|i| self.requirements[i].1)
    }

    pub fn operations(&self) -> &[KvOp<StateValueId>] {
        self.effects.operations()
    }

    /// Original SSA operands in this graph, including exact public successors.
    pub fn source_operations(&self) -> impl Iterator<Item = KvOp<KvSource>> + '_ {
        self.effects.source_operations()
    }

    /// Exact appends whose two row operands are public feeds. A prefix of
    /// the new rows depends only on the corresponding input rows. This says
    /// nothing about a reader's outputs, which may see the entire append.
    pub fn direct_appends(&self) -> impl Iterator<Item = (KvSource, KvSource, [&str; 2])> {
        self.source_operations().filter_map(|op| {
            let KvOp::Update {
                write: KvWrite::Append,
                past,
                next,
                step: [k, v],
            } = op
            else {
                return None;
            };
            let feed = |id| match &self.ports[&id].source {
                Source::Feed(name, _) => Some(name.as_str()),
                _ => None,
            };
            Some((past, next, [feed(k)?, feed(v)?]))
        })
    }

    /// Restrict an admitted plan to a closed append and its readers. Reuse
    /// the source proofs, including field ordinals and projection geometry.
    /// The full plan still guards shared dimensions across regions.
    pub(super) fn row_slice(
        self: &Arc<Self>,
        root: ValueId,
        ops: Vec<KvOp<KvSource>>,
        tensors: impl Iterator<Item = ValueId>,
    ) -> Option<Arc<Self>> {
        if self.operations().len() == ops.len() {
            return Some(self.clone());
        }
        let ports = tensors
            .map(|id| Some((id, self.ports.get(&id)?.clone())))
            .collect::<Option<_>>()?;
        Some(Arc::new(Self {
            effects: KvEffects::resolve(ops).ok()?,
            requirements: Box::new([(root, self.requirements(root)?)]),
            ports,
            offsets: HashMap::new(),
        }))
    }

    pub(super) fn projected_rows(&self) -> Vec<ValueId> {
        let mut ids = self
            .ports
            .iter()
            .filter_map(|(&id, port)| matches!(port.source, Source::Projected { .. }).then_some(id))
            .collect::<Vec<_>>();
        ids.sort_unstable_by_key(|id| id.0);
        ids
    }

    pub(super) fn reads_feed(&self, id: ValueId) -> bool {
        self.ports
            .get(&id)
            .is_some_and(|p| matches!(p.source, Source::Feed(..)))
    }

    pub(super) fn reads_field(&self, id: ValueId) -> bool {
        self.ports
            .get(&id)
            .is_some_and(|p| matches!(p.source, Source::Field { .. }))
    }

    pub(super) fn source(&self, id: StateValueId) -> KvSource {
        self.effects.source(id)
    }

    pub(super) fn new(
        g: &Graph,
        ops: Vec<KvOp<KvSource>>,
        field_reads: &HashMap<ValueId, (ValueId, usize)>,
    ) -> Result<Self, String> {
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
        let mut origins = None;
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
            let source = match (role, v.is_graph_input()) {
                (Role::Input | Role::Row, true) => {
                    let name = v
                        .name
                        .clone()
                        .ok_or_else(|| error(format!("unnamed operand {id:?}")))?;
                    Source::Feed(name, dtype)
                }
                (Role::Output, false) => {
                    Source::Produced(v.name.clone().filter(|_| v.is_graph_output()))
                }
                (Role::Row, false) => {
                    if let Some(&(root, index)) = field_reads.get(&id) {
                        Source::Field { root, index }
                    } else {
                        let origins = origins.get_or_insert_with(|| projection::Origins::new(&ops));
                        let proof = projection::prove(g, id, shape, origins).ok_or_else(|| error(format!(
                        "{id:?} needs a graph input, an input field, an axis-preserving FP32 bias Add, or a proven FP32 Gemm projection with head split and transpose"
                    )))?;
                        Source::Projected {
                            proof,
                            output: v.name.clone(),
                        }
                    }
                }
                _ => {
                    return Err(error(format!(
                        "{id:?} has the wrong graph boundary for its KV role"
                    )));
                }
            };
            ports.insert(id, Port { shape, source });
            Ok(())
        };
        for &op in &ops {
            match op {
                KvOp::Import {
                    state: KvSource::Native(_),
                    ..
                } => {}
                KvOp::Import {
                    state: KvSource::Tensors(pair),
                    ..
                } => {
                    for id in pair {
                        add(id, DataType::Float32, Role::Input)?;
                    }
                }
                KvOp::Update {
                    step, next, write, ..
                } => {
                    if let KvWrite::Indexed { start, .. } = write {
                        let v = g
                            .try_value(start)
                            .ok_or_else(|| error(format!("unknown KVUpdate start {start:?}")))?;
                        let Some([batch]) = v.tensor_shape().map(|s| s.as_slice()) else {
                            return Err(error(format!(
                                "KVUpdate start {start:?} must be an Int64 [B] vector"
                            )));
                        };
                        if !v.is_graph_input()
                            || g.is_initializer(start)
                            || v.tensor_dtype() != Some(DataType::Int64)
                        {
                            return Err(error(format!(
                                "KVUpdate start {start:?} must be an Int64 graph input without an initializer"
                            )));
                        }
                        offsets.insert(
                            start,
                            (
                                v.name.clone().ok_or_else(|| {
                                    error(format!("unnamed KVUpdate start {start:?}"))
                                })?,
                                *batch,
                            ),
                        );
                    }
                    for id in step {
                        add(id, DataType::Float32, Role::Row)?;
                    }
                    if let KvSource::Tensors(pair) = next {
                        for id in pair {
                            add(id, DataType::Float32, Role::Output)?;
                        }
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
            effects: KvEffects::resolve(ops)?,
            requirements: Box::default(),
            ports,
            offsets,
        };
        plan.check(
            |_| None,
            |_| None,
            |_, _| None,
            Boundary::Static,
            HashMap::new(),
            |_, _| {},
        )?;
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
        self.source_operations().any(|op| match op {
            KvOp::Import {
                state: KvSource::Tensors(pair),
                ..
            } => pair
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
        let pair = |id| match self.source(id) {
            KvSource::Tensors(ids) => Ok(ids),
            KvSource::Native(port) => Err(error(format!(
                "state {port:?} requires a native value binding instead of tensor feedback"
            ))),
        };
        let mut roots = HashMap::new();
        let mut pending = HashSet::new();
        for &op in self.operations() {
            match op {
                KvOp::Import { state, .. } => {
                    let names = pair(state)?.map(|id| match &self.ports[&id].source {
                        Source::Feed(name, _) => name.as_str(),
                        _ => unreachable!("validated import is a graph input"),
                    });
                    roots.insert(state, names);
                    pending.extend(names.into_iter().filter(|name| inputs.contains(name)));
                }
                KvOp::Update { past, next, .. } => {
                    let names = roots[&past];
                    roots.insert(next, names);
                    let sources = pair(next)?.map(|id| match &self.ports[&id].source {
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
        self.check(
            inputs,
            |_| None,
            |_, _| None,
            Boundary::Graph,
            HashMap::new(),
            |_, _| {},
        )
        .map(|_| ())
    }

    /// Validate the concrete logical history of each native input. No tensor
    /// projection or materialization is needed to check native state.
    pub fn bind_with_states<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        histories: impl Fn(ValueId) -> Option<KvHistory>,
    ) -> Result<(), String> {
        self.check(
            inputs,
            histories,
            |_, _| None,
            Boundary::Graph,
            HashMap::new(),
            |_, _| {},
        )
        .map(|_| ())
    }

    /// Check concrete operands and return the expected geometry of each
    /// native successor, including intermediate and sibling writes.
    /// Symbols already bound by other inputs belong to this same source graph.
    pub fn bind_successors<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        histories: impl Fn(ValueId) -> Option<KvHistory>,
        fields: impl Fn(ValueId, usize) -> Option<Binding<'a>>,
        symbols: HashMap<crate::SymbolId, usize>,
    ) -> Result<BoundKvTransitions, String> {
        let mut outputs = HashMap::new();
        let single_row = self.check(
            inputs,
            histories,
            fields,
            Boundary::Graph,
            symbols,
            |id, history| {
                outputs.insert(id, history);
            },
        )?;
        Ok(BoundKvTransitions {
            successors: outputs,
            single_row,
        })
    }

    pub(super) fn check<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        histories: impl Fn(ValueId) -> Option<KvHistory>,
        fields: impl Fn(ValueId, usize) -> Option<Binding<'a>>,
        boundary: Boundary,
        mut symbols: HashMap<crate::SymbolId, usize>,
        mut successor: impl FnMut(ValueId, KvHistory),
    ) -> Result<bool, String> {
        let bound = !matches!(boundary, Boundary::Static);
        let mut single_row = true;
        type Shape = [Option<usize>; 4];
        let mut facts = HashMap::new();
        let mut masks = HashMap::new();
        for (&id, p) in &self.ports {
            let mut shape = p.shape.map(Dim::as_static);
            if bound {
                let (name, dtype, declared): (&str, _, &[Dim]) = match &p.source {
                    Source::Feed(name, dtype) => (name, *dtype, p.shape.as_slice()),
                    // The same operand is checked twice. At the graph boundary
                    // prove the source axes. At the kernel boundary bind the
                    // actual projected row under its own SSA name.
                    Source::Projected { output, .. } if matches!(boundary, Boundary::Rows) => (
                        output.as_deref().ok_or_else(|| {
                            error(format!(
                                "unnamed projected row {id:?}, preserve its SSA name"
                            ))
                        })?,
                        DataType::Float32,
                        p.shape.as_slice(),
                    ),
                    Source::Projected { proof, .. } => proof.binding(&p.shape),
                    Source::Field { .. } => ("bundle field", DataType::Float32, p.shape.as_slice()),
                    Source::Produced(_) => {
                        facts.insert(id, shape);
                        continue;
                    }
                };
                let feed = match p.source {
                    Source::Field { root, index } => fields(root, index).ok_or_else(|| {
                        error(format!(
                            "missing field {index} of {root:?}, bind the incoming bundle"
                        ))
                    })?,
                    _ => inputs(name)
                        .ok_or_else(|| error(format!("missing binding for {name:?}")))?,
                };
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
                // Resolve only axes proven from the projection source or static geometry.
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
        let mut versions = Vec::new();
        for &op in self.operations() {
            match op {
                KvOp::Import { state, capacity } => {
                    let (k, v) = match self.source(state) {
                        KvSource::Tensors(ids) => {
                            if ids[0] == ids[1] {
                                return Err(error(format!(
                                    "KV inputs {ids:?} require distinct K and V ports"
                                )));
                            }
                            pair(ids, &facts)?
                        }
                        KvSource::Native(_) if !bound => ([None; 4], [None; 4]),
                        KvSource::Native(id) => {
                            let KvHistory {batch, heads, length, key_width, value_width} = histories(id)
                                .ok_or_else(||error(format!("missing KVCache input {id:?}, supply the retained state or an explicit initial value")))?;
                            if [batch, heads, key_width, value_width].contains(&0) {
                                return Err(error(format!(
                                    "KVCache input {id:?} requires positive batch, heads and component widths"
                                )));
                            }
                            (
                                [batch, heads, length, key_width].map(Some),
                                [batch, heads, length, value_width].map(Some),
                            )
                        }
                    };
                    if k[2].is_some_and(|len| len > capacity) {
                        return Err(error(format!(
                            "KV input {:?} length exceeds capacity {capacity}",
                            self.source(state)
                        )));
                    }
                    versions.push((capacity, k, v));
                }
                KvOp::Update {
                    past,
                    step,
                    next,
                    write,
                } => {
                    let (capacity, mut k, mut v) = versions[past.index()];
                    let (nk, nv) = pair(step, &facts)?;
                    single_row &= nk[0] == Some(1) && nk[2] == Some(1);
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
                        KvWrite::Indexed { start, mode } => {
                            let (name, dim) = &self.offsets[&start];
                            if !agree(k[2], Some(capacity))
                                || !agree(v[2], Some(capacity))
                                || !agree(k[0], dim.as_static())
                            {
                                return Err(error(format!(
                                    "KVUpdate {next:?} requires a full bank of {capacity} rows and one offset per lane in {name:?}"
                                )));
                            }
                            if bound {
                                let (Some(batch), Some(rows)) = (k[0], nk[2]) else {
                                    return Err(error(format!(
                                        "unresolved KVUpdate geometry for {next:?}"
                                    )));
                                };
                                if let Dim::Symbolic(symbol) = dim
                                    && *symbols.entry(*symbol).or_insert(batch) != batch
                                {
                                    return Err(error(format!(
                                        "KVUpdate offset {name:?} violates batch symbol {symbol:?}, expected {batch}"
                                    )));
                                }
                                check_offsets(name, inputs(name), mode, batch, rows, capacity)?;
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
                    k[2] = length;
                    v[2] = length;
                    for axis in [0, 1, 3] {
                        k[axis] = k[axis].or(nk[axis]);
                        v[axis] = v[axis].or(nv[axis]);
                    }
                    if bound && let KvSource::Native(id) = self.source(next) {
                        let (
                            [Some(batch), Some(heads), Some(length), Some(key_width)],
                            Some(value_width),
                        ) = (k, v[3])
                        else {
                            return Err(error(format!(
                                "unresolved shape for KVAppend successor {id:?}"
                            )));
                        };
                        successor(
                            id,
                            KvHistory {
                                batch,
                                heads,
                                length,
                                key_width,
                                value_width,
                            },
                        );
                    }
                    if let KvSource::Tensors([key, value]) = self.source(next) {
                        for (id, expected) in [(key, k), (value, v)] {
                            verify(id, &self.ports[&id], expected, &mut symbols)?;
                            facts.insert(id, expected);
                        }
                    }
                    versions.push((capacity, k, v));
                }
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output,
                } => {
                    let (_, k, v) = versions[state.index()];
                    let q = facts[&query];
                    single_row &= q[0] == Some(1) && q[2] == Some(1);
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
        Ok(single_row)
    }
}

fn check_offsets(
    name: &str,
    feed: Option<Binding<'_>>,
    mode: IndexedMode,
    batch: usize,
    rows: usize,
    capacity: usize,
) -> Result<(), String> {
    let bytes = feed
        .filter(|v| v.dtype == DataType::Int64 && v.shape == [batch])
        .and_then(|v| v.data)
        .filter(|data| batch.checked_mul(8) == Some(data.len()))
        .ok_or_else(|| {
            error(format!(
                "KVUpdate requires readable Int64 [{batch}] offsets in {name:?}"
            ))
        })?;
    // Row count was checked against the bound. Compare to the last legal
    // start so even INT64_MAX plus a multi-row chunk cannot overflow.
    for (lane, &word) in bytes.as_chunks::<8>().0.iter().enumerate() {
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
