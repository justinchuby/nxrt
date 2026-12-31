mod indices;

use super::*;
use indices::IndexPort;
use std::{num::NonZeroUsize, sync::Arc};

/// Geometry resolved from a single binding of the source plan.
#[derive(Debug, Default)]
pub struct BoundKvTransitions {
    pub successors: HashMap<ValueId, KvHistory>,
    /// Absent when row dispatch cannot bind one positive batch-one block per operand.
    pub row_counts: Option<KvRowCounts>,
}

/// Geometry of batch-one Q/K/V operands. The uniform path is allocation-free.
/// Keep the checked query axes when lengths differ, so row binding can borrow
/// their shapes without allocating a second table for every region.
#[derive(Debug)]
pub struct KvRowCounts(pub(super) RowGeometry);

#[derive(Debug)]
pub(super) enum RowGeometry {
    Uniform(NonZeroUsize),
    ByOperand(HashMap<ValueId, [usize; 4]>),
}

impl KvRowCounts {
    pub fn uniform(&self) -> Option<NonZeroUsize> {
        match self.0 {
            RowGeometry::Uniform(n) => Some(n),
            RowGeometry::ByOperand(_) => None,
        }
    }

    pub(super) fn rows(&self, id: ValueId) -> Option<usize> {
        match &self.0 {
            RowGeometry::Uniform(n) => Some(n.get()),
            RowGeometry::ByOperand(axes) => Some(axes.get(&id)?[2]),
        }
    }
}

/// Validated logical operations and their binding requirements.
/// IDs refer to this plan's source graph only. It carries no mutable history.
#[derive(Debug)]
pub struct KvPlan {
    effects: KvEffects<KvSource>,
    pub(super) requirements: Box<[(ValueId, KvRequirements)]>,
    ports: HashMap<ValueId, Port>,
    indices: HashMap<ValueId, IndexPort>,
}

#[derive(Debug, Clone)]
struct Port {
    // Graph bindings and score semantics use the declared rank. Row
    // kernels use canonical axes, which cannot distinguish [] from [1].
    rank: usize,
    shape: [Dim; 4],
    source: Source,
}

#[derive(Debug, Clone)]
enum Source {
    // A public [B] attention length. Unlike a projected padding mask,
    // this control is observed as INT64 at both boundaries.
    Lengths(String),
    Feed {
        name: String,
        dtype: DataType,
    },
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
    Coordinates(projection::Coordinates),
    // The complete chronological range is proven against the reader's version.
    ScoreRule(projection::ScoreRule),
}

#[derive(Clone, Copy)]
pub(super) enum Boundary<'a> {
    Static,
    Graph,
    Invocation,
    Rows(&'a [(&'a str, KvRowMask<'a>)]),
}

enum Role {
    Coordinates(projection::Coordinates),
    Input,
    Lengths,
    Mask,
    Row,
    Computed,
    ScoreRule(projection::ScoreRule),
}

/// A public feed and the axis corresponding to appended KV rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRowFeed<'a> {
    pub name: &'a str,
    pub axis: usize,
}

/// The public rows needed to select a synchronized prefix of K and V.
#[derive(Debug, Clone, Copy)]
pub struct KvPrefixInputs<'a>([(KvRowFeed<'a>, &'a [String]); 2]);

impl<'a> KvPrefixInputs<'a> {
    /// A feed can occur more than once when K and V share a producer.
    pub fn feeds(self) -> impl Iterator<Item = KvRowFeed<'a>> {
        self.0.into_iter().flat_map(|(data, extra)| {
            std::iter::once(data).chain(extra.iter().map(|name| KvRowFeed { name, axis: 1 }))
        })
    }
}

/// A borrowed tensor binding. Masks and write indices require contiguous Host bytes.
pub struct Binding<'a> {
    pub dtype: DataType,
    pub shape: &'a [usize],
    pub data: Option<&'a [u8]>,
}

impl KvPlan {
    /// Inferred constraints on an opaque input or the key of a recognized
    /// tensor pair, independent of placement.
    pub fn requirements(&self, input: ValueId) -> Option<KvRequirements> {
        self.requirements
            .binary_search_by_key(&input.0, |(id, _)| id.0)
            .ok()
            .map(|i| self.requirements[i].1)
    }

    /// Recognition and native admission each use one source convention
    /// for the entire plan. Every valid plan starts with a history import.
    pub fn has_tensor_history(&self) -> bool {
        matches!(
            self.source_operations().next(),
            Some(KvOp::Import {
                state: KvSource::Tensors(_),
                ..
            })
        )
    }

    pub fn operations(&self) -> &[KvOp<StateValueId>] {
        self.effects.operations()
    }

    /// Each append or query constrains only its own row axis.
    pub(super) fn row_operands(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.operations()
            .iter()
            .flat_map(|op| match op {
                KvOp::Update {
                    step,
                    write: KvWrite::Append,
                    ..
                } => step.as_slice(),
                // Indexed updates are store writes. Only their readers
                // participate in row dispatch.
                KvOp::Update { .. } => &[],
                KvOp::Attention { query, .. } => std::slice::from_ref(query),
                KvOp::Import { .. } | KvOp::Read { .. } => &[],
            })
            .copied()
    }

    /// Original SSA operands in this graph, including exact public successors.
    pub fn source_operations(&self) -> impl Iterator<Item = KvOp<KvSource>> + '_ {
        self.effects.source_operations()
    }

    /// Exact appends whose two row operands are public feeds. A prefix of
    /// the new rows depends only on the corresponding input rows. This says
    /// nothing about a reader's outputs, which may see the entire append.
    pub fn direct_appends(&self) -> impl Iterator<Item = (KvSource, KvSource, [&str; 2])> {
        self.appends_with(|source| match source {
            Source::Feed { name, .. } => Some(name.as_str()),
            _ => None,
        })
    }

    /// A cut after row N cannot depend on later feed rows. This proof
    /// applies only to the appended state, never to reader outputs.
    /// Check every returned feed, including per-row auxiliary inputs.
    pub fn prefix_appends(&self) -> impl Iterator<Item = (KvSource, KvSource, KvPrefixInputs<'_>)> {
        self.appends_with(|source| match source {
            Source::Feed { name, .. } => Some((KvRowFeed { name, axis: 2 }, &[][..])),
            Source::Projected { proof, .. } => proof.prefix_feeds(),
            _ => None,
        })
        .map(|(past, next, operands)| (past, next, KvPrefixInputs(operands)))
    }

    fn appends_with<'a, T: 'a>(
        &'a self,
        operand: impl Fn(&'a Source) -> Option<T> + 'a,
    ) -> impl Iterator<Item = (KvSource, KvSource, [T; 2])> + 'a {
        self.source_operations().filter_map(move |op| {
            let KvOp::Update {
                write: KvWrite::Append,
                past,
                next,
                step: [k, v],
            } = op
            else {
                return None;
            };
            let feed = |id| operand(&self.ports[&id].source);
            Some((past, next, [feed(k)?, feed(v)?]))
        })
    }

    /// Restrict an admitted plan to one history version and its readers. Reuse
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
            indices: HashMap::new(),
        }))
    }

    pub(super) fn projected_rows(&self) -> Vec<ValueId> {
        let mut ids = self
            .ports
            .iter()
            .filter_map(|(&id, port)| {
                matches!(
                    port.source,
                    Source::Projected { .. } | Source::Coordinates(_)
                )
                .then_some(id)
            })
            .collect::<Vec<_>>();
        ids.sort_unstable_by_key(|id| id.0);
        ids
    }

    pub(super) fn operand_axes(&self, id: ValueId) -> Option<[Dim; 4]> {
        Some(self.ports.get(&id)?.shape)
    }

    /// Only a scalar can omit the key axis without an explicit Expand.
    /// This also covers a scalar Where with scalar alternatives.
    pub(super) fn scalar_score(&self, id: ValueId) -> bool {
        self.ports[&id].rank == 0
    }

    pub(super) fn score_rule(&self, id: ValueId) -> Option<projection::ScoreRule> {
        match self.ports.get(&id)?.source {
            Source::ScoreRule(rule) => Some(rule),
            _ => None,
        }
    }

    /// A score may borrow both the actual coordinates and key visibility.
    pub(super) fn score_inputs(&self, id: ValueId) -> impl Iterator<Item = ValueId> {
        let inputs = match self.score_rule(id) {
            Some(rule) => [
                match rule.term {
                    projection::ScoreTerm::Positions(keys, _) => Some(keys),
                    _ => None,
                },
                rule.operand(),
            ],
            None => [Some(id), None],
        };
        inputs.into_iter().flatten()
    }

    pub(super) fn reads_feed(&self, id: ValueId) -> bool {
        self.ports
            .get(&id)
            .is_some_and(|p| matches!(p.source, Source::Feed { .. } | Source::Lengths(_)))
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
        let mut indices = HashMap::new();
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
            if matches!(role, Role::Lengths)
                && (v.tensor_dtype() != Some(DataType::Int64)
                    || !v.is_graph_input()
                    || g.is_initializer(id))
            {
                return Err(error(format!(
                    "nonpad_kv_seqlen {id:?} must be an INT64 [B] graph input without an initializer, supply one valid length per lane"
                )));
            }
            if v.tensor_dtype() != Some(dtype) || g.is_initializer(id) {
                return Err(error(format!(
                    "{id:?} requires a {dtype:?} tensor with no initializer"
                )));
            }
            // The concatenated [B,L] coordinate tensor is itself the
            // feedback result. Borrow it as a broadcast row with no cast.
            let declared = v
                .tensor_shape()
                .ok_or_else(|| error(format!("{id:?} needs a declared KV operand rank")))?;
            let shape = match (&role, declared.as_slice()) {
                (Role::Lengths, &[b]) => [b, Dim::Static(1), Dim::Static(1), Dim::Static(1)],
                (Role::Lengths, _) => return Err(error(format!(
                    "nonpad_kv_seqlen {id:?} needs an INT64 vector [B], got {declared:?}"
                ))),
                (Role::Coordinates(_), &[b, l]) => [b, Dim::Static(1), Dim::Static(1), l],
                (Role::Mask, dims)
                | (Role::ScoreRule(projection::ScoreRule {
                    term: projection::ScoreTerm::Broadcast(..), ..
                }), dims) => {
                    kv_mask_axes(dims, Dim::Static(1)).ok_or_else(|| error(format!(
                        "KVAttention mask {id:?} has shape {dims:?}, supply a scalar or one to four axes ending in the exact key length"
                    )))?
                }
                (_, &[b, h, u, d]) => [b, h, u, d],
                _ => {
                    return Err(error(format!(
                        "{id:?} requires known rank 4 or proven [B,L] coordinates"
                    )));
                }
            };
            let source = match (role, v.is_graph_input()) {
                (role @ (Role::Input | Role::Row | Role::Mask | Role::Lengths), true) => {
                    let name = v
                        .name
                        .clone()
                        .ok_or_else(|| error(format!("unnamed operand {id:?}")))?;
                    if matches!(role, Role::Lengths) {
                        Source::Lengths(name)
                    } else {
                        Source::Feed { name, dtype }
                    }
                }
                (Role::Coordinates(info), false) => Source::Coordinates(info),
                (Role::ScoreRule(rule), false) => Source::ScoreRule(rule),
                (Role::Mask, false) => Source::Projected {
                    proof: projection::padding(g, id, shape).ok_or_else(|| error(format!(
                        "KVAttention mask {id:?} needs public Boolean visibility, [B,L] padding, Expand to the live query and key axes, aligned position coordinates or a proven same-chunk mask from this query and KV version"
                    )))?,
                    output: v.name.clone(),
                },
                (Role::Computed, false) => {
                    Source::Produced(v.name.clone().filter(|_| v.is_graph_output()))
                }
                (Role::Row, false) => {
                    if let Some(&(root, index)) = field_reads.get(&id) {
                        Source::Field { root, index }
                    } else {
                        let origins = origins.get_or_insert_with(|| projection::Origins::new(&ops));
                        let proof = projection::prove(g, id, shape, origins).ok_or_else(|| error(format!(
                        "{id:?} needs a graph input, an input field, an immutable FP32 Gather with public indices, an axis-preserving FP32 bias Add, or a proven FP32 projection with head split and transpose"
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
            ports.insert(
                id,
                Port {
                    shape,
                    source,
                    rank: declared.len(),
                },
            );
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
                    if let Some(id) = write.control() {
                        indices.insert(id, IndexPort::new(g, id, write)?);
                    }
                    for id in step {
                        add(id, DataType::Float32, Role::Row)?;
                    }
                    if let KvSource::Tensors(pair) = next {
                        for id in pair {
                            add(id, DataType::Float32, Role::Computed)?;
                        }
                    }
                }
                KvOp::Read { outputs, .. } => {
                    for id in outputs {
                        add(id, DataType::Float32, Role::Computed)?;
                    }
                }
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    alignment,
                    scores,
                    output,
                    ..
                } => {
                    add(query, DataType::Float32, Role::Row)?;
                    if let Some(id) = alignment.lengths() {
                        add(id, DataType::Int64, Role::Lengths)?;
                    }
                    if let Some(mask) = mask {
                        let dtype = match g.value(mask).tensor_dtype() {
                            Some(t @ (DataType::Bool | DataType::Float32)) => t,
                            _ => {
                                return Err(error(format!(
                                    "KVAttention mask {mask:?} requires Boolean visibility or FP32 additive bias"
                                )));
                            }
                        };
                        let rule = if let Some((keys, term, proof, visible)) =
                            projection::coordinates(g, mask, query, field_reads)
                        {
                            add(keys, DataType::Int32, Role::Coordinates(proof))?;
                            Some(projection::ScoreRule {
                                term: projection::ScoreTerm::Positions(keys, term),
                                visible,
                            })
                        } else if let Some(rule) = projection::broadcast(g, mask, query, state) {
                            Some(rule)
                        } else if dtype == DataType::Bool {
                            projection::index_predicate(g, mask, state, query)
                        } else if g.value(mask).is_graph_input() {
                            None
                        } else {
                            Some(projection::per_key(g, mask, state).ok_or_else(|| error(format!(
                                "KVAttention bias {mask:?} must follow the key axis of {state:?}, use a public FP32 bias, Expand to the live query and key axes, Where(visibility, 0, -inf), aligned position coordinates or derive the range from this version with optional Where(visibility, bias, -inf)"
                            )))?)
                        };
                        if let Some(rule) = rule {
                            if let Some(input) = rule.operand() {
                                let dtype = match rule.term {
                                    projection::ScoreTerm::Broadcast(..) => {
                                        g.value(input).tensor_dtype().ok_or_else(|| {
                                            error(format!("declare the mask dtype for {input:?}"))
                                        })?
                                    }
                                    _ => DataType::Bool,
                                };
                                add(input, dtype, Role::Mask)?;
                            }
                            add(mask, dtype, Role::ScoreRule(rule))?;
                        } else {
                            add(mask, dtype, Role::Mask)?;
                        }
                    }
                    add(output, DataType::Float32, Role::Computed)?;
                    if let Some((id, _)) = scores {
                        add(id, DataType::Float32, Role::Computed)?;
                    }
                }
            }
        }
        let plan = Self {
            effects: KvEffects::resolve(ops)?,
            requirements: Box::default(),
            ports,
            indices,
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
        !self.indices.is_empty()
            || self.ports.values().any(|p| match &p.source {
                Source::Lengths(_) => true,
                Source::Feed { dtype, .. } => *dtype == DataType::Bool,
                Source::Projected { proof, .. } => proof.binding(&p.shape).1 == DataType::Bool,
                _ => false,
            })
    }

    /// Both histories and fixed banks require the full supplied tensor. An unrelated feedback slot may use separate capacity and length.
    pub fn imports_history(&self, input: &str) -> bool {
        self.source_operations().any(|op| match op {
            KvOp::Import {
                state: KvSource::Tensors(pair),
                ..
            } => pair.iter().any(
                |id| matches!(&self.ports[id].source, Source::Feed { name, .. } if name == input),
            ),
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
                        Source::Feed { name, .. } => name.as_str(),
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
                KvOp::Attention { .. } | KvOp::Read { .. } => {}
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
    /// logical successor, including intermediate and sibling writes.
    /// For tensor plans, provide histories by the K port of each input pair.
    /// Successors use the same convention. The raw tensor API is [Self::bind].
    /// Symbols already bound by other inputs belong to this same source graph.
    pub fn bind_successors<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        histories: impl Fn(ValueId) -> Option<KvHistory>,
        fields: impl Fn(ValueId, usize) -> Option<Binding<'a>>,
        symbols: HashMap<crate::SymbolId, usize>,
    ) -> Result<BoundKvTransitions, String> {
        let mut outputs = HashMap::new();
        let row_counts = self.check(
            inputs,
            histories,
            fields,
            Boundary::Invocation,
            symbols,
            |id, history| {
                outputs.insert(id, history);
            },
        )?;
        Ok(BoundKvTransitions {
            successors: outputs,
            row_counts,
        })
    }

    pub(super) fn check<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        histories: impl Fn(ValueId) -> Option<KvHistory>,
        fields: impl Fn(ValueId, usize) -> Option<Binding<'a>>,
        boundary: Boundary<'_>,
        mut symbols: HashMap<crate::SymbolId, usize>,
        mut successor: impl FnMut(ValueId, KvHistory),
    ) -> Result<Option<KvRowCounts>, String> {
        let bound = !matches!(boundary, Boundary::Static);
        let mut common = None;
        let mut uniform = true;
        let mut observe = |axes: [Option<usize>; 4]| {
            if let [Some(1), _, Some(count), _] = axes {
                uniform &= *common.get_or_insert(count) == count;
            } else {
                uniform = false;
            }
        };
        type Shape = [Option<usize>; 4];
        let mut facts = HashMap::new();
        let mut controls = HashMap::new();
        let mut checked_masks = HashSet::new();
        // A symbolic broadcast axis may be one or the consumer extent.
        // Intersect these alternatives before checking any exact symbol
        // assignments. The first reader must not bind every sibling.
        let mut broadcasts = (!bound).then(HashMap::new);
        // An invocation supplies retained histories instead of tensor feeds.
        // Bind both original declarations before resolving dependent symbols.
        let paired = matches!(boundary, Boundary::Invocation) && self.has_tensor_history();
        if paired {
            for op in self.source_operations() {
                let KvOp::Import {
                    state: KvSource::Tensors([k, v]),
                    ..
                } = op
                else {
                    continue;
                };
                let h = histories(k).ok_or_else(|| {
                    error(format!("missing history for tensor pair {k:?}, {v:?}"))
                })?;
                for (id, width) in [(k, h.key_width), (v, h.value_width)] {
                    let shape = [h.batch, h.heads, h.length, width].map(Some);
                    verify(id, &self.ports[&id], shape, &mut symbols)?;
                    facts.insert(id, shape);
                }
            }
        }
        for (&id, p) in &self.ports {
            if paired && facts.contains_key(&id) {
                continue;
            }
            let mut shape = p.shape.map(Dim::as_static);
            if bound {
                let (name, dtype, declared): (&str, _, &[Dim]) = match &p.source {
                    Source::Lengths(name) => (name, DataType::Int64, &p.shape[..1]),
                    Source::Feed { name, dtype } => {
                        let declared = if matches!(boundary, Boundary::Rows(_)) {
                            p.shape.as_slice()
                        } else {
                            &p.shape[4 - p.rank..]
                        };
                        (name, *dtype, declared)
                    }
                    // The same operand is checked twice. At the graph boundary
                    // prove the source axes. At the kernel boundary bind the
                    // actual projected row under its own SSA name.
                    Source::Coordinates(info) if matches!(boundary, Boundary::Rows(_)) => (
                        info.output.as_deref().ok_or_else(|| {
                            error(format!("unnamed coordinate projection {id:?}"))
                        })?,
                        DataType::Int32,
                        p.shape.as_slice(),
                    ),
                    Source::Coordinates(info) => {
                        let actual = info.bind(&inputs, &fields, &mut symbols)?;
                        verify(id, p, actual, &mut symbols)?;
                        facts.insert(id, actual);
                        continue;
                    }
                    Source::Projected { output, proof }
                        if matches!(boundary, Boundary::Rows(_)) =>
                    {
                        (
                            output.as_deref().ok_or_else(|| {
                                error(format!(
                                    "unnamed projected row {id:?}, preserve its SSA name"
                                ))
                            })?,
                            proof.output_dtype(),
                            p.shape.as_slice(),
                        )
                    }
                    Source::Projected { proof, .. } => proof.binding(&p.shape),
                    Source::Field { .. } => ("bundle field", DataType::Float32, p.shape.as_slice()),
                    Source::Produced(_) | Source::ScoreRule(_) => {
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
                // Only a checked row range binding proves Boolean contents
                // without bytes. Keep dtype, axis and symbol checks above
                // and the per-reader broadcast checks below.
                let ranged = dtype == DataType::Bool
                    && feed.data.is_none()
                    && matches!(boundary, Boundary::Rows(masks) if masks.iter().any(|(n, m)|
                        *n == name && matches!(m, KvRowMask::Ranges(_))));
                if (dtype == DataType::Bool && !ranged) || matches!(p.source, Source::Lengths(_)) {
                    controls.insert(
                        id,
                        (
                            name,
                            feed.data.ok_or_else(|| {
                                if dtype == DataType::Bool {
                                    error(format!("mask {name:?} needs readable Boolean data"))
                                } else {
                                    error(format!(
                                        "nonpad_kv_seqlen {name:?} needs readable INT64 data"
                                    ))
                                }
                            })?,
                        ),
                    );
                }
            }
            facts.insert(id, shape);
        }
        let agree = |a: Option<usize>, b: Option<usize>| a.is_none() || b.is_none() || a == b;
        let pair = |ids: Pair, facts: &HashMap<ValueId, Shape>| -> Result<(Shape, Shape), String> {
            let (mut k, mut v) = (facts[&ids[0]], facts[&ids[1]]);
            if !(0..3).all(|i| agree(k[i], v[i]))
                || [k[0], v[0], k[1], v[1], k[3], v[3]].contains(&Some(0))
            {
                return Err(error(format!(
                    "K/V {ids:?} require equal B,H,L and positive B,H,D,Dv; got {k:?}, {v:?}"
                )));
            }
            // Either lane can prove a shared axis before binding. Keep
            // feature widths independent and both port declarations intact.
            if !bound {
                for axis in 0..3 {
                    k[axis] = k[axis].or(v[axis]);
                    v[axis] = k[axis];
                }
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
                    if matches!(write, KvWrite::Append) {
                        observe(nk);
                    }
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
                            let index = &self.indices[&id];
                            if !agree(k[2], Some(capacity)) || !agree(v[2], Some(capacity)) {
                                return Err(error(format!(
                                    "KVUpdate {next:?} requires a full bank of {capacity} rows"
                                )));
                            }
                            index.check_shape(k[0], nk[2], &mut symbols)?;
                            if bound {
                                let (Some(batch), Some(rows)) = (k[0], nk[2]) else {
                                    return Err(error(format!(
                                        "unresolved KVUpdate geometry for {next:?}"
                                    )));
                                };
                                index.bind(inputs(&index.name), write, batch, rows, capacity)?;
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
                    if matches!(boundary, Boundary::Invocation) {
                        let id = self.source(next).anchor();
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
                KvOp::Read {
                    state,
                    outputs: [key, value],
                } => {
                    let (_, k, v) = versions[state.index()];
                    pair([key, value], &facts)?;
                    for (id, expected) in [(key, k), (value, v)] {
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                    }
                }
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    alignment,
                    scores,
                    output,
                    ..
                } => {
                    let (_, k, v) = versions[state.index()];
                    let q = facts[&query];
                    observe(q);
                    if let Some(id) = alignment.lengths() {
                        let batch = facts[&id][0];
                        if !agree(batch, k[0]) || !agree(batch, q[0]) {
                            return Err(error(format!(
                                "nonpad_kv_seqlen {id:?} must supply one length per KV batch lane, got {batch:?} for Q {q:?} and K {k:?}"
                            )));
                        }
                        if let Some(&(name, bytes)) = controls.get(&id) {
                            let (lanes, extra) = bytes.as_chunks::<8>();
                            if !extra.is_empty() || Some(lanes.len()) != batch {
                                return Err(error(format!(
                                    "nonpad_kv_seqlen {name:?} requires one INT64 per lane for batch {batch:?}, got {} bytes",
                                    bytes.len()
                                )));
                            }
                            for (lane, &raw) in lanes.iter().enumerate() {
                                let n = i64::from_le_bytes(raw);
                                if n < 0 || k[2].is_some_and(|keys| n as u64 > keys as u64) {
                                    return Err(error(format!(
                                        "nonpad_kv_seqlen {name:?} lane {lane} is {n}, supply a length from zero through the observed KV extent {:?}",
                                        k[2]
                                    )));
                                }
                            }
                        }
                    }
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
                    if let Some((id, _)) = scores {
                        verify(id, &self.ports[&id], [q[0], q[1], q[2], k[2]], &mut symbols)?;
                    }
                    if let Some(projection::ScoreTerm::Positions(keys, _)) =
                        mask.and_then(|id| self.score_rule(id)).map(|r| r.term)
                    {
                        let coords = facts[&keys];
                        if !agree(coords[0], q[0])
                            || !agree(coords[3], k[2])
                            || matches!((q[2],k[2]),(Some(u),Some(l)) if u>l)
                        {
                            return Err(error(format!(
                                "coordinate history {keys:?} {coords:?} must cover the full KV version {k:?} and end with query rows {q:?}"
                            )));
                        }
                    }
                    // Check the compact operand and the authored result
                    // separately. Only leading singleton axes can broadcast.
                    let rule = mask.and_then(|id| self.score_rule(id));
                    let keep = rule.and_then(|r| r.operand());
                    let target = rule.and_then(|r| match r.term {
                        projection::ScoreTerm::Broadcast(_, target) => Some(target),
                        _ => None,
                    });
                    let scalar = mask.is_some_and(|id| self.scalar_score(id));
                    for id in keep.into_iter().chain(mask) {
                        // A scalar has no key axis. Repeating an existing
                        // key axis still requires an explicit expansion.
                        let supplied = if keep.is_some() && Some(id) == mask {
                            self.ports[&id].shape.map(|dim| match dim {
                                Dim::Static(n) => Some(n),
                                Dim::Symbolic(s) => symbols.get(&s).copied(),
                            })
                        } else {
                            facts[&id]
                        };
                        let mut expected = [q[0], q[1], q[2], k[2]];
                        let grid = if let Some(projection::BroadcastTarget::LiveGrid {
                            expanded,
                            shape,
                        }) = target
                            && Some(id) == mask
                        {
                            if expanded != id {
                                verify_axes(expanded, shape, expected, &mut symbols)?;
                            }
                            true
                        } else {
                            false
                        };
                        let repeat = scalar
                            || (Some(id) == keep && target.is_some_and(|t| t.repeats_keys()));
                        if !grid {
                            for (i, axis) in expected.iter_mut().enumerate() {
                                if i == 3 && !repeat {
                                    continue;
                                }
                                if supplied[i] == Some(1) {
                                    *axis = Some(1);
                                } else if let Some(broadcasts) = &mut broadcasts
                                    && supplied[i].is_none()
                                    && let Some(extent) = *axis
                                    && let Dim::Symbolic(symbol) = self.ports[&id].shape[i]
                                {
                                    let (_, _, allowed) =
                                        broadcasts.entry(symbol).or_insert((id, i, extent));
                                    if *allowed != extent {
                                        *allowed = 1;
                                    }
                                    *axis = None;
                                }
                            }
                        }
                        if matches!(
                            self.score_rule(id).map(|rule| rule.term),
                            Some(
                                projection::ScoreTerm::SameChunk(_)
                                    | projection::ScoreTerm::BidirectionalPrefix(_)
                            )
                        ) {
                            // Membership always spans every query. Only the
                            // optional visibility can widen batch and heads.
                            let axes = keep.map(|id| facts[&id]).unwrap_or([Some(1); 4]);
                            expected = [axes[0], axes[1], q[2], k[2]];
                        }
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                        if let Some(&(name, mask)) = controls.get(&id)
                            && checked_masks.insert(id)
                        {
                            let Some(width) = k[2] else {
                                return Err(error("unresolved mask extent"));
                            };
                            if !facts[&id].iter().zip(expected).all(|(&a, b)| a == b)
                                || expected
                                    .into_iter()
                                    .try_fold(1usize, |n, v| n.checked_mul(v?))
                                    != Some(mask.len())
                                || mask.iter().any(|&x| x > 1)
                            {
                                return Err(error(format!(
                                    "KVAttention mask {name:?} ({id:?}) requires Boolean data for shape {:?} with L={width}, got {} bytes. Supply only 0 or 1",
                                    &expected.map(Option::unwrap_or_default)
                                        [4 - self.ports[&id].rank..],
                                    mask.len()
                                )));
                            }
                        }
                    }
                }
            }
        }
        for (symbol, (id, axis, allowed)) in broadcasts.into_iter().flatten() {
            if let Some(&actual) = symbols.get(&symbol)
                && actual != 1
                && actual != allowed
            {
                let choices = if allowed == 1 {
                    "1".to_owned()
                } else {
                    format!("1 or {allowed}")
                };
                return Err(error(format!(
                    "mask {id:?} axis {axis} cannot broadcast extent {actual}, supply {choices} for the shared dimension"
                )));
            }
        }
        if uniform {
            return Ok(common
                .and_then(NonZeroUsize::new)
                .map(|n| KvRowCounts(RowGeometry::Uniform(n))));
        }
        // Only invocation dispatch consumes this proof. Resolve heterogeneous
        // widths from already checked operands before any store is touched.
        if !matches!(boundary, Boundary::Invocation) {
            return Ok(None);
        }
        let mut counts = HashMap::new();
        for operand in self.row_operands() {
            let [Some(1), Some(h), Some(n), Some(d)] = facts[&operand] else {
                return Ok(None);
            };
            if n == 0 {
                return Ok(None);
            }
            counts.insert(operand, [1, h, n, d]);
        }
        Ok(Some(KvRowCounts(RowGeometry::ByOperand(counts))))
    }
}

fn verify(
    id: ValueId,
    port: &Port,
    expected: [Option<usize>; 4],
    symbols: &mut HashMap<crate::SymbolId, usize>,
) -> Result<(), String> {
    verify_axes(id, port.shape, expected, symbols)
}

fn verify_axes(
    id: ValueId,
    shape: [Dim; 4],
    expected: [Option<usize>; 4],
    symbols: &mut HashMap<crate::SymbolId, usize>,
) -> Result<(), String> {
    for (axis, extent) in expected.into_iter().enumerate() {
        let Some(extent) = extent else { continue };
        let declared = match shape[axis] {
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

impl projection::Coordinates {
    fn bind<'a>(
        &self,
        inputs: &impl Fn(&str) -> Option<Binding<'a>>,
        fields: &impl Fn(ValueId, usize) -> Option<Binding<'a>>,
        symbols: &mut HashMap<crate::SymbolId, usize>,
    ) -> Result<[Option<usize>; 4], String> {
        let mut length = 0usize;
        let mut batch = None;
        for (source, shape) in &self.feeds {
            let feed = match source {
                projection::CoordinateSource::Input(name) => inputs(name),
                projection::CoordinateSource::Field(root, index) => fields(*root, *index),
            }
            .ok_or_else(|| error(format!("missing coordinates {source:?}")))?;
            let [b, n] = *feed.shape else {
                return Err(error(format!("coordinates {source:?} require rank two")));
            };
            if feed.dtype != DataType::Int32
                || !shape.iter().zip([b, n]).all(|(&dim, v)| match dim {
                    Dim::Static(d) => d == v,
                    Dim::Symbolic(s) => *symbols.entry(s).or_insert(v) == v,
                })
            {
                return Err(error(format!(
                    "coordinates {source:?} require INT32 {shape:?}, got {:?} {:?}",
                    feed.dtype, feed.shape
                )));
            }
            batch = Some(b);
            length = length
                .checked_add(n)
                .ok_or_else(|| error("coordinate length overflow"))?;
        }
        Ok([batch, Some(1), Some(1), Some(length)])
    }
}
