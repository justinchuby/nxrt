//! Single-lane reads, functional appends, or both at one history version.
mod group;
mod mask;
pub use mask::{KvMaskKeys, KvPositionRule, KvRowMask, KvScore, KvScoreKind};
use mask::{RowTerm, ScoreSource};
mod schedule;
pub use schedule::KvRowWave;
mod stage;
mod wiring;
use super::*;
pub use stage::KvTensorStage;
use std::{num::NonZeroUsize, sync::Arc};
pub use wiring::{KvRowField, KvRowOperand, KvRowPartition, KvRowWiring};

/// Named, contiguous inputs for a row program. Preserve the original mask
/// axes even when the flattened size also fits a different broadcast.
#[derive(Clone, Copy)]
pub struct KvRowInputs<'a> {
    pub rows: &'a [(&'a str, &'a [f32])],
    pub masks: &'a [(&'a str, KvRowMask<'a>)],
}

impl<'a> KvRowInputs<'a> {
    pub fn unmasked(rows: &'a [(&'a str, &'a [f32])]) -> Self {
        Self { rows, masks: &[] }
    }
}

enum History {
    Native(ValueId),
    Tensors([String; 2]),
}

struct Reader {
    query: String,
    valid_lengths: Option<String>,
    score_source: Option<ValueId>,
    score: ScoreSource,
    shared_score_rows: bool,
    log_normalizer: bool,
    options: KvAttentionOptions,
}

/// Requirements of one reader, including observable reductions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvReaderOptions {
    pub attention: KvAttentionOptions,
    /// The caller supplies this reader's key limit and alignment at dispatch.
    pub external_lengths: bool,
    pub score: Option<KvScoreKind>,
    /// The score operand broadcasts across query positions before
    /// applying attention windows. A symbolic query extent is not proof.
    pub shared_score_rows: bool,
    /// Emit [1,Hq,U,1] logsumexp over masked scores after this context.
    pub log_normalizer: bool,
}

/// One reader of the observed version. Several readers may share a mask.
#[derive(Clone, Copy)]
pub struct KvQueryRow<'a> {
    pub values: &'a [f32],
    /// Valid chronological prefix for this reader. Keep score strides and
    /// the store extent physical even when this prefix is shorter or empty.
    pub valid_keys: usize,
    pub options: KvAttentionOptions,
    pub score: KvScore<'a>,
    pub log_normalizer: bool,
}

/// A proven whole region. Inputs are FP32 rows and optional score operands, with the
/// past pair supplied by a single logical history. No provider, store or
/// request identity is involved in this proof.
pub struct KvRowRegion {
    plan: Arc<KvPlan>,
    nodes: Vec<NodeId>,
    past: History,
    step: Option<[String; 2]>,
    queries: Vec<Reader>,
    row_inputs: usize,
    mask_inputs: usize,
    heads: usize,
    fields: Vec<KvRowField>,
    dynamic: bool,
    required_rows: Option<NonZeroUsize>,
}

/// Only tensor readers proven by recognition can own the extent nodes.
/// Collect in reader order so shared lengths enter a region exactly once.
fn reader_extents(g: &Graph, contexts: &[ValueId]) -> Vec<NodeId> {
    let mut seen = HashSet::new();
    contexts
        .iter()
        .filter_map(|&id| {
            let n = g.node(g.value(id).producer()?);
            if n.op_type != "Attention" || n.inputs().len() != 7 {
                return None;
            }
            recognize::full_lengths(g, n)
        })
        .flatten()
        .filter(|&id| seen.insert(id))
        .collect()
}

impl KvRowRegion {
    /// Probe an external tensor graph with an explicit caller binding.
    pub fn probe(g: &Graph, binding: KvBinding) -> Option<Self> {
        Self::closed(g, Arc::new(recognize_kv(g, &[binding])?))
    }

    /// Validate graph-level state before offering the original region to an EP.
    pub fn native(g: &Graph, input: NativeKvInput) -> Result<Option<Self>, String> {
        Ok(Self::admitted(g, &inspect_native(g, &[input])?))
    }

    pub(super) fn admitted(g: &Graph, plan: &NativeStatePlan) -> Option<Self> {
        if !plan.bundle_ops().is_empty() {
            return None;
        }
        Self::closed(g, plan.kv.clone()?)
    }

    fn closed(g: &Graph, plan: Arc<KvPlan>) -> Option<Self> {
        // Auxiliary score reductions require the invocation partition's proof.
        if !g.initializers().is_empty()
            || plan.operations().iter().any(|op| {
                matches!(
                    op,
                    KvOp::Attention {
                        scores: Some(_),
                        ..
                    }
                )
            })
        {
            return None;
        }
        Self::prove(
            g,
            plan,
            g.inputs(),
            g.outputs(),
            g.topological_order().ok()?,
            Vec::new(),
            0,
        )
        // Standalone step callers have no store negotiation. Fixed chunks
        // are offered through the invocation partition only.
        .filter(|r| r.required_rows.is_none_or(|n| n.get() == 1))
    }

    fn prove(
        g: &Graph,
        plan: Arc<KvPlan>,
        inputs: &[ValueId],
        outputs: &[ValueId],
        nodes: Vec<NodeId>,
        fields: Vec<KvRowField>,
        rule_nodes: usize,
    ) -> Option<Self> {
        let mut dynamic = false;
        let mut required_rows = None;
        let [KvOp::Import { state: root, .. }, tail @ ..] = plan.operations() else {
            return None;
        };
        let source = plan.source(*root);
        let past = source.ports();
        let (observed, step, reads) = match tail {
            [
                KvOp::Update {
                    write: KvWrite::Append,
                    past,
                    step,
                    next,
                },
                reads @ ..,
            ] if past == root => (next, Some(step), reads),
            [KvOp::Attention { .. } | KvOp::Read { .. }, ..] => (root, None, tail),
            _ => return None,
        };
        let successor = step.map(|_| plan.source(*observed));
        let exports = successor.as_ref().map_or(&[][..], KvSource::ports);
        let mut readers = 0;
        for op in reads {
            match op {
                KvOp::Read { state, .. } if state == observed && rule_nodes != 0 => (),
                KvOp::Attention { .. } => readers += 1,
                _ => return None,
            }
        }
        // A write alone is observable through its exported successor.
        // A borrow still needs a real reader. Never elide a KVRead.
        if (readers == 0 && (step.is_none() || !reads.is_empty()))
            || !g.sparse_initializers().is_empty()
            || outputs.len() != readers + exports.len()
            || !outputs.ends_with(exports)
        {
            return None;
        }
        let name = |id: ValueId| g.value(id).name.clone();
        // Dynamic dimensions are checked again against the concrete row
        // geometry at bind time. Decline already incompatible static geometry.
        let mut mask_ports = reads
            .iter()
            .filter_map(|op| match op {
                KvOp::Attention { mask: Some(id), .. } => Some(*id),
                _ => None,
            })
            .flat_map(|id| plan.score_inputs(id))
            .collect::<HashSet<_>>();
        mask_ports.extend(reads.iter().filter_map(|op| match op {
            KvOp::Attention { valid_lengths, .. } => *valid_lengths,
            _ => None,
        }));
        // Bind each immutable SSA value once even when Q, K and V share
        // it. History and score operands use different binding contracts.
        let mut row_ports = reads
            .iter()
            .filter_map(|op| match op {
                KvOp::Attention { query, .. } => Some(*query),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let mut widths = [None, None];
        for &input in inputs {
            if matches!(source,KvSource::Native(id) if input == id) {
                continue;
            }
            let dims = plan.operand_axes(input)?;
            if dims[0].as_static().is_some_and(|n| n != 1) {
                return None;
            }
            // A key-padding row can be shared by an arbitrary number of
            // queries. Only Q/K/V operands constrain the dispatch width.
            if mask_ports.contains(&input) {
                continue;
            }
            if !past.contains(&input)
                && let Some(n) = dims[2].as_static()
            {
                let n = NonZeroUsize::new(n)?;
                if *required_rows.get_or_insert(n) != n {
                    return None;
                }
            }
            dynamic |= !dims[0].is_static() || (!past.contains(&input) && !dims[2].is_static());
            // Check every role of an aliased row. A query or key that is
            // also a value constrains both feature widths.
            let roles = [
                row_ports.contains(&input)
                    || past.first() == Some(&input)
                    || step.is_some_and(|s| input == s[0]),
                past.get(1) == Some(&input) || step.is_some_and(|s| input == s[1]),
            ];
            for (used, width) in roles.into_iter().zip(&mut widths) {
                if used
                    && let Some(d) = dims[3].as_static()
                    && *width.get_or_insert(d) != d
                {
                    return None;
                }
            }
        }
        let mut queries = Vec::with_capacity(readers);
        let mut heads = None;
        if let Some(pair) = step {
            row_ports.extend(pair);
        }
        if row_ports
            .iter()
            .any(|id| !inputs.contains(id) || past.contains(id) || mask_ports.contains(id))
        {
            return None;
        }
        for &output in &outputs[..readers] {
            let (query, mask, valid_lengths, options, log_normalizer) =
                reads.iter().find_map(|op| match op {
                    KvOp::Attention {
                        state,
                        query,
                        mask,
                        valid_lengths,
                        options,
                        scores,
                        output: y,
                    } if state == observed && *y == output => {
                        Some((*query, *mask, *valid_lengths, *options, scores.is_some()))
                    }
                    _ => None,
                })?;
            let h = g.value(query).tensor_shape()?[1].as_static()?;
            let score = ScoreSource::prove(g, &plan, mask, inputs, h)?;
            if *heads.get_or_insert(h) != h {
                return None;
            }
            queries.push(Reader {
                query: name(query)?,
                valid_lengths: match valid_lengths {
                    Some(id) => Some(name(id)?),
                    None => None,
                },
                score_source: mask,
                shared_score_rows: mask.is_none_or(|id| {
                    // Coordinate and chunk predicates depend on the query
                    // even when the key validity input is shared.
                    let visible = match plan.score_rule(id) {
                        Some(rule)
                            if matches!(
                                rule.term,
                                projection::ScoreTerm::Linear(_)
                                    | projection::ScoreTerm::Broadcast(..)
                            ) =>
                        {
                            rule.operand()
                        }
                        Some(_) => return false,
                        None => Some(id),
                    };
                    visible.is_none_or(|id| {
                        plan.operand_axes(id)
                            .is_some_and(|shape| shape[2].as_static() == Some(1))
                    })
                }),
                log_normalizer,
                options,
                score,
            });
        }
        // No other computation, captures, extra inputs or observable results.
        let append_nodes = match successor {
            None => 0,
            Some(KvSource::Native(_)) => 1,
            Some(KvSource::Tensors([k, v])) if g.value(k).producer() == g.value(v).producer() => 0,
            Some(KvSource::Tensors(_)) => 2,
        };
        let extents = reader_extents(g, &outputs[..readers]);
        let reductions = queries
            .iter()
            .filter(|reader| reader.log_normalizer)
            .count();
        if nodes.len() != append_nodes + readers + extents.len() + rule_nodes + reductions
            || inputs.len() != past.len() + row_ports.len() + mask_ports.len()
        {
            return None;
        }
        let step = match step {
            Some([k, v]) => Some([name(*k)?, name(*v)?]),
            None => None,
        };
        let past = match source {
            KvSource::Tensors([k, v]) => History::Tensors([name(k)?, name(v)?]),
            KvSource::Native(id) => History::Native(id),
        };
        Some(Self {
            nodes,
            fields,
            dynamic,
            required_rows,
            plan,
            past,
            step,
            queries,
            row_inputs: row_ports.len(),
            mask_inputs: mask_ports.len(),
            heads: heads.unwrap_or(0),
        })
    }

    /// Incoming fields to borrow in addition to public tensor inputs.
    pub fn fields(&self) -> &[KvRowField] {
        &self.fields
    }

    /// A static query or update constrains the direct path even if the other
    /// row operands are dynamic. Never impose this on a tensor fallback.
    pub fn required_rows(&self) -> Option<NonZeroUsize> {
        self.required_rows
    }

    /// A larger batch or nonuniform step may require a tensor projection.
    pub fn dynamic_rows(&self) -> bool {
        self.dynamic
    }

    /// A read-only region has no new K/V operands and no successor.
    pub fn appends(&self) -> bool {
        self.step.is_some()
    }

    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
    pub fn plan(&self) -> &KvPlan {
        &self.plan
    }
    /// Zero for an append without readers. No query shape is bound in that case.
    pub fn query_heads(&self) -> usize {
        self.heads
    }
    pub fn readers(&self) -> usize {
        self.queries.len()
    }

    /// Logical query sources in context output order. Equal names in a
    /// region denote one binding even when the readers use different rules.
    pub fn reader_queries(&self) -> impl Iterator<Item = &str> + '_ {
        self.queries.iter().map(|q| q.query.as_str())
    }

    /// Original mask or bias edge in context output order. Compare IDs
    /// only within this region. The edge identifies the complete score
    /// operand before each reader's own window, scale and softcap.
    pub fn reader_score_sources(&self) -> impl Iterator<Item = Option<ValueId>> + '_ {
        self.queries.iter().map(|q| q.score_source)
    }

    /// Length controls in context order. Equal sources in this region
    /// share a binding. None denotes the full observed version.
    pub fn reader_length_sources(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        self.queries.iter().map(|q| q.valid_lengths.as_deref())
    }

    /// One requirement per context output. A provider must implement the
    /// complete set, including any reduced score outputs.
    pub fn reader_options(&self) -> impl Iterator<Item = KvReaderOptions> + '_ {
        self.queries.iter().map(|q| KvReaderOptions {
            attention: q.options,
            external_lengths: q.valid_lengths.is_some(),
            score: q.score.kind(),
            shared_score_rows: q.shared_score_rows,
            log_normalizer: q.log_normalizer,
        })
    }

    /// Score operands and valid lengths are bound separately from Q/K/V.
    pub fn is_mask(&self, name: &str) -> bool {
        self.queries
            .iter()
            .any(|r| r.score.uses(name) || r.valid_lengths.as_deref() == Some(name))
    }

    pub fn mask_inputs(&self) -> usize {
        self.mask_inputs
    }

    fn row_shapes(&self, h: KvHistory, count: usize) -> ([[usize; 4]; 2], [usize; 4]) {
        let step = [h.key_width, h.value_width].map(|w| [1, h.heads, count, w]);
        (step, [1, self.heads, count, h.key_width])
    }

    /// Verify full axes before flattening an internal tensor. Equal element
    /// counts cannot distinguish a transposed head and feature dimension.
    pub fn operand_shape(
        &self,
        name: &str,
        history: KvHistory,
        count: NonZeroUsize,
    ) -> Option<[usize; 4]> {
        let (step, query) = self.row_shapes(history, count.get());
        if let Some(i) = self.step.iter().flatten().position(|n| n == name) {
            Some(step[i])
        } else {
            self.queries
                .iter()
                .any(|reader| reader.query == name)
                .then_some(query)
        }
    }

    /// Resolve the row ABI once before staging. Queries follow output order.
    pub fn bind<'a>(
        &'a self,
        prefix: usize,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
        inputs: KvRowInputs<'a>,
    ) -> Result<BoundKvRows<'a>, String> {
        if self.queries.iter().any(|q| q.log_normalizer) {
            return Err(error(
                "standalone KV steps return contexts only, use InvocationSession for log normalizers",
            ));
        }
        self.bind_chunk(
            KvHistory {
                batch: 1,
                heads: kv_heads,
                length: prefix,
                key_width,
                value_width,
            },
            NonZeroUsize::MIN,
            inputs,
        )
    }

    /// Bind one batch lane. The whole append precedes every read, including
    /// the first query. Visibility follows each graph reader's rules and optional mask.
    pub fn bind_chunk<'a>(
        &'a self,
        history: KvHistory,
        count: NonZeroUsize,
        inputs: KvRowInputs<'a>,
    ) -> Result<BoundKvRows<'a>, String> {
        let KvHistory {
            batch,
            heads: kv_heads,
            length: prefix,
            key_width,
            value_width,
        } = history;
        if batch != 1 {
            return Err(error(
                "KV row dispatch needs one batch lane, use tensor execution for larger batches",
            ));
        }
        let count = count.get();
        let past = [key_width, value_width].map(|width| [1, kv_heads, prefix, width]);
        let (step, query) = self.row_shapes(history, count);
        let context_len = self
            .heads
            .checked_mul(value_width)
            .and_then(|n| n.checked_mul(count))
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| {
                error("FP32 context row exceeds addressable size, reduce head count or value width")
            })?;
        if inputs.rows.len() != self.row_inputs || inputs.masks.len() != self.mask_inputs {
            return Err(error(format!(
                "supply {} distinct FP32 row inputs and {} score masks, received {} FP32 rows and {} masks",
                self.row_inputs,
                self.mask_inputs,
                inputs.rows.len(),
                inputs.masks.len()
            )));
        }
        let read_len = prefix
            .checked_add(if self.appends() { count } else { 0 })
            .ok_or_else(|| error("KV row length overflow, reduce prefix"))?;
        for &(name, mask) in inputs.masks {
            if !self.is_mask(name) {
                return Err(error(format!(
                    "unexpected mask {name:?}, supply each declared score input once"
                )));
            }
            mask.check(name, self.heads, count, read_len, || {
                self.queries.iter().filter(|r| r.score.uses(name)).all(|r| {
                    matches!(
                        r.score.kind(),
                        Some(
                            KvScoreKind::Visibility {
                                keys: KvMaskKeys::Singleton | KvMaskKeys::FullOrSingleton,
                                ..
                            } | KvScoreKind::Additive {
                                keys: KvMaskKeys::Singleton | KvMaskKeys::FullOrSingleton,
                                ..
                            }
                        )
                    )
                })
            })?;
        }
        let get = |name: &str| {
            inputs
                .rows
                .iter()
                .find_map(|&(n, data)| (n == name).then_some(data))
        };
        let mask_data = |name: &str| {
            inputs
                .masks
                .iter()
                .find_map(|(n, data)| (*n == name).then_some(data))
        };
        let tensor = |name: &str| {
            if let Some(mask) = mask_data(name) {
                return Some(mask.binding());
            }
            let shape = if let Some(i) = match &self.past {
                History::Tensors(names) => names.iter().position(|n| n == name),
                History::Native(_) => None,
            } {
                &past[i]
            } else {
                let shape = if let Some(i) = self.step.iter().flatten().position(|n| n == name) {
                    &step[i]
                } else {
                    &query
                };
                if get(name)?.len() != shape[1].checked_mul(shape[3])?.checked_mul(count)? {
                    return None;
                }
                shape
            };
            Some(Binding {
                dtype: DataType::Float32,
                shape,
                data: None,
            })
        };
        self.plan.check(
            tensor,
            |id| {
                matches!(self.past,History::Native(port) if port==id).then_some(KvHistory {
                    batch: 1,
                    heads: kv_heads,
                    length: prefix,
                    key_width,
                    value_width,
                })
            },
            |root, index| {
                let field = self
                    .fields
                    .iter()
                    .find(|f| f.root == root && f.index == index)?;
                tensor(&field.name)
            },
            plan::Boundary::Rows,
            HashMap::new(),
            |_, _| {},
        )?;
        let row =
            |name: &String| get(name).ok_or_else(|| error(format!("missing FP32 row {name:?}")));
        Ok(BoundKvRows {
            region: self,
            key_width,
            value_width,
            context_len,
            count,
            kv_heads,
            read_len,
            step: match &self.step {
                Some([k, v]) => Some([row(k)?, row(v)?]),
                None => None,
            },
            queries: self
                .queries
                .iter()
                .map(|reader| {
                    let score = match &reader.score {
                        ScoreSource::Plain => KvScore::Plain,
                        ScoreSource::Rule { term, visible, .. } => {
                            let visible = visible
                                .as_deref()
                                .map(|name| match mask_data(name) {
                                    Some(KvRowMask::Boolean(shape, data)) => Ok((*shape, *data)),
                                    _ => Err(error(format!(
                                        "supply Boolean visibility {name:?} for this score rule"
                                    ))),
                                })
                                .transpose()?;
                            match term {
                                RowTerm::Positions { name, rule } => {
                                    let Some(KvRowMask::Coordinates(_, keys)) = mask_data(name)
                                    else {
                                        return Err(error(format!(
                                            "supply INT32 coordinates {name:?}"
                                        )));
                                    };
                                    KvScore::Positions {
                                        keys,
                                        rule: rule.map(Box::as_ref),
                                        visible,
                                    }
                                }
                                RowTerm::Linear(slopes) => KvScore::Linear { slopes, visible },
                                RowTerm::SameChunk(size) => KvScore::SameChunk {
                                    size: *size,
                                    visible,
                                },
                            }
                        }
                        ScoreSource::Mask { name, .. } => {
                            KvScore::Mask(*mask_data(name).ok_or_else(|| {
                                error(format!(
                                    "missing score mask {name:?}, supply the declared mask"
                                ))
                            })?)
                        }
                    };
                    let valid_keys = match reader.valid_lengths.as_deref() {
                        None => read_len,
                        Some(name) => {
                            let Some(KvRowMask::ValidLength(raw)) = mask_data(name) else {
                                return Err(error(format!(
                                    "supply INT64 [1] nonpad_kv_seqlen {name:?}"
                                )));
                            };
                            // Already bounded by the plan against this exact version.
                            i64::from_le_bytes(**raw) as usize
                        }
                    };
                    Ok(KvQueryRow {
                        valid_keys,
                        values: row(&reader.query)?,
                        options: reader.options,
                        log_normalizer: reader.log_normalizer,
                        score,
                    })
                })
                .collect::<Result<_, String>>()?,
        })
    }
}

/// All slices borrow this invocation's checked inputs. Only the original
/// region can interpret its binding, even for another graph of equal shape.
pub struct BoundKvRows<'a> {
    region: &'a KvRowRegion,
    kv_heads: usize,
    key_width: usize,
    value_width: usize,
    context_len: usize,
    count: usize,
    read_len: usize,
    step: Option<[&'a [f32]; 2]>,
    queries: Vec<KvQueryRow<'a>>,
}
impl<'a> BoundKvRows<'a> {
    pub fn region(&self) -> &'a KvRowRegion {
        self.region
    }
    pub fn prefix(&self) -> usize {
        self.read_len - if self.step.is_some() { self.count } else { 0 }
    }
    /// Tokens per query head and per appended head, in head-major order.
    pub fn row_count(&self) -> usize {
        self.count
    }
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }
    pub fn key_width(&self) -> usize {
        self.key_width
    }
    pub fn value_width(&self) -> usize {
        self.value_width
    }
    /// Number of FP32 elements in one reader's output.
    pub fn context_len(&self) -> usize {
        self.context_len
    }
    /// FP32 result order shared by the kernel, completion validator and
    /// tensor wiring. The checked context extent bounds both products.
    pub fn output_shapes(&self) -> impl Iterator<Item = [usize; 4]> + '_ {
        let heads = self.region.query_heads();
        self.queries.iter().flat_map(move |reader| {
            std::iter::once([1, heads, self.count, self.value_width])
                .chain(reader.log_normalizer.then_some([1, heads, self.count, 1]))
        })
    }

    /// Physical row count of the observed version, before masking.
    pub fn read_len(&self) -> usize {
        self.read_len
    }
    /// The checked head-major K/V block for an append, absent on a borrow.
    pub fn step(&self) -> Option<[&'a [f32]; 2]> {
        self.step
    }
    pub fn queries(&self) -> &[KvQueryRow<'a>] {
        &self.queries
    }
}
