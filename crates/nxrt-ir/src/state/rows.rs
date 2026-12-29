//! Single-lane reads, functional appends, or both at one history version.
mod group;
mod mask;
pub use mask::{
    KvIndexRule, KvMaskKeys, KvPositionRule, KvRangeMask, KvRowMask, KvScore, KvScoreKind,
};
use mask::{RowTerm, ScoreSource};
mod schedule;
pub use schedule::KvRowWave;
mod stage;
mod wiring;
use super::*;
pub use stage::KvTensorStage;
use std::{num::NonZeroUsize, sync::Arc};
pub use wiring::{KvRowField, KvRowOperand, KvRowPartition, KvRowWiring};

/// Named rows and score inputs for a row program. Preserve the original mask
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

struct Append {
    ids: [ValueId; 2],
    names: [String; 2],
}

struct Reader {
    heads: usize,
    id: ValueId,
    query: String,
    alignment: KvAlignment,
    valid_lengths: Option<String>,
    score_source: Option<ValueId>,
    score: ScoreSource,
    score_rows: KvScoreRows,
    log_normalizer: bool,
    options: KvAttentionOptions,
}

/// A symbolic query extent never proves that two rows can share storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvScoreRows {
    /// The entire operand broadcasts over queries, or is absent.
    Shared,
    /// A coordinate or index rule varies, but its key validity row broadcasts.
    SharedVisibility,
    /// The complete operand may vary by query.
    PerQuery,
}

/// Requirements of one reader, including observable reductions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvReaderOptions {
    /// Static Hq of this reader. Each Hq must be a multiple of the history's Hkv.
    pub query_heads: usize,
    pub attention: KvAttentionOptions,
    pub alignment: KvAlignment,
    pub score: Option<KvScoreKind>,
    /// Broadcast proof before applying the reader window.
    pub score_rows: KvScoreRows,
    /// Emit [1,Hq,U,1] logsumexp over masked scores after this context.
    pub log_normalizer: bool,
}

/// One reader of the observed version. Several readers may share a mask.
#[derive(Clone, Copy)]
pub struct KvQueryRow<'a> {
    /// Group consecutive query heads by query_heads / kv_heads.
    pub query_heads: usize,
    pub values: &'a [f32],
    /// Query rows per head, independent of the append and other readers.
    pub count: usize,
    /// Checked number of FP32 elements in this reader's context.
    pub context_len: usize,
    /// Valid chronological prefix for this reader. Keep score strides and
    /// the store extent physical even when this prefix is shorter or empty.
    pub valid_keys: usize,
    /// First logical query position. Can be negative for a short prefix.
    pub query_start: i64,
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
    step: Option<Append>,
    queries: Vec<Reader>,
    row_inputs: usize,
    mask_inputs: usize,
    common_heads: Option<usize>,
    fields: Vec<KvRowField>,
    dynamic: bool,
}

/// The logical successor keeps the public IDs. For coverage we need the
/// actual writer, plus any shared Identity and length nodes exactly once.
fn row_helpers(
    g: &Graph,
    contexts: &[ValueId],
    successor: Option<KvSource>,
) -> (Vec<NodeId>, Option<KvSource>) {
    let mut seen = HashSet::new();
    let mut nodes = Vec::new();
    let mut visit = |id| {
        if seen.insert(id) {
            nodes.push(id);
        }
    };
    for &output in contexts {
        if let Some(id) = g.value(output).producer() {
            recognize::reader_helpers(g, g.node(id), &mut visit);
        }
    }
    let writer = successor.map(|source| match source {
        KvSource::Tensors(pair) => {
            let written = recognize::history_pair(g, pair, &mut visit);
            // Fused Attention already accounted for its past inputs above.
            if let Some((_, past, _, _)) = recognize::paired_write(g, written) {
                recognize::history_pair(g, past, &mut visit);
            }
            KvSource::Tensors(written)
        }
        native => native,
    });
    (nodes, writer)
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
        // A standalone call has no output rewiring stage. Require each
        // requested reduction directly after its context, then pass the
        // same context-only list to prove as the invocation partition.
        let mut reductions = HashMap::new();
        let mut constants = HashSet::new();
        for op in plan.operations() {
            if let KvOp::Attention {
                output,
                scores: Some((id, mode)),
                ..
            } = op
            {
                let (z, axis) = mode.log_normalizer(g, *id)?;
                constants.insert(axis);
                reductions.insert(*output, z);
            }
        }
        let mut contexts = Vec::new();
        let outputs = if reductions.is_empty() {
            g.outputs()
        } else {
            let mut ports = g.outputs().iter().copied();
            while let Some(port) = ports.next() {
                contexts.push(port);
                if let Some(z) = reductions.remove(&port)
                    && ports.next()? != z
                {
                    return None;
                }
            }
            if !reductions.is_empty() {
                return None;
            }
            &contexts
        };
        if constants.len() != g.initializers().len() {
            // Count only constants consumed by the proven length expression.
            for id in row_helpers(g, outputs, None).0 {
                constants.extend(
                    g.node(id)
                        .inputs()
                        .iter()
                        .flatten()
                        .copied()
                        .filter(|&v| immutable(g, v).is_some()),
                );
            }
            if constants.len() != g.initializers().len() {
                return None;
            }
        }
        Self::prove(
            g,
            plan,
            g.inputs(),
            outputs,
            g.topological_order().ok()?,
            Vec::new(),
            0,
        )
        // Standalone step callers have no store negotiation. Fixed chunks
        // are offered through the invocation partition only.
        .filter(|r| r.fixed_rows().all(|n| n.get() == 1))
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
        // Bind each immutable SSA value once even when Q, K and V share
        // it. History and score operands use different binding contracts.
        let mut row_ports = HashSet::new();
        let mut mask_ports = HashSet::new();
        let mut prefix_masks = HashMap::new();
        for op in reads {
            let KvOp::Attention {
                query,
                mask,
                alignment,
                options,
                ..
            } = op
            else {
                continue;
            };
            row_ports.insert(*query);
            mask_ports.extend(alignment.lengths());
            let Some(id) = *mask else { continue };
            mask_ports.extend(plan.score_inputs(id));
            if let Some(rule) = plan.score_rule(id)
                && matches!(rule.term, projection::ScoreTerm::BidirectionalPrefix(_))
            {
                // Without lookahead, k <= valid_len - remaining <= observed_len
                // - remaining. This implies (k < P || k <= q) even for q < 0.
                // Preserve padding and the original plan's input checks.
                let effective = prefix_masks.entry(id).or_insert(rule.visible);
                let window = options.visibility;
                if !alignment.end_aligned() || !window.excludes_future() {
                    // Keep one shared grid if any sibling needs lookahead.
                    *effective = Some(id);
                }
            }
        }
        // Dynamic dimensions are checked again against the concrete row
        // geometry at bind time. Decline already incompatible static geometry.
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
                NonZeroUsize::new(n)?;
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
            let (query, mask, alignment, options, log_normalizer) =
                reads.iter().find_map(|op| match op {
                    KvOp::Attention {
                        state,
                        query,
                        mask,
                        alignment,
                        options,
                        scores,
                        output: y,
                    } if state == observed && *y == output => {
                        Some((*query, *mask, *alignment, *options, scores.is_some()))
                    }
                    _ => None,
                })?;
            let h = g.value(query).tensor_shape()?[1].as_static()?;
            let mask = mask.and_then(|id| prefix_masks.get(&id).copied().unwrap_or(Some(id)));
            let score = ScoreSource::prove(g, &plan, mask, inputs, h)?;
            queries.push(Reader {
                heads: h,
                id: query,
                query: name(query)?,
                alignment,
                valid_lengths: match alignment.lengths() {
                    Some(id) => Some(name(id)?),
                    None => None,
                },
                score_source: mask,
                score_rows: mask.map_or(KvScoreRows::Shared, |id| {
                    let shared = |v| {
                        plan.operand_axes(v)
                            .is_some_and(|shape| shape[2].as_static() == Some(1))
                    };
                    let operand = match plan.score_rule(id) {
                        Some(rule)
                            if matches!(
                                rule.term,
                                projection::ScoreTerm::Linear(_)
                                    | projection::ScoreTerm::Broadcast(..)
                            ) =>
                        {
                            rule.operand()
                        }
                        Some(rule) => {
                            return if rule.visible.is_some_and(shared) {
                                KvScoreRows::SharedVisibility
                            } else {
                                KvScoreRows::PerQuery
                            };
                        }
                        None => Some(id),
                    };
                    if operand.is_none_or(shared) {
                        KvScoreRows::Shared
                    } else {
                        KvScoreRows::PerQuery
                    }
                }),
                log_normalizer,
                options,
                score,
            });
        }
        // No other computation, captures, extra inputs or observable results.
        let (helpers, writer) = row_helpers(g, &outputs[..readers], successor);
        let append_nodes = match writer {
            None => 0,
            Some(KvSource::Native(_)) => 1,
            Some(KvSource::Tensors([k, v])) if g.value(k).producer() == g.value(v).producer() => 0,
            Some(KvSource::Tensors(_)) => 2,
        };
        let reductions = queries
            .iter()
            .filter(|reader| reader.log_normalizer)
            .count();
        if nodes.len() != append_nodes + readers + helpers.len() + rule_nodes + reductions
            || inputs.len() != past.len() + row_ports.len() + mask_ports.len()
        {
            return None;
        }
        let step = match step {
            Some([k, v]) => Some(Append {
                ids: [*k, *v],
                names: [name(*k)?, name(*v)?],
            }),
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
            plan,
            past,
            step,
            common_heads: queries
                .first()
                .map(|q| q.heads)
                .filter(|&h| queries.iter().all(|q| q.heads == h)),
            queries,
            row_inputs: row_ports.len(),
            mask_inputs: mask_ports.len(),
        })
    }

    /// Incoming fields to borrow in addition to public tensor inputs.
    pub fn fields(&self) -> &[KvRowField] {
        &self.fields
    }

    /// Fixed extents constrain the corresponding operand only. A kernel
    /// with a single shared width must check every one before compilation.
    pub fn fixed_rows(&self) -> impl Iterator<Item = NonZeroUsize> + '_ {
        self.plan
            .row_operands()
            .filter_map(|id| NonZeroUsize::new(self.plan.operand_axes(id)?[2].as_static()?))
    }

    /// A larger batch or an unsupported chunk may require a tensor projection.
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
    pub fn readers(&self) -> usize {
        self.queries.len()
    }

    /// Exact observed key count when a tensor lane fixes it. All readers
    /// in a row region see one version. Binding verifies both lanes against
    /// the actual read extent, including the append for successor reads.
    pub fn fixed_read_len(&self) -> Option<NonZeroUsize> {
        let state = self.plan.operations().iter().find_map(|op| match op {
            KvOp::Attention { state, .. } => Some(*state),
            _ => None,
        })?;
        let KvSource::Tensors(pair) = self.plan.source(state) else {
            return None;
        };
        pair.into_iter()
            .find_map(|id| NonZeroUsize::new(self.plan.operand_axes(id)?[2].as_static()?))
    }

    /// Resolve each query independently. A fixed extent belongs to its
    /// own reader. Only symbolic axes use the requested specialization.
    pub fn reader_widths(&self, dynamic: NonZeroUsize) -> impl Iterator<Item = NonZeroUsize> + '_ {
        self.queries.iter().map(move |r| {
            self.plan
                .operand_axes(r.id)
                .and_then(|axes| axes[2].as_static())
                .and_then(NonZeroUsize::new)
                .unwrap_or(dynamic)
        })
    }

    /// Concrete Q axes for a read-only program. Keep the single-count
    /// representation for uniform readers. Binding still verifies all
    /// caller input sizes, shared symbols and masks against this plan.
    pub fn specialize_reads(
        &self,
        dynamic: NonZeroUsize,
        key_width: usize,
    ) -> Result<KvRowCounts, String> {
        if self.appends() || key_width == 0 {
            return Err(error(
                "query specialization needs a read-only region and positive key width, use bind_rows for an append",
            ));
        }
        let first = self
            .reader_widths(dynamic)
            .next()
            .ok_or_else(|| error("query specialization needs a reader"))?;
        if self.common_heads.is_some() && self.reader_widths(dynamic).all(|n| n == first) {
            return Ok(KvRowCounts(plan::RowGeometry::Uniform(first)));
        }
        let axes = self
            .queries
            .iter()
            .zip(self.reader_widths(dynamic))
            .map(|(r, n)| (r.id, [1, r.heads, n.get(), key_width]))
            .collect();
        Ok(KvRowCounts(plan::RowGeometry::ByOperand(axes)))
    }

    /// Logical query sources in context output order. Equal names in a
    /// region denote one binding even when the readers use different rules.
    pub fn reader_queries(&self) -> impl Iterator<Item = &str> + '_ {
        self.queries.iter().map(|q| q.query.as_str())
    }

    /// Effective mask or bias edge in context output order. Compare IDs
    /// only within this region. A prefix predicate implied by all consumers'
    /// windows is absent. Apply each reader's own window, scale and softcap.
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
            query_heads: q.heads,
            attention: q.options,
            alignment: q.alignment,
            score: q.score.kind(),
            score_rows: q.score_rows,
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

    /// Check every operand before dispatching the first region.
    pub fn accepts_counts(&self, counts: &KvRowCounts, chunks: bool) -> bool {
        self.plan
            .row_operands()
            .all(|id| counts.rows(id).is_some_and(|n| chunks || n == 1))
    }

    /// Verify full axes before flattening an internal tensor. Equal element
    /// counts cannot distinguish a transposed head and feature dimension.
    pub fn operand_shape(
        &self,
        name: &str,
        history: KvHistory,
        counts: &KvRowCounts,
    ) -> Option<[usize; 4]> {
        if let Some(Append { ids, names }) = &self.step
            && let Some(i) = names.iter().position(|n| n == name)
        {
            return Some([
                1,
                history.heads,
                counts.rows(ids[i])?,
                [history.key_width, history.value_width][i],
            ]);
        }
        let reader = self.queries.iter().find(|r| r.query == name)?;
        Some([1, reader.heads, counts.rows(reader.id)?, history.key_width])
    }

    /// Resolve a single row before staging. Each context is followed by
    /// its optional masked-score reduction, as in `output_shapes`.
    pub fn bind<'a>(
        &'a self,
        prefix: usize,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
        inputs: KvRowInputs<'a>,
    ) -> Result<BoundKvRows<'a>, String> {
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
        self.bind_rows(
            history,
            &KvRowCounts(plan::RowGeometry::Uniform(count)),
            inputs,
        )
    }

    /// Resolve each reader at its own query length over the complete history.
    pub fn bind_rows<'a>(
        &'a self,
        history: KvHistory,
        counts: &KvRowCounts,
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
        let appended = match &self.step {
            None => 0,
            Some(step) => match step.ids.map(|id| counts.rows(id)) {
                [Some(k), Some(v)] if k == v => k,
                got => {
                    return Err(error(format!(
                        "KV append {:?} needs matching row counts, got {got:?}, bind rows from this plan",
                        step.names
                    )));
                }
            },
        };
        let past = [key_width, value_width].map(|width| [1, kv_heads, prefix, width]);
        let step = [key_width, value_width].map(|width| [1, kv_heads, appended, width]);
        // Uniform row counts need not mean uniform query shapes. Keep
        // the single stack shape for the common case. Specialized reads
        // already carry their per-operand axes and can borrow them directly.
        let common = counts
            .uniform()
            .zip(self.common_heads)
            .map(|(n, h)| [1, h, n.get(), key_width]);
        let mixed;
        let geometry = if let (Some(n), None) = (counts.uniform(), self.common_heads) {
            mixed = plan::RowGeometry::ByOperand(
                self.queries
                    .iter()
                    .map(|r| (r.id, [1, r.heads, n.get(), key_width]))
                    .collect(),
            );
            &mixed
        } else {
            &counts.0
        };
        let query = |r: &Reader| match geometry {
            plan::RowGeometry::Uniform(_) => common.as_ref(),
            plan::RowGeometry::ByOperand(axes) => axes
                .get(&r.id)
                .filter(|&&[b, h, n, d]| b == 1 && h == r.heads && n > 0 && d == key_width),
        };
        let query_count = |r: &Reader| {
            query(r).map(|axes| axes[2]).ok_or_else(|| {
                error(format!(
                    "missing query geometry for {:?}, bind rows from this plan",
                    r.query
                ))
            })
        };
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
            .checked_add(appended)
            .ok_or_else(|| error("KV row length overflow, reduce prefix"))?;
        for &(name, mask) in inputs.masks {
            if !self.is_mask(name) {
                return Err(error(format!(
                    "unexpected mask {name:?}, supply each declared score input once"
                )));
            }
            for r in self.queries.iter().filter(|r| r.score.uses(name)) {
                let count = query_count(r)?;
                mask.check(name, r.heads, count, read_len, || {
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
                })?;
            }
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
                let shape = if let Some(Append { names, .. }) = &self.step
                    && let Some(i) = names.iter().position(|n| n == name)
                {
                    &step[i]
                } else {
                    common
                        .as_ref()
                        .or_else(|| query(self.queries.iter().find(|r| r.query == name)?))?
                };
                if get(name)?.len() != shape[1].checked_mul(shape[3])?.checked_mul(shape[2])? {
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
            plan::Boundary::Rows(inputs.masks),
            HashMap::new(),
            |_, _| {},
        )?;
        let row =
            |name: &String| get(name).ok_or_else(|| error(format!("missing FP32 row {name:?}")));
        Ok(BoundKvRows {
            region: self,
            key_width,
            value_width,
            appended,
            kv_heads,
            read_len,
            step: match &self.step {
                Some(Append { names: [k, v], .. }) => Some([row(k)?, row(v)?]),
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
                                RowTerm::Indices(rule) => KvScore::Indices {
                                    rule: *rule,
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
                    let count = query_count(reader)?;
                    let context_len = reader.heads.checked_mul(value_width)
                        .and_then(|n| n.checked_mul(count))
                        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
                        .ok_or_else(|| error("FP32 context row exceeds addressable size, reduce head count or value width"))?;
                    Ok(KvQueryRow {
                        query_heads: reader.heads,
                        count,
                        context_len,
                        valid_keys,
                        query_start: match reader.alignment {
                            KvAlignment::Start => 0,
                            KvAlignment::AfterPast => prefix as i64,
                            KvAlignment::End | KvAlignment::External(_) => valid_keys as i64 - count as i64,
                        },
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
    appended: usize,
    read_len: usize,
    step: Option<[&'a [f32]; 2]>,
    queries: Vec<KvQueryRow<'a>>,
}
impl<'a> BoundKvRows<'a> {
    pub fn region(&self) -> &'a KvRowRegion {
        self.region
    }
    pub fn prefix(&self) -> usize {
        self.read_len - self.appended
    }
    /// Rows written per KV head. A pure borrow writes zero rows.
    pub fn appended(&self) -> usize {
        self.appended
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
    /// FP32 result order shared by the kernel, completion validator and
    /// tensor wiring. The checked context extent bounds both products.
    pub fn output_shapes(&self) -> impl Iterator<Item = [usize; 4]> + '_ {
        self.queries.iter().flat_map(move |reader| {
            let heads = reader.query_heads;
            std::iter::once([1, heads, reader.count, self.value_width])
                .chain(reader.log_normalizer.then_some([1, heads, reader.count, 1]))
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
