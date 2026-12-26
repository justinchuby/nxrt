//! A private tensor bridge from a proven row transition to an ordinary
//! execution provider. Only the store stages writes. Readers with distinct
//! policies share a table and frozen page views inside one ONNX graph.
use super::super::super::{Candidate, geometry};
use super::super::{PendingPagedChunk, PendingPagedStep};
use super::bound::BoundPools;
use super::{PagedHistory, PagedKvStore, PagedReplica, ReplicaInput, ReplicaLayout, ReplicaWrites};
use anyhow::{Context, Result, ensure};
use nxrt_ep_api::attention_window::AttentionWindow;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef,
    state::{
        BoundKvRows, KvAttentionOptions, KvQueryRow, KvRowInputs, KvRowMask, KvRowRegion, KvScore,
        KvScoreKind, KvVisibility,
    },
    static_shape,
};
use nxrt_kv::{LayerKv, LayerTensorConfig};
use nxrt_session::{
    InferenceSession, SessionBuilder, Tensor,
    state::{StateConflict, WriteTicket},
};
use std::{num::NonZeroUsize, ops::Range, sync::Arc};

/// Explicit synchronous placement for one KV pair and a fixed total query count.
/// The reader owns reusable scratch and replica slots, never a committed head.
pub struct ReplicaRowSession {
    region: KvRowRegion,
    reader: RowReader,
    ranges: Vec<Range<usize>>,
}

struct RowReader {
    session: InferenceSession,
    storage: Storage,
    layout: ReplicaLayout,
    store: std::sync::Weak<std::sync::Mutex<super::super::Pool>>,
    capacity: usize,
    staging: Vec<Staged>,
    outputs: usize,
}

#[derive(Clone, Copy, PartialEq)]
struct Policy {
    mask: Option<(DataType, usize)>,
    attention: KvAttentionOptions,
}

fn chunk_size(score: Option<KvScoreKind>) -> Option<NonZeroUsize> {
    match score {
        Some(KvScoreKind::SameChunk { size } | KvScoreKind::MaskedChunk { size, .. }) => Some(size),
        _ => None,
    }
}

/// Bound new allocations by the widest possible reader. A window can
/// straddle two pages even when its token count fits in a single page.
/// An aligned chunk starts on a page, so no extra leading page is needed.
fn bounded_layout(
    mut layout: ReplicaLayout,
    region: &KvRowRegion,
    page: usize,
) -> Result<ReplicaLayout> {
    layout.validate(page)?;
    let width = region
        .reader_options()
        .map(|rule| {
            let mut width = layout.blocks_per_sequence;
            if let Some(left) = rule
                .attention
                .visibility
                .left
                .and_then(|n| usize::try_from(n).ok())
            {
                width = width.min(1 + left.div_ceil(page));
            }
            if let Some(size) = chunk_size(rule.score) {
                let span = size.get();
                let pages = if span.is_multiple_of(page) {
                    span / page
                } else {
                    1 + (span - 1).div_ceil(page)
                };
                width = width.min(pages);
            }
            width
        })
        .max()
        .unwrap_or(layout.blocks_per_sequence);
    layout.blocks_per_sequence = width;
    layout.blocks = layout.blocks.min(layout.batch * width);
    Ok(layout)
}

impl Policy {
    fn resolve(region: &KvRowRegion, page_size: usize) -> Result<Vec<Self>> {
        // A page boundary enforces a chunk boundary only when every
        // reader can drop the earlier pages. A global sibling prevents it.
        let mut chunks = region.reader_options().map(|r| chunk_size(r.score));
        let common_chunk = chunks.next().flatten().filter(|size| {
            size.get().is_multiple_of(page_size) && chunks.all(|n| n == Some(*size))
        });
        let mut policies = Vec::new();
        for rule in region.reader_options() {
            ensure!(
                !rule.log_normalizer,
                "the compiled replica cannot return log normalizers, use InvocationSession"
            );
            let heads = |shared| if shared { 1 } else { region.query_heads() };
            let mask = match rule.score {
                None => None,
                Some(KvScoreKind::SameChunk { size }) if Some(size) == common_chunk => None,
                Some(KvScoreKind::SameChunk { .. }) => Some((DataType::Bool, 1)),
                Some(
                    KvScoreKind::Visibility { shared_heads }
                    | KvScoreKind::MaskedChunk { shared_heads, .. },
                ) => Some((DataType::Bool, heads(shared_heads))),
                Some(KvScoreKind::Additive { shared_heads }) => {
                    Some((DataType::Float32, heads(shared_heads)))
                }
                Some(kind) => anyhow::bail!(
                    "the compiled replica cannot evaluate {kind:?}, use InvocationSession for computed score rules"
                ),
            };
            let mut attention = rule.attention;
            // The flattened query is always last in its own prefix. A length
            // plus a static left extent suffices even for different windows.
            // Explicit holes already intersect the window in Host staging.
            attention.visibility = if mask.is_some() {
                KvVisibility::default()
            } else {
                KvVisibility {
                    causal: true,
                    left: attention.visibility.left,
                    right: None,
                }
            };
            policies.push(Policy { mask, attention });
        }
        ensure!(
            !policies.is_empty(),
            "paged replica requires a reader, use a direct append for write-only state"
        );
        // Identical programs can reuse one set of scratch bindings serially.
        if policies.iter().all(|p| *p == policies[0]) {
            policies.truncate(1);
        }
        Ok(policies)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operand {
    Lengths,
    Query(usize),
    Mask { index: usize, heads: usize },
}

pub(super) struct Staged {
    pub(super) source: Operand,
    pub(super) name: String,
    pub(super) tensor: Tensor,
}

impl Staged {
    fn fill(
        &mut self,
        rows: &[BoundKvRows<'_>],
        ranges: &[Range<usize>],
        base: usize,
    ) -> Result<()> {
        if matches!(self.source, Operand::Lengths) && base != 0 {
            return Ok(());
        }
        let bytes = self.tensor.unique_host_bytes_mut()?;
        match self.source {
            Operand::Lengths => {
                for (dst, range) in bytes.chunks_exact_mut(8).zip(ranges) {
                    dst.copy_from_slice(&(range.len() as i64).to_le_bytes());
                }
            }
            Operand::Query(index) => {
                for (dst, row) in bytes.chunks_exact_mut(bytes.len() / rows.len()).zip(rows) {
                    let values = row.queries()[base + index].values;
                    for (word, x) in dst.chunks_exact_mut(4).zip(values) {
                        word.copy_from_slice(&x.to_le_bytes());
                    }
                }
            }
            Operand::Mask { index, heads } => {
                let row_bytes = bytes.len() / rows.len();
                for ((dst, row), range) in bytes.chunks_exact_mut(row_bytes).zip(rows).zip(ranges) {
                    fill_mask(dst, heads, range, row.queries()[base + index])?;
                }
            }
        }
        Ok(())
    }
}

/// Write the intersection directly into the reusable binding. A symbolic
/// head axis reserves all heads, but a token may provide one broadcast row.
fn fill_mask(
    dst: &mut [u8],
    heads: usize,
    range: &Range<usize>,
    query: KvQueryRow<'_>,
) -> Result<()> {
    let length = range.end;
    let (start, end) = AttentionWindow::reader_range(&query, length, 1);
    let (lo, hi) = (start - range.start, end - range.start);
    let rows = dst.chunks_exact_mut(dst.len() / heads);
    match query.score {
        KvScore::SameChunk { visible: None, .. } => {
            dst[..lo].fill(0);
            dst[lo..hi].fill(1);
            dst[hi..].fill(0);
        }
        KvScore::Mask(KvRowMask::Boolean(_, visible))
        | KvScore::SameChunk {
            visible: Some((_, visible)),
            ..
        } => {
            for (out, src) in rows.zip(visible.chunks_exact(length).cycle()) {
                out[..lo].fill(0);
                out[lo..hi].copy_from_slice(&src[start..end]);
                out[hi..].fill(0);
            }
        }
        KvScore::Mask(KvRowMask::Additive(_, bias)) => {
            // Zero is neutral. Only -inf excludes future tokens, padding
            // and expired keys, including on reuse after a longer prefix.
            let hidden = f32::NEG_INFINITY.to_le_bytes();
            for (out, src) in rows.zip(bias.chunks_exact(length).cycle()) {
                let (words, _) = out.as_chunks_mut::<4>();
                words[..lo].fill(hidden);
                for (word, value) in words[lo..hi].iter_mut().zip(&src[start..end]) {
                    *word = value.to_le_bytes();
                }
                words[hi..].fill(hidden);
            }
        }
        _ => anyhow::bail!("expected a Boolean or FP32 mask, rebuild the paged reader"),
    }
    Ok(())
}

enum Storage {
    Tensors(Box<PagedReplica>),
    Bindings(Box<BoundPools>),
}

impl PagedReplica {
    /// Compile the bounded read geometry once. Placement and tensor fallback
    /// are controlled by the supplied session builder. The private graph
    /// describes the replica only and never changes the model's state ABI.
    pub fn compile_rows(
        self,
        region: KvRowRegion,
        builder: SessionBuilder,
    ) -> Result<ReplicaRowSession> {
        let store = PagedKvStore(self.store.upgrade().ok_or(StateConflict::Foreign)?);
        store.compile_reader(self.layout, region, builder, move |_, _| {
            Ok(Storage::Tensors(Box::new(self)))
        })
    }
}

impl PagedKvStore {
    /// Allocate persistent inputs and context on one selected executor.
    /// Block counts are ceilings. Tighten them for proven local readers
    /// before allocating pools, indices and explicit score bindings.
    /// The limit covers all input and output payloads, excluding workspace and
    /// Host staging. Optional capture runs after a successful eager warmup.
    pub fn compile_bound_rows(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        binding_byte_limit: usize,
        try_capture: bool,
    ) -> Result<ReplicaRowSession> {
        let page = self.read()?.cache().page_table.page_size;
        let layout = bounded_layout(layout, &region, page)?;
        self.compile_reader(layout, region, builder, |session, ports| {
            Ok(Storage::Bindings(Box::new(BoundPools::new(
                session,
                layout,
                ports,
                binding_byte_limit,
                try_capture,
            )?)))
        })
    }

    fn compile_reader(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        storage: impl FnOnce(&InferenceSession, &ReaderPorts) -> Result<Storage>,
    ) -> Result<ReplicaRowSession> {
        ensure!(
            region.appends(),
            "paged replica steps require an append, use InvocationSession for read-only attention"
        );
        ensure!(
            layout.queries == layout.batch,
            "paged row dispatch needs one table row per query, set batch and queries to the total token count"
        );
        let (layer, size) = {
            let loan = self.read()?;
            let cache = loan.cache();
            (geometry(cache)?, cache.page_table.page_size)
        };
        layout.validate(size)?;
        let policies = Policy::resolve(&region, size)?;
        let heads = region.query_heads();
        ensure!(
            heads > 0 && heads.is_multiple_of(layer.num_kv_heads),
            "cannot group {heads} query heads over {} KV heads, select a compatible replica",
            layer.num_kv_heads
        );
        let capacity = size * layout.blocks_per_sequence;
        let query_shape = [layout.batch, heads, 1, layer.key_width];
        for shape in [
            query_shape,
            [layout.batch, layer.num_kv_heads, capacity, layer.key_width],
            [
                layout.batch,
                layer.num_kv_heads,
                capacity,
                layer.value_width,
            ],
            [layout.batch, heads, 1, layer.value_width],
            [layout.batch, heads, 1, capacity],
        ] {
            ensure!(
                nxrt_ir::checked_expected_bytes(DataType::Float32, &shape)
                    .is_some_and(|n| n <= isize::MAX as usize),
                "paged Attention shape {shape:?} exceeds addressable memory, reduce batch, heads or page capacity"
            );
        }
        let (graph, ports) = reader_graph(layout, layer, size, &region, &policies)?;
        let session = builder
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .build()
            .context("compile the paged KV reader with the requested session placement")?;
        let host = session.host_tensor_allocator()?;
        Ok(ReplicaRowSession {
            region,
            ranges: Vec::new(),
            reader: RowReader {
                storage: storage(&session, &ports)?,
                store: Arc::downgrade(&self.0),
                layout,
                session,
                capacity,
                outputs: policies.len(),
                staging: ports
                    .stages
                    .iter()
                    .zip(&ports.shapes[POOL_PORTS..])
                    .map(|(&source, (name, dtype, shape))| {
                        Ok(Staged {
                            source,
                            name: name.clone(),
                            tensor: host.zeros(*dtype, shape.clone())?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            },
        })
    }
}

impl ReplicaRowSession {
    /// Inspect placement without exposing the mutable executor or its buffers.
    pub fn graph(&self) -> &Graph {
        self.reader.session.graph()
    }

    /// Cumulative successful binding transfers, by graph port. These exclude
    /// provider-private copies. Empty for the ordinary tensor bridge.
    pub fn binding_transfers(
        &self,
    ) -> impl Iterator<Item = (&str, nxrt_session::DeviceBindingTransferStats)> {
        let ports = match &self.reader.storage {
            Storage::Bindings(pools) => &pools.ports[..],
            Storage::Tensors(_) => &[],
        };
        ports.iter().map(|p| {
            (
                p.output_name().unwrap_or_else(|| p.input_name()),
                p.transfer_stats(),
            )
        })
    }

    /// If the executor declined recording, retain its reason for inspection.
    pub fn capture_decline(&self) -> Option<&str> {
        match &self.reader.storage {
            Storage::Bindings(pools) => pools.decline.as_deref(),
            Storage::Tensors(_) => None,
        }
    }

    pub fn captured_segments(&self) -> usize {
        self.reader.session.captured_graph_segment_count()
    }

    /// A failed batch returns no publication rights. After successful
    /// completion, each independent lineage can accept or discard its result.
    /// Replica writes are shared across the batch and all attention readers.
    pub fn stage(
        &mut self,
        batch: Vec<(WriteTicket<PagedHistory>, KvRowInputs<'_>)>,
    ) -> Result<(Vec<PendingPagedStep>, ReplicaWrites)> {
        let (chunks, writes) =
            self.stage_chunks(batch.into_iter().map(|(ticket, row)| (ticket, [row])))?;
        let steps = chunks
            .into_iter()
            .map(|mut chunk| PendingPagedStep {
                ticket: chunk.ticket,
                next: chunk.next,
                contexts: chunk.contexts.pop().expect("one row per step"),
                bytes_read: chunk.bytes_read,
            })
            .collect();
        Ok((steps, writes))
    }

    /// Stage independent, nonempty chunks in input order. The total number
    /// of ready query rows must equal the compiled batch size. Each lineage
    /// gets one private fork and can publish a different leading cut.
    pub fn stage_chunks<'a, T: AsRef<[KvRowInputs<'a>]>>(
        &mut self,
        batch: impl IntoIterator<Item = (WriteTicket<PagedHistory>, T)>,
    ) -> Result<(Vec<PendingPagedChunk>, ReplicaWrites)> {
        let total = self.reader.layout.queries;
        let store = PagedKvStore(self.reader.store.upgrade().ok_or(StateConflict::Foreign)?);
        let mut loan = store.write()?;
        let cache = loan.cache();
        let capacity = self.reader.capacity;
        let mut rows = Vec::new();
        self.ranges.clear();
        let mut members = Vec::new();
        // Validate the entire workload before the first fork. Every accepted
        // member consumes at least one of the compiled query rows.
        for (index, (ticket, chunk)) in batch.into_iter().enumerate() {
            ticket.ensure_active()?;
            let base = ticket.base().get();
            let chunk = chunk.as_ref();
            ensure!(
                chunk.len() <= total - rows.len(),
                "paged chunk {index} exceeds the {total} compiled query rows, reduce the batch"
            );
            let start = rows.len();
            store.bind_chunk_rows(cache, &self.region, index, base, chunk, &mut rows)?;
            // Every reader sees a suffix of this query's prefix, possibly
            // with holes. Only skip whole pages excluded by every reader.
            // Keep the logical coordinates for mask strides and chunk math.
            let size = cache.page_table.page_size;
            for (offset, row) in rows[start..].iter().enumerate() {
                let end = row.prefix() + 1;
                let first = row
                    .queries()
                    .iter()
                    .map(|q| AttentionWindow::reader_range(q, end, 1).0)
                    .min()
                    .unwrap_or(0);
                let range = first - first % size..end;
                ensure!(
                    range.len() <= capacity,
                    "paged row {index} token {offset} needs rows {range:?} in {capacity} replica slots, increase blocks_per_sequence before appending"
                );
                self.ranges.push(range);
            }
            // Dense fallback can multiply a hidden future value by zero.
            // A nonfinite suffix would then corrupt an earlier context.
            for (offset, row) in rows[start..].iter().enumerate().skip(1) {
                ensure!(
                    row.step()
                        .expect("validated chunk append")
                        .into_iter()
                        .flatten()
                        .all(|v| v.is_finite()),
                    "paged row {index} token {offset} contains nonfinite future KV, use sequential dispatch"
                );
            }
            members.push((ticket, chunk.len()));
        }
        ensure!(
            rows.len() == total,
            "paged batch has {} queries, supply exactly {total}",
            rows.len()
        );
        let mut pending = Vec::with_capacity(members.len());
        let mut start = 0;
        for (ticket, count) in members {
            let base = ticket.base().get();
            let fork = Candidate::fork(cache, base.sequence, base.length)?;
            let child = fork.sequence();
            for row in &rows[start..start + count] {
                ticket.ensure_active()?;
                let [key, value] = row.step().expect("validated chunk append");
                fork.cache
                    .append_token_kv(child, &[LayerKv { key, value }])?;
            }
            start += count;
            let next = PagedHistory {
                store: store.clone(),
                sequence: fork.commit(),
                length: base.length + count,
            };
            pending.push(PendingPagedChunk {
                ticket,
                next,
                contexts: (0..count)
                    .map(|_| Vec::with_capacity(self.region.readers()))
                    .collect(),
                bytes_read: 0,
            });
        }
        drop(loan);
        let writes = self
            .reader
            .dispatch(&store, &rows, &self.ranges, &mut pending)?;
        for step in &pending {
            step.ticket.ensure_active()?;
            ensure!(
                step.contexts
                    .iter()
                    .all(|c| c.len() == self.region.readers()),
                "incomplete paged KV outputs, check provider completion before retrying"
            );
        }
        Ok((pending, writes))
    }
}

impl RowReader {
    // No cache loan or mutable page access survives into reader execution.
    fn dispatch(
        &mut self,
        store: &PagedKvStore,
        rows: &[BoundKvRows<'_>],
        ranges: &[Range<usize>],
        pending: &mut [PendingPagedChunk],
    ) -> Result<ReplicaWrites> {
        let session = &mut self.session;
        let heads = rows[0].region().query_heads();
        // Each query projects its own range of the frozen fork. Placement
        // deduplicates shared pages across queries and independent lineages.
        // The read graph never consumes write slots or sequence cursors.
        let inputs = pending
            .iter()
            .flat_map(|p| std::iter::repeat_n(&p.next, p.contexts.len()))
            .zip(ranges)
            .map(|(history, range)| ReplicaInput {
                history,
                queries: NonZeroUsize::MIN,
                start: range.start,
                end: range.end,
            })
            .collect::<Vec<_>>();
        enum Reader<'a> {
            Tensors(super::ReplicaView<'a>),
            Bindings(&'a mut BoundPools),
        }
        let (mut program, writes) = match &mut self.storage {
            Storage::Tensors(replica) => {
                let view = replica.bind(&inputs)?;
                let writes = view.writes;
                (Reader::Tensors(view), writes)
            }
            Storage::Bindings(pools) => {
                let writes = pools.upload(store, self.layout, &inputs)?;
                (Reader::Bindings(pools), writes)
            }
        };
        drop(inputs);
        for base in (0..rows[0].queries().len()).step_by(self.outputs) {
            for chunk in pending.iter() {
                chunk.ticket.ensure_active()?;
            }
            for port in &mut self.staging {
                port.fill(rows, ranges, base)?;
            }
            let result;
            let failure = || {
                format!(
                    "execute paged KV reader group at {base}, discard tentative rows on failure"
                )
            };
            let contexts = match &mut program {
                Reader::Bindings(pools) => pools
                    .read(session, &self.staging, base == 0)
                    .with_context(failure)?,
                Reader::Tensors(view) => {
                    let [keys, values] = &view.layers[0];
                    let mut feeds = Vec::with_capacity(POOL_PORTS + self.staging.len());
                    feeds.extend([
                        ("blocks", view.block_table),
                        ("keys", keys),
                        ("values", values),
                    ]);
                    feeds.extend(self.staging.iter().map(|p| (p.name.as_str(), &p.tensor)));
                    result = session.run(&feeds).with_context(failure)?;
                    result.as_slice()
                }
            };
            ensure!(
                contexts.len() == self.outputs,
                "paged KV reader returned {} contexts, expected {}, check output placement",
                contexts.len(),
                self.outputs
            );
            for (i, context) in contexts.iter().enumerate() {
                let expected = [rows.len(), heads, 1, rows[0].value_width()];
                ensure!(
                    context.dtype == DataType::Float32 && context.shape == expected,
                    "paged KV reader {} produced {:?} {:?}, check provider for FP32 {expected:?}",
                    base + i,
                    context.dtype,
                    context.shape
                );
                let bytes = context.try_as_host_bytes()?;
                let stride = rows[0].context_len() * size_of::<f32>();
                let outputs = pending.iter_mut().flat_map(|chunk| &mut chunk.contexts);
                for (contexts, part) in outputs.zip(bytes.chunks_exact(stride)) {
                    contexts.push(nxrt_ir::read_vec_le::<f32>(part)?);
                }
            }
        }
        Ok(writes)
    }
}

// One table and two fixed pools precede all per-batch operands and contexts.
pub(super) const POOL_PORTS: usize = 3;
pub(super) struct ReaderPorts {
    pub(super) shapes: Vec<(String, DataType, Vec<usize>)>,
    pub(super) stages: Vec<Operand>,
}

fn port_name(base: &str, index: usize) -> String {
    if index == 0 {
        base.into()
    } else {
        format!("{base}{index}")
    }
}

fn reader_graph(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    region: &KvRowRegion,
    policies: &[Policy],
) -> Result<(Graph, ReaderPorts)> {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let ReplicaLayout {
        batch,
        blocks,
        blocks_per_sequence: cols,
        ..
    } = layout;
    let time = cols * size;
    let kv = layer.num_kv_heads;
    let heads = region.query_heads();
    let mut ports = ReaderPorts {
        shapes: Vec::new(),
        stages: Vec::new(),
    };
    let mut input = |name: String, dtype, shape: Vec<usize>| {
        let id = g.create_named_value(name.clone(), dtype, static_shape(shape.iter().copied()));
        g.add_input(id);
        ports.shapes.push((name, dtype, shape));
        id
    };
    let table = input("blocks".into(), DataType::Int32, vec![batch, cols]);
    let [keys, values] =
        [("keys", layer.key_width), ("values", layer.value_width)].map(|(name, width)| {
            input(
                name.into(),
                DataType::Float32,
                vec![blocks, size, kv, width],
            )
        });
    let lengths = policies.iter().any(|p| p.mask.is_none()).then(|| {
        ports.stages.push(Operand::Lengths);
        input("lengths".into(), DataType::Int64, vec![batch])
    });
    let mut queries = std::collections::HashMap::new();
    let mut readers = Vec::new();
    for (i, (policy, source)) in policies.iter().zip(region.reader_queries()).enumerate() {
        // Deduplicate by graph provenance, never by matching runtime values.
        let q = *queries.entry(source).or_insert_with(|| {
            ports.stages.push(Operand::Query(i));
            input(
                port_name("q", i),
                DataType::Float32,
                vec![batch, heads, 1, layer.key_width],
            )
        });
        let mask = policy.mask.map(|(dtype, heads)| {
            ports.stages.push(Operand::Mask { index: i, heads });
            input(port_name("mask", i), dtype, vec![batch, heads, 1, time])
        });
        readers.push((q, mask, policy.attention));
    }
    let [key, value] =
        [(keys, layer.key_width), (values, layer.value_width)].map(|(pool, width)| {
            let gathered = g.create_value(
                DataType::Float32,
                static_shape([batch, cols, size, kv, width]),
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(pool), Some(table)],
                vec![gathered],
            ));
            let shape = [batch, time, kv, width];
            let dims = g.create_value(DataType::Int64, static_shape([4]));
            g.set_initializer(
                dims,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![4],
                    shape
                        .into_iter()
                        .flat_map(|v| (v as i64).to_le_bytes())
                        .collect(),
                ))),
            );
            let flat = g.create_value(DataType::Float32, static_shape(shape));
            g.insert_node(Node::new(
                NodeId(0),
                "Reshape",
                vec![Some(gathered), Some(dims)],
                vec![flat],
            ));
            let out = g.create_value(DataType::Float32, static_shape([batch, kv, time, width]));
            let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(flat)], vec![out]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            g.insert_node(transpose);
            out
        });
    for (i, (q, mask, options)) in readers.into_iter().enumerate() {
        let mut inputs = vec![Some(q), Some(key), Some(value)];
        if mask.is_some() {
            inputs.push(mask);
        } else {
            inputs.extend([None, None, None, lengths]);
        }
        let name = port_name("context", i);
        let shape = vec![batch, heads, 1, layer.value_width];
        let out = g.create_named_value(
            name.clone(),
            DataType::Float32,
            static_shape(shape.iter().copied()),
        );
        ports.shapes.push((name, DataType::Float32, shape));
        let mut attention = Node::new(NodeId(0), "Attention", inputs, vec![out]);
        attention.attributes = options.attributes().map_err(anyhow::Error::msg)?;
        g.insert_node(attention);
        g.add_output(out);
    }
    Ok((g, ports))
}
