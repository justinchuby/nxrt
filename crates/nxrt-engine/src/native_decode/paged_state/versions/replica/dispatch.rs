//! A private tensor bridge from a proven row transition to an ordinary
//! execution provider. Only the store stages writes. Readers with distinct
//! policies share a table and frozen page views inside one ONNX graph.
mod output;
mod schedule;
mod score;
use super::super::super::{
    Candidate, PagedBatchOutputs, PagedRowOutputs, RowNormalizers, geometries, geometry,
};
use super::super::{PendingPagedChunk, PendingPagedStep};
use super::bound::BoundPools;
use super::{
    PageSpan, PagedHistory, PagedKvStore, PagedReplica, ReplicaInput, ReplicaLayout, ReplicaWrites,
};
use anyhow::{Context, Result, ensure};
use nxrt_ep_api::attention_window::AttentionWindow;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef,
    state::{
        BoundKvRows, KvHistory, KvRowCounts, KvRowInputs, KvRowMask, KvRowRegion, KvScore,
        KvScoreMode,
    },
    static_shape,
};
use nxrt_kv::{LayerKv, LayerTensorConfig};
use nxrt_session::{
    InferenceSession, SessionBuilder, Tensor,
    state::{StateConflict, WriteTicket},
};
use output::{Kind, Output};
use schedule::{Schedule, plan_readers};
use score::{
    PageOrder, Policy, RowBounds, ScorePort, Window, bounded_layout, fill_mask, fill_repeated,
};
use std::{
    num::NonZeroUsize,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError, Weak},
};

/// Explicit synchronous placement for one KV pair and fixed per-reader extents.
/// The reader owns reusable scratch and replica slots, never a committed head.
pub struct ReplicaRowSession {
    region: KvRowRegion,
    has_normalizers: bool,
    reader: RowReader,
    projection: Projection,
}

struct Projection {
    order: PageOrder,
    lanes: Vec<Range<usize>>,
    spans: Vec<PageSpan>,
}

#[derive(Clone, Copy)]
struct ProjectedKeys<'a>(&'a [PageSpan]);

impl ProjectedKeys<'_> {
    fn end(self) -> usize {
        self.0.last().unwrap().end
    }

    // Map an absolute prefix to the number of table positions it covers.
    // A key between two compacted spans maps to their common boundary.
    fn relative(self, key: usize) -> usize {
        let i = self.0.partition_point(|s| s.start <= key);
        if i == 0 {
            return 0;
        }
        let prev = self.0[i - 1];
        let limit = self
            .0
            .get(i)
            .map_or(prev.offset + (prev.end - prev.start), |s| s.offset);
        limit.min(prev.offset + (key - prev.start))
    }

    fn absolute(self, local: usize) -> usize {
        if let [span] = self.0 {
            return span.start + local;
        }
        let i = self.0.partition_point(|s| s.offset <= local);
        let span = self.0[i - 1];
        span.start + (local - span.offset)
    }
}

struct RowReader {
    session: InferenceSession,
    storage: Storage,
    layout: ReplicaLayout,
    store: std::sync::Weak<std::sync::Mutex<super::super::Pool>>,
    layer: LayerTensorConfig,
    page_size: usize,
    read_counts: Option<KvRowCounts>,
    staging: Vec<Staged>,
    outputs: Vec<Output>,
    initialized: bool,
    schedule: Schedule,
}

#[derive(Clone, Copy)]
pub(super) enum Refresh {
    Initial,
    Batch,
    Reader,
}

#[derive(Clone, Copy)]
pub(super) enum MaskStage {
    Repeated,
    Padding,
    Rows { align_in_graph: bool },
}

#[derive(Clone, Copy)]
pub(super) enum Operand {
    Prefix,
    Lengths {
        index: usize,
        shared: bool,
    },
    Query {
        index: usize,
        shared: bool,
    },
    PackedQueries {
        kv_heads: usize,
    },
    Linear(usize),
    Bounds {
        kind: RowBounds,
        window: bool,
        index: usize,
        shared: bool,
    },
    Mask {
        stage: MaskStage,
        rows: usize,
        index: usize,
        heads: usize,
        shared: bool,
    },
}

impl Operand {
    pub(super) fn active(self, refresh: Refresh) -> bool {
        match self {
            Self::Linear(_) => matches!(refresh, Refresh::Initial),
            Self::Prefix | Self::PackedQueries { .. } => !matches!(refresh, Refresh::Reader),
            Self::Lengths { shared, .. }
            | Self::Query { shared, .. }
            | Self::Bounds { shared, .. }
            | Self::Mask { shared, .. } => !shared || !matches!(refresh, Refresh::Reader),
        }
    }
}

pub(super) struct Staged {
    pub(super) source: Operand,
    pub(super) name: String,
    pub(super) tensor: Tensor,
    // None requests a full upload. Some(empty) means the mirror is clean.
    // Dirty spans use absolute byte offsets in this binding.
    pub(super) changes: Option<Vec<Range<usize>>>,
}

impl Staged {
    fn fill(
        &mut self,
        rows: &[BoundKvRows<'_>],
        projection: &Projection,
        base: usize,
        compare_masks: bool,
    ) -> Result<()> {
        let ranges = projection.keys();
        let bytes = self.tensor.unique_host_bytes_mut()?;
        match self.source {
            Operand::Prefix => {
                for (dst, range) in bytes.chunks_exact_mut(4).zip(ranges) {
                    dst.copy_from_slice(&(range.relative(range.end()) as i32).to_le_bytes());
                }
            }
            Operand::Lengths { index, .. } => {
                for ((dst, row), range) in bytes.chunks_exact_mut(8).zip(rows).zip(ranges) {
                    // Intersect the prefix with the projection. Even a nonzero
                    // length maps to zero when the whole lane misses its chunk.
                    let end = row.queries()[base + index].valid_keys;
                    let relative = range.relative(end);
                    dst.copy_from_slice(&(relative as i64).to_le_bytes());
                }
            }
            Operand::PackedQueries { kv_heads } => {
                // [B, KV head, reader, queries per KV head, D]. Concatenating
                // whole Q rows would map later readers to the wrong KV head.
                for (dst, row) in bytes.chunks_exact_mut(bytes.len() / rows.len()).zip(rows) {
                    let width = row.queries()[0].values.len() / kv_heads;
                    let mut words = dst.chunks_exact_mut(4);
                    for h in 0..kv_heads {
                        for query in row.queries() {
                            let group = &query.values[h * width..][..width];
                            for (value, word) in group.iter().zip(words.by_ref()) {
                                word.copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                }
            }
            Operand::Query { index, .. } => {
                for (dst, row) in bytes.chunks_exact_mut(bytes.len() / rows.len()).zip(rows) {
                    let values = row.queries()[base + index].values;
                    for (word, x) in dst.chunks_exact_mut(4).zip(values) {
                        word.copy_from_slice(&x.to_le_bytes());
                    }
                }
            }
            Operand::Linear(index) => {
                let KvScore::Linear {
                    slopes,
                    visible: None,
                } = rows[0].queries()[index].score
                else {
                    anyhow::bail!(
                        "expected immutable linear slopes for reader {index}, rebuild the replica"
                    );
                };
                for (out, slope) in bytes
                    .chunks_exact_mut(bytes.len() / slopes.len())
                    .zip(slopes)
                {
                    for (k, word) in out.chunks_exact_mut(4).enumerate() {
                        word.copy_from_slice(&(slope * k as f32).to_le_bytes());
                    }
                }
            }
            Operand::Bounds {
                kind,
                index,
                window,
                ..
            } => {
                for ((dst, row), range) in bytes
                    .chunks_exact_mut(bytes.len() / rows.len())
                    .zip(rows)
                    .zip(ranges)
                {
                    let mut query = row.queries()[base + index];
                    if window {
                        // Compute the chronological window alone. The score
                        // operand may have a separate index predicate.
                        query.score = KvScore::Plain;
                    } else {
                        query.options.visibility = Default::default();
                        query.valid_keys = range.end();
                    }
                    for (i, bounds) in dst.chunks_exact_mut(kind.words() * 4).enumerate() {
                        let (start, end) =
                            AttentionWindow::reader_range(&query, row.read_len(), query.count - i);
                        // Clip both endpoints before rebasing. The projection
                        // can miss this chunk entirely or belong to a sibling.
                        let relative = |key: usize| (range.relative(key) as i32).to_le_bytes();
                        let (lower, upper) = bounds.split_at_mut(bounds.len() - 4);
                        if kind == RowBounds::Interval {
                            lower.copy_from_slice(&relative(start.min(end)));
                        }
                        upper.copy_from_slice(&relative(end));
                    }
                }
            }
            Operand::Mask {
                stage,
                index,
                heads,
                rows: mask_rows,
                ..
            } => {
                let lane_bytes = bytes.len() / rows.len();
                if compare_masks && !matches!(stage, MaskStage::Repeated) {
                    self.changes.get_or_insert_default().clear();
                } else {
                    self.changes = None;
                }
                for (lane, ((dst, row), range)) in bytes
                    .chunks_exact_mut(lane_bytes)
                    .zip(rows)
                    .zip(ranges)
                    .enumerate()
                {
                    let mut query = row.queries()[base + index];
                    let align_in_graph = match stage {
                        MaskStage::Repeated => {
                            fill_repeated(dst, heads, mask_rows, query.score)?;
                            continue;
                        }
                        MaskStage::Padding => {
                            // Stage only the original holes. Applying the first query's
                            // chronological bounds here would hide keys from later rows.
                            let KvScore::Indices {
                                visible: Some((shape @ [1, _, 1, _], data)),
                                ..
                            } = query.score
                            else {
                                anyhow::bail!(
                                    "expected one Boolean validity row per head, rebuild the paged reader for these query axes"
                                );
                            };
                            query.score = KvScore::Mask(KvRowMask::Boolean(shape, data));
                            true
                        }
                        MaskStage::Rows { align_in_graph } => align_in_graph,
                    };
                    if align_in_graph {
                        query.options.visibility = Default::default();
                        query.valid_keys = range.end();
                    }
                    fill_mask(
                        dst,
                        heads,
                        mask_rows,
                        range,
                        row.read_len(),
                        query,
                        self.changes
                            .as_mut()
                            .map(|spans| (lane * lane_bytes, spans)),
                    )?;
                }
            }
        }
        Ok(())
    }
}

enum Storage {
    Tensors(Box<PagedReplica>),
    Shared(ReplicaRowGroup, Option<Arc<SiblingTable>>),
    Bindings(Box<BoundPools>),
}

impl ReplicaLayout {
    // Index each observed version once. The query axis belongs to Q,
    // independent of the number of keys or write slots in the bank.
    pub(super) fn projection(self) -> Self {
        Self {
            queries: self.batch,
            ..self
        }
    }

    fn query_width(self, region: &KvRowRegion, page: usize) -> Result<NonZeroUsize> {
        self.projection().validate(page)?;
        ensure!(
            self.queries > 0
                && self.queries <= i32::MAX as usize
                && self.queries.is_multiple_of(self.batch),
            "paged reader needs a positive INT32 query count divisible by batch {}, got {}",
            self.batch,
            self.queries
        );
        let width = NonZeroUsize::new(self.queries / self.batch).context("empty query group")?;
        ensure!(
            !region.appends() || width.get() == 1,
            "paged appends need one table row per query, set batch and queries to the total token count"
        );
        if region.appends() {
            ensure!(
                region.fixed_rows().all(|n| n == width),
                "paged appends require one row per operand, use InvocationSession for multi-row writes"
            );
        } else if let Some(required) = region.reader_widths(width).max() {
            ensure!(
                width == required,
                "widest paged reader requires query width {required}, got {width}, adjust queries or batch"
            );
        }
        Ok(width)
    }
}

/// Compile independent synchronous readers over one mutable projection.
/// Only the replica payload and page placement are shared. The source
/// store, committed histories and publication rights remain caller-owned.
#[derive(Clone)]
pub struct ReplicaRowGroup(Arc<Mutex<ProjectionGroup>>);

// An empty cell claims one shape during compilation. Only compiled readers
// own the allocation. A failed compile or the last drop releases the grant.
type SiblingTable = OnceLock<Mutex<Tensor>>;

struct ProjectionGroup {
    replica: PagedReplica,
    tables: Vec<([usize; 2], Weak<SiblingTable>)>,
}

impl ProjectionGroup {
    fn table(&mut self, shape: [usize; 2]) -> Result<Option<Arc<SiblingTable>>> {
        let pool = self.replica.layout;
        if shape == [pool.batch, pool.blocks_per_sequence] {
            return Ok(None);
        }
        // The group fixes the allocator and element type.
        // No session holds a mutable table outside the projection loan.
        self.tables.retain(|(_, table)| table.strong_count() != 0);
        if let Some(table) = self
            .tables
            .iter()
            .find(|(dims, _)| *dims == shape)
            .and_then(|(_, weak)| weak.upgrade())
        {
            if table.get().is_none() {
                return Err(super::super::PagedStoreBusy.into());
            }
            return Ok(Some(table));
        }
        let table = Arc::new(OnceLock::new());
        self.tables.push((shape, Arc::downgrade(&table)));
        Ok(Some(table))
    }
}

impl ReplicaRowGroup {
    fn acquire(&self) -> Result<MutexGuard<'_, ProjectionGroup>> {
        match self.0.try_lock() {
            Ok(guard) => Ok(guard),
            Err(TryLockError::WouldBlock) => Err(super::super::PagedStoreBusy.into()),
            Err(TryLockError::Poisoned(_)) => anyhow::bail!(
                "paged replica reader panicked during dispatch, rebuild the group from committed histories"
            ),
        }
    }

    /// Keep the original physical block count. Each session selects its
    /// batch and table width within the original bounds and its own query
    /// count. Appends require one table row per query. Readers share one
    /// exact INT32 table per live shape, including the original table.
    /// Concurrent use returns PagedStoreBusy. Allocate a separate replica
    /// for overlapping execution. A session keeps the group alive.
    pub fn compile_rows(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
    ) -> Result<ReplicaRowSession> {
        let shape = [layout.batch, layout.blocks_per_sequence];
        let (store, table, allocator) = {
            let mut group = self.acquire()?;
            let pool = group.replica.layout;
            ensure!(
                layout.blocks == pool.blocks
                    && (1..=pool.batch).contains(&layout.batch)
                    && (1..=pool.blocks_per_sequence).contains(&layout.blocks_per_sequence),
                "paged reader requests {} blocks and table {shape:?}, keep the shared {} blocks and choose a positive table within [{}, {}]",
                layout.blocks,
                pool.blocks,
                pool.batch,
                pool.blocks_per_sequence
            );
            let table = group.table(shape)?;
            let replica = &group.replica;
            (
                PagedKvStore(replica.store.upgrade().ok_or(StateConflict::Foreign)?),
                table,
                replica.allocator.clone(),
            )
        };
        // Reserve before compiling. A declined plan drops its grant without
        // allocating a table, and an unfunded reader never reaches the EP.
        let allocate_table = table
            .as_ref()
            .filter(|slot| slot.get().is_none())
            .map(|_| allocator.admit_table(layout.batch, layout.blocks_per_sequence))
            .transpose()
            .context("reserve the sibling page table, check the replica budget")?;
        store.compile_reader(layout, region, builder, None, None, |_, _, _| {
            // A shared buffer can require the exact compiled port size.
            // Never pass a shorter logical view of the original table.
            if let (Some(slot), Some(allocate)) = (&table, allocate_table) {
                let tensor = allocate()
                    .context("allocate the sibling page table, check the allocator capacity")?;
                slot.set(Mutex::new(tensor)).map_err(|_| {
                    anyhow::anyhow!(
                        "duplicate page table for shape {shape:?}, rebuild the reader group"
                    )
                })?;
            }
            Ok(Storage::Shared(self.clone(), table))
        })
    }
}

impl PagedReplica {
    /// Share this allocation and its resident page identities across
    /// sequential sessions. No copies or additional KV capacity are needed.
    pub fn into_reader_group(self) -> ReplicaRowGroup {
        ReplicaRowGroup(Arc::new(Mutex::new(ProjectionGroup {
            replica: self,
            tables: Vec::new(),
        })))
    }

    /// Compile the bounded read geometry once. Placement and tensor fallback
    /// are controlled by the supplied session builder. The private graph
    /// describes the replica only and never changes the model's state ABI.
    pub fn compile_rows(
        self,
        region: KvRowRegion,
        builder: SessionBuilder,
    ) -> Result<ReplicaRowSession> {
        let store = PagedKvStore(self.store.upgrade().ok_or(StateConflict::Foreign)?);
        store.compile_reader(self.layout, region, builder, None, None, move |_, _, _| {
            Ok(Storage::Tensors(Box::new(self)))
        })
    }
}

impl PagedKvStore {
    /// Allocate persistent inputs and context on one selected executor.
    /// Block counts are ceilings. Tighten them for proven local readers
    /// before allocating pools, indices and explicit score bindings.
    /// The limit covers all input and output payloads, excluding workspace and
    /// Host staging. Compatible readers pack Q heads when they fit the limit
    /// and reuse one binding set serially otherwise. Optional capture runs
    /// after a successful eager warmup.
    pub fn compile_bound_rows(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        binding_byte_limit: usize,
        try_capture: bool,
    ) -> Result<ReplicaRowSession> {
        self.compile_binding(
            layout,
            region,
            builder,
            binding_byte_limit,
            try_capture,
            None,
        )
    }

    /// Bind a read-only program to one physical KV pair of a committed
    /// bundle. The selected layer fixes both the geometry and the source
    /// components for the lifetime of these persistent bindings.
    pub fn compile_bound_layer(
        &self,
        layer: usize,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        binding_byte_limit: usize,
        try_capture: bool,
    ) -> Result<ReplicaRowSession> {
        ensure!(
            !region.appends(),
            "a single layer cannot append to a bundle, use bind_layers for an atomic multi-layer write"
        );
        self.compile_binding(
            layout,
            region,
            builder,
            binding_byte_limit,
            try_capture,
            Some(layer),
        )
    }

    fn compile_binding(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        binding_byte_limit: usize,
        try_capture: bool,
        layer: Option<usize>,
    ) -> Result<ReplicaRowSession> {
        self.compile_reader(
            layout,
            region,
            builder,
            Some(binding_byte_limit),
            layer,
            |session, layout, ports| {
                Ok(Storage::Bindings(Box::new(BoundPools::new(
                    session,
                    layout,
                    ports,
                    try_capture,
                    layer.unwrap_or(0),
                )?)))
            },
        )
    }

    fn compile_reader(
        &self,
        layout: ReplicaLayout,
        region: KvRowRegion,
        builder: SessionBuilder,
        limit: Option<usize>,
        selected: Option<usize>,
        storage: impl FnOnce(&InferenceSession, ReplicaLayout, &ReaderPorts) -> Result<Storage>,
    ) -> Result<ReplicaRowSession> {
        let (layer, size) = {
            let loan = self.read()?;
            let cache = loan.cache();
            let layer = if let Some(index) = selected {
                let layers = geometries(cache)?;
                *layers.get(index).with_context(|| {
                    format!(
                        "paged KV layer {index} is out of range, select a layer below {}",
                        layers.len()
                    )
                })?
            } else {
                geometry(cache)?
            };
            (layer, cache.page_table.page_size())
        };
        let query_width = layout.query_width(&region, size)?;
        let read_counts = (!region.appends())
            .then(|| region.specialize_reads(query_width, layer.key_width))
            .transpose()
            .map_err(anyhow::Error::msg)?;
        let heads = region.query_heads();
        ensure!(
            heads > 0 && heads.is_multiple_of(layer.num_kv_heads),
            "cannot group {heads} query heads over {} KV heads, select a compatible replica",
            layer.num_kv_heads
        );
        let schedule::ReaderPlan {
            layout,
            order,
            graph,
            ports,
            schedule,
        } = plan_readers(layout, layer, size, &region, query_width, limit)?;
        let session = builder
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .build()
            .context("compile the paged KV reader with the requested session placement")?;
        let host = session.host_tensor_allocator()?;
        let has_normalizers = region.reader_options().any(|rule| rule.log_normalizer);
        let projection = Projection {
            order,
            lanes: Vec::new(),
            spans: Vec::new(),
        };
        Ok(ReplicaRowSession {
            region,
            has_normalizers,
            projection,
            reader: RowReader {
                storage: storage(&session, layout, &ports)?,
                store: Arc::downgrade(&self.0),
                layout,
                session,
                layer,
                page_size: size,
                read_counts,
                schedule,
                initialized: false,
                outputs: ports.outputs,
                staging: ports
                    .stages
                    .iter()
                    .zip(&ports.shapes[POOL_PORTS..])
                    .map(|(&source, (name, dtype, shape))| {
                        Ok(Staged {
                            changes: None,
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
    /// Number of synchronous session runs for one admitted query batch.
    /// Provider kernels and device submissions can differ from this count.
    pub fn runs_per_batch(&self) -> usize {
        self.reader.schedule.runs(self.region.readers())
    }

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
            Storage::Tensors(_) | Storage::Shared(..) => &[],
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
            Storage::Tensors(_) | Storage::Shared(..) => None,
        }
    }

    pub fn captured_segments(&self) -> usize {
        self.reader.session.captured_graph_segment_count()
    }

    /// Warm selected absolute page ranges before Q is ready on this reader.
    /// Supply one to `layout.batch` ready histories (one table row each) and ordered,
    /// non-overlapping ranges with page-aligned starts. A partial batch warms
    /// pages only, without assigning final lanes or uploading a table.
    /// Each range may end mid-page. The byte limit includes padding and indices.
    /// Call on a separate execution owner to overlap another layer's work.
    /// A later read always derives visibility from its own graph and inputs.
    pub fn prefetch(
        &mut self,
        batch: &[(ReplicaInput<'_>, &[Range<usize>])],
        max_upload_bytes: usize,
    ) -> Result<ReplicaWrites> {
        let reader = &mut self.reader;
        let layout = reader.layout.projection();
        ensure!(
            reader.read_counts.is_some(),
            "prefetch requires a read-only region, stage appends under the writer ticket"
        );
        let Storage::Bindings(pools) = &mut reader.storage else {
            anyhow::bail!("prefetch requires persistent bindings, compile a bound reader");
        };
        ensure!(
            (1..=layout.batch).contains(&batch.len()),
            "prefetch expects 1 to {} ready histories, got {}, supply a nonempty subset of the batch",
            layout.batch,
            batch.len()
        );
        let store = PagedKvStore(reader.store.upgrade().ok_or(StateConflict::Foreign)?);
        let page = reader.page_size;
        self.projection.clear();
        for (lane, (input, ranges)) in batch.iter().enumerate() {
            ensure!(
                input.queries == NonZeroUsize::MIN
                    && !ranges.is_empty()
                    && ranges.len() <= layout.blocks_per_sequence,
                "prefetch lane {lane} needs one table row and between 1 and {} ranges",
                layout.blocks_per_sequence
            );
            let base = self.projection.spans.len();
            let mut offset = 0;
            let mut previous = 0;
            for range in *ranges {
                ensure!(
                    range.start >= previous
                        && range.start.is_multiple_of(page)
                        && !range.is_empty()
                        && range.end <= input.history.rows(),
                    "prefetch lane {lane} range {range:?} must be ordered, nonempty, aligned to {page} and within {} committed rows",
                    input.history.rows()
                );
                ensure!(
                    range.len() <= page * layout.blocks_per_sequence - offset,
                    "prefetch lane {lane} exceeds {} blocks, narrow the ranges or increase capacity",
                    layout.blocks_per_sequence
                );
                self.projection.spans.push(PageSpan {
                    start: range.start,
                    end: range.end,
                    offset,
                });
                offset += range.len().next_multiple_of(page);
                previous = range.end;
            }
            self.projection
                .lanes
                .push(base..self.projection.spans.len());
        }
        let inputs = batch
            .iter()
            .zip(self.projection.keys())
            .map(|((input, _), keys)| ReplicaInput {
                spans: keys.0,
                ..*input
            })
            .collect::<Vec<_>>();
        layout.require_fit(pools.upload(&store, layout, &inputs, Some(max_upload_bytes))?)
    }

    /// Read each compiled query group over every borrowed, nonempty history.
    /// Each reader keeps its declared query alignment. Within each
    /// group Q and contexts use head, query, component order. The result
    /// groups follow batch order, then graph reader order. No writer or successor is created.
    /// Requested log normalizers follow head and query order within each reader.
    /// ReplicaWrites counts changes to the replica alone.
    pub fn read(
        &mut self,
        batch: &[(&PagedHistory, KvRowInputs<'_>)],
    ) -> Result<(PagedBatchOutputs, ReplicaWrites)> {
        self.read_views(batch, |history| history)
    }

    pub(in super::super) fn read_views<H>(
        &mut self,
        batch: &[(&H, KvRowInputs<'_>)],
        history_of: fn(&H) -> &PagedHistory,
    ) -> Result<(PagedBatchOutputs, ReplicaWrites)> {
        let counts = self.reader.read_counts.as_ref().context(
            "this paged region appends KV, use stage or stage_chunks with a write ticket",
        )?;
        let total = self.reader.layout.batch;
        ensure!(
            batch.len() == total,
            "paged batch has {} histories, supply exactly {total}",
            batch.len()
        );
        let store = PagedKvStore(self.reader.store.upgrade().ok_or(StateConflict::Foreign)?);
        let mut rows = Vec::with_capacity(total);
        self.projection.clear();
        // Geometry was fixed at compilation. The only cache loan needed
        // is the one that validates and projects all pages together.
        let layer = self.reader.layer;
        for (index, &(view, feeds)) in batch.iter().enumerate() {
            let history = history_of(view);
            if !Arc::ptr_eq(&history.store.0, &store.0) {
                return Err(StateConflict::Foreign.into());
            }
            let row = self
                .region
                .bind_rows(
                    KvHistory {
                        batch: 1,
                        heads: layer.num_kv_heads,
                        length: history.rows(),
                        key_width: layer.key_width,
                        value_width: layer.value_width,
                    },
                    counts,
                    feeds,
                )
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("bind paged read {index} at length {}", history.rows()))?;
            self.projection.push(&self.reader, &row, index)?;
            rows.push(row);
        }
        let mut reads = Borrowed {
            batch,
            history_of,
            outputs: self.allocate_outputs(total),
        };
        let writes = self
            .reader
            .dispatch(&store, &rows, &mut self.projection, &mut reads)?;
        Ok((reads.outputs, writes))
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
                outputs: PagedRowOutputs {
                    contexts: chunk.outputs.contexts.pop().expect("one row per step"),
                    normalizers: chunk.outputs.normalizers.pop().unwrap_or_default(),
                },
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
        ensure!(
            self.region.appends(),
            "this paged region only reads history, use read with borrowed versions instead of reserving a writer"
        );
        let total = self.reader.layout.queries;
        let store = PagedKvStore(self.reader.store.upgrade().ok_or(StateConflict::Foreign)?);
        let mut loan = store.write()?;
        let cache = loan.cache();
        let mut rows = Vec::new();
        self.projection.clear();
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
            for (offset, row) in rows[start..].iter().enumerate() {
                self.projection.push(&self.reader, row, start + offset)?;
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
                outputs: self.allocate_outputs(count),
                bytes_read: 0,
            });
        }
        drop(loan);
        let writes =
            self.reader
                .dispatch(&store, &rows, &mut self.projection, pending.as_mut_slice())?;
        Ok((pending, writes))
    }

    fn allocate_outputs(&self, count: usize) -> PagedBatchOutputs {
        let readers = self.region.readers();
        let mut normalizers = Vec::new();
        if self.has_normalizers {
            normalizers.resize_with(count, || {
                RowNormalizers(vec![None; readers].into_boxed_slice())
            });
        }
        PagedBatchOutputs {
            contexts: (0..count).map(|_| Vec::with_capacity(readers)).collect(),
            normalizers,
        }
    }
}

// Flatten query rows without copying contexts or manufacturing tickets
// for immutable histories. Both paths validate the same output contract.
trait QueryBatch {
    fn inputs(&self) -> impl Iterator<Item = ReplicaInput<'_>>;
    fn groups(&mut self) -> impl Iterator<Item = &mut PagedBatchOutputs>;
    fn ensure_active(&self) -> Result<()>;
}

struct Borrowed<'a, H> {
    batch: &'a [(&'a H, KvRowInputs<'a>)],
    history_of: fn(&H) -> &PagedHistory,
    outputs: PagedBatchOutputs,
}

impl<H> QueryBatch for Borrowed<'_, H> {
    fn inputs(&self) -> impl Iterator<Item = ReplicaInput<'_>> {
        self.batch
            .iter()
            .map(|(view, _)| (self.history_of)(view).replica_input(NonZeroUsize::MIN))
    }
    fn groups(&mut self) -> impl Iterator<Item = &mut PagedBatchOutputs> {
        std::iter::once(&mut self.outputs)
    }
    fn ensure_active(&self) -> Result<()> {
        Ok(())
    }
}

impl QueryBatch for [PendingPagedChunk] {
    fn inputs(&self) -> impl Iterator<Item = ReplicaInput<'_>> {
        self.iter().flat_map(|p| {
            std::iter::repeat_n(
                ReplicaInput {
                    append_base: Some(p.ticket.base().get()),
                    ..p.next.replica_input(NonZeroUsize::MIN)
                },
                p.outputs.contexts.len(),
            )
        })
    }
    fn groups(&mut self) -> impl Iterator<Item = &mut PagedBatchOutputs> {
        self.iter_mut().map(|chunk| &mut chunk.outputs)
    }
    fn ensure_active(&self) -> Result<()> {
        for chunk in self {
            chunk.ticket.ensure_active()?;
        }
        Ok(())
    }
}

impl Projection {
    fn clear(&mut self) {
        self.lanes.clear();
        self.spans.clear();
    }

    fn keys(&self) -> impl Iterator<Item = ProjectedKeys<'_>> {
        self.lanes
            .iter()
            .map(|lane| ProjectedKeys(&self.spans[lane.clone()]))
    }

    // Windows advance monotonically. Collect their page intervals before
    // creating any fork, then merge overlapping or adjacent runs in place.
    fn push(&mut self, reader: &RowReader, row: &BoundKvRows<'_>, index: usize) -> Result<()> {
        self.project(row, index, reader.page_size, reader.layout, false)
    }

    // The first placement counted distinct physical pages, including
    // sharing across lanes. Only try again if at least one page vanished.
    fn fit_pool(
        &mut self,
        rows: &[BoundKvRows<'_>],
        page: usize,
        layout: ReplicaLayout,
    ) -> Result<bool> {
        let blocks = |spans: &[PageSpan]| {
            spans
                .iter()
                .map(|s| (s.end - s.start).div_ceil(page))
                .sum::<usize>()
        };
        let before = blocks(&self.spans);
        self.clear();
        for (index, row) in rows.iter().enumerate() {
            self.project(row, index, page, layout, true)?;
        }
        Ok(blocks(&self.spans) < before)
    }

    fn project(
        &mut self,
        row: &BoundKvRows<'_>,
        index: usize,
        page: usize,
        layout: ReplicaLayout,
        compact: bool,
    ) -> Result<()> {
        let capacity = page * layout.blocks_per_sequence;
        let base = self.spans.len();
        let mut first = row.read_len();
        let mut end = 0;
        for query in row.queries().iter().filter(|q| q.valid_keys > 0) {
            let (lo, _) = AttentionWindow::reader_range(query, row.read_len(), query.count);
            let (_, hi) = AttentionWindow::reader_range(query, row.read_len(), 1);
            if lo < hi {
                let start = lo - lo % page;
                if self.order != PageOrder::Contiguous {
                    self.spans.push(PageSpan {
                        start,
                        end: hi,
                        offset: 0,
                    });
                }
                first = first.min(start);
                end = end.max(hi);
            }
        }
        if self.spans.len() == base {
            self.spans.push(PageSpan {
                start: first.min(end),
                end,
                offset: 0,
            });
        }
        let runs = &mut self.spans[base..];
        runs.sort_unstable_by_key(|s| s.start);
        let mut last = 0;
        for i in 1..runs.len() {
            let mut next = runs[i];
            let prev = &mut runs[last];
            let boundary = prev.end.next_multiple_of(page);
            if next.start <= boundary {
                prev.end = prev.end.max(next.end);
            } else {
                prev.end = boundary;
                next.offset = if self.order == PageOrder::Compact {
                    prev.offset + (boundary - prev.start)
                } else {
                    next.start - first
                };
                last += 1;
                runs[last] = next;
            }
        }
        let tail = runs[last];
        let required = tail.offset + (tail.end - tail.start);
        self.spans.truncate(base + last + 1);
        if (compact || required > capacity)
            && let Some(keep) = Self::padding(row)
        {
            ensure!(
                self.fit_padding(&keep[..end], base, page, capacity),
                "paged query {index} needs more than {} visible pages, increase blocks_per_sequence",
                layout.blocks_per_sequence
            );
        } else {
            ensure!(
                required <= capacity,
                "paged query {index} needs {required} keys from rows {}..{end} in {capacity} replica slots, increase blocks_per_sequence",
                first.min(end)
            );
        }
        self.lanes.push(base..self.spans.len());
        Ok(())
    }

    // Only inspect mask bytes when the ordinary projection cannot fit.
    // Dropping a column changes distances and query alignment. Every
    // reader must be position independent and exclude the entire page.
    fn padding<'a>(row: &BoundKvRows<'a>) -> Option<&'a [u8]> {
        let region = row.region();
        if region.appends() || !identical(region.reader_score_sources()) {
            return None;
        }
        let mut shared = None;
        for q in row.queries() {
            let KvScore::Mask(KvRowMask::Boolean([1, 1, 1, width], keep)) = q.score else {
                return None;
            };
            if width != row.read_len() || q.options.visibility != Default::default() {
                return None;
            }
            shared = Some(keep);
        }
        shared
    }

    fn fit_padding(&mut self, keep: &[u8], base: usize, page: usize, capacity: usize) -> bool {
        self.spans.truncate(base);
        let mut offset = 0;
        for (i, visible) in keep.chunks(page).enumerate() {
            if !visible.contains(&1) {
                continue;
            }
            if offset == capacity {
                return false;
            }
            let start = i * page;
            if let Some(last) = self.spans[base..].last_mut().filter(|s| s.end == start) {
                last.end += visible.len();
            } else {
                self.spans.push(PageSpan {
                    start,
                    end: start + visible.len(),
                    offset,
                });
            }
            offset += page;
        }
        // An empty list means the complete history to index_rows.
        if offset == 0 {
            self.spans.push(PageSpan {
                start: 0,
                end: 0,
                offset: 0,
            });
        }
        true
    }
}

impl RowReader {
    // No cache loan or mutable page access survives into reader execution.
    fn dispatch(
        &mut self,
        store: &PagedKvStore,
        rows: &[BoundKvRows<'_>],
        projection: &mut Projection,
        batch: &mut (impl QueryBatch + ?Sized),
    ) -> Result<ReplicaWrites> {
        let session = &mut self.session;
        enum Reader<'a> {
            Tensors(&'a mut PagedReplica, Option<&'a mut Tensor>),
            Bindings(&'a mut BoundPools),
        }
        // Retain exclusive access through all synchronous consumers, even
        // when the session needs multiple dispatches for one query batch.
        let mut shared;
        let mut sibling;
        let mut program = match &mut self.storage {
            Storage::Tensors(replica) => Reader::Tensors(replica, None),
            Storage::Shared(group, table) => {
                shared = group.acquire()?;
                sibling = table
                    .as_ref()
                    .map(|slot| {
                        slot.get()
                            .context("missing compiled page table, rebuild the reader group")?
                            .try_lock()
                            .map_err(|_| {
                                anyhow::anyhow!(
                                    "sibling page table unavailable, rebuild the reader group"
                                )
                            })
                    })
                    .transpose()?;
                Reader::Tensors(&mut shared.replica, sibling.as_deref_mut())
            }
            Storage::Bindings(pools) => Reader::Bindings(pools),
        };
        let layout = self.layout.projection();
        let mut upload = |projection: &Projection| {
            let inputs = batch
                .inputs()
                .zip(projection.keys())
                .map(|(input, keys)| ReplicaInput {
                    spans: keys.0,
                    ..input
                })
                .collect::<Vec<_>>();
            match &mut program {
                Reader::Tensors(replica, table) => {
                    replica.upload(&inputs, super::Indices::Table, table.as_deref_mut())
                }
                Reader::Bindings(pools) => pools.upload(store, layout, &inputs, None),
            }
        };
        // None is a pre-write capacity refusal. Never retry a transfer,
        // a provider call or an append under a different visibility rule.
        let mut writes = upload(projection)?;
        if writes.is_none()
            && self.read_counts.is_some()
            && projection.fit_pool(rows, self.page_size, layout)?
        {
            writes = upload(projection)?;
        }
        let writes = layout.require_fit(writes)?;
        let readers = rows[0].queries().len();
        for base in 0..self.schedule.runs(readers) {
            batch.ensure_active()?;
            let refresh = if !self.initialized {
                Refresh::Initial
            } else if base == 0 {
                Refresh::Batch
            } else {
                Refresh::Reader
            };
            // Staging doubles as the mirror of completed mask uploads.
            // An interrupted fill or partial upload invalidates that proof.
            let compare_masks = self.initialized && matches!(program, Reader::Bindings(_));
            self.initialized = false;
            for port in &mut self.staging {
                if port.source.active(refresh) {
                    port.fill(rows, projection, base, compare_masks)?;
                }
            }
            let result;
            let failure = || {
                format!(
                    "execute paged KV reader group at {base}, discard tentative rows on failure"
                )
            };
            let tensors = match &mut program {
                Reader::Bindings(pools) => pools
                    .read(session, &self.staging, refresh)
                    .with_context(failure)?,
                Reader::Tensors(view, table) => {
                    let [keys, values] = &view.layers[0];
                    let mut feeds = Vec::with_capacity(POOL_PORTS + self.staging.len());
                    feeds.extend([
                        ("blocks", table.as_deref().unwrap_or(&view.indices[0])),
                        ("keys", keys),
                        ("values", values),
                    ]);
                    feeds.extend(self.staging.iter().map(|p| (p.name.as_str(), &p.tensor)));
                    result = session.run(&feeds).with_context(failure)?;
                    result.as_slice()
                }
            };
            // After a failed first upload the next attempt must still
            // initialize all constant bindings.
            self.initialized = true;
            ensure!(
                tensors.len() == self.outputs.len(),
                "paged KV reader returned {} outputs, expected {}, check output placement",
                tensors.len(),
                self.outputs.len()
            );
            for (port, tensor) in self.outputs.iter().zip(tensors) {
                port.unpack(tensor, self.schedule, base, readers, batch)?;
            }
        }
        batch.ensure_active()?;
        ensure!(
            batch
                .groups()
                .flat_map(|g| &g.contexts)
                .all(|c| c.len() == readers),
            "incomplete paged KV outputs, check provider completion before retrying"
        );
        Ok(writes)
    }
}

// One table and two fixed pools precede all per-batch operands and outputs.
pub(super) const POOL_PORTS: usize = 3;
pub(super) struct ReaderPorts {
    outputs: Vec<Output>,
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

fn identical<T: PartialEq>(mut values: impl Iterator<Item = T>) -> bool {
    values
        .next()
        .is_some_and(|first| values.all(|value| value == first))
}

impl RowBounds {
    fn visibility(
        self,
        g: &mut Graph,
        bounds: ValueId,
        batch: usize,
        rows: usize,
        time: usize,
    ) -> ValueId {
        // Keep the ramp symbolic so constructing a candidate before budget
        // admission stays O(1). Gather preserves the INT32 bounds in providers
        // whose standalone Split is restricted to floating-point inputs.
        let args = [0, time as i32, 1].map(|value| {
            let id = g.create_value(DataType::Int32, static_shape([]));
            g.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int32,
                    vec![],
                    value.to_le_bytes().to_vec(),
                ))),
            );
            Some(id)
        });
        let keys = g.create_value(DataType::Int32, static_shape([time]));
        g.insert_node(Node::new(NodeId(0), "Range", args.to_vec(), vec![keys]));
        let (lower, upper) = if self == RowBounds::Interval {
            let [start, end] = [0i32, 1].map(|index| {
                let column = g.create_value(DataType::Int32, static_shape([1]));
                g.set_initializer(
                    column,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int32,
                        vec![1],
                        index.to_le_bytes().to_vec(),
                    ))),
                );
                let result = g.create_value(DataType::Int32, static_shape([batch, 1, rows, 1]));
                let mut gather = Node::new(
                    NodeId(0),
                    "Gather",
                    vec![Some(bounds), Some(column)],
                    vec![result],
                );
                gather.attributes.insert("axis".into(), Attribute::Int(3));
                g.insert_node(gather);
                result
            });
            (Some(start), end)
        } else {
            (None, bounds)
        };
        let mut predicate = |op, lhs, rhs| {
            let result = g.create_value(DataType::Bool, static_shape([batch, 1, rows, time]));
            g.insert_node(Node::new(
                NodeId(0),
                op,
                vec![Some(lhs), Some(rhs)],
                vec![result],
            ));
            result
        };
        let before = predicate("Less", keys, upper);
        if let Some(lower) = lower {
            let after = predicate("GreaterOrEqual", keys, lower);
            predicate("And", after, before)
        } else {
            before
        }
    }
}

fn reader_graph(
    layout: ReplicaLayout,
    layer: LayerTensorConfig,
    size: usize,
    region: &KvRowRegion,
    policies: &[Policy],
    schedule: Schedule,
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
    let heads = schedule.heads(region);
    let mut ports = ReaderPorts {
        outputs: Vec::new(),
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
    // A single program can be executed serially for several readers.
    // Keep an input live across those executions only if all sources and
    // the staging transformation agree. Every new batch refreshes it.
    let serial = matches!(schedule, Schedule::Serial);
    let shared_lengths = serial && identical(region.reader_length_sources());
    let mut lengths = std::collections::HashMap::new();
    for (i, (policy, source)) in policies
        .iter()
        .zip(region.reader_length_sources())
        .enumerate()
    {
        if policy.needs_lengths() {
            let number = lengths.len();
            lengths.entry(source).or_insert_with(|| {
                ports.stages.push(Operand::Lengths {
                    index: i,
                    shared: shared_lengths,
                });
                input(port_name("lengths", number), DataType::Int64, vec![batch])
            });
        }
    }
    // All leading readers see the same projection starting at key zero.
    // A single padding row covers every query even for ragged histories.
    let prefix = policies
        .iter()
        .any(|p| p.window == Window::PaddedStart)
        .then(|| {
            ports.stages.push(Operand::Prefix);
            input("prefix".into(), DataType::Int32, vec![batch, 1, 1, 1])
        });
    let shared_query = serial && identical(region.reader_queries());
    let shared_mask = serial
        && identical(
            region.reader_score_sources().zip(
                region
                    .reader_options()
                    .map(|rule| rule.attention.visibility.left),
            ),
        );
    let mut queries = std::collections::HashMap::new();
    let mut readers = Vec::new();
    for (i, (policy, source)) in policies.iter().zip(region.reader_queries()).enumerate() {
        // Deduplicate by graph provenance, never by matching runtime values.
        let q = *queries.entry(source).or_insert_with(|| {
            ports.stages.push(match schedule {
                Schedule::Packed { kv_heads, .. } => Operand::PackedQueries { kv_heads },
                _ => Operand::Query {
                    index: i,
                    shared: shared_query,
                },
            });
            input(
                port_name("q", i),
                DataType::Float32,
                vec![batch, heads, policy.width, layer.key_width],
            )
        });
        let mut padding = None;
        let mask = match policy.score {
            ScorePort::Plain | ScorePort::Shared { .. } => None,
            ScorePort::Rows(dtype, heads) | ScorePort::Repeated(dtype, heads) => {
                let repeated = matches!(policy.score, ScorePort::Repeated(..));
                ports.stages.push(Operand::Mask {
                    stage: if repeated {
                        MaskStage::Repeated
                    } else {
                        MaskStage::Rows {
                            align_in_graph: policy.window != Window::InMask,
                        }
                    },
                    rows: policy.mask_rows,
                    index: i,
                    heads,
                    shared: shared_mask,
                });
                Some(input(
                    port_name("mask", i),
                    dtype,
                    vec![
                        batch,
                        heads,
                        policy.mask_rows,
                        if repeated { 1 } else { time },
                    ],
                ))
            }
            ScorePort::Bounds(kind, padding_heads) => {
                if let Some(h) = padding_heads {
                    ports.stages.push(Operand::Mask {
                        stage: MaskStage::Padding,
                        rows: 1,
                        index: i,
                        heads: h,
                        shared: shared_mask,
                    });
                    padding = Some(input(
                        port_name("padding", i),
                        DataType::Bool,
                        vec![batch, h, 1, time],
                    ));
                }
                ports.stages.push(Operand::Bounds {
                    kind,
                    window: false,
                    index: i,
                    shared: shared_mask,
                });
                Some(input(
                    port_name(
                        if kind == RowBounds::End {
                            "ends"
                        } else {
                            "bounds"
                        },
                        i,
                    ),
                    DataType::Int32,
                    vec![batch, 1, policy.width, kind.words()],
                ))
            }
            ScorePort::Linear { index, heads } => {
                ports.stages.push(Operand::Linear(index));
                Some(input(
                    port_name("bias", i),
                    DataType::Float32,
                    vec![1, heads, 1, time],
                ))
            }
        };
        let window = if let Window::Rebased(kind) = policy.window {
            ports.stages.push(Operand::Bounds {
                kind,
                window: true,
                index: i,
                shared: false,
            });
            let id = input(
                port_name("window", i),
                DataType::Int32,
                vec![batch, 1, policy.width, kind.words()],
            );
            Some((kind, id))
        } else {
            None
        };
        readers.push((q, mask, policy, padding, window));
    }
    let padding_row = prefix.map(|end| RowBounds::End.visibility(&mut g, end, batch, 1, time));
    for (_, mask, policy, padding, window) in &mut readers {
        if let ScorePort::Bounds(kind, heads) = policy.score {
            let bounds = mask.context("missing paged score bounds, rebuild the replica reader")?;
            let visible = kind.visibility(&mut g, bounds, batch, policy.width, time);
            *mask = Some(if let Some(h) = heads {
                let result =
                    g.create_value(DataType::Bool, static_shape([batch, h, policy.width, time]));
                g.insert_node(Node::new(
                    NodeId(0),
                    "And",
                    vec![Some(visible), *padding],
                    vec![result],
                ));
                result
            } else {
                visible
            });
        }
        let visibility = if let Some((kind, bounds)) = *window {
            Some((
                kind.visibility(&mut g, bounds, batch, policy.width, time),
                policy.width,
            ))
        } else if policy.window == Window::PaddedStart {
            padding_row.map(|row| (row, 1))
        } else {
            None
        };
        // And and Where broadcast a singleton key over the visibility row.
        // Only a direct Attention operand needs an explicit Expand, because
        // a short mask there hides the remaining keys.
        if let Some((visible, rows)) = visibility {
            *mask = Some(match *mask {
                None => visible,
                Some(operand) => {
                    let value = g.value(operand);
                    let dtype = value.tensor_dtype().context("missing replica score type")?;
                    let h = value.shape()[1]
                        .as_static()
                        .context("missing replica score heads")?;
                    let u = value.shape()[2]
                        .as_static()
                        .context("missing replica score rows")?;
                    let result = g.create_value(dtype, static_shape([batch, h, u.max(rows), time]));
                    let mut inputs = vec![Some(visible), Some(operand)];
                    let op = if dtype == DataType::Bool {
                        "And"
                    } else {
                        let hidden = g.create_value(DataType::Float32, static_shape([]));
                        g.set_initializer(
                            hidden,
                            WeightRef::Inline(Arc::new(TensorData::from_raw(
                                DataType::Float32,
                                vec![],
                                f32::NEG_INFINITY.to_le_bytes().to_vec(),
                            ))),
                        );
                        inputs.push(Some(hidden));
                        "Where"
                    };
                    g.insert_node(Node::new(NodeId(0), op, inputs, vec![result]));
                    result
                }
            });
        } else if let ScorePort::Repeated(dtype, heads) = policy.score {
            let target = g.create_value(DataType::Int64, static_shape([1]));
            g.set_initializer(
                target,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (time as i64).to_le_bytes().to_vec(),
                ))),
            );
            let expanded =
                g.create_value(dtype, static_shape([batch, heads, policy.mask_rows, time]));
            g.insert_node(Node::new(
                NodeId(0),
                "Expand",
                vec![*mask, Some(target)],
                vec![expanded],
            ));
            *mask = Some(expanded);
        }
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
    for (i, (&(q, mask, policy, _, _), source)) in readers
        .iter()
        .zip(region.reader_length_sources())
        .enumerate()
    {
        let mask = match policy.score {
            ScorePort::Shared { reader } => Some(
                readers[reader]
                    .1
                    .context("shared score binding missing, rebuild the replica reader")?,
            ),
            _ => mask,
        };
        let mut inputs = vec![Some(q), Some(key), Some(value)];
        inputs.push(mask);
        if policy.needs_lengths() {
            inputs.extend([None, None, Some(lengths[&source])]);
        }
        let out = ports.output(
            &mut g,
            i,
            Kind::Context,
            [batch, heads, policy.width, layer.value_width],
        );
        let mut attention = Node::new(NodeId(0), "Attention", inputs, vec![out]);
        attention.attributes = policy.attention.attributes().map_err(anyhow::Error::msg)?;
        if policy.log_normalizer {
            // Keep scores internal. Providers can fuse the sole key-axis
            // reduction, while other placements execute ordinary ONNX.
            let scores = g.create_value(
                DataType::Float32,
                static_shape([batch, heads, policy.width, time]),
            );
            attention.set_outputs(vec![Some(out), None, None, Some(scores)]);
            attention.attributes.insert(
                "qk_matmul_output_mode".into(),
                Attribute::Int(KvScoreMode::Masked as i64),
            );
            g.insert_node(attention);
            let axis = g.create_value(DataType::Int64, static_shape([1]));
            g.set_initializer(
                axis,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int64,
                    vec![1],
                    (-1i64).to_le_bytes().to_vec(),
                ))),
            );
            let z = ports.output(
                &mut g,
                i,
                Kind::LogNormalizer,
                [batch, heads, policy.width, 1],
            );
            g.insert_node(Node::new(
                NodeId(0),
                "ReduceLogSumExp",
                vec![Some(scores), Some(axis)],
                vec![z],
            ));
        } else {
            g.insert_node(attention);
        }
    }
    Ok((g, ports))
}

#[cfg(test)]
#[test]
fn shared_projection_declines_overlap_without_holding_the_page_store() -> Result<()> {
    use nxrt_kv::{KvDType, PageTensorConfig, PagedKvCache};
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 16,
            dtype: KvDType::F32,
        },
        2,
    ))?;
    let group = store
        .host_replica(
            ReplicaLayout {
                blocks: 2,
                batch: 2,
                blocks_per_sequence: 2,
                queries: 2,
            },
            &nxrt_session::HostTensorAllocator::standalone(),
        )?
        .into_reader_group();
    let other = group.clone();
    let loan = group.acquire()?;
    let busy = other
        .acquire()
        .err()
        .expect("a second writer must be declined");
    assert!(busy.is::<super::super::PagedStoreBusy>());
    let head = store.start()?;
    assert_eq!(head.pin()?.get().rows(), 0);
    drop(loan);
    // A pending compiler holds no projection lock. It prevents a second
    // reservation of its shape without blocking unrelated readers.
    let pending = group.acquire()?.table([1, 2])?.unwrap();
    let conflict = other.acquire()?.table([1, 2]).unwrap_err();
    assert!(conflict.is::<super::super::PagedStoreBusy>());
    assert!(other.acquire()?.table([2, 2])?.is_none());
    let narrow = other.acquire()?.table([1, 1])?.unwrap();
    assert!(!Arc::ptr_eq(&pending, &narrow));
    drop(pending);
    let ready = other.acquire()?.table([1, 2])?.unwrap();
    let tensor = Tensor::zeros(DataType::Int32, vec![1, 2])?;
    assert!(ready.set(Mutex::new(tensor)).is_ok());
    let second = group.acquire()?.table([1, 2])?.unwrap();
    assert!(Arc::ptr_eq(&ready, &second));
    drop((ready, second));
    assert!(group.acquire()?.table([1, 2])?.unwrap().get().is_none());
    drop(group);
    drop(store);
    drop(head);
    assert!(other.acquire()?.replica.store.upgrade().is_none());
    Ok(())
}
