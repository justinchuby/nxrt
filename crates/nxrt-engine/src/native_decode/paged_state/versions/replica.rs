//! Read-only token-major projection of immutable histories. The source pool
//! keeps page authority. A replica owns its allocations and local slot map.
mod bound;
mod dispatch;
pub use dispatch::{ReplicaRowGroup, ReplicaRowSession};

use super::{PagedHistory, PagedKvStore};
use crate::{ProcessorAllocationRole, ProcessorAllocationScope};
use anyhow::{Context, Result, ensure};
use nxrt_ep_api::{ExternalDeviceAllocation, abi::shared_tensor::PluginSharedTensorAllocator};
use nxrt_ir::DataType;
use nxrt_kv::{PAGED_BLOCK_TABLE_PAD, PageId, PagedIndexRow, PagedKvCache, PagedRequest};
use nxrt_session::{HostTensorAllocator, Tensor, state::StateConflict};
use std::{
    collections::HashMap,
    num::NonZeroUsize,
    sync::{Arc, Mutex, Weak},
};

/// Blocks and table width are upper bounds. For a compiled read-only
/// bank, `queries / batch` is the widest reader and the specialization
/// of symbolic query axes. Shorter fixed readers keep their own extent.
/// Appending readers use one projected prefix per query. A raw projection
/// still supplies exactly `queries` slot mappings.
#[derive(Clone, Copy)]
pub struct ReplicaLayout {
    pub blocks: usize,
    pub batch: usize,
    pub blocks_per_sequence: usize,
    pub queries: usize,
}

impl ReplicaLayout {
    fn require_fit(self, writes: Option<ReplicaWrites>) -> Result<ReplicaWrites> {
        writes.with_context(|| format!(
            "batch needs at least {} distinct pages, increase replica capacity from {} or split the batch",
            self.blocks + 1, self.blocks
        ))
    }

    fn validate(self, size: usize) -> Result<()> {
        let Self {
            blocks,
            batch,
            blocks_per_sequence: width,
            queries,
        } = self;
        ensure!(
            nxrt_kv::is_valid_paged_block_size(size),
            "paged replica needs a power-of-two block size of at least 16, got {size}"
        );
        let max = i32::MAX as usize;
        ensure!(
            blocks > 0
                && blocks <= max / size
                && batch > 0
                && batch <= queries
                && queries <= max
                && width > 0
                && width <= blocks
                && batch <= max / width
                && queries <= batch.saturating_mul(width * size),
            "invalid replica shape ({blocks} blocks, batch {batch}, width {width}, queries {queries}), use positive INT32 extents and at least one query per sequence within capacity"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct ReplicaInput<'a> {
    history: &'a PagedHistory,
    // Only the pure append path has a pinned, unchanged parent prefix.
    append_base: Option<&'a PagedHistory>,
    queries: NonZeroUsize,
    // Raw update views bind the entire history. A reader supplies at
    // least one span, including 0..0 for an empty projection.
    spans: &'a [PageSpan],
}

/// Page-aligned source and destination in units of keys. Only the last
/// span in a lane may have a partial final page.
#[derive(Clone, Copy)]
struct PageSpan {
    start: usize,
    end: usize,
    offset: usize,
}

impl PagedHistory {
    /// The last `queries` committed rows supply the slot mapping.
    pub fn replica_input(&self, queries: NonZeroUsize) -> ReplicaInput<'_> {
        ReplicaInput {
            history: self,
            append_base: None,
            queries,
            spans: &[],
        }
    }
}

/// Writes to backing during this bind. Excludes initial allocation and any
/// subsequent EP transfers. Count clearing separately from live payload.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaWrites {
    /// Nonempty slots refreshed, including those with only a suffix cleared.
    pub pages: usize,
    pub kv_bytes: usize,
    pub cleared_bytes: usize,
    pub index_bytes: usize,
}

/// Synchronous tensor loan. Finish all reads before releasing this view.
/// No mutable bindings or authority to update the original KV are granted.
pub struct ReplicaView<'a> {
    /// Separate K/V per layer, each [block, row, kv_head, component_width].
    pub layers: &'a [[Tensor; 2]],
    /// Local block numbers, padded to the configured row width.
    pub block_table: &'a Tensor,
    pub slot_mapping: &'a Tensor,
    pub past_seqlens: &'a Tensor,
    pub cumulative_sequence_length: &'a Tensor,
    pub writes: ReplicaWrites,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Source {
    page: PageId,
    generation: Option<u64>,
    rows: usize,
}

impl Source {
    fn has_generation(self, generation: Option<u64>) -> bool {
        self.generation.is_some() && self.generation == generation
    }

    fn same_allocation(self, other: Self) -> bool {
        self.page == other.page && self.has_generation(other.generation)
    }

    fn is_live(self, cache: &PagedKvCache) -> bool {
        cache
            .page_table
            .pages()
            .get(&self.page)
            .is_some_and(|page| {
                page.ref_count > 0 && self.has_generation(page.allocation_generation())
            })
    }
}

#[derive(Clone)]
struct ReplicaAllocator {
    host: HostTensorAllocator,
    shared: Option<(Arc<PluginSharedTensorAllocator>, ProcessorAllocationScope)>,
}

struct Payload {
    dtype: DataType,
    shape: Vec<usize>,
    bytes: usize,
}

impl Payload {
    fn new(dtype: DataType, shape: Vec<usize>) -> Result<Self> {
        let bytes = nxrt_ir::checked_expected_bytes(dtype, &shape)
            .filter(|&bytes| bytes > 0 && bytes <= isize::MAX as usize)
            .with_context(|| format!("invalid paged replica {dtype:?} shape {shape:?}, reduce capacity or check layer geometry"))?;
        Ok(Self {
            dtype,
            shape,
            bytes,
        })
    }

    fn table(batch: usize, width: usize) -> Result<Self> {
        Self::new(DataType::Int32, vec![batch, width])
    }
}

struct ReplicaPlan {
    layers: Vec<[Payload; 2]>,
    indices: [Payload; 4],
    bytes: usize,
}

struct ReplicaAdmission<'a> {
    host: &'a HostTensorAllocator,
    shared: Option<(
        &'a Arc<PluginSharedTensorAllocator>,
        crate::ProcessorExternalAdmission,
    )>,
}

impl ReplicaAllocator {
    // A shared replica must fit as a whole before even the first slab
    // reaches the plugin. Each backing then retains its own exact share.
    fn admit(&self, bytes: usize) -> Result<ReplicaAdmission<'_>> {
        let shared = match &self.shared {
            None => None,
            Some((plugin, scope)) => {
                let grant = scope
                    .reserve_external(bytes.try_into()?, ProcessorAllocationRole::SemanticState)
                    .with_context(|| format!(
                        "reserve {bytes} bytes for shared paged replica before allocation, reduce capacity or increase the state budget"
                    ))?;
                Some((plugin, grant))
            }
        };
        Ok(ReplicaAdmission {
            host: &self.host,
            shared,
        })
    }

    fn admit_table(
        &self,
        batch: usize,
        width: usize,
    ) -> Result<impl FnOnce() -> Result<Tensor> + '_> {
        let table = Payload::table(batch, width)?;
        let mut admission = self.admit(table.bytes)?;
        Ok(move || admission.zeros(table))
    }
}

impl ReplicaAdmission<'_> {
    fn zeros(&mut self, payload: Payload) -> Result<Tensor> {
        let Payload {
            dtype,
            shape,
            bytes,
        } = payload;
        let Some((shared, grant)) = &mut self.shared else {
            return Ok(self.host.zeros(dtype, shape)?);
        };
        let funding = grant.split_off(bytes.try_into()?)?;
        let buffer = shared.allocate(dtype, &shape).with_context(|| format!(
            "allocate {bytes} bytes for shared replica {dtype:?} {shape:?}, check plugin capacity or request Host storage"
        ))?;
        ensure!(
            buffer.byte_len() == bytes,
            "shared replica allocation size differs from {bytes} bytes, check plugin allocator"
        );
        // SAFETY: the plugin certifies Host access. We exclusively own
        // the fresh allocation until the initialized tensor takes it.
        unsafe {
            std::ptr::write_bytes(buffer.address().as_ptr().cast::<u8>(), 0, bytes);
            Ok(self
                .host
                .adopt_plugin_output(dtype, shape, buffer, funding)?)
        }
    }
}

pub struct PagedReplica {
    allocator: ReplicaAllocator,
    // Identity only. A bound view owns a copy and must not pin the source lease.
    store: Weak<Mutex<super::Pool>>,
    layout: ReplicaLayout,
    layers: Vec<[Tensor; 2]>,
    indices: [Tensor; 4],
    // None after a partial failure. The next bind rewrites or clears every slot.
    resident: Option<Vec<Option<Source>>>,
    placement: Placement,
    // Reused only by narrower sibling tables, bounded by physical slots.
    spare_slots: HashMap<PageId, usize>,
    payload_bytes: usize,
}

impl PagedKvStore {
    /// Explicit Host reference using the caller's allocation authority.
    pub fn host_replica(
        &self,
        layout: ReplicaLayout,
        host: &HostTensorAllocator,
    ) -> Result<PagedReplica> {
        self.make_replica(
            layout,
            ReplicaAllocator {
                host: host.clone(),
                shared: None,
            },
        )
    }

    /// All payloads, including indices, must use the requested plugin allocator.
    /// A missing capability declines before allocation. No implicit Host fallback.
    pub fn shared_replica(
        &self,
        layout: ReplicaLayout,
        host: &HostTensorAllocator,
        shared: &Arc<PluginSharedTensorAllocator>,
        scope: &ProcessorAllocationScope,
    ) -> Result<PagedReplica> {
        ensure!(
            shared.is_host_accessible()
                && shared.supports_dtype(DataType::Float32)
                && shared.supports_dtype(DataType::Int32),
            "paged replica requires Host-accessible shared FP32 and INT32 storage, choose a compatible plugin or request a Host replica"
        );
        self.make_replica(
            layout,
            ReplicaAllocator {
                host: host.clone(),
                shared: Some((shared.clone(), scope.clone())),
            },
        )
    }

    /// Price all FP32 pools and INT32 indices before allocating any backing.
    /// Excludes workspace, allocator overhead and additional sibling tables.
    /// This estimate does not reserve capacity.
    pub fn replica_payload_bytes(&self, layout: ReplicaLayout) -> Result<usize> {
        Ok(self.replica_plan(layout)?.bytes)
    }

    fn replica_plan(&self, layout: ReplicaLayout) -> Result<ReplicaPlan> {
        let loan = self.read()?;
        let table = &loan.cache().page_table;
        let size = table.page_size();
        layout.validate(size)?;
        let ReplicaLayout {
            blocks,
            batch,
            blocks_per_sequence: width,
            queries,
        } = layout;
        let mut layers = Vec::with_capacity(table.layer_configs().len());
        for layer in table.layer_configs() {
            let pool = |width| {
                Payload::new(
                    DataType::Float32,
                    vec![blocks, size, layer.num_kv_heads, width],
                )
            };
            layers.push([pool(layer.key_width)?, pool(layer.value_width)?]);
        }
        let indices = [
            Payload::table(batch, width)?,
            Payload::new(DataType::Int32, vec![queries])?,
            Payload::new(DataType::Int32, vec![batch])?,
            Payload::new(DataType::Int32, vec![batch + 1])?,
        ];
        let bytes = layers
            .iter()
            .flatten()
            .chain(&indices)
            .try_fold(0usize, |sum, payload| sum.checked_add(payload.bytes))
            .context("replica payload overflow, reduce the page or batch capacity")?;
        Ok(ReplicaPlan {
            layers,
            indices,
            bytes,
        })
    }

    fn make_replica(
        &self,
        layout: ReplicaLayout,
        allocator: ReplicaAllocator,
    ) -> Result<PagedReplica> {
        let ReplicaPlan {
            layers,
            indices,
            bytes,
        } = self.replica_plan(layout)?;
        let mut admitted = allocator.admit(bytes)?;
        let mut buffers = Vec::with_capacity(layers.len());
        for [key, value] in layers {
            buffers.push([admitted.zeros(key)?, admitted.zeros(value)?]);
        }
        let [table, slots, past, cumulative] = indices;
        let indices = [
            admitted.zeros(table)?,
            admitted.zeros(slots)?,
            admitted.zeros(past)?,
            admitted.zeros(cumulative)?,
        ];
        drop(admitted);
        Ok(PagedReplica {
            allocator,
            store: Arc::downgrade(&self.0),
            layout,
            layers: buffers,
            indices,
            // Both tensor allocators zero the entire pool before the first bind.
            placement: Placement::default(),
            spare_slots: HashMap::new(),
            resident: Some(vec![None; layout.blocks]),
            payload_bytes: bytes,
        })
    }
}

impl PagedReplica {
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Bind compatible immutable histories, including frozen private candidates. Never materialize a full
    /// present tensor. Reordering alone does not move resident KV pages.
    pub fn bind(&mut self, inputs: &[ReplicaInput<'_>]) -> Result<ReplicaView<'_>> {
        let writes = self
            .layout
            .require_fit(self.upload(inputs, Indices::Full, None)?)?;
        let [table, mapping, past, cumulative] = &self.indices;
        Ok(ReplicaView {
            layers: &self.layers,
            block_table: table,
            slot_mapping: mapping,
            past_seqlens: past,
            cumulative_sequence_length: cumulative,
            writes,
        })
    }

    // Only retain pages covered by a current pin and accessible to a
    // full sibling. Never carry over another request's bytes.
    fn retain_sibling_pages(
        &mut self,
        cache: &PagedKvCache,
        inputs: &[ReplicaInput<'_>],
        padded: bool,
    ) {
        let Some(old) = &self.resident else { return };
        let slots = &mut self.placement.slots;
        self.spare_slots.clear();
        for (i, (slot, prior)) in slots.iter().zip(old).enumerate() {
            // A masked Gather can still load the padding slot.
            if slot.is_none()
                && !(padded && i == PAGED_BLOCK_TABLE_PAD as usize)
                && let Some(source) = prior
            {
                self.spare_slots.insert(source.page, i);
            }
        }
        let size = cache.page_table.page_size();
        for input in inputs {
            if self.spare_slots.is_empty() {
                break;
            }
            let length = input.history.rows();
            let count = length.div_ceil(size);
            if input.append_base.is_some() || count > self.layout.blocks_per_sequence {
                continue;
            }
            let Some(pages) = cache.page_table.get_sequence(input.history.sequence) else {
                continue;
            };
            for (block, id) in pages.iter().take(count).enumerate() {
                if let Some(&slot) = self.spare_slots.get(id)
                    && let Some(source) = old[slot]
                    && source.rows <= length - block * size
                    && source.is_live(cache)
                {
                    slots[slot] = Some(source);
                    self.spare_slots.remove(id);
                }
            }
        }
    }

    // A compiled Attention graph consumes only the table and pools.
    // Slot mapping belongs to the public view of a sequence update.
    fn upload(
        &mut self,
        inputs: &[ReplicaInput<'_>],
        indices: Indices,
        reader_table: Option<&mut Tensor>,
    ) -> Result<Option<ReplicaWrites>> {
        let layout = match indices {
            Indices::Full => self.layout,
            Indices::Table => reader_table
                .as_ref()
                .map_or(self.layout, |table| ReplicaLayout {
                    batch: table.shape[0],
                    blocks_per_sequence: table.shape[1],
                    ..self.layout
                })
                .projection(),
        };
        let store = PagedKvStore(self.store.upgrade().ok_or(StateConflict::Foreign)?);
        let loan = store.read()?;
        let cache = loan.cache();
        let size = cache.page_table.page_size();
        let rows = index_rows(&store, cache, layout, inputs, indices)?;
        if !self
            .placement
            .try_build(cache, &rows, layout, self.resident.as_deref(), false)?
        {
            return Ok(None);
        }
        if layout.blocks_per_sequence < self.layout.blocks_per_sequence {
            self.retain_sibling_pages(cache, inputs, rows.iter().any(|row| row.padding > 0));
        }
        let placement = &mut self.placement;
        let old = self.resident.take();
        let mut writes = ReplicaWrites::default();
        for (slot, update) in placement.updates(old.as_deref(), size, true) {
            for (i, pair) in self.layers.iter_mut().enumerate() {
                for (kv, tensor) in pair.iter_mut().enumerate() {
                    let bytes = tensor.unique_host_bytes_mut()?;
                    let stride = bytes.len() / layout.blocks;
                    let block = &mut bytes[slot * stride..(slot + 1) * stride];
                    update.apply(block, cache, i * 2 + kv, &mut writes)?;
                }
            }
            writes.pages += usize::from(update.source.is_some());
        }
        let [table, mapping, past, cumulative] = &mut self.indices;
        writes.index_bytes += update(reader_table.unwrap_or(table), placement.table(&rows))?;
        if matches!(indices, Indices::Full) {
            let slots = rows.iter().flat_map(|span| span.row.slots()).map(|slot| {
                let slot = slot as usize;
                let page = (slot / size) as PageId;
                (placement.local(page) * size + slot % size) as i32
            });
            writes.index_bytes += update(mapping, slots)?;
            writes.index_bytes += update(past, rows.iter().map(|span| span.row.past_len()))?;
            // Layout validation bounds the total query count by INT32_MAX.
            let ends = rows.iter().scan(0i32, |sum, span| {
                *sum += span.row.context_len() - span.row.past_len();
                Some(*sum)
            });
            writes.index_bytes += update(cumulative, std::iter::once(0).chain(ends))?;
        }
        self.resident = Some(placement.finish(old));
        Ok(Some(writes))
    }
}

// One borrow per contiguous run. Gaps require neither a page table
// walk nor an intermediate list of page IDs.
struct IndexSpan<'a> {
    row: PagedIndexRow<'a>,
    padding: usize,
    tail: Option<TailCopy>,
}

fn index_rows<'a>(
    store: &PagedKvStore,
    cache: &'a PagedKvCache,
    layout: ReplicaLayout,
    inputs: &[ReplicaInput<'_>],
    indices: Indices,
) -> Result<Vec<IndexSpan<'a>>> {
    ensure!(
        inputs.len() == layout.batch,
        "replica expects {} sequences, got {}, select a matching layout",
        layout.batch,
        inputs.len()
    );
    let size = cache.page_table.page_size();
    let mut rows = Vec::with_capacity(inputs.len());
    let mut total = 0usize;
    for (i, input) in inputs.iter().enumerate() {
        let history = input.history;
        if !Arc::ptr_eq(&store.0, &history.store.0) {
            return Err(StateConflict::Foreign.into());
        }
        let query_len = input.queries.get();
        total = total
            .checked_add(query_len)
            .context("replica query count overflow, reduce the batch")?;
        let full = PageSpan {
            start: 0,
            end: history.rows(),
            offset: 0,
        };
        let spans = if input.spans.is_empty() {
            std::slice::from_ref(&full)
        } else {
            input.spans
        };
        let request = PagedRequest {
            seq: history.sequence,
            query_len: match indices {
                Indices::Table => 0,
                Indices::Full => query_len,
            },
        };
        for (j, span) in spans.iter().enumerate() {
            let stop = span.offset / size + (span.end - span.start).div_ceil(size);
            let next = spans
                .get(j + 1)
                .map_or(layout.blocks_per_sequence, |s| s.offset / size);
            ensure!(
                stop <= next,
                "sequence {i} needs {stop} blocks, increase replica row width beyond {next}"
            );
            let row = PagedIndexRow::bind(&cache.page_table, request, Some(span.start..span.end))?;
            rows.push(IndexSpan {
                tail: TailCopy::visible(cache, input, *span, row.pages()),
                row,
                padding: next - stop,
            });
        }
    }
    ensure!(
        total == layout.queries,
        "replica expects {} query rows, got {total}, select a matching layout",
        layout.queries
    );
    Ok(rows)
}

fn update(target: &mut Tensor, mut data: impl Iterator<Item = i32>) -> Result<usize> {
    let buffer = target.unique_host_bytes_mut()?;
    let mismatch = "replica index shape changed, rebuild the binding";
    let mut written = 0;
    for word in buffer.chunks_exact_mut(4) {
        let value = data.next().context(mismatch)?;
        let bytes = value.to_ne_bytes();
        if word != bytes {
            word.copy_from_slice(&bytes);
            written += 4;
        }
    }
    ensure!(data.next().is_none(), mismatch);
    Ok(written)
}

struct PageUpdate {
    source: Option<Source>,
    keep: usize,
    end: usize,
}

impl PageUpdate {
    fn plan(
        previous: Option<Option<Source>>,
        source: Option<Source>,
        page_size: usize,
        tails: &Tails,
    ) -> Option<Self> {
        // Store writers detach before mutating a frozen page. Different
        // readers of the same allocation can expose different prefix lengths.
        let keep = match (previous, source) {
            (Some(Some(old)), Some(new)) if old.same_allocation(new) => old.rows.min(new.rows),
            (Some(Some(old)), Some(new)) => tails.shared_rows(old, new),
            _ => 0,
        };
        // Padding is zero after a successful bind. With no residency map
        // (first binding or partial failure) refresh even the padding.
        let prior = previous.map_or(page_size, |slot| slot.map_or(0, |s| s.rows));
        let end = prior.max(source.map_or(0, |s| s.rows));
        (keep < end).then_some(Self { source, keep, end })
    }

    // The same row interval applies to every layer and both components.
    // Only this byte range is initialized when block is reusable scratch.
    fn apply(
        &self,
        block: &mut [u8],
        cache: &PagedKvCache,
        component: usize,
        writes: &mut ReplicaWrites,
    ) -> Result<std::ops::Range<usize>> {
        let stride = block.len() / cache.page_table.page_size();
        let span = self.keep * stride..self.end * stride;
        let dst = &mut block[span.clone()];
        let copied = pack(dst, cache, self.source, self.keep, component)?;
        dst[copied..].fill(0);
        writes.kv_bytes += copied;
        writes.cleared_bytes += dst.len() - copied;
        Ok(span)
    }
}

fn pack(
    block: &mut [u8],
    cache: &PagedKvCache,
    source: Option<Source>,
    first: usize,
    component: usize,
) -> Result<usize> {
    let Some(source) = source else { return Ok(0) };
    let geom = cache.page_table.layer_configs()[component / 2];
    let page = &cache.page_table.pages()[&source.page];
    let mut offset = 0;
    for row in first..source.rows {
        for head in 0..geom.num_kv_heads {
            let values = page
                .head_token_f32(cache.page_table.page_size(), component, head, row)
                .with_context(|| {
                    format!(
                        "page {} is not Host FP32, materialize it before binding",
                        source.page
                    )
                })?;
            let len = std::mem::size_of_val(values);
            for (word, value) in block[offset..offset + len].chunks_exact_mut(4).zip(values) {
                word.copy_from_slice(&value.to_ne_bytes());
            }
            offset += len;
        }
    }
    Ok(offset)
}

#[derive(Clone, Copy)]
enum Indices {
    Full,
    Table,
}

// One append can detach only its parent's partial last page. A private
// proposal may previously have exposed more rows than were committed.
// Cap the copied prefix at the ticket's live cut.
struct TailCopy {
    parent: Source,
    child: PageId,
}

impl TailCopy {
    fn visible(
        cache: &PagedKvCache,
        input: &ReplicaInput<'_>,
        span: PageSpan,
        blocks: &[PageId],
    ) -> Option<Self> {
        let base = input.append_base?;
        let table = &cache.page_table;
        let size = table.page_size();
        let rows = base.rows() % size;
        let start = base.rows() - rows;
        if rows == 0 || !(span.start..span.end).contains(&start) {
            return None;
        }
        // PagedIndexRow proved a contiguous, page-aligned projection.
        let page = *table.get_sequence(base.sequence)?.get(start / size)?;
        let generation = table.pages().get(&page)?.allocation_generation()?;
        let child = blocks[(start - span.start) / size];
        Some(Self {
            parent: Source {
                page,
                generation: Some(generation),
                rows,
            },
            child,
        })
    }
}

// Only the previous successful binding and current proposal matter.
// Child IDs are local to their respective binding. Only the parent
// allocation identity can prove common rows across different bindings.
#[derive(Default)]
struct Tails {
    previous: HashMap<PageId, Source>,
    next: HashMap<PageId, Source>,
    first_child: HashMap<PageId, PageId>,
}

impl Tails {
    fn shared_rows(&self, old: Source, new: Source) -> usize {
        let Some(&parent) = self.next.get(&new.page) else {
            return 0;
        };
        let common = if parent.same_allocation(old) {
            parent.rows
        } else if let Some(prior) = self.previous.get(&old.page)
            && prior.same_allocation(parent)
        {
            prior.rows.min(parent.rows)
        } else {
            return 0;
        };
        common.min(old.rows).min(new.rows)
    }
}

struct RequiredPage {
    source: Source,
    slot: Option<usize>,
}

// Only plain indices and allocation identities live here. Reuse the
// planning storage without keeping any loan or pending append alive.
#[derive(Default)]
struct Placement {
    required: HashMap<PageId, RequiredPage>,
    order: Vec<PageId>,
    slots: Vec<Option<Source>>,
    tails: Tails,
}

impl Placement {
    fn local(&self, page: PageId) -> usize {
        self.required[&page]
            .slot
            .expect("all requested pages placed")
    }

    // Install the new residency only after all writes have succeeded.
    // The old slot map becomes scratch for the following bind.
    fn finish(&mut self, old: Option<Vec<Option<Source>>>) -> Vec<Option<Source>> {
        std::mem::swap(&mut self.tails.previous, &mut self.tails.next);
        std::mem::replace(&mut self.slots, old.unwrap_or_default())
    }

    // Emit the padded local table directly into the stable destination.
    fn table<'a>(&'a self, rows: &'a [IndexSpan<'_>]) -> impl Iterator<Item = i32> + 'a {
        rows.iter().flat_map(move |span| {
            span.row
                .pages()
                .iter()
                .map(|&id| self.local(id) as i32)
                .chain(std::iter::repeat_n(PAGED_BLOCK_TABLE_PAD, span.padding))
        })
    }

    fn updates<'a>(
        &'a self,
        old: Option<&'a [Option<Source>]>,
        size: usize,
        padding_known: bool,
    ) -> impl Iterator<Item = (usize, PageUpdate)> + 'a {
        self.slots
            .iter()
            .enumerate()
            .filter_map(move |(slot, &source)| {
                let previous = old
                    .map(|slots| slots[slot])
                    .filter(|value| padding_known || value.is_some());
                PageUpdate::plan(previous, source, size, &self.tails).map(|update| (slot, update))
            })
    }

    // Only a shortage of distinct slots returns false. The caller may
    // change its projection before any page or index has been written.
    fn try_build(
        &mut self,
        cache: &PagedKvCache,
        rows: &[IndexSpan<'_>],
        layout: ReplicaLayout,
        old: Option<&[Option<Source>]>,
        prefetch: bool,
    ) -> Result<bool> {
        let size = cache.page_table.page_size();
        let Self {
            slots,
            tails,
            required,
            order,
        } = self;
        slots.clear();
        tails.next.clear();
        tails.first_child.clear();
        required.clear();
        order.clear();
        for IndexSpan { row, tail, .. } in rows {
            let length = row.context_len() as usize;
            let blocks = row.pages();
            if let Some(copy) = tail {
                // Only one sibling can inherit the resident slot.
                tails
                    .first_child
                    .entry(copy.parent.page)
                    .or_insert(copy.child);
                tails.next.insert(copy.child, copy.parent);
            }
            for (block, &page) in blocks.iter().enumerate() {
                let rows = size.min(length - block * size);
                match required.entry(page) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let source = &mut entry.get_mut().source;
                        source.rows = source.rows.max(rows);
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        if order.len() == layout.blocks {
                            return Ok(false);
                        }
                        order.push(page);
                        entry.insert(RequiredPage {
                            source: Source {
                                page,
                                generation: None,
                                rows,
                            },
                            slot: None,
                        });
                    }
                }
            }
        }
        // Check the maximum requested extent once per distinct page.
        for &page in order.iter() {
            let source = &mut required.get_mut(&page).expect("requested page").source;
            let physical = cache.page_table.pages().get(&page).with_context(|| {
                format!("missing page {page}, rebuild the replica from a live version")
            })?;
            ensure!(
                source.rows <= physical.filled,
                "page {page} needs {} rows but only {} are initialized, restore a complete version",
                source.rows,
                physical.filled
            );
            source.generation = physical.allocation_generation();
        }
        slots.resize(layout.blocks, None);
        // Reserve all hits before assigning misses. A new first request must
        // not evict a shared page required by a later member.
        for (i, previous) in old.into_iter().flatten().enumerate() {
            let Some(old) = previous else { continue };
            let hit = required
                .get(&old.page)
                .filter(|next| old.same_allocation(next.source));
            // The detached child is freshly allocated. A recycled numeric
            // ID in another slot cannot claim it ahead of its parent.
            let inherited = || {
                tails
                    .first_child
                    .get(&old.page)
                    .filter(|child| tails.next[*child].same_allocation(*old))
                    .and_then(|child| required.get(child))
            };
            if let Some(next) = hit.or_else(inherited) {
                let mut source = next.source;
                // Shorter hints must not erase useful rows. Demand still
                // enforces the requested length and zeroes the suffix.
                if prefetch && old.same_allocation(source) {
                    source.rows = source.rows.max(old.rows);
                }
                slots[i] = Some(source);
                required.get_mut(&source.page).expect("requested page").slot = Some(i);
            }
        }
        // Hints can arrive in disjoint ranges or from independent lanes.
        // A dropped or recycled page is as replaceable as an empty slot.
        // Inspect only candidates needed for prefetch misses.
        let mut vacant = old
            .filter(|_| prefetch)
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(i, prior)| {
                prior
                    .is_none_or(|source| !source.is_live(cache))
                    .then_some(i)
            });
        let mut free = 0..slots.len();
        for &page in order.iter() {
            let entry = required.get_mut(&page).expect("requested page");
            if entry.slot.is_none() {
                let i = vacant
                    .find(|&i| slots[i].is_none())
                    .or_else(|| free.find(|&i| slots[i].is_none()))
                    .context("no free replica slot, increase the page capacity")?;
                slots[i] = Some(entry.source);
                entry.slot = Some(i);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sibling_proofs_require_the_same_live_parent_and_both_cuts() {
        let parent = Source {
            page: 3,
            generation: Some(9),
            rows: 6,
        };
        // A dropped proposal frees the child ID. The next proposal may
        // reuse that number with a different generation and a new suffix.
        let old = Source {
            page: 4,
            generation: Some(1),
            rows: 8,
        };
        let new = Source {
            generation: Some(2),
            ..old
        };
        let mut tails = Tails::default();
        tails.previous.insert(old.page, parent);
        for (base, expected) in [
            (Source { rows: 7, ..parent }, 6),
            (Source { rows: 4, ..parent }, 4),
            (
                Source {
                    generation: Some(10),
                    ..parent
                },
                0,
            ),
            (
                Source {
                    generation: None,
                    ..parent
                },
                0,
            ),
            (Source { page: 5, ..parent }, 0),
        ] {
            tails.next.insert(new.page, base);
            assert_eq!(tails.shared_rows(old, new), expected);
        }
        tails.next.insert(new.page, parent);
        assert_eq!(tails.shared_rows(Source { rows: 2, ..old }, new), 2);
        assert_eq!(tails.shared_rows(old, Source { rows: 3, ..new }), 3);
        let retry = PageUpdate::plan(None, Some(new), 16, &tails).unwrap();
        assert_eq!((retry.keep, retry.end), (0, 16));
    }
}
