//! Immutable values retain their own store or dense Host backing across
//! session teardown. Sharing an owner authorizes handoff, never publication.
use super::*;
use crate::{HostTensorAllocator, PendingHostTensor};
use nxrt_ep_api::state_region::{KvRowDispatch, KvRowReader, KvRowWriter};
use nxrt_ir::state::BoundKvRows;
use std::num::NonZeroUsize;
mod append_cost;
pub use append_cost::{KvAppendBatch, KvAppendFootprint};
mod segments;
mod stream;
mod usage;
use stream::Source;
pub use usage::{StateStorageRetention, StateStorageUnits, StateStorageUsage, StateUnitBytes};

/// Exact import capability for this geometry. Every store accepts a
/// complete pair. Stored sources can export directly into a private bank
/// or stream ranges to a block importer when the destination opts in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvImport {
    Pair,
    /// A private Host destination can receive an exact export in place.
    Direct,
    Blocks(NonZeroUsize),
}

/// Negotiated KV path for an exact migration. A row loan still writes a
/// new destination. Sharing an immutable owner needs no migration at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvTransfer {
    Import(KvImport),
    BorrowRows,
}

/// Conflict scope of a synchronous row loan or import. This only answers
/// whether two accesses can overlap. It grants no authority to share state.
#[derive(Clone, Copy)]
pub struct KvRowAccess<'a>(Option<&'a dyn Sync>);

impl<'a> KvRowAccess<'a> {
    /// An isolated bank or a fresh allocation that cannot conflict with a peer.
    pub const INDEPENDENT: Self = Self(None);

    /// All handles to a pool must pass the same underlying Arc allocation.
    /// Decline the capability if a single conflict scope cannot be identified.
    pub fn pool<T: Sync>(pool: &'a Arc<T>) -> Self {
        Self(Some(pool.as_ref()))
    }

    fn compatible(self, other: Self) -> bool {
        match (self.0, other.0) {
            // Both allocations are borrowed here. Never persist their addresses.
            (Some(a), Some(b)) => !std::ptr::addr_eq(a, b),
            _ => true,
        }
    }
}

/// Host storage charged for one transfer while the original cut stays live.
/// Excludes allocator metadata, graph execution and future private writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostTransferFootprint {
    /// Destination payload, including reserved capacity and page padding.
    pub retained_bytes: u64,
    /// Peak transient payload, including any private gather or packing buffers.
    pub scratch_bytes: u64,
}

impl HostTransferFootprint {
    /// Conservative peak while destination storage and scratch coexist.
    /// Widen before adding so even oversized offers compare exactly.
    pub fn peak_bytes(self) -> u128 {
        u128::from(self.retained_bytes) + u128::from(self.scratch_bytes)
    }

    /// Combine serial imports whose destinations remain live together.
    pub fn include_serial(&mut self, next: Self) -> Result<()> {
        self.retained_bytes = self
            .retained_bytes
            .checked_add(next.retained_bytes)
            .ok_or_else(|| {
                rejected("destination storage exceeds u64, reduce slot capacities".into())
            })?;
        self.scratch_bytes = self.scratch_bytes.max(next.scratch_bytes);
        Ok(())
    }

    pub(super) fn with_staging(mut self, staging: usize) -> Result<Self> {
        self.scratch_bytes = self
            .scratch_bytes
            .checked_add(staging as u64)
            .ok_or_else(|| {
                rejected("KV import scratch exceeds u64, reduce the transfer size".into())
            })?;
        Ok(self)
    }

    fn check_limit(self, limit: Self) -> Result<()> {
        if self.retained_bytes > limit.retained_bytes || self.scratch_bytes > limit.scratch_bytes {
            return Err(rejected(format!(
                "KV import needs {self:?}, exceeding {limit:?}, replan the transfer"
            )));
        }
        Ok(())
    }
}

pub trait KvRowStore: Send + Sync {
    /// Additional backing for a direct append after an independent import.
    /// Exclude the import itself. Required only for explicit append forecasts.
    fn imported_append_footprint(
        &self,
        _history: KvHistory,
        _rows: NonZeroUsize,
    ) -> Result<KvAppendFootprint> {
        Err(rejected("unknown imported KV append footprint, implement imported_append_footprint or budget writes explicitly".into()))
    }

    /// Bound the Host cost of an exact import without allocating the destination.
    /// Include store-private scratch only. Session adds any transfer tensors.
    /// Required for adaptive placement. Explicit transfers can omit this offer.
    fn import_footprint(&self, _history: KvHistory) -> Result<HostTransferFootprint> {
        Err(rejected(
            "unknown KV import footprint, implement import_footprint or use explicit migration"
                .into(),
        ))
    }

    /// Accept exact single-lane rows directly from a compatible pin.
    fn row_import_access(&self) -> Option<KvRowAccess<'_>> {
        None
    }

    /// Import only the visible rows. A failed read discards the whole child.
    fn import_rows(
        &self,
        _history: KvHistory,
        _rows: &dyn KvRowReader,
    ) -> Result<Box<dyn StoredKv>> {
        Err(rejected("store offered borrowed KV import without a receiver, implement import_rows or decline row import".into()))
    }

    /// Every imported and derived version supports private fixed-bank
    /// replacements for all validated slot maps within its geometry.
    /// Readers of the candidate must see the exact FP32 replacement,
    /// including when consumed by Attention in the very same call.
    fn supports_replacements(&self) -> bool {
        false
    }

    /// Import a validated FP32 pair. A failed import must release all staging.
    fn import(&self, history: KvHistory, tensors: &[Tensor; 2]) -> Result<Box<dyn StoredKv>>;

    /// Opt into migration only if import preserves every FP32 row exactly.
    /// Check geometry without reserving storage. Recheck during import.
    fn check_exact_import(&self, _history: KvHistory) -> Result<KvImport> {
        Err(rejected(
            "store cannot guarantee exact KV import, share the owner or choose a lossless store"
                .into(),
        ))
    }

    /// Required for a Direct offer. Allocate an unpublished bank first,
    /// then fill it from the source without holding a shared store lock.
    /// Discard the bank on any error. A failed export is never retried.
    fn import_direct(&self, _source: KvDirect<'_>) -> Result<Box<dyn StoredKv>> {
        Err(rejected(
            "store offered direct KV import without a receiver, implement import_direct or offer Pair"
                .into(),
        ))
    }

    /// Required for a Blocks offer. Failure discards the private candidate
    /// and never triggers a retry with a larger allocation.
    fn import_blocks(&self, _source: KvBlocks<'_>) -> Result<Box<dyn StoredKv>> {
        Err(rejected(
            "store offered KV blocks without an importer, implement import_blocks or offer Pair"
                .into(),
        ))
    }

    /// Accept a whole head-major block in one private append, and support
    /// every query reading the resulting version. Default stores get one row.
    fn supports_chunks(&self) -> bool {
        false
    }

    /// Admit interior cuts of an imported FP32 append only when every
    /// imported row survives exactly and the result offers exact_prefixes.
    /// Availability is still checked on the actual pinned version.
    fn supports_import_prefixes(&self) -> bool {
        false
    }
}

/// An exact, nonempty transfer. The destination chooses the block
/// size. Only the session can allocate staging or access the source store.
pub struct KvBlocks<'a> {
    rows: NonZeroUsize,
    history: KvHistory,
    source: Source<'a>,
    allocator: &'a HostTensorAllocator,
}

impl KvBlocks<'_> {
    pub fn history(&self) -> KvHistory {
        self.history
    }

    /// Visit all rows in order, releasing the source borrow before each
    /// callback. Each pair is compact [batch, heads, block length, width].
    pub fn visit(
        self,
        mut visit: impl FnMut(KvHistory, [&[f32]; 2]) -> nxrt_ep_api::Result<()>,
    ) -> Result<()> {
        self.visit_staged(|block, [key, val]| {
            let words = block.batch * block.heads * block.length;
            visit(
                block,
                [
                    block_words(key, words * block.key_width)?,
                    block_words(val, words * block.value_width)?,
                ],
            )?;
            Ok(())
        })
    }

    fn visit_staged(
        mut self,
        mut visit: impl FnMut(KvHistory, [&PendingHostTensor; 2]) -> Result<()>,
    ) -> Result<()> {
        let h = self.history;
        let rows = self.rows;
        kv_export_bytes(h)?;
        let mut block = KvHistory {
            length: h.length.min(rows.get()),
            ..h
        };
        let [mut key, mut val] = export_pair(block, self.allocator)?;
        for start in (0..h.length).step_by(rows.get()) {
            block.length = rows.get().min(h.length - start);
            // The complete history byte count above bounds both products.
            let words = block.batch * block.heads * block.length;
            let k = words * block.key_width;
            let v = words * block.value_width;
            self.source.export_into(KvExport {
                history: h,
                rows: start..start + block.length,
                stride: block.length,
                fields: [
                    &mut key.unique_host_bytes_mut()?[..k * size_of::<f32>()],
                    &mut val.unique_host_bytes_mut()?[..v * size_of::<f32>()],
                ]
                .map(Some),
            })?;
            visit(block, [&key, &val])?;
        }
        Ok(())
    }
}

fn block_words(field: &PendingHostTensor, count: usize) -> Result<&[f32]> {
    field
        .tensor()
        .try_as_slice_f32()
        .and_then(|words| words.get(..count))
        .ok_or_else(|| rejected("KV block migration requires aligned Host FP32 staging".into()))
}

fn export_pair(
    history: KvHistory,
    allocator: &HostTensorAllocator,
) -> Result<[PendingHostTensor; 2]> {
    Ok([
        export_field(history, history.key_width, allocator)?,
        export_field(history, history.value_width, allocator)?,
    ])
}

fn export_field(
    history: KvHistory,
    width: usize,
    allocator: &HostTensorAllocator,
) -> Result<PendingHostTensor> {
    allocator
        .zeros(
            DataType::Float32,
            vec![history.batch, history.heads, history.length, width],
        )
        .map(PendingHostTensor::new)
        .map_err(Into::into)
}

/// A single exact export into destination-owned FP32 storage. The source
/// sees only live rows. It cannot reach spare capacity between heads.
pub struct KvDirect<'a> {
    history: KvHistory,
    source: Source<'a>,
}

impl KvDirect<'_> {
    pub fn history(&self) -> KvHistory {
        self.history
    }

    /// Supply exclusive, initialized [batch, heads, capacity, width] banks
    /// in K, V order. No store lock may be held across the source callback.
    pub fn fill(mut self, capacity: usize, fields: [&mut [f32]; 2]) -> Result<()> {
        let h = self.history;
        if capacity < h.length {
            return Err(rejected(format!(
                "direct KV import needs {} rows per head, got {capacity}. Allocate a larger bank",
                h.length
            )));
        }
        for ((name, field), width) in ["key", "value"]
            .into_iter()
            .zip(&fields)
            .zip([h.key_width, h.value_width])
        {
            let words = h
                .batch
                .checked_mul(h.heads)
                .and_then(|n| n.checked_mul(capacity))
                .and_then(|n| n.checked_mul(width));
            if words != Some(field.len()) {
                return Err(rejected(format!(
                    "direct KV {name} bank has {} FP32 elements, supply [{}, {}, {capacity}, {width}]",
                    field.len(),
                    h.batch,
                    h.heads
                )));
            }
        }
        let [key, value] = fields;
        fn bytes(field: &mut [f32]) -> &mut [u8] {
            // SAFETY: initialized f32 has no padding, every bit pattern is
            // valid and the byte view exclusively reborrows the whole slice.
            unsafe { field.align_to_mut::<u8>().1 }
        }
        self.source.export_into(KvExport {
            history: h,
            rows: 0..h.length,
            stride: capacity,
            fields: [Some(bytes(key)), Some(bytes(value))],
        })?;
        // Tensor exports use little-endian bytes. Bank consumers use native FP32.
        #[cfg(target_endian = "big")]
        for (field, width) in [(key, h.key_width), (value, h.value_width)] {
            if !field.is_empty() {
                for head in field.chunks_exact_mut(capacity * width) {
                    for word in &mut head[..h.length * width] {
                        *word = f32::from_le_bytes(word.to_ne_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}

/// A scoped Host destination. The receiving owner decides head spacing.
/// Nothing is published until all requested fields are complete.
pub struct KvExport<'a> {
    history: KvHistory,
    rows: std::ops::Range<usize>,
    stride: usize,
    fields: [Option<&'a mut [u8]>; 2],
}

impl<'a> KvExport<'a> {
    /// Read a stored version into independent Host tensors. The store must
    /// validate its snapshot against the requested geometry before writing.
    pub fn read(
        value: &dyn StoredKv,
        history: KvHistory,
        allocator: &HostTensorAllocator,
    ) -> Result<[Tensor; 2]> {
        Self::read_pair(Source::Pin(value), history, allocator)
    }

    fn read_pair(
        source: Source<'_>,
        history: KvHistory,
        allocator: &HostTensorAllocator,
    ) -> Result<[Tensor; 2]> {
        Ok(Self::read_fields(source, history, allocator, [true; 2])?
            .map(|field| field.expect("both fields requested")))
    }

    fn read_fields(
        mut source: Source<'_>,
        history: KvHistory,
        allocator: &HostTensorAllocator,
        required: [bool; 2],
    ) -> Result<[Option<Tensor>; 2]> {
        kv_export_bytes(history)?;
        let allocate = |needed: bool, width| {
            needed
                .then(|| export_field(history, width, allocator))
                .transpose()
        };
        let mut key = allocate(required[0], history.key_width)?;
        let mut val = allocate(required[1], history.value_width)?;
        source.export_into(KvExport {
            history,
            rows: 0..history.length,
            stride: history.length,
            fields: [
                key.as_mut()
                    .map(|t| t.unique_host_bytes_mut())
                    .transpose()?,
                val.as_mut()
                    .map(|t| t.unique_host_bytes_mut())
                    .transpose()?,
            ],
        })?;
        Ok([key, val].map(|t| t.map(PendingHostTensor::publish)))
    }

    /// Geometry of the complete pinned version, even for a partial read.
    pub fn history(&self) -> KvHistory {
        self.history
    }

    /// Logical interval to copy for every batch and head. Always the full
    /// version unless the source explicitly supports range export.
    pub fn rows(&self) -> std::ops::Range<usize> {
        self.rows.clone()
    }

    /// Writable K and V bytes for one head, encoded as little-endian FP32.
    /// Skip a missing field. Each present slice starts at rows().start and
    /// spans exactly rows().len() rows, including empty histories. Explicit
    /// exports and transfers always request both fields.
    pub fn head_mut(&mut self, batch: usize, head: usize) -> Result<[Option<&mut [u8]>; 2]> {
        let h = self.history;
        if batch >= h.batch || head >= h.heads {
            return Err(rejected(format!(
                "KV export batch {batch}, head {head} outside {h:?}. Use the pinned history dimensions"
            )));
        }
        // Construction checked both field extents, including the physical
        // stride. Empty exports need no offset arithmetic.
        let len = self.rows.len();
        let offset = if len == 0 {
            0
        } else {
            (batch * h.heads + head) * self.stride
        };
        let range = |width: usize| {
            let bytes = |n: usize| n * width * size_of::<f32>();
            bytes(offset)..bytes(offset + len)
        };
        let [key, value] = &mut self.fields;
        Ok([
            key.as_deref_mut().map(|k| &mut k[range(h.key_width)]),
            value.as_deref_mut().map(|v| &mut v[range(h.value_width)]),
        ])
    }
}

/// Trusted store implementation. No mutation of an observable version.
/// Host projection is explicit even on a unified-memory device.
pub trait StoredKv: Send + Sync {
    /// Price a direct append with this exact parent pinned. Account for
    /// other writers in the same forecast before assuming unused capacity.
    fn append_footprint<'a>(
        &'a self,
        _history: KvHistory,
        _rows: NonZeroUsize,
        _batch: &mut KvAppendBatch<'a>,
    ) -> Result<KvAppendFootprint> {
        Err(rejected("unknown live KV append footprint, implement append_footprint or budget writes explicitly".into()))
    }

    /// Optional diagnostics. Report the live backing of this pin without
    /// exporting rows, changing recency or counting other pool users.
    fn record_storage<'a>(&'a self, _units: &mut StateStorageUnits<'a>) -> Result<()> {
        Err(rejected("unknown KV backing, implement StoredKv::record_storage or query logical export bytes only".into()))
    }

    fn export_into(&self, destination: KvExport<'_>) -> Result<()>;
    /// Opt in when export reconstructs this complete logical history
    /// exactly. This does not require support for interior prefix cuts.
    fn supports_exact_export(&self) -> bool {
        false
    }

    /// Opt in to compact exports of arbitrary row intervals from this pin.
    fn supports_range_export(&self) -> bool {
        false
    }

    /// Lend exact single-lane rows while a compatible destination writes.
    /// Fail on conflicting access and hold no pool lock across import.
    /// Offer range export as well for transfers within the same pool.
    fn row_loan_access(&self) -> Option<KvRowAccess<'_>> {
        None
    }

    fn borrow_rows(&self, _history: KvHistory) -> Result<Box<dyn KvRowReader + '_>> {
        Err(rejected("store offered a KV row loan without a reader, implement borrow_rows or decline the loan".into()))
    }

    /// Check a retained, strictly longer tensor result before exporting the
    /// parent. Reject only a known impossibility. Do not stage data, reserve
    /// memory or assume success authorizes a later import or extension.
    fn check_projected_growth(&self, _next: KvHistory) -> Result<()> {
        Ok(())
    }

    /// Optionally retain a longer tensor result by sharing a verified prefix
    /// of this exact snapshot. Decline before writing to use ordinary import.
    /// Errors discard all private work and never trigger a second attempt.
    fn try_extend(&self, _projection: ProjectedKv<'_>) -> Result<Option<Box<dyn StoredKv>>> {
        Ok(None)
    }

    /// Pin the complete current version for synchronous access. A borrow
    /// cannot allocate a successor or expose a writer to the provider.
    fn read(&self, request: RowRead<'_>) -> Result<()>;
    /// Fork privately. Run the supplied dispatch exactly once and retain
    /// the child only after the writer and its synchronous reads succeed.
    fn append(&self, request: RowAppend<'_>) -> Result<Box<dyn StoredKv>>;

    /// Produce a new full bank, preserving all untouched rows and the
    /// immutable parent. An error discards the entire private candidate.
    fn replace(&self, _request: RowReplacement<'_>) -> Result<Box<dyn StoredKv>> {
        Err(rejected(
            "KV store claimed fixed writes without implementing replacement".into(),
        ))
    }

    /// Opt in only when this pinned version preserves every row exactly.
    /// A rolling, lossy or evictable store
    /// must decline unless it can guarantee that for this version.
    fn exact_prefixes(&self) -> Option<&dyn ExactKvPrefixes> {
        None
    }
}

/// The immutable Host feed and a validated, longer FP32 tensor result.
/// An EP can rewrite the prefix. Only share rows proven bit-identical.
pub struct ProjectedKv<'a> {
    prior: [&'a Tensor; 2],
    history: KvHistory,
    pair: &'a [Tensor; 2],
}

impl<'a> ProjectedKv<'a> {
    /// Borrow the complete result for a suffix import if the first `rows`
    /// of every batch, head and component match the source exactly.
    /// Zero permits reuse of empty capacity only. Write the whole result.
    pub fn verified_prefix(self, rows: usize) -> Result<Option<(KvHistory, &'a [Tensor; 2])>> {
        Ok(self
            .verified_prefix_or(rows, rows)?
            .map(|(_, h, pair)| (h, pair)))
    }

    /// Verify two possible cuts in one pass over each K/V lane. Prefer the
    /// longer cut, retaining the shorter one if only the extra rows differ.
    /// A mismatch within the required rows declines prefix sharing entirely.
    pub fn verified_prefix_or(
        self,
        preferred: usize,
        required: usize,
    ) -> Result<Option<(usize, KvHistory, &'a [Tensor; 2])>> {
        if required > preferred || preferred > self.prior[0].shape[2] {
            return Ok(None);
        }
        let mut matched = preferred;
        for (old, new) in self.prior.iter().zip(self.pair) {
            if matched == 0 {
                break;
            }
            if matched > old.shape[2] || old.shape.contains(&0) {
                return Ok(None);
            }
            let stride = old.shape[3] * size_of::<f32>();
            let before = old.try_as_host_bytes()?.chunks_exact(old.shape[2] * stride);
            let after = new.try_as_host_bytes()?.chunks_exact(new.shape[2] * stride);
            let end = required * stride;
            for (a, b) in before.zip(after) {
                if a[..end] != b[..end] {
                    return Ok(None);
                }
                if matched > required && a[end..matched * stride] != b[end..matched * stride] {
                    matched = required;
                }
            }
        }
        Ok(Some((matched, self.history, self.pair)))
    }
}

/// Fork a complete immutable prefix, including all information required
/// for the next read. Revalidate availability at use. Never substitute a
/// nearby cut, modify the source or expose a partially restored value.
pub trait ExactKvPrefixes {
    fn fork_prefix(&self, rows: usize) -> Result<Box<dyn StoredKv>>;
}

/// A single-use read of an immutable version. Only the selected provider
/// receives the checked inputs and can complete this particular request.
pub struct RowRead<'a> {
    program: &'a StateProgram<KvRowRegion>,
    rows: &'a BoundKvRows<'a>,
    result: &'a mut Option<Vec<Vec<f32>>>,
}
impl RowRead<'_> {
    pub fn history(&self) -> KvHistory {
        KvHistory {
            batch: 1,
            heads: self.rows.kv_heads(),
            length: self.rows.prefix(),
            key_width: self.rows.key_width(),
            value_width: self.rows.value_width(),
        }
    }
    pub fn dispatch(self, reader: &dyn KvRowReader) -> Result<()> {
        *self.result = Some(
            self.program
                .dispatch(KvRowDispatch::for_read(self.rows, reader))?,
        );
        Ok(())
    }
}

/// An append needs a private writer. The provider reads its staged result.
pub struct RowAppend<'a>(RowRead<'a>);
impl RowAppend<'_> {
    /// Number of staged tokens per head. This is independent of prefix length.
    pub fn row_count(&self) -> usize {
        self.0.rows.appended()
    }
    pub fn history(&self) -> KvHistory {
        self.0.history()
    }
    pub fn dispatch(self, writer: &mut dyn KvRowWriter) -> Result<()> {
        *self.0.result = Some(
            self.0
                .program
                .dispatch(KvRowDispatch::for_append(self.0.rows, writer))?,
        );
        Ok(())
    }
}

struct Authority {
    capacity: NonZeroUsize,
    store: Option<Arc<dyn KvRowStore>>,
}

/// Clone to authorize compatible ports across sessions. A fresh owner with
/// identical limits does not grant access to the same values.
#[derive(Clone)]
pub struct KvOwner(Arc<Authority>);

impl KvOwner {
    /// Explicit dense Host representation for ordinary tensor providers.
    pub fn dense(capacity: NonZeroUsize) -> Self {
        Self(Arc::new(Authority {
            capacity,
            store: None,
        }))
    }
    pub fn with_store(capacity: NonZeroUsize, store: Arc<dyn KvRowStore>) -> Self {
        Self(Arc::new(Authority {
            capacity,
            store: Some(store),
        }))
    }
    pub fn capacity(&self) -> NonZeroUsize {
        self.0.capacity
    }
    pub(super) fn supports_replacements(&self) -> bool {
        self.0
            .store
            .as_ref()
            .is_some_and(|s| s.supports_replacements())
    }
    pub(super) fn supports_rows(&self) -> bool {
        self.0.store.is_some()
    }
    pub(super) fn supports_chunks(&self) -> bool {
        self.0
            .store
            .as_ref()
            .is_some_and(|store| store.supports_chunks())
    }
    pub(super) fn supports_chunk_prefixes(&self) -> bool {
        self.0
            .store
            .as_ref()
            .is_none_or(|s| s.supports_import_prefixes())
    }
    pub(super) fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(super) fn owns(&self, value: &StateValue) -> bool {
        value.kv().is_ok_and(|kv| self.same_owner(&kv.owner))
    }

    pub(super) fn plan_migration(&self, source: &StateValue) -> Result<(KvTransfer, usize)> {
        source.check_exact_export()?;
        let kv = source.kv()?;
        let offer = self.check_exact_import(kv.history)?;
        // Dense output owns the export, dense input supplies a borrowed pair.
        let (Some(store), Backing::Stored { value, .. }) = (&self.0.store, &kv.backing) else {
            return Ok((KvTransfer::Import(KvImport::Pair), 0));
        };
        if offer == KvImport::Direct {
            return Ok((KvTransfer::Import(offer), 0));
        }
        if kv.history.batch == 1
            && kv.history.length != 0
            && let Some(write) = store.row_import_access()
            && let Some(read) = value.row_loan_access()
            && read.compatible(write)
        {
            return Ok((KvTransfer::BorrowRows, 0));
        }
        let mut staging = kv.history;
        if let KvImport::Blocks(rows) = offer
            && staging.length != 0
            && value.supports_range_export()
        {
            staging.length = staging.length.min(rows.get());
            return Ok((KvTransfer::Import(offer), kv_export_bytes(staging)?));
        }
        Ok((
            KvTransfer::Import(KvImport::Pair),
            kv_export_bytes(staging)?,
        ))
    }

    pub(super) fn import_footprint(&self, history: KvHistory) -> Result<HostTransferFootprint> {
        match &self.0.store {
            Some(store) => store.import_footprint(history),
            None => Ok(HostTransferFootprint {
                retained_bytes: kv_export_bytes(history)? as u64,
                scratch_bytes: 0,
            }),
        }
    }

    pub(super) fn check_exact_import(&self, history: KvHistory) -> Result<KvImport> {
        if history.length > self.capacity().get() {
            return Err(rejected(format!(
                "cannot migrate {} rows into KV capacity {}, choose a larger owner",
                history.length,
                self.capacity()
            )));
        }
        if let Some(store) = &self.0.store {
            return store.check_exact_import(history);
        }
        Ok(KvImport::Pair)
    }

    pub(super) fn migrate(
        &self,
        route: KvTransfer,
        source: &StateValue,
        allocator: &crate::HostTensorAllocator,
        bound: Option<HostTransferFootprint>,
    ) -> Result<StateValue> {
        // Never widen a checked transfer to more staging at installation.
        let (current, staging) = self.plan_migration(source)?;
        if current != route {
            return Err(rejected(
                "KV migration capability changed, replan the transfer before staging".into(),
            ));
        }
        let kv = source.kv()?;
        let h = kv.history;
        let check_cost = || -> Result<()> {
            if let Some(limit) = bound {
                self.import_footprint(h)?
                    .with_staging(staging)?
                    .check_limit(limit)?;
            }
            Ok(())
        };
        check_cost()?;
        let Some(store) = &self.0.store else {
            // The export already owns the destination's final dense allocation.
            return self.create(h, source.export_in(allocator)?);
        };
        let child = match &kv.backing {
            Backing::Dense(pair) => store.import(h, pair)?,
            Backing::Stored { value, .. } => match route {
                KvTransfer::BorrowRows => {
                    let rows = value.borrow_rows(h)?;
                    store.import_rows(h, rows.as_ref())?
                }
                KvTransfer::Import(KvImport::Direct) => store.import_direct(KvDirect {
                    history: h,
                    source: Source::Pin(value.as_ref()),
                })?,
                KvTransfer::Import(KvImport::Blocks(rows)) => store.import_blocks(KvBlocks {
                    rows,
                    history: h,
                    source: Source::Pin(value.as_ref()),
                    allocator,
                })?,
                KvTransfer::Import(KvImport::Pair) => {
                    let pair = KvExport::read(value.as_ref(), h, allocator)?;
                    // Export ran foreign code. Ordinary pair import can be
                    // lossy and the full pair is still live at this point.
                    self.check_exact_import(h)?;
                    check_cost()?;
                    store.import(h, &pair)?
                }
            },
        };
        Ok(self.imported(h, child))
    }

    // Sharing physical storage alone cannot prove a direct append trajectory.
    fn imported(&self, history: KvHistory, value: Box<dyn StoredKv>) -> StateValue {
        StateValue::from_kv(KvSnapshot {
            owner: self.clone(),
            history,
            backing: Backing::Stored {
                value,
                appended: false,
            },
        })
    }

    pub(super) fn create(&self, history: KvHistory, tensors: [Tensor; 2]) -> Result<StateValue> {
        check_pair(history, &tensors)?;
        self.retain_checked(history, tensors)
    }

    fn retain_checked(&self, history: KvHistory, tensors: [Tensor; 2]) -> Result<StateValue> {
        if let Some(store) = &self.0.store {
            return Ok(self.imported(history, store.import(history, &tensors)?));
        }
        let [k, v] = tensors;
        let backing = Backing::Dense(Box::new([
            k.into_owned_host_contiguous()?,
            v.into_owned_host_contiguous()?,
        ]));
        Ok(StateValue::from_kv(KvSnapshot {
            owner: self.clone(),
            history,
            backing,
        }))
    }
}

enum Backing {
    Dense(Box<[Tensor; 2]>),
    Stored {
        value: Box<dyn StoredKv>,
        // Only the direct row dispatch preserves the source by construction.
        // A projected tensor import is a new anchor even in the same pool.
        appended: bool,
    },
}
struct KvSnapshot {
    owner: KvOwner,
    history: KvHistory,
    backing: Backing,
}

enum Snapshot {
    Kv(KvSnapshot),
    Bundle(BundleBinding, Box<[Tensor]>),
    Segments(Box<segments::Segments>),
}

/// Clone pins the same immutable snapshot without copying or publishing it.
#[derive(Clone)]
pub struct StateValue(Arc<Snapshot>);

/// Compare across calls without pinning the Host allocation or risking
/// address reuse after rollback, cancellation or branch replacement.
pub(in crate::state) struct SnapshotIdentity(std::sync::Weak<Snapshot>);

impl SnapshotIdentity {
    pub(in crate::state) fn matches(&self, value: &StateValue) -> bool {
        self.0.as_ptr() == Arc::as_ptr(&value.0)
    }
}

impl StateValue {
    pub(in crate::state) fn identity(&self) -> SnapshotIdentity {
        SnapshotIdentity(Arc::downgrade(&self.0))
    }
}

pub(super) fn check_pair(h: KvHistory, pair: &[Tensor; 2]) -> Result<()> {
    for ((name, t), width) in ["key", "value"]
        .into_iter()
        .zip(pair)
        .zip([h.key_width, h.value_width])
    {
        let expected = [h.batch, h.heads, h.length, width];
        if t.dtype != DataType::Float32 || t.shape != expected {
            return Err(rejected(format!(
                "KV {name} expected FP32 {expected:?}, got {:?} {:?}. Supply the complete logical history",
                t.dtype, t.shape
            )));
        }
        t.try_as_host_bytes()?;
    }
    Ok(())
}

fn kv_export_bytes(h: KvHistory) -> Result<usize> {
    // Empty histories have no payload, regardless of the configured capacity.
    let lane = h
        .length
        .checked_mul(h.batch)
        .and_then(|n| n.checked_mul(h.heads))
        .and_then(|n| n.checked_mul(size_of::<f32>()));
    lane.and_then(|n| n.checked_mul(h.key_width)?.checked_add(n.checked_mul(h.value_width)?))
        .ok_or_else(|| rejected(format!(
            "FP32 KV export payload exceeds usize for {h:?}, shorten the history or export fewer lanes"
        )))
}

impl StateValue {
    /// Require lossless export before checkpointing. Ordinary inspection
    /// may also be supported by stores with approximate representations.
    pub fn check_exact_export(&self) -> Result<()> {
        if let Snapshot::Kv(kv) = self.0.as_ref()
            && let Backing::Stored { value, .. } = &kv.backing
            && !value.supports_exact_export()
        {
            return Err(rejected("store cannot guarantee exact KV export, share the owner or restore a complete history".into()));
        }
        Ok(())
    }

    /// Concrete shapes in bundle schema order, without materializing segments.
    pub fn field_shapes(&self) -> Result<Vec<&[usize]>> {
        match self.0.as_ref() {
            Snapshot::Bundle(_, fields) => Ok(fields.iter().map(|f| f.shape.as_slice()).collect()),
            Snapshot::Segments(parts) => Ok(vec![&parts.shape]),
            Snapshot::Kv(_) => Err(rejected(
                "expected TensorBundle, use history for KVCache".into(),
            )),
        }
    }

    fn from_kv(kv: KvSnapshot) -> Self {
        Self(Arc::new(Snapshot::Kv(kv)))
    }

    fn kv(&self) -> Result<&KvSnapshot> {
        match self.0.as_ref() {
            Snapshot::Kv(kv) => Ok(kv),
            Snapshot::Bundle(..) | Snapshot::Segments(_) => Err(rejected(
                "expected KVCache, use export_fields for TensorBundle".into(),
            )),
        }
    }

    pub(super) fn bundle(&self) -> Option<&BundleBinding> {
        match self.0.as_ref() {
            Snapshot::Bundle(binding, _) => Some(binding),
            Snapshot::Segments(parts) => parts.base.bundle(),
            Snapshot::Kv(_) => None,
        }
    }

    pub(super) fn from_bundle(binding: BundleBinding, fields: Box<[Tensor]>) -> Self {
        Self(Arc::new(Snapshot::Bundle(binding, fields)))
    }

    // Scoped to one borrow of a live snapshot. Never persist this key or
    // substitute owner identity, since sibling snapshots can diverge.
    pub(super) fn snapshot_key(&self) -> impl Eq + std::hash::Hash + '_ {
        Arc::as_ptr(&self.0)
    }

    /// Logical payload bytes of one explicit Host export. Does not read a
    /// store or allocate output tensors. Excludes names, allocation padding,
    /// physical storage and any provider-specific transfer or scratch costs.
    pub fn export_bytes(&self) -> Result<usize> {
        match self.0.as_ref() {
            Snapshot::Kv(kv) => kv_export_bytes(kv.history),
            Snapshot::Segments(parts) => Ok(parts.bytes),
            Snapshot::Bundle(binding, fields) => fields.iter().try_fold(0usize, |sum, t| {
                sum.checked_add(t.try_as_host_bytes()?.len())
                    .ok_or_else(|| {
                        rejected(format!(
                            "bundle {:?} export payload exceeds usize, reduce field extents",
                            binding.spec.schema
                        ))
                    })
            }),
        }
    }

    /// Independent writable Host copies in schema order. Dense fields use
    /// their original allocators. A segmented history uses its tail allocator.
    pub fn export_fields(&self) -> Result<Vec<(String, Tensor)>> {
        self.export_fields_with(None)
    }

    /// Copy every field through the supplied Host allocator, including
    /// materialization of a segmented history.
    pub fn export_fields_in(
        &self,
        allocator: &HostTensorAllocator,
    ) -> Result<Vec<(String, Tensor)>> {
        self.export_fields_with(Some(allocator))
    }

    fn export_fields_with(
        &self,
        allocator: Option<&HostTensorAllocator>,
    ) -> Result<Vec<(String, Tensor)>> {
        let (binding, fields) = self.copy_bundle_fields(allocator)?;
        Ok(binding
            .spec
            .fields
            .iter()
            .map(|f| f.name.clone())
            .zip(fields)
            .collect())
    }

    pub(super) fn copy_bundle_fields(
        &self,
        allocator: Option<&HostTensorAllocator>,
    ) -> Result<(&BundleBinding, Vec<Tensor>)> {
        match self.0.as_ref() {
            Snapshot::Segments(parts) => Ok((
                parts.base.bundle().expect("bundle base"),
                vec![parts.materialize(allocator)?],
            )),
            Snapshot::Bundle(binding, fields) => {
                let copies = bundle::allocate_fields(fields.iter().map(|field| match allocator {
                    Some(a) => a.copy_tensor(field),
                    None => field.host_tensor_allocator()?.copy_tensor(field),
                }))?;
                Ok((binding, copies))
            }
            Snapshot::Kv(_) => Err(rejected(
                "expected TensorBundle, use export for KVCache".into(),
            )),
        }
    }

    pub(super) fn check_projected_growth(&self, next: KvHistory) -> Result<()> {
        if let Snapshot::Kv(kv) = self.0.as_ref()
            && next.length > kv.history.length
            && let Backing::Stored { value, .. } = &kv.backing
        {
            value.check_projected_growth(next)?;
        }
        Ok(())
    }

    pub(super) fn projected_result(
        &self,
        prior: Option<[&Tensor; 2]>,
        history: KvHistory,
        pair: [Tensor; 2],
    ) -> Result<Self> {
        let kv = self.kv()?;
        check_pair(history, &pair)?;
        let extended = KvHistory {
            length: history.length,
            ..kv.history
        };
        if let (Backing::Stored { value, .. }, Some(prior)) = (&kv.backing, prior)
            && history.length > kv.history.length
            && history == extended
            && value.supports_exact_export()
            && let Some(next) = value.try_extend(ProjectedKv {
                prior,
                history,
                pair: &pair,
            })?
        {
            return Ok(kv.owner.imported(history, next));
        }
        kv.owner.retain_checked(history, pair)
    }

    pub fn history(&self) -> Result<KvHistory> {
        Ok(self.kv()?.history)
    }
    /// Independent, writable Host tensors. Dense fields retain their original
    /// allocator. Stored values use standalone Host memory for this explicit
    /// caller export. Use export_in to select a specific allocation authority.
    pub fn export(&self) -> Result<[Tensor; 2]> {
        self.export_with(None)
    }

    /// Allocate both independent fields through the supplied Host allocator.
    pub fn export_in(&self, allocator: &HostTensorAllocator) -> Result<[Tensor; 2]> {
        self.export_with(Some(allocator))
    }

    fn export_with(&self, allocator: Option<&HostTensorAllocator>) -> Result<[Tensor; 2]> {
        let kv = self.kv()?;
        match &kv.backing {
            Backing::Dense(pair) => {
                let copy = |field: &Tensor| match allocator {
                    Some(a) => a.copy_tensor(field),
                    None => field.host_tensor_allocator()?.copy_tensor(field),
                };
                let key = PendingHostTensor::new(copy(&pair[0])?);
                let val = copy(&pair[1])?;
                Ok([key.publish(), val])
            }
            Backing::Stored { value, .. } => {
                let allocator = allocator
                    .cloned()
                    .unwrap_or_else(HostTensorAllocator::standalone);
                KvExport::read(value.as_ref(), kv.history, &allocator)
            }
        }
    }

    pub(super) fn project_stored(
        &self,
        allocator: &HostTensorAllocator,
        required: [bool; 2],
    ) -> Result<[Option<Tensor>; 2]> {
        let kv = self.kv()?;
        let Backing::Stored { value, .. } = &kv.backing else {
            unreachable!("dense projections borrow their existing fields")
        };
        KvExport::read_fields(Source::Pin(value.as_ref()), kv.history, allocator, required)
    }

    pub(super) fn dense(&self) -> Option<&[Tensor]> {
        match self.0.as_ref() {
            Snapshot::Bundle(_, fields) => Some(fields),
            Snapshot::Segments(_) => None,
            Snapshot::Kv(kv) => match &kv.backing {
                Backing::Dense(t) => Some(t.as_ref()),
                Backing::Stored { .. } => None,
            },
        }
    }
    pub(super) fn recoverable_parent_rows(&self, previous: &Self) -> Result<Option<usize>> {
        Ok(match self.0.as_ref() {
            Snapshot::Kv(KvSnapshot {
                backing:
                    Backing::Stored {
                        value,
                        appended: true,
                    },
                ..
            }) if value.exact_prefixes().is_some() => Some(previous.history()?.length),
            Snapshot::Segments(parts) => parts.parent_rows(previous),
            _ => None,
        })
    }

    // Segmented field appends preserve their proven earlier boundaries.
    // KV versions must independently opt in, even after a successful fork.
    pub(super) fn can_anchor_prefixes(&self) -> bool {
        matches!(self.0.as_ref(), Snapshot::Segments(_)) || self.has_exact_prefixes()
    }

    pub(super) fn has_exact_prefixes(&self) -> bool {
        let Snapshot::Kv(kv) = self.0.as_ref() else {
            return false;
        };
        match &kv.backing {
            Backing::Dense(_) => true,
            Backing::Stored { value, .. } => value.exact_prefixes().is_some(),
        }
    }

    pub(super) fn recover_prefix(
        &self,
        slot: &str,
        step: NonZeroUsize,
        rows: usize,
    ) -> Result<Self> {
        self.fork_prefix(rows)
            .map_err(|source| crate::SessionError::SlotRecoveryFailed {
                slot: slot.to_owned(),
                step: step.get(),
                rows,
                source: Box::new(source),
            })
    }

    /// The caller proves the selected boundary from the graph or a chain
    /// of direct appends. Imported anchors never extend that chain.
    fn fork_prefix(&self, rows: usize) -> Result<Self> {
        if let Snapshot::Segments(parts) = self.0.as_ref() {
            return parts.fork_prefix(rows);
        }
        let kv = self.kv()?;
        let history = kv.history;
        let unavailable = || {
            rejected(format!(
                "cannot recover exact prefix of {rows} rows from {history:?}, retain the original version"
            ))
        };
        if rows >= history.length {
            return Err(unavailable());
        }
        let backing = match &kv.backing {
            Backing::Stored { value, .. } => Backing::Stored {
                value: value
                    .exact_prefixes()
                    .ok_or_else(unavailable)?
                    .fork_prefix(rows)?,
                appended: false,
            },
            Backing::Dense(pair) => {
                // Dense backing was validated and made contiguous at creation.
                // Each batch/head has its own suffix to skip, even when Dk != Dv.
                let copy = |tensor: &Tensor| -> Result<Tensor> {
                    let mut shape = tensor.shape.clone();
                    shape[2] = rows;
                    let source = tensor.try_as_host_bytes()?;
                    let stride = history
                        .length
                        .checked_mul(shape[3])
                        .and_then(|n| n.checked_mul(tensor.dtype.byte_size()))
                        .filter(|&n| n > 0)
                        .ok_or_else(unavailable)?;
                    Ok(tensor
                        .host_tensor_allocator()?
                        .fill(tensor.dtype, shape, |dest| {
                            if rows != 0 {
                                let keep = stride / history.length * rows;
                                for (src, dst) in
                                    source.chunks_exact(stride).zip(dest.chunks_exact_mut(keep))
                                {
                                    dst.copy_from_slice(&src[..keep]);
                                }
                            }
                            Ok(())
                        })?)
                };
                Backing::Dense(Box::new([copy(&pair[0])?, copy(&pair[1])?]))
            }
        };
        Ok(Self::from_kv(KvSnapshot {
            owner: kv.owner.clone(),
            history: KvHistory {
                length: rows,
                ..history
            },
            backing,
        }))
    }

    pub(super) fn replace_rows(&self, request: RowReplacement<'_>) -> Result<Self> {
        let kv = self.kv()?;
        let Backing::Stored { value, .. } = &kv.backing else {
            return Err(rejected("KV replacement requires a bound row store".into()));
        };
        let next = value.replace(request)?;
        Ok(Self::from_kv(KvSnapshot {
            owner: kv.owner.clone(),
            history: kv.history,
            // An arbitrary write grants no prefix recovery across the edit.
            backing: Backing::Stored {
                value: next,
                appended: false,
            },
        }))
    }

    pub(super) fn dispatch_rows(
        &self,
        program: &StateProgram<KvRowRegion>,
        rows: &BoundKvRows<'_>,
        successor: Option<KvHistory>,
    ) -> Result<(Option<Self>, Vec<Vec<f32>>)> {
        let kv = self.kv()?;
        let Backing::Stored { value: source, .. } = &kv.backing else {
            return Err(rejected(
                "KV row execution requires a bound row store".into(),
            ));
        };
        let mut result = None;
        let request = RowRead {
            program,
            rows,
            result: &mut result,
        };
        let next = if let Some(history) = successor {
            let value = source.append(RowAppend(request))?;
            Some(Self::from_kv(KvSnapshot {
                owner: kv.owner.clone(),
                history,
                backing: Backing::Stored {
                    value,
                    appended: true,
                },
            }))
        } else {
            source.read(request)?;
            None
        };
        let contexts = result.ok_or_else(|| {
            rejected("KV store omitted dispatch, discard the candidate and check the store implementation".into())
        })?;
        Ok((next, contexts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_export_grants_only_live_rows_after_checking_both_banks() -> Result<()> {
        struct Source;
        impl StoredKv for Source {
            fn export_into(&self, mut dst: KvExport<'_>) -> Result<()> {
                let h = dst.history();
                assert!(dst.head_mut(h.batch, 0).is_err());
                assert!(dst.head_mut(0, h.heads).is_err());
                for b in 0..h.batch {
                    for head in 0..h.heads {
                        let [k, v] = dst.head_mut(b, head)?.map(Option::unwrap);
                        assert_eq!((k.len(), v.len()), (4, 8));
                        let x = (b * h.heads + head) as f32;
                        k.copy_from_slice(&x.to_le_bytes());
                        v[..4].copy_from_slice(&(-x).to_le_bytes());
                        v[4..].copy_from_slice(&(-0f32).to_le_bytes());
                    }
                }
                Ok(())
            }
            fn read(&self, _: RowRead<'_>) -> Result<()> {
                unreachable!()
            }
            fn append(&self, _: RowAppend<'_>) -> Result<Box<dyn StoredKv>> {
                unreachable!()
            }
        }
        let direct = || KvDirect {
            history: KvHistory {
                batch: 2,
                heads: 2,
                length: 1,
                key_width: 1,
                value_width: 2,
            },
            source: stream::Source::Pin(&Source),
        };
        let mut key = [7.; 8];
        let mut val = [8.; 16];
        for capacity in [0, usize::MAX] {
            assert!(direct().fill(capacity, [&mut key, &mut val]).is_err());
        }
        assert!(direct().fill(2, [&mut key, &mut val[..15]]).is_err());
        assert_eq!(key, [7.; 8]);
        assert_eq!(val, [8.; 16]);
        direct().fill(2, [&mut key, &mut val])?;
        assert_eq!(key, [0., 7., 1., 7., 2., 7., 3., 7.]);
        for (i, head) in val.chunks_exact(4).enumerate() {
            assert_eq!(head[0].to_bits(), (-(i as f32)).to_bits());
            assert_eq!(head[1].to_bits(), (-0f32).to_bits());
            assert_eq!(head[2..], [8., 8.]);
        }
        Ok(())
    }

    #[test]
    fn projection_checks_every_lane_and_component_bitwise() -> Result<()> {
        let history = KvHistory {
            batch: 2,
            heads: 2,
            length: 3,
            key_width: 1,
            value_width: 2,
        };
        let make = |len: usize, changed: Option<usize>| -> Result<_> {
            let field = |i, width| {
                let mut data = vec![0f32; 4 * len * width];
                // The final head in the final batch, with different strides.
                data[3 * len * width] = f32::from_bits(0x7fc0_0001);
                if changed == Some(i) {
                    data[(3 * len + 2) * width - 1] = -0.;
                }
                Tensor::from_f32(&[2, 2, len, width], &data)
            };
            Ok([field(0, 1)?, field(1, 2)?])
        };
        let prior = make(2, None)?;
        for changed in [None, Some(0), Some(1)] {
            let pair = make(3, changed)?;
            let request = || ProjectedKv {
                prior: prior.each_ref(),
                history,
                pair: &pair,
            };
            assert!(request().verified_prefix(1)?.is_some());
            assert_eq!(request().verified_prefix(2)?.is_some(), changed.is_none());
            assert!(request().verified_prefix(3)?.is_none());
            let expected = if changed.is_some() { 1 } else { 2 };
            assert_eq!(request().verified_prefix_or(2, 1)?.unwrap().0, expected);
            assert_eq!(
                request().verified_prefix_or(2, 0)?.unwrap().0,
                if changed.is_some() { 0 } else { 2 }
            );
            assert!(request().verified_prefix_or(1, 2)?.is_none());
            assert!(request().verified_prefix_or(3, 1)?.is_none());
            // A mismatch in the optional K tail must not skip the V prefix.
            let mut changed_v = pair;
            changed_v[1] = Tensor::zeros(DataType::Float32, vec![2, 2, 3, 2])?;
            let changed = ProjectedKv {
                prior: prior.each_ref(),
                history,
                pair: &changed_v,
            };
            assert!(changed.verified_prefix_or(2, 1)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn kv_export_checks_combined_size_without_touching_storage() {
        let mut h = KvHistory {
            batch: 2,
            heads: 3,
            length: 7,
            key_width: 4,
            value_width: 5,
        };
        assert_eq!(kv_export_bytes(h).unwrap(), 2 * 3 * 7 * 9 * 4);
        h.length = usize::MAX;
        assert!(kv_export_bytes(h).is_err());
        h.length = 1;
        h.key_width = usize::MAX / 24;
        assert!(
            kv_export_bytes(h)
                .unwrap_err()
                .to_string()
                .contains("export payload")
        );
        h.length = 0;
        assert_eq!(kv_export_bytes(h).unwrap(), 0);
    }
}
