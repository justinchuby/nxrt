//! A fixed contiguous Host bank per live branch, for the same row contract
//! as paged histories. A logical version pins only its visible prefix.
use std::{
    cell::Cell,
    collections::BTreeMap,
    num::NonZeroUsize,
    ops::Deref,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use nxrt_ep_api::{
    EpError,
    state_region::{KvRowReader, KvRowWriter},
};
use nxrt_ir::{DataType, state::KvHistory};
use nxrt_memory_api::{MemoryRole, Tier};
use nxrt_memory_governor::{HolderId, MemoryGovernor, MemoryLease};
use nxrt_session::{
    SessionError, Tensor,
    state::{
        ExactKvPrefixes, HostTransferFootprint, KvAppendBatch, KvAppendFootprint, KvDirect,
        KvExport, KvImport, KvRowAccess, KvRowStore, ProjectedKv, RowAppend, RowRead, StoredKv,
    },
};

type Result<T> = std::result::Result<T, SessionError>;

fn invalid(reason: impl Into<String>) -> SessionError {
    SessionError::UnsupportedExecutionState {
        reason: reason.into(),
    }
}

fn loan<T>(attempt: std::sync::TryLockResult<T>) -> nxrt_ep_api::Result<T> {
    match attempt {
        Ok(guard) => Ok(guard),
        // The only mutable region is beyond every pin. If a provider
        // unwinds, its unpinned tail is overwritten before it is visible.
        Err(std::sync::TryLockError::Poisoned(error)) => Ok(error.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => Err(EpError::KernelFailed(
            "contiguous KV bank in use, retry after the active synchronous call".into(),
        )),
    }
}

/// Opt-in one-lane FP32 storage. Use `owner()` to bind a graph.
/// The governor funds both banks while an older version diverges.
#[derive(Clone)]
pub struct ContiguousKvStore(Arc<Pool>);

struct Pool {
    capacity: NonZeroUsize,
    governor: Arc<dyn MemoryGovernor + Send + Sync>,
    holder: HolderId,
    reads: AtomicU64,
    copies: AtomicU64,
}

impl ContiguousKvStore {
    pub fn new(
        capacity: NonZeroUsize,
        governor: Arc<dyn MemoryGovernor + Send + Sync>,
        holder: HolderId,
    ) -> Self {
        Self(Arc::new(Pool {
            capacity,
            governor,
            holder,
            reads: AtomicU64::new(0),
            copies: AtomicU64::new(0),
        }))
    }

    /// Mint a new authority. Clone the returned owner to share state
    /// between sessions, including when both sessions use the same store.
    pub fn owner(&self) -> nxrt_session::state::KvOwner {
        nxrt_session::state::KvOwner::with_store(self.0.capacity, Arc::new(self.clone()))
    }

    /// Bytes lent to EP readers, excluding explicit exports and branch copies.
    pub fn invocation_bytes_read(&self) -> u64 {
        self.0.reads.load(Ordering::Relaxed)
    }

    /// Live prefix bytes copied into divergent banks, excluding new rows.
    pub fn fork_bytes_copied(&self) -> u64 {
        self.0.copies.load(Ordering::Relaxed)
    }

    fn bank_bytes(&self, h: KvHistory) -> nxrt_ep_api::Result<usize> {
        if h.batch != 1
            || h.heads == 0
            || h.key_width == 0
            || h.value_width == 0
            || h.length > self.0.capacity.get()
        {
            return Err(EpError::KernelFailed(format!(
                "contiguous KV requires one lane, nonempty heads and widths and at most {} rows, got {h:?}",
                self.0.capacity.get()
            )));
        }
        h.key_width
            .checked_add(h.value_width)
            .and_then(|n| n.checked_mul(h.heads))
            .and_then(|n| n.checked_mul(self.0.capacity.get()))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "contiguous KV bank overflows for {h:?}, reduce capacity or widths"
                ))
            })
    }

    fn allocate(&self, h: KvHistory) -> nxrt_ep_api::Result<Bank> {
        let bytes = self.bank_bytes(h)?;
        let lease = self
            .0
            .governor
            .reserve(Tier::Host, bytes as u64, MemoryRole::KvCache, self.0.holder)
            .map_err(|e| EpError::Backend {
                operation: "reserving a contiguous Host KV bank",
                source: Box::new(e),
            })?;
        let mut fields = [Vec::new(), Vec::new()];
        for (field, width) in fields.iter_mut().zip([h.key_width, h.value_width]) {
            let n = h.heads * self.0.capacity.get() * width;
            field.try_reserve_exact(n).map_err(|e| {
                EpError::KernelFailed(format!(
                    "cannot allocate {bytes} bytes for contiguous KV, reduce capacity: {e}"
                ))
            })?;
            field.resize(n, 0.);
        }
        Ok(Bank {
            store: self.clone(),
            data: RwLock::new(fields),
            pins: Mutex::default(),
            cow_bytes: 0,
            _lease: lease,
        })
    }
}

type Fields = [Vec<f32>; 2];
struct Bank {
    store: ContiguousKvStore,
    cow_bytes: u64,
    data: RwLock<Fields>,
    // No provider calls under this lock. Pins can disappear in any order.
    pins: Mutex<BTreeMap<usize, usize>>,
    _lease: MemoryLease,
}

struct Version {
    bank: Arc<Bank>,
    h: KvHistory,
}

impl Bank {
    fn pins(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, usize>> {
        self.pins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn pin(self: &Arc<Self>, h: KvHistory) -> Box<dyn StoredKv> {
        *self.pins().entry(h.length).or_default() += 1;
        Box::new(Version {
            bank: self.clone(),
            h,
        })
    }
}

impl Drop for Version {
    fn drop(&mut self) {
        let mut pins = self.bank.pins();
        let count = pins
            .get_mut(&self.h.length)
            .expect("each live version pins its extent");
        *count -= 1;
        if *count == 0 {
            pins.remove(&self.h.length);
        }
    }
}

impl ExactKvPrefixes for Version {
    fn fork_prefix(&self, rows: usize) -> Result<Box<dyn StoredKv>> {
        if rows > self.h.length {
            return Err(invalid(format!(
                "requested {rows} rows from a {}-row contiguous KV version, choose a shorter prefix",
                self.h.length
            )));
        }
        Ok(self.bank.pin(KvHistory {
            length: rows,
            ..self.h
        }))
    }
}

// The bank size proof bounds every head offset. The source is either a
// compact block (import or append) or another bank (branch copy).
fn write(
    fields: &mut Fields,
    capacity: usize,
    h: KvHistory,
    offset: usize,
    source: [&[f32]; 2],
    stride: usize,
) {
    for ((dest, src), width) in fields
        .iter_mut()
        .zip(source)
        .zip([h.key_width, h.value_width])
    {
        let len = h.length * width;
        for head in 0..h.heads {
            let start = (head * capacity + offset) * width;
            let from = head * stride * width;
            dest[start..start + len].copy_from_slice(&src[from..from + len]);
        }
    }
}

impl KvRowStore for ContiguousKvStore {
    fn imported_append_footprint(
        &self,
        h: KvHistory,
        rows: NonZeroUsize,
    ) -> Result<KvAppendFootprint> {
        self.bank_bytes(h)?;
        if rows.get() > self.0.capacity.get() - h.length {
            return Err(invalid(format!(
                "contiguous KV bank cannot append {rows} rows at length {}, increase bank capacity",
                h.length
            )));
        }
        Ok(KvAppendFootprint::default())
    }

    fn supports_chunks(&self) -> bool {
        true
    }
    fn supports_import_prefixes(&self) -> bool {
        true
    }
    fn import_footprint(&self, h: KvHistory) -> Result<HostTransferFootprint> {
        Ok(HostTransferFootprint {
            retained_bytes: self.bank_bytes(h)? as u64,
            scratch_bytes: 0,
        })
    }

    fn check_exact_import(&self, h: KvHistory) -> Result<KvImport> {
        self.bank_bytes(h)?;
        Ok(KvImport::Direct)
    }

    fn import_direct(&self, source: KvDirect<'_>) -> Result<Box<dyn StoredKv>> {
        let h = source.history();
        let mut bank = self.allocate(h)?;
        // The new bank has no pins. Never take a shared pool lock while
        // reading the source, which may use this same store.
        let [key, value] = bank
            .data
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        source.fill(self.0.capacity.get(), [key, value])?;
        Ok(Arc::new(bank).pin(h))
    }

    fn import(&self, h: KvHistory, pair: &[Tensor; 2]) -> Result<Box<dyn StoredKv>> {
        self.bank_bytes(h)?;
        let mut source: [&[f32]; 2] = [&[], &[]];
        for (i, width) in [h.key_width, h.value_width].into_iter().enumerate() {
            let t = &pair[i];
            let shape = [1, h.heads, h.length, width];
            if t.dtype != DataType::Float32 || t.shape != shape {
                return Err(invalid(format!(
                    "contiguous KV component {i} requires FP32 {shape:?}, got {:?} {:?}",
                    t.dtype, t.shape
                )));
            }
            t.try_as_host_bytes()?;
            if h.length == 0 {
                continue;
            }
            source[i] = t
                .try_as_slice_f32()
                .filter(|s| s.len() == h.heads * h.length * width)
                .ok_or_else(|| {
                    invalid(format!(
                        "supply aligned Host FP32 storage for contiguous KV component {i}"
                    ))
                })?;
        }
        let mut bank = self.allocate(h)?;
        write(
            bank.data
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            self.0.capacity.get(),
            h,
            0,
            source,
            h.length,
        );
        Ok(Arc::new(bank).pin(h))
    }
}

struct Rows<'a, T, const COUNT: bool = true> {
    fields: T,
    pool: &'a Pool,
    history: KvHistory,
    read: Cell<u64>,
}

impl<T, const COUNT: bool> Drop for Rows<'_, T, COUNT> {
    fn drop(&mut self) {
        if !COUNT {
            return;
        }
        self.pool
            .reads
            .fetch_add(self.read.get(), Ordering::Relaxed);
    }
}

impl<T: Deref<Target = Fields>, const COUNT: bool> Rows<'_, T, COUNT> {
    fn row(
        &self,
        field: usize,
        head: usize,
        position: usize,
        width: usize,
    ) -> nxrt_ep_api::Result<&[f32]> {
        if head >= self.history.heads || position >= self.history.length {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "contiguous KV head {head} position {position} outside {:?}, bind a visible row",
                    self.history
                ),
            });
        }
        let start = (head * self.pool.capacity.get() + position) * width;
        if COUNT {
            self.read.set(
                self.read
                    .get()
                    .saturating_add((width * size_of::<f32>()) as u64),
            );
        }
        Ok(&self.fields[field][start..start + width])
    }
}

impl<T: Deref<Target = Fields>, const COUNT: bool> KvRowReader for Rows<'_, T, COUNT> {
    fn key(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.row(0, head, position, self.history.key_width)
    }
    fn value(&self, head: usize, position: usize) -> nxrt_ep_api::Result<&[f32]> {
        self.row(1, head, position, self.history.value_width)
    }
}

struct Writer<'a> {
    rows: Rows<'a, std::sync::RwLockWriteGuard<'a, Fields>>,
    count: usize,
}
impl KvRowWriter for Writer<'_> {
    fn append(&mut self, step: [&[f32]; 2]) -> nxrt_ep_api::Result<&dyn KvRowReader> {
        let h = self.rows.history;
        if self.count == 0
            || step[0].len() != h.heads * self.count * h.key_width
            || step[1].len() != h.heads * self.count * h.value_width
        {
            return Err(EpError::KernelFailed(format!(
                "expected one contiguous KV append of {} rows for {h:?}, check the row plan",
                self.count
            )));
        }
        write(
            &mut self.rows.fields,
            self.rows.pool.capacity.get(),
            KvHistory {
                length: self.count,
                ..h
            },
            h.length,
            step,
            self.count,
        );
        self.rows.history.length += self.count;
        self.count = 0;
        Ok(&self.rows)
    }
}

impl Version {
    // Only provider dispatch counts towards invocation_bytes_read.
    fn reader<const COUNT: bool>(
        &self,
        h: KvHistory,
    ) -> nxrt_ep_api::Result<Rows<'_, std::sync::RwLockReadGuard<'_, Fields>, COUNT>> {
        if h != self.h {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "contiguous KV read {h:?} differs from pin {:?}, rebind the selected version",
                    self.h
                ),
            });
        }
        Ok(Rows {
            fields: loan(self.bank.data.try_read())?,
            pool: &self.bank.store.0,
            history: self.h,
            read: Cell::new(0),
        })
    }

    // Check under the bank's write loan. Only an exclusive writer can
    // raise the largest pinned extent. A prefix fork cannot raise it.
    fn has_longer_pin(&self) -> bool {
        self.bank
            .pins()
            .last_key_value()
            .is_some_and(|(&end, _)| end > self.h.length)
    }

    fn copy_prefix(&self) -> nxrt_ep_api::Result<Arc<Bank>> {
        let store = &self.bank.store;
        let capacity = store.0.capacity.get();
        // Fund the second bank outside the source lock. The original pin
        // protects its prefix even if a sibling advances in the meantime.
        let mut private = store.allocate(self.h)?;
        {
            let source = loan(self.bank.data.try_read())?;
            write(
                private
                    .data
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                capacity,
                self.h,
                0,
                [&source[0], &source[1]],
                capacity,
            );
            let bytes = self.h.length
                * self.h.heads
                * (self.h.key_width + self.h.value_width)
                * size_of::<f32>();
            private.cow_bytes = bytes as u64;
            store
                .0
                .copies
                .fetch_add(private.cow_bytes, Ordering::Relaxed);
        }
        Ok(Arc::new(private))
    }
}

impl StoredKv for Version {
    fn append_footprint<'a>(
        &'a self,
        h: KvHistory,
        rows: NonZeroUsize,
        batch: &mut KvAppendBatch<'a>,
    ) -> Result<KvAppendFootprint> {
        if h != self.h {
            return Err(invalid(
                "KV forecast differs from the pinned history, rebind the current cut",
            ));
        }
        let store = &self.bank.store;
        let fresh = store.imported_append_footprint(h, rows)?;
        let _loan = loan(self.bank.data.try_read())?;
        if !self.has_longer_pin() && batch.first_writer(&self.bank, 0)? {
            return Ok(fresh);
        }
        let bytes = store.bank_bytes(h)?;
        Ok(KvAppendFootprint {
            private_bytes: bytes as u64,
            cow_bytes: (bytes / store.0.capacity * h.length) as u64,
        })
    }

    fn record_storage<'a>(
        &'a self,
        units: &mut nxrt_session::state::StateStorageUnits<'a>,
    ) -> Result<()> {
        units.record(
            &self.bank,
            0,
            nxrt_session::state::StateUnitBytes {
                allocated: self.bank.store.bank_bytes(self.h)? as u64,
                copied_on_write: self.bank.cow_bytes,
            },
        )
    }

    fn supports_exact_export(&self) -> bool {
        true
    }
    fn exact_prefixes(&self) -> Option<&dyn ExactKvPrefixes> {
        Some(self)
    }

    fn try_extend(&self, projection: ProjectedKv<'_>) -> Result<Option<Box<dyn StoredKv>>> {
        let prefix = self.h.length;
        let Some((next, pair)) = projection.verified_prefix(prefix)? else {
            return Ok(None);
        };
        let capacity = self.bank.store.0.capacity.get();
        if next.length > capacity
            || next.length <= prefix
            || (KvHistory {
                length: prefix,
                ..next
            }) != self.h
        {
            return Ok(None);
        }
        let (Some(k), Some(v)) = (pair[0].try_as_slice_f32(), pair[1].try_as_slice_f32()) else {
            return Ok(None);
        };
        // The complete result is already available. A competing reader or
        // longer branch can keep this bank while ordinary import builds a new one.
        let mut fields = match self.bank.data.try_write() {
            Err(std::sync::TryLockError::WouldBlock) => return Ok(None),
            attempt => loan(attempt)?,
        };
        if self.has_longer_pin() {
            return Ok(None);
        }
        write(
            &mut fields,
            capacity,
            KvHistory {
                length: next.length - prefix,
                ..next
            },
            prefix,
            [
                &k[prefix * next.key_width..],
                &v[prefix * next.value_width..],
            ],
            next.length,
        );
        // Pin before releasing the write loan, just like a row append.
        Ok(Some(self.bank.pin(next)))
    }

    fn row_loan_access(&self) -> Option<KvRowAccess<'_>> {
        Some(KvRowAccess::INDEPENDENT)
    }

    fn borrow_rows(&self, h: KvHistory) -> Result<Box<dyn KvRowReader + '_>> {
        Ok(Box::new(self.reader::<false>(h)?))
    }

    fn read(&self, request: RowRead<'_>) -> Result<()> {
        let rows = self.reader::<true>(request.history())?;
        request.dispatch(&rows)
    }

    fn append(&self, request: RowAppend<'_>) -> Result<Box<dyn StoredKv>> {
        let store = &self.bank.store;
        let capacity = store.0.capacity.get();
        if request.history() != self.h
            || request.row_count() == 0
            || request.row_count() > capacity - self.h.length
        {
            return Err(invalid(format!(
                "cannot append {} rows to contiguous KV {:?} with capacity {capacity}, check geometry or grow the store",
                request.row_count(),
                self.h
            )));
        }
        let private;
        let mut fields = loan(self.bank.data.try_write())?;
        let bank = if self.has_longer_pin() {
            drop(fields);
            private = self.copy_prefix()?;
            fields = loan(private.data.try_write())?;
            &private
        } else {
            &self.bank
        };
        let mut writer = Writer {
            count: request.row_count(),
            rows: Rows {
                fields,
                pool: &bank.store.0,
                history: self.h,
                read: Cell::new(0),
            },
        };
        request.dispatch(&mut writer)?;
        if writer.count != 0 {
            return Err(invalid(
                "contiguous KV provider skipped its append, discard the incomplete step",
            ));
        }
        // Publish the pin before unlocking. On error the dirty tail was
        // never pinned, and a retry will overwrite every requested row.
        Ok(bank.pin(writer.rows.history))
    }

    fn supports_range_export(&self) -> bool {
        true
    }

    fn export_into(&self, mut destination: KvExport<'_>) -> Result<()> {
        let h = self.h;
        if destination.history() != h {
            return Err(invalid(format!(
                "contiguous KV export expected {h:?}, got {:?}, use the pinned geometry",
                destination.history()
            )));
        }
        if h.length == 0 {
            return Ok(());
        }
        let fields = loan(self.bank.data.try_read())?;
        let rows = destination.rows();
        for head in 0..h.heads {
            let start = head * self.bank.store.0.capacity.get() + rows.start;
            for ((bytes, field), width) in destination
                .head_mut(0, head)?
                .into_iter()
                .zip(fields.iter())
                .zip([h.key_width, h.value_width])
            {
                let Some(bytes) = bytes else { continue };
                let src = &field[start * width..(start + rows.len()) * width];
                for (&v, dest) in src.iter().zip(bytes.chunks_exact_mut(size_of::<f32>())) {
                    dest.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    #[test]
    fn unwinding_writer_never_exposes_dirty_tail_or_strands_the_bank() {
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            24,
            0,
        )));
        let store = ContiguousKvStore::new(2.try_into().unwrap(), governor, HolderId::new(1));
        let h = KvHistory {
            batch: 1,
            heads: 1,
            length: 1,
            key_width: 1,
            value_width: 2,
        };
        let bank = Arc::new(store.allocate(h).unwrap());
        let old = bank.pin(h);
        let allocator = nxrt_session::HostTensorAllocator::standalone();
        let open = || Writer {
            count: 1,
            rows: Rows {
                fields: loan(bank.data.try_write()).unwrap(),
                pool: &store.0,
                history: h,
                read: Cell::new(0),
            },
        };
        assert!(old.borrow_rows(KvHistory { length: 2, ..h }).is_err());
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut writer = open();
            let private = writer.append([&[9.], &[1., 2.]]).unwrap();
            assert_eq!(private.key(0, 1).unwrap(), [9.]);
            assert!(KvExport::read(old.as_ref(), h, &allocator).is_err());
            assert!(old.borrow_rows(h).is_err());
            panic!("provider failed after append");
        }))
        .unwrap_err();
        assert_eq!(
            failure.downcast_ref::<&str>(),
            Some(&"provider failed after append")
        );
        let mut retry = open();
        assert_eq!(retry.rows.key(0, 0).unwrap(), [0.]);
        assert!(retry.rows.key(0, 1).is_err());
        assert!(retry.rows.value(1, 0).is_err());
        assert!(retry.append([&[1.], &[1.]]).is_err());
        let updated = retry.append([&[4.], &[5., 6.]]).unwrap();
        assert_eq!(updated.key(0, 1).unwrap(), [4.]);
        assert_eq!(updated.value(0, 1).unwrap(), [5., 6.]);
        assert!(retry.append([&[9.], &[1., 2.]]).is_err());
        drop(retry);
        assert_eq!(
            KvExport::read(old.as_ref(), h, &allocator).unwrap()[0].to_vec_f32(),
            [0.]
        );
    }
}
