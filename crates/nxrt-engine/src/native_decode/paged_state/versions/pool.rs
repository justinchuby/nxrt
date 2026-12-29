//! Share the table itself, never copy it. The only strong references are
//! the pool and its scoped loans. No weak reference to the cache escapes.
//! The outer store can still be referenced weakly by a replica.
use super::{PagedKvStore, PagedStoreBusy};
use anyhow::Result;
use nxrt_kv::{KvCacheOps, PagedKvCache, SequenceId};
use std::cell::Cell;
use std::sync::{Arc, MutexGuard};

pub(super) struct Pool {
    // A writer takes this slot. Readers keep the pool's reference in place.
    available: Option<Arc<PagedKvCache>>,
    retired: Vec<SequenceId>,
    // Merge each loan's local count under the existing release lock.
    // Concurrent readers never update shared counters per key or value.
    invocation_bytes: u64,
}

impl Pool {
    pub(super) fn new(cache: PagedKvCache) -> Self {
        Self {
            available: Some(Arc::new(cache)),
            retired: Vec::new(),
            invocation_bytes: 0,
        }
    }

    fn finish_loan(&mut self, bytes_read: usize) {
        self.invocation_bytes = self.invocation_bytes.saturating_add(bytes_read as u64);
        if !self.retired.is_empty()
            && let Some(cache) = self.available.as_mut().and_then(Arc::get_mut)
        {
            for id in self.retired.drain(..) {
                let _ = cache.remove(id);
            }
        }
    }
}

impl PagedKvStore {
    /// Cumulative logical FP32 K/V bytes lent to raw invocation row kernels,
    /// including repeated reads and discarded attempts. Updated when each loan
    /// ends. Sample between calls on an isolated pool for exact deltas.
    /// Excludes writes, COW, imports, exports and separate staged step APIs.
    /// This measures borrowed rows, not memory bus traffic.
    pub fn invocation_bytes_read(&self) -> u64 {
        self.lock().invocation_bytes
    }

    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn read(&self) -> Result<ReadLoan<'_>> {
        let cache = Arc::clone(self.lock().available.as_ref().ok_or(PagedStoreBusy)?);
        Ok(ReadLoan {
            store: self,
            cache: Some(cache),
            invocation_bytes: Cell::new(0),
        })
    }

    pub(super) fn write(&self) -> Result<WriteLoan<'_>> {
        // Check uniqueness and remove the cache under the same lock.
        // Arc::make_mut would silently duplicate the entire page table.
        let cache = self
            .lock()
            .available
            .take_if(|cache| Arc::get_mut(cache).is_some())
            .ok_or(PagedStoreBusy)?;
        Ok(WriteLoan {
            store: self,
            cache: Some(cache),
            invocation_bytes: Cell::new(0),
        })
    }

    pub(super) fn retire(&self, sequence: SequenceId) {
        let mut pool = self.lock();
        if let Some(cache) = pool.available.as_mut().and_then(Arc::get_mut) {
            let _ = cache.remove(sequence);
        } else {
            pool.retired.push(sequence);
        }
    }
}

/// No lock is held while an EP accesses rows. Releasing the reference and
/// checking for deferred removals are serialized with new admissions.
pub(super) struct ReadLoan<'a> {
    store: &'a PagedKvStore,
    cache: Option<Arc<PagedKvCache>>,
    pub(super) invocation_bytes: Cell<usize>,
}
impl ReadLoan<'_> {
    pub(super) fn cache(&self) -> &PagedKvCache {
        self.cache.as_deref().expect("live read loan")
    }
}
impl std::ops::Deref for ReadLoan<'_> {
    type Target = PagedKvCache;

    fn deref(&self) -> &Self::Target {
        self.cache()
    }
}

impl Drop for ReadLoan<'_> {
    fn drop(&mut self) {
        let mut pool = self.store.lock();
        drop(self.cache.take());
        pool.finish_loan(self.invocation_bytes.get());
    }
}

pub(super) struct WriteLoan<'a> {
    store: &'a PagedKvStore,
    cache: Option<Arc<PagedKvCache>>,
    invocation_bytes: Cell<usize>,
}
impl WriteLoan<'_> {
    pub(super) fn cache(&mut self) -> &mut PagedKvCache {
        self.for_invocation().0
    }

    pub(super) fn for_invocation(&mut self) -> (&mut PagedKvCache, &Cell<usize>) {
        let cache = self
            .cache
            .as_mut()
            .and_then(Arc::get_mut)
            .expect("exclusive write loan");
        (cache, &self.invocation_bytes)
    }
}
impl Drop for WriteLoan<'_> {
    fn drop(&mut self) {
        let mut pool = self.store.lock();
        pool.available = self.cache.take();
        pool.finish_loan(self.invocation_bytes.get());
    }
}
