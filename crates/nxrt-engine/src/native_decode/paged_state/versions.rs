//! One cache authority for immutable page versions shared by sibling programs.
//! Never expose sequence IDs through this API. A lineage fork initially owns
//! the same version, and only a staged append creates another page sequence.
mod batch;
mod cost;
mod invoke;
mod layers;
mod replica;
pub use batch::{BoundPagedBatch, PagedChunk, PagedChunkOutcome, PendingPagedChunk};
pub use cost::PagedForkCost;
pub use layers::{
    PagedBundle, PagedLayerStep, PagedLayers, PendingPagedLayers, RecoveredPrefix,
    SparsePagedLayers,
};
pub use replica::{
    PagedReplica, ReplicaInput, ReplicaLayout, ReplicaRowSession, ReplicaView, ReplicaWrites,
};

use super::PagedKvStep;
use anyhow::{Context, Result, ensure};
use nxrt_ir::state::{KvRowInputs, KvRowRegion};
use nxrt_kv::{KvCacheOps, MaterializedKv, PagedKvCache, SequenceId};
use nxrt_session::state::{StateConflict, StateHandle, StateProgram, VersionPin, WriteTicket};
use std::sync::{Arc, Mutex, MutexGuard};

/// Issue one store for compatible histories within one isolation scope.
/// Binding a program grants no access to other callers' heads or snapshots.
#[derive(Clone)]
pub struct PagedKvStore(Arc<Mutex<Pool>>);

#[derive(Debug, thiserror::Error)]
#[error("paged store is in use, retry after the synchronous dispatch or export returns")]
pub struct PagedStoreBusy;

struct Pool {
    available: Option<Box<PagedKvCache>>,
    retired: Vec<SequenceId>,
}

// The cache requires exclusive access. Lend it to one synchronous invocation
// without holding a mutex across provider code. The loan ends before the
// caller decides to publish. An overlapping invocation may retry.
struct Loan<'a> {
    store: &'a PagedKvStore,
    cache: Option<Box<PagedKvCache>>,
}

impl Loan<'_> {
    fn cache(&mut self) -> &mut PagedKvCache {
        self.cache.as_deref_mut().expect("live cache loan")
    }
}
impl Drop for Loan<'_> {
    fn drop(&mut self) {
        let mut pool = self.store.lock();
        let cache = self.cache();
        for id in pool.retired.drain(..) {
            let _ = cache.remove(id);
        }
        pool.available = self.cache.take();
    }
}

impl PagedKvStore {
    /// Take ownership of an empty FP32 pool, including any governor lease.
    pub fn new(cache: PagedKvCache) -> Result<Self> {
        super::geometries(&cache)?;
        ensure!(
            cache.page_table.sequences.is_empty(),
            "paged state store requires an empty cache, retire existing sequences before transferring ownership"
        );
        Ok(Self(Arc::new(Mutex::new(Pool {
            available: Some(Box::new(cache)),
            retired: Vec::new(),
        }))))
    }

    fn lock(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn borrow(&self) -> Result<Loan<'_>> {
        let cache = self.lock().available.take().ok_or(PagedStoreBusy)?;
        Ok(Loan {
            store: self,
            cache: Some(cache),
        })
    }

    pub fn start(&self) -> Result<StateHandle<PagedHistory>> {
        Ok(StateHandle::new(self.empty_history()?))
    }

    fn empty_history(&self) -> Result<PagedHistory> {
        let sequence = self.borrow()?.cache().create_sequence();
        Ok(PagedHistory {
            store: self.clone(),
            sequence,
            length: 0,
        })
    }

    pub fn bind(&self, program: StateProgram<KvRowRegion>) -> PagedKvSession {
        PagedKvSession {
            store: self.clone(),
            step: PagedKvStep::new(program),
        }
    }

    /// Physical pages in use and the subset referenced by multiple cache
    /// sequences. Logical pins of the same sequence do not duplicate pages.
    pub fn live_page_counts(&self) -> Result<(usize, usize)> {
        Ok(self.borrow()?.cache().page_table.live_page_counts())
    }
}

/// A version pin keeps its original store and sequence alive independently
/// of the programs, the handle and the caller's copy of the store.
pub struct PagedHistory {
    store: PagedKvStore,
    sequence: SequenceId,
    length: usize,
}

impl PagedHistory {
    pub fn rows(&self) -> usize {
        self.length
    }

    /// Trim an unpublished private candidate only.
    fn trim(&mut self, cut: usize) -> Result<()> {
        if cut != self.length {
            self.store.borrow()?.cache().rewind_to(self.sequence, cut)?;
            self.length = cut;
        }
        Ok(())
    }

    fn prefix(&self, rows: usize) -> Result<Self> {
        let mut loan = self.store.borrow()?;
        let cache = loan.cache();
        // Reject a gap even when the requested end is still retained.
        // Revalidate and fork while holding the same exclusive cache loan.
        cache
            .validate_attention_cut(self.sequence, rows, 0, 0)
            .with_context(|| {
                format!(
                    "full attention needs all rows 0..{rows} of the {}-row history",
                    self.length
                )
            })?;
        let sequence = cache
            .fork(self.sequence, rows)
            .with_context(|| format!("fork validated prefix at row {rows} of {}", self.length))?;
        Ok(Self {
            store: self.store.clone(),
            sequence,
            length: rows,
        })
    }

    /// Start a branch at a logical cut, sharing prefix pages until a write.
    /// For a full snapshot, VersionPin::fork also shares the sequence table.
    pub fn fork_at(&self, rows: usize) -> Result<StateHandle<Self>> {
        Ok(StateHandle::new(self.prefix(rows)?))
    }

    /// Publish a shorter prefix as a fresh version without mutating any
    /// snapshot. A rejected cut or cancellation leaves the head unchanged.
    pub fn rewind(ticket: WriteTicket<Self>, rows: usize) -> Result<VersionPin<Self>> {
        ticket.ensure_active()?;
        let candidate = ticket.base().get().prefix(rows)?;
        Ok(ticket.publish_pinned(candidate)?)
    }

    /// Explicit full tensor materialization. Ordinary handoff borrows pages.
    pub fn export(&self) -> Result<MaterializedKv> {
        Ok(self
            .store
            .borrow()?
            .cache()
            .materialize_sequence(self.sequence)?)
    }
}

impl Drop for PagedHistory {
    fn drop(&mut self) {
        let mut pool = self.store.lock();
        if let Some(cache) = pool.available.as_mut() {
            let _ = cache.remove(self.sequence);
        } else {
            pool.retired.push(self.sequence);
        }
    }
}

pub struct PagedKvSession {
    store: PagedKvStore,
    step: PagedKvStep,
}

impl PagedKvSession {
    /// Execute under a reserved writer, then release exclusive store access.
    /// Cancellation during dispatch cannot publish or free in-flight inputs.
    pub fn stage(
        &self,
        ticket: WriteTicket<PagedHistory>,
        inputs: KvRowInputs<'_>,
    ) -> Result<PendingPagedStep> {
        ticket.ensure_active()?;
        let base = ticket.base().get();
        if !Arc::ptr_eq(&self.store.0, &base.store.0) {
            return Err(StateConflict::Foreign.into());
        }
        let mut loan = self.store.borrow()?;
        let mut staged = self.step.stage(loan.cache(), base.sequence, inputs)?;
        let contexts = std::mem::take(&mut staged.contexts);
        let bytes_read = staged.bytes_read();
        let next = PagedHistory {
            store: self.store.clone(),
            sequence: staged.commit(),
            length: base.length + 1,
        };
        drop(loan);
        ticket.ensure_active()?;
        Ok(PendingPagedStep {
            ticket,
            next,
            contexts,
            bytes_read,
        })
    }
}

/// Inspect before accepting. Drop to abort. No cache loan survives staging.
#[must_use]
pub struct PendingPagedStep {
    ticket: WriteTicket<PagedHistory>,
    next: PagedHistory,
    contexts: Vec<Vec<f32>>,
    bytes_read: usize,
}

impl PendingPagedStep {
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.contexts
    }
    pub fn publish(self) -> Result<PagedStepResult, StateConflict> {
        Ok(PagedStepResult {
            state: self.ticket.publish_pinned(self.next)?,
            contexts: self.contexts,
            bytes_read: self.bytes_read,
        })
    }
}

pub struct PagedStepResult {
    pub state: VersionPin<PagedHistory>,
    pub contexts: Vec<Vec<f32>>,
    /// Bytes borrowed by KvRowReader callbacks. Replica paths report their
    /// batch writes separately and do not measure device memory traffic.
    pub bytes_read: usize,
}
