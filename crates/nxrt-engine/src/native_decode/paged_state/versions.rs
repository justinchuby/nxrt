//! One cache authority for immutable page versions shared by sibling programs.
//! Never expose sequence IDs through this API. A lineage fork initially owns
//! the same version, and only a staged append creates another page sequence.
mod batch;
mod cost;
mod invoke;
mod layers;
mod pool;
mod replica;
pub use batch::{BoundPagedBatch, PagedChunk, PagedChunkOutcome, PendingPagedChunk};
pub use cost::PagedForkCost;
pub use layers::{
    PagedBundle, PagedLayerStep, PagedLayers, PendingPagedLayers, RecoveredPrefix,
    SparsePagedLayers,
};
pub use replica::{
    PagedReplica, ReplicaInput, ReplicaLayout, ReplicaRowGroup, ReplicaRowSession, ReplicaView,
    ReplicaWrites,
};

use super::{PagedKvStep, PagedRowOutputs, RowNormalizers};
use anyhow::{Context, Result, ensure};
use nxrt_ir::state::{KvRowInputs, KvRowRegion};
use nxrt_kv::{KvCacheOps, MaterializedKv, PagedKvCache, SequenceId};
use nxrt_session::state::{StateConflict, StateHandle, StateProgram, VersionPin, WriteTicket};
use pool::Pool;
use std::sync::{Arc, Mutex};

/// Issue one store for compatible histories within one isolation scope.
/// Binding a program grants no access to other callers' heads or snapshots.
#[derive(Clone)]
pub struct PagedKvStore(Arc<Mutex<Pool>>);

#[derive(Debug, thiserror::Error)]
#[error("paged store has a conflicting loan, retry after active readers or the writer finish")]
pub struct PagedStoreBusy;

impl PagedKvStore {
    /// Take ownership of an empty FP32 pool, including any governor lease.
    pub fn new(cache: PagedKvCache) -> Result<Self> {
        super::geometries(&cache)?;
        ensure!(
            cache.page_table.sequences.is_empty(),
            "paged state store requires an empty cache, retire existing sequences before transferring ownership"
        );
        Ok(Self(Arc::new(Mutex::new(Pool::new(cache)))))
    }

    pub fn start(&self) -> Result<StateHandle<PagedHistory>> {
        Ok(StateHandle::new(self.empty_history()?))
    }

    fn empty_history(&self) -> Result<PagedHistory> {
        Ok(self.create_history(self.write()?.cache()))
    }

    fn create_history(&self, cache: &mut PagedKvCache) -> PagedHistory {
        PagedHistory {
            store: self.clone(),
            sequence: cache.create_sequence(),
            length: 0,
        }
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
        Ok(self.read()?.cache().page_table.live_page_counts())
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
            self.store.write()?.cache().rewind_to(self.sequence, cut)?;
            self.length = cut;
        }
        Ok(())
    }

    fn prefix(&self, rows: usize) -> Result<Self> {
        let mut loan = self.store.write()?;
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
            .read()?
            .cache()
            .materialize_sequence(self.sequence)?)
    }
}

impl Drop for PagedHistory {
    fn drop(&mut self) {
        self.store.retire(self.sequence);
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
        let mut loan = self.store.write()?;
        let mut staged = self.step.stage(loan.cache(), base.sequence, inputs)?;
        let outputs = std::mem::take(&mut staged.outputs);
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
            outputs,
            bytes_read,
        })
    }
}

/// Inspect before accepting. Drop to abort. No cache loan survives staging.
#[must_use]
pub struct PendingPagedStep {
    ticket: WriteTicket<PagedHistory>,
    next: PagedHistory,
    outputs: PagedRowOutputs,
    bytes_read: usize,
}

impl PendingPagedStep {
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.outputs.contexts
    }
    pub fn log_normalizer(&self, reader: usize) -> Option<&[f32]> {
        self.outputs.log_normalizer(reader)
    }
    pub fn publish(self) -> Result<PagedStepResult, StateConflict> {
        Ok(PagedStepResult {
            state: self.ticket.publish_pinned(self.next)?,
            contexts: self.outputs.contexts,
            normalizers: self.outputs.normalizers,
            bytes_read: self.bytes_read,
        })
    }
}

pub struct PagedStepResult {
    pub state: VersionPin<PagedHistory>,
    pub contexts: Vec<Vec<f32>>,
    normalizers: RowNormalizers,
    /// Bytes borrowed by KvRowReader callbacks. Replica paths report their
    /// batch writes separately and do not measure device memory traffic.
    pub bytes_read: usize,
}

impl PagedStepResult {
    pub fn log_normalizer(&self, reader: usize) -> Option<&[f32]> {
        self.normalizers.get(reader)
    }
}
