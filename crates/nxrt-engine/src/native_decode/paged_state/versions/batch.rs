//! Ragged causal chunks. One ticket and one private page fork per lineage,
//! even when several one-token invocations run against the same candidate.
use super::super::{Candidate, PagedBatchOutputs, geometry};
use super::{PagedHistory, PagedKvSession, PagedKvStore};
use anyhow::{Context, Result, ensure};
use nxrt_ir::state::{BoundKvRows, KvRowInputs, KvRowRegion};
use nxrt_kv::PagedKvCache;
use nxrt_session::state::{
    StateConflict, StateHandle, StateVersion, VersionPin, WriteCancellation, WriteTicket,
};
use std::{num::NonZeroUsize, sync::Arc};

/// Bind each ordered list of token feeds to an explicit expected version.
/// Members advance independently. Coupled model groups require one bundle.
pub struct PagedChunk<'a> {
    pub handle: &'a StateHandle<PagedHistory>,
    pub expected: &'a StateVersion,
    pub steps: &'a [KvRowInputs<'a>],
}

struct Member<'a> {
    ticket: WriteTicket<PagedHistory>,
    rows: Vec<BoundKvRows<'a>>,
}

/// A short-lived reservation. No page fork or store loan survives binding.
#[must_use = "dropping the batch releases its reservations"]
pub struct BoundPagedBatch<'a> {
    session: &'a PagedKvSession,
    members: Vec<Member<'a>>,
}

impl PagedKvStore {
    // Direct execution keeps one vector per member. Replica execution
    // appends to a single query batch. Both must prove the same cuts.
    pub(super) fn bind_chunk_rows<'a>(
        &self,
        cache: &PagedKvCache,
        region: &'a KvRowRegion,
        index: usize,
        base: &PagedHistory,
        steps: &[KvRowInputs<'a>],
        rows: &mut Vec<BoundKvRows<'a>>,
    ) -> Result<()> {
        ensure!(
            region.appends(),
            "paged chunk {index} requires an append, use InvocationSession for read-only attention"
        );
        let layer = geometry(cache)?;
        if !Arc::ptr_eq(&self.0, &base.store.0) {
            return Err(StateConflict::Foreign.into());
        }
        ensure!(
            !steps.is_empty(),
            "paged chunk {index} is empty, omit idle members"
        );
        cache.validate_attention_cut(base.sequence, base.length, 0, 0)?;
        // Grow only as concrete steps pass the region capacity guard.
        for (offset, &feeds) in steps.iter().enumerate() {
            let prefix = base
                .length
                .checked_add(offset)
                .context("paged chunk position overflow, reduce the chunk length")?;
            rows.push(
                region
                    .bind(
                        prefix,
                        layer.num_kv_heads,
                        layer.key_width,
                        layer.value_width,
                        feeds,
                    )
                    .map_err(anyhow::Error::msg)
                    .with_context(|| {
                        format!("bind paged chunk {index} token {offset} at position {prefix}")
                    })?,
            );
        }
        Ok(())
    }
}

impl PagedKvSession {
    /// Reject aliases, stale versions, foreign stores or any invalid token
    /// before dispatching the first member. No cache identifiers escape.
    pub fn bind_batch<'a>(&'a self, chunks: &[PagedChunk<'a>]) -> Result<BoundPagedBatch<'a>> {
        ensure!(!chunks.is_empty(), "supply at least one paged chunk");
        let writers: Vec<_> = chunks.iter().map(|c| (c.handle, c.expected)).collect();
        let tickets = StateHandle::reserve_many(&writers)?;
        let loan = self.store.read()?;
        let cache = loan.cache();
        let mut members = Vec::with_capacity(chunks.len());
        for (index, (chunk, ticket)) in chunks.iter().zip(tickets).enumerate() {
            let mut rows = Vec::new();
            self.store.bind_chunk_rows(
                cache,
                self.step.program.region(),
                index,
                ticket.base().get(),
                chunk.steps,
                &mut rows,
            )?;
            members.push(Member { ticket, rows });
        }
        Ok(BoundPagedBatch {
            session: self,
            members,
        })
    }
}

impl BoundPagedBatch<'_> {
    /// Cancellation is scoped to this attempt, even if the same version is retried.
    pub fn cancellations(&self) -> impl Iterator<Item = (&StateVersion, WriteCancellation)> {
        self.members
            .iter()
            .map(|m| (m.ticket.base().version(), m.ticket.cancellation()))
    }

    /// Execute serially under one cache loan. Each member has an isolated
    /// successor. An execution failure retires only that member's private fork.
    pub fn stage(self) -> Result<Vec<PagedChunkOutcome>> {
        let mut loan = self.session.store.write()?;
        Ok(self
            .members
            .into_iter()
            .map(|member| {
                let base = member.ticket.base().version().clone();
                PagedChunkOutcome {
                    base,
                    staged: member.stage(self.session, loan.cache()),
                }
            })
            .collect())
    }
}

impl Member<'_> {
    fn stage(
        self,
        session: &PagedKvSession,
        cache: &mut PagedKvCache,
    ) -> Result<PendingPagedChunk> {
        let Self { ticket, rows } = self;
        ticket.ensure_active()?;
        let base = ticket.base().get();
        let mut candidate = Candidate::fork(cache, base.sequence, base.length)?;
        let mut contexts = Vec::with_capacity(rows.len());
        let mut normalizers = Vec::new();
        for row in rows {
            ticket.ensure_active()?;
            let outputs = session
                .step
                .dispatch(&row, &mut candidate)
                .with_context(|| format!("stage paged token at position {}", row.prefix()))?;
            contexts.push(outputs.contexts);
            // Every token uses the same region and reduction signature.
            if !outputs.normalizers.0.is_empty() {
                normalizers.push(outputs.normalizers);
            }
        }
        ticket.ensure_active()?;
        let bytes_read = candidate.bytes_read.get();
        let next = PagedHistory {
            store: session.store.clone(),
            length: base.length + contexts.len(),
            sequence: candidate.commit(),
        };
        Ok(PendingPagedChunk {
            ticket,
            next,
            outputs: PagedBatchOutputs {
                contexts,
                normalizers,
            },
            bytes_read,
        })
    }
}

/// The originating lineage and epoch travel with successes and errors.
#[must_use]
pub struct PagedChunkOutcome {
    pub base: StateVersion,
    pub staged: Result<PendingPagedChunk>,
}

/// Inspect all tentative contexts in token and graph output order. Drop to
/// reject the whole chunk without advancing the epoch.
#[must_use]
pub struct PendingPagedChunk {
    pub(super) ticket: WriteTicket<PagedHistory>,
    pub(super) next: PagedHistory,
    pub(super) outputs: PagedBatchOutputs,
    pub(super) bytes_read: usize,
}

impl PendingPagedChunk {
    pub fn contexts(&self) -> &[Vec<Vec<f32>>] {
        &self.outputs.contexts
    }

    /// One value per query head for this tentative token and reader.
    pub fn log_normalizer(&self, token: usize, reader: usize) -> Option<&[f32]> {
        self.outputs.log_normalizer(token, reader)
    }

    /// Includes reads made for subsequently rejected tokens.
    pub fn bytes_read(&self) -> usize {
        self.bytes_read
    }

    /// Publish one nonempty leading cut at a fresh epoch. A partial cut
    /// rewinds only the private tail. On error the whole candidate retires.
    pub fn publish_prefix(mut self, accepted: NonZeroUsize) -> Result<VersionPin<PagedHistory>> {
        self.ticket.ensure_active()?;
        ensure!(
            accepted.get() <= self.outputs.contexts.len(),
            "cannot accept {accepted} tokens from a {}-token paged chunk, choose a shorter prefix",
            self.outputs.contexts.len()
        );
        if accepted.get() < self.outputs.contexts.len() {
            let cut = self.ticket.base().get().length + accepted.get();
            self.next.trim(cut)?;
        }
        Ok(self.ticket.publish_pinned(self.next)?)
    }
}
