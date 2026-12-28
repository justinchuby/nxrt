//! Dependent layers and an immutable carry share one committed boundary.
//! A later query may depend on earlier contexts, so bind it only when ready.
mod sparse;
pub use sparse::{RecoveredPrefix, SparsePagedLayers};

use super::super::{Candidate, PagedKvStep, PagedRowOutputs, geometries};
use super::{PagedHistory, PagedKvStore};
use anyhow::{Context, Result, ensure};
use nxrt_ir::state::{KvRowInputs, KvRowRegion};
use nxrt_kv::{MaterializedKv, paged_cache::TokenAppend};
use nxrt_session::state::{StateConflict, StateHandle, StateProgram, VersionPin, WriteTicket};
use std::{cell::Cell, num::NonZeroUsize, sync::Arc};

/// One logical cut. Keep the sequence private so a KV-only rewind cannot
/// pair a shorter history with a later recurrent state. Restore a whole pin.
pub struct PagedBundle<C> {
    history: PagedHistory,
    carry: C,
}

impl<C> PagedBundle<C> {
    pub fn rows(&self) -> usize {
        self.history.rows()
    }
    /// Price the KV part of one staged chunk at this joint cut. The
    /// owner of the carry must account for its own state separately.
    pub fn kv_fork_cost(&self, append: NonZeroUsize) -> Result<super::PagedForkCost> {
        self.history.fork_cost(self.rows(), append)
    }

    /// Read only the KV component of this committed bundle.
    pub fn replica_input(&self, queries: NonZeroUsize) -> super::ReplicaInput<'_> {
        self.history.replica_input(queries)
    }
    pub fn carry(&self) -> &C {
        &self.carry
    }
    pub fn export(&self) -> Result<MaterializedKv> {
        self.history.export()
    }
}

impl super::ReplicaRowSession {
    /// Read the selected KV layer without exposing an independently forkable
    /// history or granting any right to mutate the bundle's carry.
    pub fn read_bundles<C>(
        &mut self,
        batch: &[(&PagedBundle<C>, KvRowInputs<'_>)],
    ) -> Result<(super::super::PagedBatchOutputs, super::ReplicaWrites)> {
        self.read_views(batch, |bundle| &bundle.history)
    }
}

pub struct PagedLayers {
    store: PagedKvStore,
    steps: Vec<PagedKvStep>,
}

impl PagedKvStore {
    /// Programs follow physical KV layer order, one per exported pair.
    /// Several attention readers of one pair belong to the same program.
    pub fn bind_layers(&self, programs: Vec<StateProgram<KvRowRegion>>) -> Result<PagedLayers> {
        let layers = geometries(self.read()?.cache())?.len();
        ensure!(
            programs.len() == layers,
            "paged store has {layers} layers but got {} programs, bind one per exported KV pair in order",
            programs.len()
        );
        ensure!(
            programs.iter().all(|p| p.region().appends()),
            "every paged layer must append, use InvocationSession for read-only attention"
        );
        Ok(PagedLayers {
            store: self.clone(),
            steps: programs.into_iter().map(PagedKvStep::new).collect(),
        })
    }
}

impl PagedLayers {
    /// Use () for pure KV or supply a complete immutable initial carry.
    pub fn start<C>(&self, carry: C) -> Result<StateHandle<PagedBundle<C>>> {
        Ok(StateHandle::new(PagedBundle {
            history: self.store.empty_history()?,
            carry,
        }))
    }

    /// Run a bounded chunk under a single reservation and private fork.
    /// The caller computes the next owned carry and an inspectable output
    /// per token. No external effects or mutation of earlier carries.
    /// Cancellation revokes publication. An admitted forward may finish
    /// against its private candidate before the next token boundary.
    pub fn stage<C, I, R>(
        &self,
        ticket: WriteTicket<PagedBundle<C>>,
        inputs: &[I],
        mut advance: impl FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
    ) -> Result<PendingPagedLayers<C, R>> {
        self.stage_retaining(ticket, inputs, &mut advance, |_| true)
            .map(PendingPagedLayers)
    }

    fn stage_retaining<C, I, R>(
        &self,
        ticket: WriteTicket<PagedBundle<C>>,
        inputs: &[I],
        advance: &mut impl FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
        mut retain: impl FnMut(usize) -> bool,
    ) -> Result<StagedLayers<C, R>> {
        ticket.ensure_active()?;
        let base = ticket.base().get();
        if !Arc::ptr_eq(&self.store.0, &base.history.store.0) {
            return Err(StateConflict::Foreign.into());
        }
        ensure!(
            !inputs.is_empty(),
            "empty paged stack, supply at least one token"
        );
        let length = base
            .rows()
            .checked_add(inputs.len())
            .context("paged stack length overflow, reduce the chunk")?;
        let mut loan = self.store.write()?;
        let cache = loan.cache();
        cache.validate_attention_cut(base.history.sequence, base.rows(), 0, 0)?;
        let candidate = Candidate::fork(cache, base.history.sequence, base.rows())?;
        let seq = candidate.sequence();
        let mut carries = Vec::new();
        let mut outputs = Vec::new();
        let mut rolling = None;
        for (offset, input) in inputs.iter().enumerate() {
            ticket.ensure_active()?;
            let position = base.rows() + offset;
            let previous = rolling
                .as_ref()
                .or_else(|| carries.last())
                .unwrap_or(&base.carry);
            let token = candidate.cache.begin_token(seq).with_context(|| {
                format!("reserve paged stack token {offset} at position {position}")
            })?;
            let (carry, output) = self.run_token(
                token,
                &candidate.bytes_read,
                &ticket,
                previous,
                input,
                advance,
            )?;
            if retain(position + 1) {
                carries.push(carry);
                rolling = None;
            } else {
                rolling = Some(carry);
            }
            outputs.push(output);
        }
        let bytes_read = candidate.bytes_read.get();
        let history = PagedHistory {
            store: self.store.clone(),
            sequence: candidate.commit(),
            length,
        };
        drop(loan);
        ticket.ensure_active()?;
        Ok(StagedLayers {
            ticket,
            history,
            carries,
            outputs,
            bytes_read,
        })
    }

    fn run_token<C, I, R>(
        &self,
        token: TokenAppend<'_>,
        bytes_read: &Cell<usize>,
        ticket: &WriteTicket<PagedBundle<C>>,
        previous: &C,
        input: &I,
        advance: &mut impl FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
    ) -> Result<(C, R)> {
        let position = token.position();
        let mut step = PagedLayerStep {
            token,
            steps: &self.steps,
            bytes_read,
            failed: false,
        };
        let result = advance(&mut step, previous, input)
            .with_context(|| format!("advance paged stack at position {position}"))?;
        // Check the whole forward once, including during sparse replay.
        // A cancelled attempt must never seal even a fully written row.
        ticket.ensure_active()?;
        ensure!(
            !step.failed,
            "paged stack at position {position} suppressed a layer failure, discard the attempt and retry"
        );
        step.token
            .finish()
            .with_context(|| format!("finish paged stack at position {position}"))?;
        Ok(result)
    }
}

/// Invocation-scoped authority to dispatch each layer exactly once.
pub struct PagedLayerStep<'a> {
    token: TokenAppend<'a>,
    steps: &'a [PagedKvStep],
    bytes_read: &'a Cell<usize>,
    failed: bool,
}

impl PagedLayerStep<'_> {
    pub fn position(&self) -> usize {
        self.token.position()
    }

    /// Every error invalidates this attempt, even if the caller catches it.
    pub fn run(&mut self, layer: usize, inputs: KvRowInputs<'_>) -> Result<PagedRowOutputs> {
        ensure!(
            !self.failed,
            "previous layer failed, retry the entire paged step"
        );
        self.failed = true;
        ensure!(
            layer == self.token.written(),
            "got KV layer {layer}, dispatch layer {} next in store order",
            self.token.written()
        );
        let geom = self
            .token
            .next_geometry()
            .context("all KV layers already ran, end this token")?;
        let step = &self.steps[layer];
        let rows = step
            .program
            .region()
            .bind(
                self.position(),
                geom.num_kv_heads,
                geom.key_width,
                geom.value_width,
                inputs,
            )
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("bind KV layer {layer}"))?;
        let result = step
            .dispatch_layer(&rows, &mut self.token, self.bytes_read)
            .with_context(|| format!("execute KV layer {layer}"))?;
        self.failed = false;
        Ok(result)
    }
}

/// Each legal nonempty cut has an exact carry, never a truncated final carry.
#[must_use = "publish a complete cut or drop to abort all groups"]
pub struct PendingPagedLayers<C, R>(StagedLayers<C, R>);

struct StagedLayers<C, R> {
    ticket: WriteTicket<PagedBundle<C>>,
    history: PagedHistory,
    carries: Vec<C>,
    outputs: Vec<R>,
    bytes_read: usize,
}

impl<C, R> StagedLayers<C, R> {
    fn publish_base_with(
        self,
        finalize: impl FnOnce(&C) -> Result<C>,
    ) -> Result<VersionPin<PagedBundle<C>>> {
        let Self {
            ticket,
            mut history,
            carries,
            outputs,
            ..
        } = self;
        drop((carries, outputs));
        ticket.ensure_active()?;
        history.trim(ticket.base().get().rows())?;
        publish_cut(ticket, history, finalize)
    }
}

impl<C, R> PendingPagedLayers<C, R> {
    pub fn outputs(&self) -> &[R] {
        &self.0.outputs
    }
    pub fn bytes_read(&self) -> usize {
        self.0.bytes_read
    }

    /// Reject every proposed row but commit a new carry derived from the
    /// original one. For a true abort, drop the proposal without publishing.
    pub fn publish_base_with(
        self,
        finalize: impl FnOnce(&C) -> Result<C>,
    ) -> Result<VersionPin<PagedBundle<C>>> {
        self.0.publish_base_with(finalize)
    }

    pub fn publish_prefix(self, accepted: NonZeroUsize) -> Result<VersionPin<PagedBundle<C>>> {
        self.publish_prefix_with(accepted, |_, _| Ok(()))
    }

    /// Finalize only the selected private carry, with the accepted outputs in
    /// proposal order. Called once after a valid cut, outside the store and
    /// coordinator locks. Keep all effects local to the candidate. Cancellation
    /// can still win until publication. Expose results only through the pin.
    pub fn publish_prefix_with(
        self,
        accepted: NonZeroUsize,
        finalize: impl FnOnce(&mut C, &[R]) -> Result<()>,
    ) -> Result<VersionPin<PagedBundle<C>>> {
        let StagedLayers {
            ticket,
            mut history,
            mut carries,
            outputs,
            ..
        } = self.0;
        ticket.ensure_active()?;
        let count = accepted.get();
        ensure!(
            count <= carries.len(),
            "cannot accept {count} tokens from {} staged boundaries, choose a shorter cut",
            carries.len()
        );
        let cut = ticket.base().get().rows() + count;
        history.trim(cut)?;
        let carry = carries.swap_remove(count - 1);
        drop(carries);
        publish_selected(ticket, history, carry, outputs, accepted, finalize)
    }
}

fn publish_selected<C, R>(
    ticket: WriteTicket<PagedBundle<C>>,
    history: PagedHistory,
    mut carry: C,
    mut outputs: Vec<R>,
    accepted: NonZeroUsize,
    finalize: impl FnOnce(&mut C, &[R]) -> Result<()>,
) -> Result<VersionPin<PagedBundle<C>>> {
    // Discard rejected outputs before entering caller code. They can own loans.
    outputs.truncate(accepted.get());
    publish_cut(ticket, history, |_| {
        finalize(&mut carry, &outputs)?;
        Ok(carry)
    })
}

// Both direct and reconstructed cuts pass through this one publication gate.
// Replay must never re-enter the caller's final decision.
fn publish_cut<C>(
    ticket: WriteTicket<PagedBundle<C>>,
    history: PagedHistory,
    finalize: impl FnOnce(&C) -> Result<C>,
) -> Result<VersionPin<PagedBundle<C>>> {
    ticket.ensure_active()?;
    let carry = finalize(ticket.base().get().carry()).with_context(|| {
        format!(
            "finalize paged prefix at row {} before publication",
            history.rows()
        )
    })?;
    Ok(ticket.publish_pinned(PagedBundle { history, carry })?)
}
