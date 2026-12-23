//! Optional checkpoint thinning for deterministic proposals. Keep replay
//! inputs and their executor together until the acceptance decision.
use super::{PagedBundle, PagedLayerStep, PagedLayers, StagedLayers};
use crate::native_decode::{RecoveryCuts, RecoveryPlan};
use anyhow::{Context, Result, ensure};
use nxrt_session::state::{VersionPin, WriteTicket};
use std::{cell::Cell, num::NonZeroUsize};

/// An inspectable proposal. No intermediate restore is published during replay.
#[must_use = "publish the exact accepted prefix or drop to reject the proposal"]
pub struct SparsePagedLayers<'a, C, I, R, F> {
    stack: &'a PagedLayers,
    inputs: &'a [I],
    advance: F,
    pending: StagedLayers<C, R>,
    positions: Vec<usize>,
}

pub struct RecoveredPrefix<C> {
    pub pin: VersionPin<PagedBundle<C>>,
    pub plan: RecoveryPlan,
    /// Logical KV reads during reconstruction only.
    pub replay_bytes_read: usize,
}

impl PagedLayers {
    /// Retain complete carries at selected absolute intermediate boundaries
    /// and the final proposal. The pinned base is always a legal restart.
    /// The transition must be deterministic from (position, carry, input).
    /// Include all conditioning and random draws in these immutable values.
    pub fn stage_sparse<'a, C, I, R, F>(
        &'a self,
        ticket: WriteTicket<PagedBundle<C>>,
        inputs: &'a [I],
        checkpoints: &RecoveryCuts,
        mut advance: F,
    ) -> Result<SparsePagedLayers<'a, C, I, R, F>>
    where
        F: FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
    {
        let base = ticket.base().get().rows();
        let mut positions = Vec::new();
        let pending = self.stage_retaining(ticket, inputs, &mut advance, |cut| {
            let keep = cut - base == inputs.len()
                || checkpoints
                    .plan(cut)
                    .is_some_and(|plan| plan.direct() == cut);
            if keep {
                positions.push(cut);
            }
            keep
        })?;
        Ok(SparsePagedLayers {
            stack: self,
            inputs,
            advance,
            pending,
            positions,
        })
    }
}

impl<C, I, R, F> SparsePagedLayers<'_, C, I, R, F> {
    pub fn outputs(&self) -> &[R] {
        &self.pending.outputs
    }
    pub fn bytes_read(&self) -> usize {
        self.pending.bytes_read
    }
    /// Staged checkpoints only. The committed base remains pinned separately.
    pub fn checkpoints(&self) -> &[usize] {
        &self.positions
    }

    /// Accept counts are relative to the proposal. Plans use absolute positions.
    pub fn plan(&self, accepted: NonZeroUsize) -> Result<RecoveryPlan> {
        self.pending.ticket.ensure_active()?;
        ensure!(
            accepted.get() <= self.inputs.len(),
            "cannot accept {accepted} tokens from {} proposals, choose a shorter cut",
            self.inputs.len()
        );
        let base = self.pending.ticket.base().get().rows();
        let matched = base + accepted.get();
        let count = self.positions.partition_point(|&p| p <= matched);
        let direct = self.positions[..count].last().copied().unwrap_or(base);
        Ok(RecoveryPlan { direct, matched })
    }

    /// Reject every proposed row and derive a new carry from the pinned
    /// base. No replay is needed. Drop the proposal instead to abort.
    pub fn publish_base_with(
        self,
        finalize: impl FnOnce(&C) -> Result<C>,
    ) -> Result<VersionPin<PagedBundle<C>>> {
        self.pending.publish_base_with(finalize)
    }

    /// Refuse insufficient replay budget before any replay or trimming.
    /// A failure discards the private fork, including any reconstructed rows.
    pub fn publish_prefix(
        self,
        accepted: NonZeroUsize,
        max_replay: usize,
    ) -> Result<RecoveredPrefix<C>>
    where
        F: FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
        R: PartialEq,
    {
        self.publish_prefix_with(accepted, max_replay, |_, _| Ok(()))
    }

    /// Finalize the recovered private carry only after every replayed output
    /// matches. The callback receives the accepted proposal outputs once,
    /// outside all locks. Keep all effects local until the returned pin proves
    /// publication. Cancellation or a callback error discards the whole cut.
    pub fn publish_prefix_with(
        mut self,
        accepted: NonZeroUsize,
        max_replay: usize,
        finalize: impl FnOnce(&mut C, &[R]) -> Result<()>,
    ) -> Result<RecoveredPrefix<C>>
    where
        F: FnMut(&mut PagedLayerStep<'_>, &C, &I) -> Result<(C, R)>,
        R: PartialEq,
    {
        let plan = self.plan(accepted)?;
        ensure!(
            plan.replay().len() <= max_replay,
            "cut {} needs {} replay steps from {}, budget is {max_replay}. Retain more checkpoints or raise the replay budget",
            plan.matched(),
            plan.replay().len(),
            plan.direct()
        );
        let StagedLayers {
            ticket,
            mut history,
            mut carries,
            outputs,
            ..
        } = self.pending;
        let base = ticket.base().get();
        let mut current = self
            .positions
            .binary_search(&plan.direct())
            .ok()
            .map(|i| carries.swap_remove(i));
        drop(carries);
        history.trim(plan.direct())?;
        let bytes = Cell::new(0);
        if !plan.replay().is_empty() {
            let mut loan = history.store.borrow()?;
            let cache = loan.cache();
            for position in plan.replay() {
                ticket.ensure_active()?;
                let index = position - base.rows();
                let token = cache
                    .begin_token(history.sequence)
                    .with_context(|| format!("reserve replay row at position {position}"))?;
                let previous = current.as_ref().unwrap_or(&base.carry);
                let (next, output) = self
                    .stack
                    .run_token(
                        token,
                        &bytes,
                        &ticket,
                        previous,
                        &self.inputs[index],
                        &mut self.advance,
                    )
                    .with_context(|| format!("replay paged stack at position {position}"))?;
                ensure!(
                    output == outputs[index],
                    "replay output differs at position {position}, retry with exact per-step checkpoints and deterministic inputs"
                );
                current = Some(next);
            }
            history.length = plan.matched();
        }
        let carry =
            current.context("missing accepted carry, retry with exact per-step checkpoints")?;
        let pin = super::publish_selected(ticket, history, carry, outputs, accepted, finalize)?;
        Ok(RecoveredPrefix {
            pin,
            plan,
            replay_bytes_read: bytes.get(),
        })
    }
}
