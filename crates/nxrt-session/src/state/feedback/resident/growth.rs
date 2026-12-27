//! Change a static profile and run its first step in one transaction.
//! The intermediate inputs never become a published representation.
use super::super::growth::{PrefixFill, PrefixGrowth, PrefixSource};
use super::handoff::HandoffInput;
use super::{
    PendingResidentStep, PluginDeviceAllocation, PluginDeviceTensor, ReadyResidentStep,
    ResidentFeedbackSession, ResidentPin, ResidentState, ResidentTicket, ResidentTransferLimits,
    Result, TensorState, VersionPin, rejected,
};
use nxrt_ep_api::abi::StagedDeviceInput;
use std::{ops::ControlFlow, sync::Arc};

/// Payload bytes for migration only. Existing checkpoints, seeds, graph
/// outputs, scratch and provider-private allocations are outside these counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentGrowthCost {
    pub shared_bytes: usize,
    pub readback_bytes: usize,
    /// Also the new Device input payload allocated by this plan.
    pub upload_bytes: usize,
    /// Largest Host payload, reused between readback and upload.
    pub peak_staging_bytes: usize,
}

#[must_use = "stage the growth or drop it to release the write ticket"]
pub struct ResidentGrowth<'a> {
    target: &'a ResidentFeedbackSession,
    ticket: ResidentTicket,
    source: GrowthSource,
    changes: Vec<Option<PrefixFill<'a>>>,
    cost: ResidentGrowthCost,
}

// Ordinary growth borrows the ticket's own pin. Only an explicit alternate
// source needs an additional owner between planning and staging.
enum GrowthSource {
    Ticket,
    Replica(ResidentPin),
    Checkpoint(VersionPin<TensorState>),
}

impl GrowthSource {
    fn input<'a>(&'a self, ticket: &'a ResidentTicket) -> HandoffInput<'a> {
        match self {
            Self::Ticket => HandoffInput::Device(ticket.base().get()),
            Self::Replica(pin) => HandoffInput::Device(pin.get()),
            Self::Checkpoint(pin) => HandoffInput::Host(pin),
        }
    }
}

#[must_use = "run the first destination step or drop it to abort growth"]
pub struct StagedResidentGrowth<'a> {
    target: &'a ResidentFeedbackSession,
    ticket: ResidentTicket,
    inputs: ResidentState,
}

fn overflow() -> crate::SessionError {
    rejected("resident growth payload overflow, select a smaller destination".into())
}

impl ResidentFeedbackSession {
    /// Plan an explicit Host bridge from the ticket's exact Device state.
    /// Both profiles must belong to the same spec and weight scope. Every
    /// changed slot needs a caller-proven live length and destination seed.
    pub fn plan_growth<'a>(
        &'a self,
        ticket: ResidentTicket,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        self.plan_growth_from(ticket, GrowthSource::Ticket, prefixes)
    }

    /// Grow directly from a verified Device replica. Keep the original
    /// writer and publish only the first completed destination step.
    pub fn plan_growth_from_replica<'a>(
        &'a self,
        ticket: ResidentTicket,
        replica: &ResidentPin,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        self.plan_growth_from(ticket, GrowthSource::Replica(replica.clone()), prefixes)
    }

    /// Use one exact Host checkpoint for every slot, including unchanged
    /// inputs. The old Device may have lost its fence. Its runtime need
    /// not be accessible, and no intermediate repair is published.
    pub fn plan_growth_from_checkpoint<'a>(
        &'a self,
        ticket: ResidentTicket,
        checkpoint: &VersionPin<TensorState>,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        self.plan_growth_from(
            ticket,
            GrowthSource::Checkpoint(checkpoint.clone()),
            prefixes,
        )
    }

    fn plan_growth_from<'a>(
        &'a self,
        ticket: ResidentTicket,
        source: GrowthSource,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        ticket.ensure_active()?;
        // Only verified replicas retain the version across storage
        // types. This proves the schema, slot order and old extents.
        let expected = ticket.base().version();
        match &source {
            GrowthSource::Ticket => {}
            GrowthSource::Replica(pin) => pin.version().check(expected)?,
            GrowthSource::Checkpoint(pin) => pin.version().check(expected)?,
        }
        let base = ticket.base().get();
        let spec = &self.layout.spec;
        if !Arc::ptr_eq(&spec.0, &base.layout.spec.0) {
            return Err(rejected(
                "foreign resident growth source, bind both profiles with the same TensorStateSpec"
                    .into(),
            ));
        }
        if prefixes.is_empty() {
            return Err(rejected(
                "no growing Device slots, use plan_handoff for equal shapes".into(),
            ));
        }
        let mut changes: Vec<_> = base.values.iter().map(|_| None).collect();
        for prefix in prefixes {
            let i = spec.index(prefix.slot)?;
            if changes[i].is_some() {
                return Err(rejected(format!(
                    "duplicate growth for {:?}, specify each changed Device slot once",
                    prefix.slot
                )));
            }
            let slot = &spec.0.slots[i];
            slot.check(prefix.initializer)?;
            changes[i] = Some(PrefixFill::plan(
                prefix.slot,
                slot.dtype,
                &base.layout.slots[i].1,
                base.values[i].byte_len(),
                prefix.initializer,
                prefix.axis,
                prefix.live,
            )?);
        }
        let input = source.input(&ticket);
        let mut cost = ResidentGrowthCost::default();
        for (i, (_, shape)) in self.layout.slots.iter().enumerate() {
            let previous = &base.layout.slots[i].1;
            let actual = changes[i].as_ref().map_or(previous, |p| &p.seed().shape);
            if actual != shape {
                return Err(rejected(format!(
                    "resident growth slot {:?} would supply {actual:?}, expected {shape:?}. Declare every changed prefix with the exact destination initializer",
                    spec.0.slots[i].name
                )));
            }
            let slot = input.growth_cost(self, i, changes[i].as_ref());
            cost.shared_bytes = cost
                .shared_bytes
                .checked_add(slot.shared_bytes)
                .ok_or_else(overflow)?;
            cost.readback_bytes = cost
                .readback_bytes
                .checked_add(slot.readback_bytes)
                .ok_or_else(overflow)?;
            cost.upload_bytes = cost
                .upload_bytes
                .checked_add(slot.upload_bytes)
                .ok_or_else(overflow)?;
            cost.peak_staging_bytes = cost.peak_staging_bytes.max(slot.peak_staging_bytes);
        }
        Ok(ResidentGrowth {
            target: self,
            ticket,
            source,
            changes,
            cost,
        })
    }
}

impl HandoffInput<'_> {
    // Schedule and admission derive from the same immutable source and fill.
    fn growth_cost(
        self,
        target: &ResidentFeedbackSession,
        i: usize,
        fill: Option<&PrefixFill<'_>>,
    ) -> ResidentGrowthCost {
        let mut cost = ResidentGrowthCost::default();
        if let Some(fill) = fill {
            if matches!(self, Self::Device(_)) {
                cost.readback_bytes = fill.readback_bytes();
            }
            cost.upload_bytes = fill.destination_bytes();
            cost.peak_staging_bytes = cost.upload_bytes;
        } else {
            match self {
                Self::Host(pin) => cost.upload_bytes = pin.get().values[i].as_bytes().len(),
                Self::Device(state) if self.shares_with(target) => {
                    cost.shared_bytes = state.values[i].byte_len()
                }
                Self::Device(state) => {
                    let bytes = state.values[i].byte_len();
                    cost.readback_bytes = bytes;
                    cost.upload_bytes = bytes;
                    cost.peak_staging_bytes = bytes;
                }
            }
        }
        cost
    }
}

/// Next operation and payload bytes. Sharing does not transfer the payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthTransfer {
    Share(usize),
    Readback(usize),
    Upload(usize),
}

/// A single writer owns all private inputs and at most one Host range.
/// Dropping this cursor discards the growth without publishing a version.
#[must_use = "advance the transfer or drop it to abort growth"]
pub struct ResidentGrowthPrefetch<'a> {
    plan: ResidentGrowth<'a>,
    values: Vec<PluginDeviceTensor>,
    staged: Option<StagedDeviceInput<'a>>,
}

impl<'a> ResidentGrowth<'a> {
    pub fn cost(&self) -> ResidentGrowthCost {
        self.cost
    }

    /// Populate every input synchronously, checking cancellation between copies.
    pub fn stage(self, limits: ResidentTransferLimits) -> Result<StagedResidentGrowth<'a>> {
        let mut pending = self.prefetch(limits)?;
        loop {
            match pending.advance()? {
                ControlFlow::Break(ready) => return Ok(ready),
                ControlFlow::Continue(next) => pending = next,
            }
        }
    }

    /// Admit the full growth before transferring anything. The cursor holds
    /// the write reservation, including while paused between transfers.
    pub fn prefetch(self, limits: ResidentTransferLimits) -> Result<ResidentGrowthPrefetch<'a>> {
        self.ticket.ensure_active()?;
        limits.check(
            "growth",
            self.cost.peak_staging_bytes,
            self.cost.upload_bytes,
        )?;
        let source = self.source.input(&self.ticket);
        let target = self.target;
        if let HandoffInput::Device(state) = source {
            state.layout.stream.ensure_idle()?;
        }
        target.stream().ensure_idle()?;
        Ok(ResidentGrowthPrefetch {
            values: Vec::with_capacity(self.changes.len()),
            plan: self,
            staged: None,
        })
    }
}

impl<'a> ResidentGrowthPrefetch<'a> {
    pub fn next_transfer(&self) -> (&str, GrowthTransfer) {
        let i = self.values.len();
        let plan = &self.plan;
        let source = plan.source.input(&plan.ticket);
        let cost = source.growth_cost(plan.target, i, plan.changes[i].as_ref());
        let action = if cost.shared_bytes != 0 {
            GrowthTransfer::Share(cost.shared_bytes)
        } else if cost.readback_bytes != 0 && self.staged.is_none() {
            GrowthTransfer::Readback(cost.readback_bytes)
        } else {
            GrowthTransfer::Upload(cost.upload_bytes)
        };
        (&plan.target.layout.spec.0.slots[i].name, action)
    }

    /// Complete a single synchronous copy or share. No transaction remains
    /// active between calls. Only a complete bundle can run the larger graph.
    pub fn advance(mut self) -> Result<ControlFlow<StagedResidentGrowth<'a>, Self>> {
        let plan = &self.plan;
        plan.ticket.ensure_active()?;
        let source = plan.source.input(&plan.ticket);
        let target = plan.target;
        let i = self.values.len();
        let input = target.layout.slots[i].0.input;
        let failure = |source| crate::SessionError::ResidentHandoff {
            slot: target.layout.spec.0.slots[i].name.clone(),
            source,
        };
        // A different call could have lost a fence while this cursor was
        // paused. Do not read another source slot for a failed destination.
        target.stream().ensure_not_quarantined().map_err(failure)?;
        let (_, action) = self.next_transfer();
        if let GrowthTransfer::Readback(bytes) = action {
            let HandoffInput::Device(state) = source else {
                unreachable!("only Device slots need readback")
            };
            let initial = (&state.layout.stream, &state.values[i], bytes);
            self.staged = Some(
                target
                    .plan
                    .stage_input(input, None, Some(initial))
                    .map_err(failure)?,
            );
            plan.ticket.ensure_active()?;
            return Ok(ControlFlow::Continue(self));
        }
        let transfer = if let Some(fill) = &plan.changes[i] {
            let mut prepared = match self.staged.take() {
                Some(staged) => staged,
                None => target
                    .plan
                    .stage_input(input, None, None)
                    .map_err(failure)?,
            };
            let data = match source {
                HandoffInput::Host(pin) => {
                    PrefixSource::Borrowed(pin.get().values[i].try_as_host_bytes()?)
                }
                HandoffInput::Device(_) => PrefixSource::Staged(fill.readback_bytes()),
            };
            fill.write(data, fill.seed().try_as_host_bytes()?, prepared.bytes_mut())
                .map_err(|e| failure(nxrt_ep_api::EpError::KernelFailed(e.to_string())))?;
            plan.ticket.ensure_active()?;
            prepared.upload(Some(target.stream()))
        } else if let Some(staged) = self.staged.take() {
            staged.upload(Some(target.stream()))
        } else {
            // A zero staging limit permits only sharing or direct pinned upload.
            source.import(target, i, 0)
        };
        self.values.push(transfer.map_err(failure)?);
        plan.ticket.ensure_active()?;
        if self.values.len() < plan.changes.len() {
            return Ok(ControlFlow::Continue(self));
        }
        Ok(ControlFlow::Break(StagedResidentGrowth {
            target,
            ticket: self.plan.ticket,
            inputs: ResidentState {
                layout: target.layout.clone(),
                values: self.values,
            },
        }))
    }
}

impl StagedResidentGrowth<'_> {
    /// Discover destination scratch and fence the first step. The caller
    /// must still publish the returned successor.
    pub fn warmup(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<ReadyResidentStep> {
        self.target.warmup_from(
            self.ticket,
            Some(&self.inputs),
            feeds,
            outputs,
            scratch_byte_limit,
        )
    }

    /// Use known destination loans. Submitted reads retain their allocations
    /// until completion even when the original writer is cancelled.
    pub fn enqueue(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch: &mut Vec<PluginDeviceAllocation>,
    ) -> Result<PendingResidentStep> {
        self.target
            .enqueue_from(self.ticket, Some(&self.inputs), feeds, outputs, scratch)
    }
}
