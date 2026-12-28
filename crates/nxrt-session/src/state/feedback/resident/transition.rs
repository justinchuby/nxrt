//! Switch resident programs and run the first step in one transaction.
//! The intermediate inputs never become a published representation.
use super::super::growth::{InputProfile, PrefixFill, PrefixResize, ProfileSource, ResizeCost};
use super::handoff::HandoffInput;
use super::transfer::{ResidentTransferStep, Transfers};
use super::{
    PendingResidentStep, PluginDeviceAllocation, PluginDeviceTensor, PublishedResidentStep,
    ReadyResidentStep, ResidentCandidate, ResidentFeedbackSession, ResidentHandle, ResidentPin,
    ResidentPublication, ResidentState, ResidentTicket, ResidentTransferLimits, Result,
    StateDecision, TensorState, VersionPin, WriteTicket, rejected,
};
use crate::{
    HostTensorAllocator,
    state::{FeedbackSession, PublishedStep, StateHandle, StateInputs},
};
use std::{ops::ControlFlow, sync::Arc};

/// Payload bytes for migration only. Existing checkpoints, seeds, graph
/// outputs, scratch and provider-private allocations are outside these counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentTransitionCost {
    pub shared_bytes: usize,
    pub readback_bytes: usize,
    /// Also the new Device input payload allocated by this plan.
    pub upload_bytes: usize,
    /// Largest Host payload, reused between readback and upload.
    pub peak_staging_bytes: usize,
}

#[must_use = "stage the transition or drop it to release the write ticket"]
pub struct ResidentTransition<'a, T = ResidentState, G = ResidentPublication> {
    target: &'a ResidentFeedbackSession,
    ticket: WriteTicket<T, G>,
    source: TransitionSource,
    changes: Vec<Option<PrefixFill<'a>>>,
    cost: ResidentTransitionCost,
}

// The writer determines who may commit. The selected immutable pin
// determines shape, cost and backing, even after a primary loses its fence.
enum TransitionSource {
    Primary(ResidentPin),
    Replica(ResidentPin),
    Checkpoint(VersionPin<TensorState>),
}

impl TransitionSource {
    fn input(&self, target: &ResidentFeedbackSession, resizing: bool) -> HandoffInput<'_> {
        match self {
            Self::Primary(pin) => HandoffInput::primary_or_host(pin.get(), target, resizing),
            Self::Replica(pin) => HandoffInput::Device(pin.get()),
            Self::Checkpoint(pin) => HandoffInput::Host(pin.shared_value()),
        }
    }
}

impl HandoffInput<'_> {
    fn geometry(&self, i: usize) -> (&[usize], usize) {
        match self {
            Self::Device(state) => state.geometry(i),
            Self::Host(pin) => pin.geometry(i),
        }
    }
}

#[must_use = "run the first destination step or drop it to abort the transition"]
pub struct StagedResidentTransition<'a, T = ResidentState, G = ResidentPublication> {
    target: &'a ResidentFeedbackSession,
    ticket: WriteTicket<T, G>,
    inputs: ResidentState,
}

fn overflow() -> crate::SessionError {
    rejected("resident transition payload overflow, select a smaller destination".into())
}

impl ResidentFeedbackSession {
    /// Stage a switch under the original ticket. Pass an empty slice for
    /// matching extents. Use plan_handoff to relocate without a forward.
    /// Reuse a retained Host checkpoint for live prefixes and share
    /// compatible unchanged Device inputs.
    /// Select a Device standby on the destination or after primary
    /// quarantine. Budget a Host bridge for cross-runtime Device reads.
    /// Both profiles must belong to the same spec and weight scope. Every
    /// changed slot needs a caller-proven live length and destination seed.
    pub fn plan_transition<'a>(
        &'a self,
        ticket: ResidentTicket,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<ResidentTransition<'a>> {
        // Freeze the Device source before costing. A paused transfer cannot
        // switch to a different runtime if the primary later loses a fence.
        let base = ticket.base();
        let source = match base.get().preferred_standby(Some(self)) {
            Some(saved) => TransitionSource::Replica(base.verified_replica(saved.clone())),
            None => TransitionSource::Primary(base.clone()),
        };
        self.plan_transition_from(ticket, source, prefixes)
    }

    /// Use a verified Device replica of a Host or Device writer. Its exact
    /// version must match the ticket. Stage with default limits to require
    /// sharing, or explicitly budget a transfer or a resized profile.
    pub fn plan_transition_from_replica<'a, T, G>(
        &'a self,
        ticket: WriteTicket<T, G>,
        replica: &ResidentPin,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<ResidentTransition<'a, T, G>> {
        self.plan_transition_from(ticket, TransitionSource::Replica(replica.clone()), prefixes)
    }

    /// Use one exact Host checkpoint for every slot, including unchanged
    /// inputs. The old Device may have lost its fence. Its runtime need
    /// not be accessible, and no intermediate repair is published.
    pub fn plan_transition_from_checkpoint<'a>(
        &'a self,
        ticket: ResidentTicket,
        checkpoint: &VersionPin<TensorState>,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<ResidentTransition<'a>> {
        self.plan_transition_from(
            ticket,
            TransitionSource::Checkpoint(checkpoint.clone()),
            prefixes,
        )
    }

    /// Move a Host writer on the first successful Device forward. Use an
    /// empty slice for matching extents. Grow directly into the upload
    /// workspace without publishing or retaining a padded Host checkpoint.
    pub fn plan_transition_from_host<'a>(
        &'a self,
        ticket: WriteTicket<TensorState>,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<ResidentTransition<'a, TensorState, ()>> {
        let source = TransitionSource::Checkpoint(ticket.base().clone());
        self.plan_transition_from(ticket, source, prefixes)
    }

    fn plan_transition_from<'a, T, G>(
        &'a self,
        ticket: WriteTicket<T, G>,
        source: TransitionSource,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<ResidentTransition<'a, T, G>> {
        ticket.ensure_active()?;
        // Only verified replicas retain the version across storage
        // types. This proves the schema, slot order and old extents.
        let expected = ticket.base().version();
        match &source {
            TransitionSource::Primary(pin) | TransitionSource::Replica(pin) => {
                pin.version().check(expected)?
            }
            TransitionSource::Checkpoint(pin) => pin.version().check(expected)?,
        }
        let base = source.input(self, false);
        let source_spec = match base {
            HandoffInput::Device(state) => &state.layout.spec,
            HandoffInput::Host(pin) => &pin.spec,
        };
        let spec = &self.layout.spec;
        if !Arc::ptr_eq(&spec.0, &source_spec.0) {
            return Err(rejected(
                "foreign resident transition source, bind both profiles with the same TensorStateSpec"
                    .into(),
            ));
        }
        // Equal profiles need no per-slot resize descriptors.
        let mut changes = Vec::new();
        if !prefixes.is_empty() {
            changes.resize_with(self.layout.slots.len(), || None);
        }
        for prefix in prefixes {
            let i = spec.index(prefix.slot)?;
            if changes[i].is_some() {
                return Err(rejected(format!(
                    "duplicate resize for {:?}, specify each changed Device slot once",
                    prefix.slot
                )));
            }
            let slot = &spec.0.slots[i];
            slot.check(prefix.initializer)?;
            let (dims, bytes) = base.geometry(i);
            changes[i] = Some(PrefixFill::plan(
                prefix.slot,
                slot.dtype,
                dims,
                bytes,
                prefix.initializer,
                prefix.axis,
                prefix.live,
            )?);
        }
        let mut cost = ResidentTransitionCost::default();
        for (i, (_, shape)) in self.layout.slots.iter().enumerate() {
            let (previous, _) = base.geometry(i);
            let fill = changes.get(i).and_then(Option::as_ref);
            let actual = fill.map_or(previous, |p| &p.seed().shape);
            if actual != shape {
                return Err(rejected(format!(
                    "resident transition slot {:?} would supply {actual:?}, expected {shape:?}. Declare every changed prefix with the exact destination initializer",
                    spec.0.slots[i].name
                )));
            }
            let input = source.input(self, fill.is_some());
            let slot = input.slot_cost(self, i, fill);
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
        Ok(ResidentTransition {
            target: self,
            ticket,
            source,
            changes,
            cost,
        })
    }
}

/// A single writer owns all private inputs and at most one Host range.
/// Dropping this cursor discards the transition without publishing a version.
#[must_use = "advance the transfer or drop it to abort the transition"]
pub struct ResidentTransitionPrefetch<'a, T = ResidentState, G = ResidentPublication> {
    plan: ResidentTransition<'a, T, G>,
    copies: Transfers<'a>,
}

impl<'a, T, G> ResidentTransition<'a, T, G> {
    fn input(&self, i: usize) -> (HandoffInput<'_>, Option<&PrefixFill<'a>>) {
        let fill = self.changes.get(i).and_then(Option::as_ref);
        let source = self.source.input(self.target, fill.is_some());
        (source, fill)
    }

    pub fn cost(&self) -> ResidentTransitionCost {
        self.cost
    }

    /// Populate every input synchronously, checking cancellation between copies.
    pub fn stage(
        self,
        limits: ResidentTransferLimits,
    ) -> Result<StagedResidentTransition<'a, T, G>> {
        let mut pending = self.prefetch(limits)?;
        let plan = &pending.plan;
        // An unchanged slot can share the primary while changed slots
        // read a Host backup. Reserve against the same per-slot source.
        pending.copies.reserve_all(
            |resizing| plan.source.input(plan.target, resizing),
            &plan.changes,
            || {
                plan.ticket.ensure_active()?;
                Ok(())
            },
        )?;
        loop {
            match pending.advance()? {
                ControlFlow::Break(ready) => return Ok(ready),
                ControlFlow::Continue(next) => pending = next,
            }
        }
    }

    /// Admit the full transition before transferring anything. The cursor holds
    /// the write reservation, including while paused between transfers.
    pub fn prefetch(
        self,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentTransitionPrefetch<'a, T, G>> {
        self.ticket.ensure_active()?;
        limits.check(
            "transition",
            self.cost.peak_staging_bytes,
            self.cost.upload_bytes,
        )?;
        let target = self.target;
        // A different source for an unchanged slot is always a shared
        // input on the target, whose stream is checked below.
        let source = self.source.input(target, !self.changes.is_empty());
        if let HandoffInput::Device(state) = source {
            state.layout.stream.ensure_idle()?;
        }
        target.stream().ensure_idle()?;
        Ok(ResidentTransitionPrefetch {
            copies: Transfers::new(target),
            plan: self,
        })
    }
}

impl<'a, T, G> ResidentTransitionPrefetch<'a, T, G> {
    pub fn next_transfer(&self) -> (&str, ResidentTransferStep) {
        let (source, fill) = self.plan.input(self.copies.slot());
        self.copies.next(source, fill)
    }

    /// Complete a single synchronous copy or share. No stream transaction remains
    /// active between calls. Only a complete bundle can run the destination graph.
    pub fn advance(self) -> Result<ControlFlow<StagedResidentTransition<'a, T, G>, Self>> {
        let Self { plan, copies } = self;
        let (source, fill) = plan.input(copies.slot());
        let next = copies.advance(source, fill, || {
            plan.ticket.ensure_active()?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(copies) => ControlFlow::Continue(Self { plan, copies }),
            ControlFlow::Break(inputs) => ControlFlow::Break(StagedResidentTransition {
                target: plan.target,
                ticket: plan.ticket,
                inputs,
            }),
        })
    }
}

impl<T, G> StagedResidentTransition<'_, T, G> {
    /// Discover destination scratch and fence the first step. The caller
    /// must still publish the returned successor.
    pub fn warmup(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<ReadyResidentStep<T, G>> {
        let done = self.target.warmup_from(
            &self.ticket,
            &self.inputs,
            feeds,
            outputs,
            scratch_byte_limit,
        )?;
        ReadyResidentStep::new(self.ticket, self.target.layout.clone(), done)
    }

    /// Use known destination loans. Submitted reads retain their allocations
    /// until completion even when the original writer is cancelled.
    pub fn enqueue(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch: &mut Vec<PluginDeviceAllocation>,
    ) -> Result<PendingResidentStep<T, G>> {
        let dispatch =
            self.target
                .enqueue_from(&self.ticket, &self.inputs, feeds, outputs, scratch)?;
        Ok(PendingResidentStep::new(
            self.ticket,
            self.target.layout.clone(),
            dispatch,
        ))
    }
}

impl ReadyResidentStep<TensorState, ()> {
    /// Inspect ordinary outputs privately. Drop the step to veto the move.
    pub fn candidate(&self) -> Result<ResidentCandidate<'_, TensorState, ()>> {
        self.ticket.ensure_active()?;
        self.state.layout.stream.ensure_idle()?;
        Ok(ResidentCandidate(self))
    }

    /// Publish the first Device result and retire the Host writer together.
    pub fn publish_to_device(self) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.ticket.ensure_active()?;
        self.state.layout.stream.ensure_idle()?;
        let (head, state) = self.ticket.move_into(self.state)?;
        Ok((
            head,
            PublishedResidentStep {
                state,
                outputs: self.outputs,
                scratch: self.scratch,
            },
        ))
    }

    /// Require a recovery copy of the new epoch before releasing the Host
    /// writer. Retrieve it from the committed pin with host_standby().
    pub fn publish_to_device_with_checkpoint(
        self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.ticket.ensure_active()?;
        self.state.admit_checkpoint(limit)?;
        let slots = self.state.readback(host).complete(&self.state, || {
            self.ticket.ensure_active()?;
            Ok(())
        })?;
        self.commit_with_backup(slots, Self::publish_to_device)
            .map(|(moved, _)| moved)
    }
}

/// One frozen source for the first Host forward. No intermediate
/// checkpoint or resized input is published.
#[must_use = "run the Host transition or drop it to abort the move"]
pub struct HostTransition<'a> {
    ticket: ResidentTicket,
    session: &'a mut FeedbackSession,
    source: HostSource,
    profile: InputProfile<'a>,
}

enum HostSource {
    Host(VersionPin<TensorState>),
    Device(ResidentPin),
}

impl FeedbackSession {
    /// Prefer a committed Host standby, otherwise read the primary or,
    /// after quarantine, its Device standby. Inspect the plan's readback
    /// cost before running. An explicit checkpoint never needs a Device.
    pub fn plan_from_resident<'a>(
        &'a mut self,
        ticket: ResidentTicket,
        checkpoint: Option<&VersionPin<TensorState>>,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<HostTransition<'a>> {
        ticket.ensure_active()?;
        let base = ticket.base();
        if let Some(saved) = checkpoint.cloned().or_else(|| base.host_standby()) {
            saved.version().check(base.version())?;
            let profile = self.plan_profile(saved.get(), prefixes)?;
            return Ok(HostTransition {
                ticket,
                session: self,
                source: HostSource::Host(saved),
                profile,
            });
        }
        let pin = match base.get().preferred_standby(None) {
            Some(saved) => base.verified_replica(saved.clone()),
            None => base.clone(),
        };
        self.plan_device_read(ticket, pin, prefixes)
    }

    /// Use a separately retained Device copy at the ticket's exact version.
    /// Never consult the primary stream or install the replica as a writer.
    pub fn plan_from_resident_replica<'a>(
        &'a mut self,
        ticket: ResidentTicket,
        replica: &ResidentPin,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<HostTransition<'a>> {
        ticket.ensure_active()?;
        self.plan_device_read(ticket, replica.clone(), prefixes)
    }

    fn plan_device_read<'a>(
        &'a mut self,
        ticket: ResidentTicket,
        pin: ResidentPin,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<HostTransition<'a>> {
        pin.version().check(ticket.base().version())?;
        let profile = self.plan_profile(pin.get(), prefixes)?;
        Ok(HostTransition {
            ticket,
            session: self,
            source: HostSource::Device(pin),
            profile,
        })
    }
}

impl HostTransition<'_> {
    pub fn cost(&self) -> ResizeCost {
        self.profile.cost
    }

    /// Budget new Host inputs including any readback overhead. Decide on the complete graph outputs
    /// in order. A veto leaves the Device head untouched.
    pub fn run<'a>(
        self,
        inputs: impl Into<StateInputs<'a>>,
        destination_byte_limit: usize,
        decide: impl FnOnce(&[crate::Tensor]) -> Result<StateDecision>,
    ) -> Result<Option<(StateHandle<TensorState>, PublishedStep)>> {
        let Self {
            ticket,
            session,
            source,
            profile,
        } = self;
        ticket.ensure_active()?;
        profile.admit(destination_byte_limit)?;
        let result = match source {
            HostSource::Host(saved) => {
                profile.evaluate_host(session, saved.get(), inputs.into())?
            }
            HostSource::Device(pin) => {
                let host = session.program.session().host_tensor_allocator()?;
                let mut reads = pin.get().readback(&host);
                reads.plan = super::ReadbackPlan::Profile(&profile);
                let slots = reads.complete(pin.get(), || {
                    ticket.ensure_active()?;
                    Ok(())
                })?;
                session.evaluate_slots(inputs.into(), |i| slots[i].tensor())?
            }
        };
        let Some(staged) = session.accept_step(&ticket, result, decide)? else {
            return Ok(None);
        };
        let (head, state) = ticket.move_into(staged.state)?;
        Ok(Some((
            head,
            PublishedStep {
                state,
                outputs: staged.outputs,
            },
        )))
    }
}
