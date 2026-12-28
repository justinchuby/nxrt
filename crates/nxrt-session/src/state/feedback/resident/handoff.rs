//! Transfer immutable fixed Device feedback independently of a graph step.
use super::transfer::{ResidentTransferStep, Transfers};
use super::{
    PublishedResidentStep, Readback, ReadyResidentStep, Recovery, ResidentCandidate,
    ResidentFeedbackSession, ResidentHandle, ResidentPin, ResidentPublication, ResidentState,
    ResidentTransfer, ResidentTransferLimits, Result, StateDecision, VersionPin, rejected,
};
use crate::{
    HostTensorAllocator, PendingHostTensor,
    state::{FeedbackSession, StateHandle, TensorState},
};
use std::{ops::ControlFlow, sync::Arc};

#[derive(Default)]
pub(super) struct Payload {
    bytes: usize,
    peak: usize,
}

impl ResidentState {
    // Resolve once per plan. Contention and ordinary in-flight work do not
    // prove a lost fence. Transfer admission still checks the chosen runtime.
    pub(super) fn preferred_standby(
        &self,
        target: Option<&ResidentFeedbackSession>,
    ) -> Option<&Arc<Self>> {
        let Some(Recovery::Device(saved)) = &self.recovery else {
            return None;
        };
        if let Some(target) = target {
            if HandoffInput::Device(self).shares_with(target) {
                return None;
            }
            if HandoffInput::Device(saved).shares_with(target) {
                return Some(saved);
            }
        }
        matches!(self.layout.stream.is_quarantined(), Ok(true)).then_some(saved)
    }

    fn checkpoint_readback<'a>(
        &'a self,
        host: &'a HostTensorAllocator,
    ) -> (&'a Self, Readback<'a>) {
        let source = self.preferred_standby(None).map_or(self, Arc::as_ref);
        let mut readback = source.readback(host);
        if let Some(Recovery::Host(saved)) = &self.recovery {
            readback.plan = super::ReadbackPlan::Saved(saved);
        }
        (source, readback)
    }

    /// Retained Host payload for a complete checkpoint, excluding allocator overhead.
    /// This query uses only the binding metadata and makes no Device calls.
    pub fn checkpoint_bytes(&self) -> Result<usize> {
        let mut payload = Payload::default();
        for value in &self.values {
            payload.add(value.byte_len())?;
        }
        Ok(payload.bytes)
    }

    pub(super) fn admit_checkpoint(&self, host_limit: usize) -> Result<()> {
        let bytes = self.checkpoint_bytes()?;
        if bytes > host_limit {
            return Err(rejected(format!(
                "resident checkpoint needs {bytes} retained Host bytes, limit {host_limit}. Increase the budget or select a smaller profile"
            )));
        }
        Ok(())
    }
}

impl Payload {
    fn add(&mut self, len: usize) -> Result<()> {
        self.bytes = self.bytes.checked_add(len).ok_or_else(|| {
            rejected("resident transfer exceeds addressable bytes. Select a smaller profile".into())
        })?;
        self.peak = self.peak.max(len);
        Ok(())
    }
}

impl ResidentPin {
    /// Recover a committed Host checkpoint even after losing the reply or
    /// quarantining the primary. No readback or primary allocation is needed.
    pub fn host_standby(&self) -> Option<VersionPin<TensorState>> {
        match &self.get().recovery {
            Some(Recovery::Host(copy)) => Some(self.verified_replica(copy.clone())),
            _ => None,
        }
    }

    /// Recover the standby retained by this representation. Its own runtime
    /// can fail independently. Normal handoff checks still apply before use.
    pub fn device_standby(&self) -> Option<ResidentPin> {
        match &self.get().recovery {
            Some(Recovery::Device(copy)) => Some(self.verified_replica(copy.clone())),
            _ => None,
        }
    }

    /// Check the byte limit and reserve every final Host tensor before
    /// reading any state. Copy a committed Host standby when present.
    /// Otherwise use the primary or, after quarantine, a Device standby.
    /// For the existing allocation without a copy, use [Self::host_standby].
    pub fn host_checkpoint(
        &self,
        host: &HostTensorAllocator,
        host_limit: usize,
    ) -> Result<VersionPin<TensorState>> {
        self.get().admit_checkpoint(host_limit)?;
        let (source, readback) = self.get().checkpoint_readback(host);
        let slots = readback.complete(source, || Ok(()))?;
        Ok(self.verified_replica(source.finish_readback(slots)))
    }

    /// Start capturing the current head one slot at a time. A new commit,
    /// revocation or same-epoch replacement stops further reads. To archive
    /// a historical pin independently, use [Self::host_checkpoint].
    pub fn prefetch_checkpoint<'a>(
        &'a self,
        head: &'a ResidentHandle,
        host: &'a HostTensorAllocator,
        host_limit: usize,
    ) -> Result<PendingHostCheckpoint<'a>> {
        head.check_replica_source(self)?;
        self.get().admit_checkpoint(host_limit)?;
        let (source, readback) = self.get().checkpoint_readback(host);
        Ok(PendingHostCheckpoint {
            head,
            expected: self,
            source,
            readback,
        })
    }
}

/// Private progress toward a Host checkpoint. No writer is reserved.
/// Drop between slots to cancel and release completed Host allocations.
#[must_use = "advance the checkpoint or drop it to discard completed slots"]
pub struct PendingHostCheckpoint<'a> {
    head: &'a ResidentHandle,
    expected: &'a ResidentPin,
    source: &'a ResidentState,
    readback: Readback<'a>,
}

impl PendingHostCheckpoint<'_> {
    /// Next slot in schema order and its Host payload size in bytes.
    pub fn next_slot(&self) -> (&str, usize) {
        self.readback.next_slot(self.source)
    }

    /// Complete one synchronous read directly into its final Host tensor.
    /// Only the final successful read can yield a recovery pin.
    pub fn advance(self) -> Result<ControlFlow<VersionPin<TensorState>, Self>> {
        let Self {
            head,
            expected,
            source,
            readback,
        } = self;
        let next = readback.advance(source, || {
            head.check_replica_source(expected)?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(readback) => ControlFlow::Continue(Self {
                head,
                expected,
                source,
                readback,
            }),
            ControlFlow::Break(slots) => {
                ControlFlow::Break(expected.verified_replica(source.finish_readback(slots)))
            }
        })
    }
}

impl FeedbackSession {
    /// Move this exact checkpoint's lineage to Host execution. No source
    /// Device call or payload copy is required, even after quarantine.
    /// Success retires all source handles. Use the returned handle for
    /// subsequent steps. Existing pins and independent forks are unchanged.
    pub fn take_over_checkpoint(
        &self,
        head: &ResidentHandle,
        checkpoint: &VersionPin<TensorState>,
    ) -> Result<StateHandle<TensorState>> {
        let source = head.pin()?;
        checkpoint.version().check(source.version())?;
        self.check_checkpoint(checkpoint.get())?;
        Ok(head.transfer_to(&source, checkpoint.clone())?)
    }

    fn check_checkpoint(&self, host: &TensorState) -> Result<()> {
        if !Arc::ptr_eq(&self.spec.0, &host.spec.0) {
            return Err(rejected("foreign checkpoint spec. Bind the Host session with the source TensorStateSpec and weight group".into()));
        }
        self.check_slot_profiles(|i| &host.values[i].shape)
    }
}

fn shared_standby_error() -> crate::SessionError {
    rejected(
        "resident standby shares the candidate runtime and its quarantine. \
         Use an independent runtime or a Host checkpoint"
            .into(),
    )
}

impl<T, G> ReadyResidentStep<T, G> {
    /// Host payload required to back this candidate before publication.
    /// A profile change may make it larger than the committed state.
    pub fn checkpoint_bytes(&self) -> Result<usize> {
        self.state.checkpoint_bytes()
    }

    /// Inspect the cost of backing this candidate on a separate runtime.
    /// Sharing one runtime would lose both copies on a single lost fence.
    /// Independent runtimes can still share a physical device.
    pub fn standby_transfer(&self, standby: &ResidentFeedbackSession) -> Result<ResidentTransfer> {
        let payload = standby.handoff_payload(&self.state)?;
        let transfer = HandoffInput::Device(&self.state).transfer(standby, &payload);
        if matches!(transfer, ResidentTransfer::Shared { .. }) {
            return Err(shared_standby_error());
        }
        Ok(transfer)
    }

    // A recovery copy is determined by the fenced successor. Only the
    // final publication depends on which representation owns the writer.
    fn start_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
    ) -> Result<PendingResidentStandby<'_, T, G>> {
        self.ticket.ensure_active()?;
        self.standby_transfer(standby)?.admit(limits)?;
        Ok(PendingResidentStandby {
            ready: self,
            copies: Transfers::new(standby),
        })
    }

    fn start_checkpoint(
        self,
        host: &HostTensorAllocator,
        host_limit: usize,
    ) -> Result<PendingResidentCheckpoint<'_, T, G>> {
        self.ticket.ensure_active()?;
        self.state.admit_checkpoint(host_limit)?;
        Ok(PendingResidentCheckpoint {
            readback: self.state.readback(host),
            ready: self,
        })
    }
}

impl ReadyResidentStep<TensorState, ()> {
    /// Back the first Device result before retiring the Host writer.
    /// Inspect candidate() first if ordinary outputs affect the decision.
    pub fn prefetch_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
    ) -> Result<PendingResidentStandby<'_, TensorState, ()>> {
        self.candidate()?;
        self.start_standby(standby, limits)
    }

    /// Atomically move to a Device primary and an independent Device
    /// standby. Keep the returned handle to recover both from its pin.
    pub fn publish_to_device_with_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
    ) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.prefetch_standby(standby, limits)?
            .stage()?
            .publish_to_device()
    }

    /// Read a private Host recovery copy of the first Device result one
    /// slot at a time. The old Host state stays authoritative until commit.
    pub fn prefetch_checkpoint(
        self,
        host: &HostTensorAllocator,
        host_limit: usize,
    ) -> Result<PendingResidentCheckpoint<'_, TensorState, ()>> {
        self.candidate()?;
        self.start_checkpoint(host, host_limit)
    }

    /// Require a recovery copy of the new epoch before releasing the Host
    /// writer. Retrieve it from the committed pin with host_standby().
    pub fn publish_to_device_with_checkpoint(
        self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.prefetch_checkpoint(host, limit)?
            .stage()?
            .publish_to_device()
    }
}

impl ReadyResidentStep {
    /// Decide once and admit the complete standby before copying. The
    /// candidate and its writer stay private until explicit publication.
    pub fn prefetch_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<PendingResidentStandby<'_>>> {
        let Some(ready) = self.accepted(decide)? else {
            return Ok(None);
        };
        ready.start_standby(standby, limits).map(Some)
    }

    /// Publish only after a full, fenced copy exists on the standby.
    /// The primary pin retains the same copy via [ResidentPin::device_standby].
    /// A veto skips all state copies. Keep the previous recovery pin until
    /// success in case the primary loses its fence during readback.
    pub fn publish_with_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<(PublishedResidentStep, ResidentPin)>> {
        let Some(pending) = self.prefetch_standby(standby, limits, decide)? else {
            return Ok(None);
        };
        pending.stage()?.publish().map(Some)
    }

    /// Decide once and check the total byte limit before any state read.
    /// Allocate and read one slot per advance, then publish the candidate and the Host
    /// recovery pin together. Dropping either stage aborts the write.
    pub fn prefetch_checkpoint(
        self,
        host: &HostTensorAllocator,
        host_limit: usize,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<PendingResidentCheckpoint<'_>>> {
        let Some(ready) = self.accepted(decide)? else {
            return Ok(None);
        };
        ready.start_checkpoint(host, host_limit).map(Some)
    }

    /// Require an independent Host checkpoint for this commit. The primary
    /// pin retains it via [ResidentPin::host_standby]. Decide first
    /// so a veto copies no state. Budget the new checkpoint independently
    /// of any previous one the caller keeps until this method succeeds.
    ///
    /// Reserve all Host destinations before reading any fenced, private
    /// slots. Failure or cancellation releases
    /// the attempt without advancing the head. A lost fence may still
    /// require the previous checkpoint to repair the original device.
    pub fn publish_with_checkpoint(
        self,
        host: &HostTensorAllocator,
        host_limit: usize,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<(PublishedResidentStep, VersionPin<TensorState>)>> {
        let Some(pending) = self.prefetch_checkpoint(host, host_limit, decide)? else {
            return Ok(None);
        };
        pending.stage()?.publish().map(Some)
    }
}

/// A private Host recovery copy for an unpublished Device step. The writer
/// stays reserved between reads. No stream transaction crosses a yield.
#[must_use = "advance the checkpoint or drop it to abort the candidate"]
pub struct PendingResidentCheckpoint<'a, T = ResidentState, G = ResidentPublication> {
    ready: ReadyResidentStep<T, G>,
    readback: Readback<'a>,
}

impl<T, G> PendingResidentCheckpoint<'_, T, G> {
    fn stage(self) -> Result<StagedResidentCheckpoint<T, G>> {
        let Self { ready, readback } = self;
        let slots = readback.complete(&ready.state, || {
            ready.ticket.ensure_active()?;
            Ok(())
        })?;
        Ok(StagedResidentCheckpoint { ready, slots })
    }

    /// Next slot in schema order and its Host payload size in bytes.
    pub fn next_slot(&self) -> (&str, usize) {
        self.readback.next_slot(&self.ready.state)
    }

    /// Complete one synchronous read into its final allocation. The last
    /// read leaves both representations private until explicit publication.
    pub fn advance(self) -> Result<ControlFlow<StagedResidentCheckpoint<T, G>, Self>> {
        let Self { ready, readback } = self;
        let next = readback.advance(&ready.state, || {
            ready.ticket.ensure_active()?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(readback) => ControlFlow::Continue(Self { ready, readback }),
            ControlFlow::Break(slots) => {
                ControlFlow::Break(StagedResidentCheckpoint { ready, slots })
            }
        })
    }
}

/// All slots are fenced. Until the Device commit succeeds, even a complete
/// checkpoint must refund its provisional allocations on drop.
#[must_use = "publish the backed candidate or drop it to abort"]
pub struct StagedResidentCheckpoint<T = ResidentState, G = ResidentPublication> {
    ready: ReadyResidentStep<T, G>,
    slots: Vec<PendingHostTensor>,
}

impl<T, G> StagedResidentCheckpoint<T, G> {
    fn commit<R>(
        mut self,
        publish: impl FnOnce(ReadyResidentStep<T, G>) -> Result<R>,
    ) -> Result<(R, Arc<TensorState>)> {
        let mut backup = Arc::new(self.ready.state.finish_readback(self.slots));
        self.ready.state.recovery = Some(Recovery::Host(backup.clone()));
        let result = publish(self.ready).inspect_err(|_| {
            // The rejected candidate has dropped its reference. Retire
            // private allocations just as dropping unfinished reads would.
            let private = Arc::get_mut(&mut backup).expect("unpublished checkpoint");
            for tensor in &mut private.values {
                tensor.require_backing_release();
            }
        })?;
        Ok((result, backup))
    }
}

impl StagedResidentCheckpoint<TensorState, ()> {
    /// Recheck the primary before retiring the Host writer.
    pub fn publish_to_device(self) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.commit(ReadyResidentStep::publish_to_device)
            .map(|(moved, _)| moved)
    }
}

impl StagedResidentCheckpoint {
    /// Revalidate the writer and Device health at the actual commit.
    pub fn publish(self) -> Result<(PublishedResidentStep, VersionPin<TensorState>)> {
        let (step, backup) = self.commit(ReadyResidentStep::publish)?;
        let checkpoint = step.state.verified_replica(backup);
        Ok((step, checkpoint))
    }
}

/// Holds the candidate's write ticket, but no stream transaction between calls.
#[must_use = "advance the standby or drop it to abort the candidate"]
pub struct PendingResidentStandby<'a, T = ResidentState, G = ResidentPublication> {
    ready: ReadyResidentStep<T, G>,
    copies: Transfers<'a>,
}

impl<T, G> PendingResidentStandby<'_, T, G> {
    fn stage(mut self) -> Result<StagedResidentStandby<T, G>> {
        self.copies.reserve_all(
            |_| HandoffInput::Device(&self.ready.state),
            &[],
            || {
                self.ready.ticket.ensure_active()?;
                Ok(())
            },
        )?;
        loop {
            match self.advance()? {
                ControlFlow::Continue(next) => self = next,
                ControlFlow::Break(staged) => return Ok(staged),
            }
        }
    }

    pub fn next_transfer(&self) -> (&str, ResidentTransferStep) {
        self.copies
            .next(HandoffInput::Device(&self.ready.state), None)
    }

    /// Finish one copy. Even the last upload leaves publication to the caller.
    pub fn advance(self) -> Result<ControlFlow<StagedResidentStandby<T, G>, Self>> {
        let Self { ready, copies } = self;
        let next = copies.advance(HandoffInput::Device(&ready.state), None, || {
            ready.ticket.ensure_active()?;
            ready.state.layout.stream.ensure_not_quarantined()?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(copies) => ControlFlow::Continue(Self { ready, copies }),
            ControlFlow::Break(backup) => {
                ControlFlow::Break(StagedResidentStandby { ready, backup })
            }
        })
    }
}

/// Fully copied, still unpublished. Neither representation may escape alone.
#[must_use = "publish the backed candidate or drop it to abort"]
pub struct StagedResidentStandby<T = ResidentState, G = ResidentPublication> {
    ready: ReadyResidentStep<T, G>,
    backup: ResidentState,
}

impl<T, G> StagedResidentStandby<T, G> {
    // The publication guard checks the complete pair, including inherited copies.
    fn commit<R>(
        mut self,
        publish: impl FnOnce(ReadyResidentStep<T, G>) -> Result<R>,
    ) -> Result<(R, Arc<ResidentState>)> {
        self.ready.ticket.ensure_active()?;
        let backup: Arc<ResidentState> = self.backup.into();
        self.ready.state.recovery = Some(Recovery::Device(backup.clone()));
        Ok((publish(self.ready)?, backup))
    }
}

impl StagedResidentStandby<TensorState, ()> {
    /// Recheck both runtimes before retiring the Host writer.
    pub fn publish_to_device(self) -> Result<(ResidentHandle, PublishedResidentStep)> {
        self.commit(ReadyResidentStep::publish_to_device)
            .map(|(moved, _)| moved)
    }
}

impl StagedResidentStandby {
    /// A sibling submission may have lost a fence on either runtime since
    /// the final upload. Recheck both before assigning the shared version.
    pub fn publish(self) -> Result<(PublishedResidentStep, ResidentPin)> {
        let (step, backup) = self.commit(ReadyResidentStep::publish)?;
        let standby = step.state.verified_replica(backup);
        Ok((step, standby))
    }
}

/// Preflight tied to an immutable source and an exact destination plan.
/// Planning makes no device calls and allocates no buffers. The source
/// type and guard follow the writer, even if a backup supplies the bytes.
pub struct ResidentHandoff<'a, T = ResidentState, G = ResidentPublication> {
    // The expected representation controls installation. Only the selected
    // input supplies bytes. They can live on independent runtimes.
    expected: &'a VersionPin<T, G>,
    target: &'a ResidentFeedbackSession,
    payload: Payload,
    input: HandoffInput<'a>,
    // Recovery follows the logical source, even when a different replica
    // supplies the transfer bytes.
    recovery: Option<Recovery>,
}

#[derive(Clone, Copy)]
pub(super) enum HandoffInput<'a> {
    Device(&'a ResidentState),
    Host(&'a Arc<TensorState>),
}

impl<'a> HandoffInput<'a> {
    /// A changed prefix needs new backing even on the same runtime.
    /// This per-slot choice must depend only on immutable inputs.
    pub(super) fn primary_or_host(
        state: &'a ResidentState,
        target: &ResidentFeedbackSession,
        resizing: bool,
    ) -> Self {
        let primary = Self::Device(state);
        if !resizing && primary.shares_with(target) {
            return primary;
        }
        match &state.recovery {
            Some(Recovery::Host(saved)) => Self::Host(saved),
            _ => primary,
        }
    }

    fn transfer(self, target: &ResidentFeedbackSession, payload: &Payload) -> ResidentTransfer {
        let Payload { bytes, peak } = *payload;
        match self {
            Self::Host(_) => ResidentTransfer::Checkpoint {
                upload_bytes: bytes,
            },
            Self::Device(_) => ResidentTransfer::device(self.shares_with(target), bytes, peak),
        }
    }

    pub(super) fn shares_with(self, target: &ResidentFeedbackSession) -> bool {
        matches!(self, Self::Device(state)
            if target.stream().shares_runtime_with(&state.layout.stream))
    }
}

/// A complete, fenced representation of the original logical version.
/// Drop to discard it. Installation verifies the exact source again.
#[must_use = "install the replica, keep a read pin or discard the transfer"]
pub struct ResidentReplica<T = ResidentState, G = ResidentPublication> {
    expected: VersionPin<T, G>,
    pub(super) state: ResidentState,
}

impl ResidentFeedbackSession {
    /// Transfer an idle Host head to this Device plan at the same epoch.
    /// On error the source stays live unless independently revoked or moved.
    /// On success its aliases are retired and pins still own their Host data.
    pub fn take_over_host(
        &self,
        head: &StateHandle<TensorState>,
        source: &VersionPin<TensorState>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentHandle> {
        head.check_transfer(source)?;
        let replica = self.plan_upload(source)?.stage(head, limits)?;
        replica.take_over(head)
    }

    /// Move an idle Host writer to a Device replica of its exact version.
    /// Accept only direct sharing with the destination runtime. For a
    /// fresh upload with an explicit budget use [Self::take_over_host].
    pub fn take_over_replica(
        &self,
        head: &StateHandle<TensorState>,
        replica: &ResidentPin,
    ) -> Result<ResidentHandle> {
        let source = head.pin()?;
        replica.version().check(source.version())?;
        let route = self.shared_replica(replica)?;
        let ready = route.copy_checked(Default::default(), || {
            head.check_transfer(&source)?;
            Ok(())
        })?;
        ready.state.ensure_installable()?;
        Ok(head.transfer_to(&source, source.verified_replica(ready.state))?)
    }

    /// Make a read-only Device replica of an exact Host version. Use this
    /// pin to fork or to promote a Host branch to its Device parent. This
    /// alone never moves write authority or installs a representation.
    /// Uploads use the pin directly with zero Host staging. An uncertain
    /// copy quarantines the entire source pin along with the destination.
    pub fn upload_checkpoint(
        &self,
        checkpoint: &VersionPin<TensorState>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentPin> {
        self.plan_upload(checkpoint)?.replicate(limits)
    }

    /// Validate a Host snapshot and report its complete upload cost before
    /// touching the Device. Prefetch may overlap Host execution. Only a
    /// completed replica can take over an idle, unchanged Host writer.
    pub fn plan_upload<'a>(
        &'a self,
        source: &'a VersionPin<TensorState>,
    ) -> Result<ResidentHandoff<'a, TensorState, ()>> {
        let payload = self.host_payload(source.get())?;
        Ok(ResidentHandoff {
            expected: source,
            target: self,
            payload,
            input: HandoffInput::Host(source.shared_value()),
            recovery: None,
        })
    }

    /// Repair a Device head from a Host pin of the same lineage and epoch.
    /// This includes the original Host pin retained across a takeover.
    /// Installation rechecks the current physical pin after the upload.
    pub fn stage_repair(
        &self,
        head: &ResidentHandle,
        checkpoint: &VersionPin<TensorState>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentReplica> {
        self.plan_handoff(&head.pin()?)?
            .with_checkpoint(checkpoint)?
            .stage(head, limits)
    }

    /// Match slots by their shared schema, independently of the two graphs'
    /// port orders. Equal labels or a common device ordinal grant no access.
    /// Prefer shared primary or standby inputs, then a retained Host
    /// checkpoint. A quarantined primary can bridge from its Device
    /// standby even to a third runtime. Explicit sources override
    /// this choice. No provider call is retried on a different route.
    pub fn plan_handoff<'a>(&'a self, source: &'a ResidentPin) -> Result<ResidentHandoff<'a>> {
        let mut route = self.direct_handoff(source)?;
        let state = source.get();
        route.input = match state.preferred_standby(Some(self)) {
            Some(saved) => HandoffInput::Device(saved),
            None => HandoffInput::primary_or_host(state, self, false),
        };
        Ok(route)
    }

    // The caller authorizes this exact replica, never its standby.
    fn shared_replica<'a>(&'a self, replica: &'a ResidentPin) -> Result<ResidentHandoff<'a>> {
        let route = self.direct_handoff(replica)?;
        if !route.input.shares_with(self) {
            return Err(rejected(
                "resident replica belongs to a different runtime. Use a plan on its runtime or upload from Host with an explicit budget".into(),
            ));
        }
        Ok(route)
    }

    fn direct_handoff<'a>(&'a self, source: &'a ResidentPin) -> Result<ResidentHandoff<'a>> {
        let payload = self.handoff_payload(source.get())?;
        Ok(ResidentHandoff {
            expected: source,
            target: self,
            payload,
            input: HandoffInput::Device(source.get()),
            recovery: source.get().recovery.clone(),
        })
    }

    pub(super) fn host_payload(&self, source: &TensorState) -> Result<Payload> {
        if !Arc::ptr_eq(&self.layout.spec.0, &source.spec.0) {
            return Err(rejected(
                "foreign Host state, use the spec that authorized this Device plan".into(),
            ));
        }
        let mut payload = Payload::default();
        for (i, (_, dims)) in self.layout.slots.iter().enumerate() {
            payload.add(source.values[i].try_as_host_bytes()?.len())?;
            if source.values[i].shape.as_slice() != dims.as_slice() {
                return Err(rejected(format!(
                    "resident seed {:?} requires {dims:?}, got {:?}. Choose a matching profile",
                    source.spec.0.slots[i].name, source.values[i].shape
                )));
            }
        }
        Ok(payload)
    }

    fn handoff_payload(&self, base: &ResidentState) -> Result<Payload> {
        if !Arc::ptr_eq(&base.layout.spec.0, &self.layout.spec.0) {
            return Err(rejected("foreign resident handoff spec. Bind both plans with the same TensorStateSpec and weight group".into()));
        }
        let mut payload = Payload::default();
        for (i, (_, dims)) in self.layout.slots.iter().enumerate() {
            let actual = &base.layout.slots[i].1;
            if actual != dims {
                return Err(rejected(format!(
                    "resident handoff slot {:?} has shape {actual:?}, expected {dims:?}. Select matching static profiles or convert explicitly",
                    self.layout.spec.0.slots[i].name
                )));
            }
            payload.add(base.values[i].byte_len())?;
        }
        Ok(payload)
    }
}

/// An interruptible, private replica. Between calls no provider command
/// is outstanding. Drop to cancel without disturbing readers or writers.
#[must_use = "advance the prefetch or drop it to discard completed slots"]
pub struct ResidentPrefetch<'a, T = ResidentState, G = ResidentPublication> {
    head: &'a StateHandle<T, G>,
    route: ResidentHandoff<'a, T, G>,
    copies: Transfers<'a>,
}

impl ResidentHandoff<'_, TensorState, ()> {
    /// Retain the exact uploaded Host allocation as a standby on the new
    /// Device representation. By default the Device pin holds no Host data.
    /// No extra read, upload or Host allocation is required.
    #[must_use]
    pub fn keep_host(mut self) -> Self {
        self.recovery = Some(Recovery::Host(self.expected.shared_value().clone()));
        self
    }
}

impl<'a> ResidentHandoff<'a> {
    /// Keep only the destination primary. This permits a healthy historical
    /// value to be promoted or restored after its standby loses a fence.
    /// The original pin, selected transfer source and budget are unchanged.
    #[must_use]
    pub fn without_standby(mut self) -> Self {
        self.recovery = None;
        self
    }

    /// Select an immutable Device copy of the very same logical version
    /// instead of reading the current head. Share its backing if possible.
    /// The original head representation remains the installation condition.
    pub fn with_replica(mut self, pin: &'a ResidentPin) -> Result<Self> {
        pin.version().check(self.expected.version())?;
        self.payload = self.target.handoff_payload(pin.get())?;
        self.input = HandoffInput::Device(pin.get());
        Ok(self)
    }

    /// Read every slot from a verified Host copy of this exact version.
    /// The Device pin identifies the representation to replace and need
    /// not be readable. Only the destination receives provider calls.
    pub fn with_checkpoint(mut self, checkpoint: &'a VersionPin<TensorState>) -> Result<Self> {
        checkpoint.version().check(self.expected.version())?;
        self.payload = self.target.host_payload(checkpoint.get())?;
        self.input = HandoffInput::Host(checkpoint.shared_value());
        Ok(self)
    }
}

impl<'a, T, G> ResidentHandoff<'a, T, G> {
    pub fn transfer(&self) -> ResidentTransfer {
        self.input.transfer(self.target, &self.payload)
    }

    /// Check the entire payload before the first provider call. A competing
    /// writer can still publish while individual slots are transferred.
    pub fn prefetch(
        self,
        head: &'a StateHandle<T, G>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentPrefetch<'a, T, G>> {
        head.check_replica_source(self.expected)?;
        self.transfer().admit(limits)?;
        Ok(ResidentPrefetch {
            head,
            copies: Transfers::new(self.target),
            route: self,
        })
    }

    /// Copy this immutable version independently of any writer. Historical
    /// pins are valid. Only a later takeover or promotion can move a head.
    pub fn replicate(self, limits: ResidentTransferLimits) -> Result<ResidentPin> {
        self.copy_checked(limits, || Ok(()))?.into_pin()
    }

    /// Stage all slots synchronously. Use [Self::prefetch] to schedule the
    /// same work one copy or share at a time.
    pub fn stage(
        self,
        head: &'a StateHandle<T, G>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentReplica<T, G>> {
        let expected = self.expected;
        self.copy_checked(limits, || {
            head.check_replica_source(expected)?;
            Ok(())
        })
    }

    pub(super) fn copy_checked(
        self,
        limits: ResidentTransferLimits,
        check: impl Fn() -> Result<()>,
    ) -> Result<ResidentReplica<T, G>> {
        check()?;
        self.transfer().admit(limits)?;
        let mut copies = Transfers::new(self.target);
        copies.reserve_all(|_| self.input, &[], &check)?;
        loop {
            match copies.advance(self.input, None, &check)? {
                ControlFlow::Continue(next) => copies = next,
                ControlFlow::Break(state) => return self.complete(state),
            }
        }
    }

    fn complete(self, mut state: ResidentState) -> Result<ResidentReplica<T, G>> {
        if matches!(self.input, HandoffInput::Host(_)) {
            state.layout.stream.ensure_idle()?;
        }
        // A standby that becomes primary no longer offers isolation.
        state.recovery = self.recovery.filter(|copy| match copy {
            Recovery::Host(_) => true,
            Recovery::Device(other) => !self
                .target
                .stream()
                .shares_runtime_with(&other.layout.stream),
        });
        Ok(ResidentReplica {
            expected: self.expected.clone(),
            state,
        })
    }
}

impl<T, G> ResidentPrefetch<'_, T, G> {
    /// Next schema slot, direction and payload. A bridge reads before uploading.
    pub fn next_transfer(&self) -> (&str, ResidentTransferStep) {
        self.copies.next(self.route.input, None)
    }

    /// Complete one synchronous copy or share. Check the exact source
    /// representation on both sides of each transfer, including the final one.
    pub fn advance(self) -> Result<ControlFlow<ResidentReplica<T, G>, Self>> {
        let Self {
            head,
            route,
            copies,
        } = self;
        let next = copies.advance(route.input, None, || {
            head.check_replica_source(route.expected)?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(copies) => ControlFlow::Continue(Self {
                head,
                route,
                copies,
            }),
            ControlFlow::Break(state) => ControlFlow::Break(route.complete(state)?),
        })
    }
}

impl<T, G> ResidentReplica<T, G> {
    /// Retain the fenced destination and its selected standby without
    /// changing the head. A later handoff must recheck the current version.
    pub fn into_pin(self) -> Result<ResidentPin> {
        self.state.layout.stream.ensure_not_quarantined()?;
        self.state
            .check_standby(super::PluginDeviceStream::ensure_not_quarantined)?;
        Ok(self.expected.verified_replica(self.state))
    }
}

impl ResidentReplica<TensorState, ()> {
    /// Retire the Host aliases only if the exact uploaded version still
    /// owns an idle writer. Reuse the completed Device buffers directly.
    pub fn take_over(self, head: &StateHandle<TensorState>) -> Result<ResidentHandle> {
        self.state.ensure_installable()?;
        let replica = self.expected.verified_replica(self.state);
        Ok(head.transfer_to(&self.expected, replica)?)
    }
}

/// A completed copy to retain with a relocated primary. Both pins must
/// represent the same committed version. Only the named backing is kept.
pub enum ResidentStandby<'a> {
    Host(&'a VersionPin<TensorState>),
    Device(&'a ResidentPin),
}

impl ResidentPin {
    // A pin can itself have a standby. Keep just its primary so repeated
    // A -> B -> A switches never retain an unbounded chain of old plans.
    fn primary_only(&self) -> Result<Arc<ResidentState>> {
        let state = self.get();
        let stream = &state.layout.stream;
        if state.recovery.is_none() {
            return Ok(self.shared_value().clone());
        }
        let values = state
            .values
            .iter()
            .enumerate()
            .map(|(i, tensor)| {
                stream.import_resident(stream, tensor, 0).map_err(|source| {
                    crate::SessionError::ResidentHandoff {
                        slot: state.layout.spec.0.slots[i].name.clone(),
                        source,
                    }
                })
            })
            .collect::<Result<_>>()?;
        Ok(ResidentState {
            layout: state.layout.clone(),
            values,
            recovery: None,
        }
        .into())
    }
}

impl ResidentReplica {
    /// Replace the primary and its recovery backing together at the same
    /// epoch. Use a shared handoff to change just the standby. Passing
    /// None releases the head's standby reference. Existing pins and
    /// writers retain their own leases. No payload allocation or copy.
    pub fn install_with_standby(
        mut self,
        head: &ResidentHandle,
        standby: Option<ResidentStandby<'_>>,
    ) -> Result<()> {
        head.check_replica_source(&self.expected)?;
        // The version proof covers the entire bundle, including its spec
        // and extents. A resize can only commit at a new epoch.
        self.state.recovery = match standby {
            None => None,
            Some(ResidentStandby::Host(pin)) => {
                pin.version().check(self.expected.version())?;
                Some(Recovery::Host(pin.shared_value().clone()))
            }
            Some(ResidentStandby::Device(pin)) => {
                pin.version().check(self.expected.version())?;
                if self
                    .state
                    .layout
                    .stream
                    .shares_runtime_with(&pin.get().layout.stream)
                {
                    return Err(shared_standby_error());
                }
                Some(Recovery::Device(pin.primary_only()?))
            }
        };
        self.install(head)
    }

    /// Keep the semantic epoch and existing readers. A writer that already
    /// reserved this version retains its base and may still commit.
    pub fn install(self, head: &ResidentHandle) -> Result<()> {
        // A later, independent submission may have lost its fence after staging.
        self.state.ensure_installable()?;
        Ok(head.install_verified_replica(&self.expected, self.state)?)
    }
}
