//! Transfer immutable fixed Device feedback independently of a graph step.
use super::{
    PluginDeviceTensor, PublishedResidentStep, Readback, ReadyResidentStep, ResidentCandidate,
    ResidentFeedbackSession, ResidentHandle, ResidentPin, ResidentPublication, ResidentState,
    ResidentTransferLimits, Result, StateDecision, VersionPin, rejected,
};
use crate::{
    HostTensorAllocator,
    state::{FeedbackSession, StateHandle, TensorState},
};
use std::{ops::ControlFlow, sync::Arc};

/// Payloads for a complete, lossless transfer in schema order. Host bridges
/// copy the payload once in each direction, staging one slot at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentTransfer {
    Shared {
        bytes: usize,
    },
    ViaHost {
        bytes_per_direction: usize,
        peak_staging_bytes: usize,
    },
    /// Upload directly from a retained Host checkpoint. No source Device
    /// access or additional Host staging is required.
    Checkpoint {
        upload_bytes: usize,
    },
}

impl ResidentTransfer {
    fn admit(self, limits: ResidentTransferLimits) -> Result<()> {
        match self {
            Self::Shared { .. } => Ok(()),
            Self::ViaHost {
                peak_staging_bytes,
                bytes_per_direction,
            } => limits.check("handoff", peak_staging_bytes, bytes_per_direction),
            Self::Checkpoint { upload_bytes } => limits.check("checkpoint upload", 0, upload_bytes),
        }
    }
}

#[derive(Default)]
pub(super) struct Payload {
    bytes: usize,
    peak: usize,
}

impl ResidentState {
    /// Retained Host payload for a complete checkpoint, excluding allocator overhead.
    /// This query uses only the binding metadata and makes no Device calls.
    pub fn checkpoint_bytes(&self) -> Result<usize> {
        let mut payload = Payload::default();
        for value in &self.values {
            payload.add(value.byte_len())?;
        }
        Ok(payload.bytes)
    }

    fn admit_checkpoint(&self, host_limit: usize) -> Result<()> {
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
    /// Download directly into the final Host tensors. Admit the complete
    /// retained payload before readback. The resulting pin retains neither
    /// the source allocations nor the Device plan.
    pub fn host_checkpoint(
        &self,
        host: &HostTensorAllocator,
        host_limit: usize,
    ) -> Result<VersionPin<TensorState>> {
        self.get().admit_checkpoint(host_limit)?;
        Ok(self.verified_replica(self.get().download(host)?))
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
        Ok(PendingHostCheckpoint {
            head,
            expected: self,
            readback: self.get().readback(host),
        })
    }
}

/// Private progress toward a Host checkpoint. No writer is reserved.
/// Drop between slots to cancel and release completed Host allocations.
#[must_use = "advance the checkpoint or drop it to discard completed slots"]
pub struct PendingHostCheckpoint<'a> {
    head: &'a ResidentHandle,
    expected: &'a ResidentPin,
    readback: Readback<'a>,
}

impl PendingHostCheckpoint<'_> {
    /// Next slot in schema order and its Host payload size in bytes.
    pub fn next_slot(&self) -> (&str, usize) {
        let i = self.readback.pending.len();
        let state = self.expected.get();
        (
            &state.layout.spec.0.slots[i].name,
            state.values[i].byte_len(),
        )
    }

    /// Complete one synchronous read directly into its final Host tensor.
    /// Only the final successful read can yield a recovery pin.
    pub fn advance(self) -> Result<ControlFlow<VersionPin<TensorState>, Self>> {
        let Self {
            head,
            expected,
            readback,
        } = self;
        let next = readback.advance(|| {
            head.check_replica_source(expected)?;
            Ok(())
        })?;
        Ok(match next {
            ControlFlow::Continue(readback) => ControlFlow::Continue(Self {
                head,
                expected,
                readback,
            }),
            ControlFlow::Break(state) => ControlFlow::Break(expected.verified_replica(state)),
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
        let host = checkpoint.get();
        if !Arc::ptr_eq(&self.spec.0, &host.spec.0) {
            return Err(rejected("foreign checkpoint spec. Bind the Host session with the source TensorStateSpec and weight group".into()));
        }
        // A slot can fit its own bounds but contradict a symbolic
        // extent shared with another slot in this particular graph.
        let mut symbols = std::collections::HashMap::new();
        for (port, slot) in &self.inputs {
            let value = &host.values[*slot];
            self.spec.0.slots[*slot].check_profile(port, value)?;
            for (axis, (dim, &actual)) in port.shape.iter().zip(&value.shape).enumerate() {
                if let nxrt_ir::Dim::Symbolic(symbol) = dim {
                    let expected = *symbols.entry(symbol).or_insert(actual);
                    if actual != expected {
                        return Err(rejected(format!(
                            "checkpoint port {:?} axis {axis} has extent {actual}, expected {expected} for {symbol:?}. Select a compatible Host graph",
                            port.name
                        )));
                    }
                }
            }
        }
        Ok(head.transfer_to(&source, checkpoint.clone())?)
    }
}

impl ReadyResidentStep {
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
            return Err(rejected(
                "resident standby shares the candidate runtime and its quarantine. Use an independent runtime or a Host checkpoint".into(),
            ));
        }
        Ok(transfer)
    }

    /// Publish only after a full, fenced copy exists on the standby.
    /// A veto skips all state copies. Keep the previous recovery pin until
    /// success in case the primary loses its fence during readback.
    pub fn publish_with_standby(
        self,
        standby: &ResidentFeedbackSession,
        limits: ResidentTransferLimits,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<(PublishedResidentStep, ResidentPin)>> {
        let Some(ready) = self.accepted(decide)? else {
            return Ok(None);
        };
        ready.ticket.ensure_active()?;
        ready.standby_transfer(standby)?.admit(limits)?;
        let backup =
            HandoffInput::Device(&ready.state).replicate(standby, limits.host_staging, || {
                ready.ticket.ensure_active()?;
                Ok(())
            })?;
        ready.publish_backed(backup).map(Some)
    }

    /// Require an independent Host checkpoint for this commit. Decide first
    /// so a veto copies no state. Budget the new checkpoint independently
    /// of any previous one the caller keeps until this method succeeds.
    ///
    /// Copy only fenced, private slots. Failure or cancellation releases
    /// the attempt without advancing the head. A lost fence may still
    /// require the previous checkpoint to repair the original device.
    pub fn publish_with_checkpoint(
        self,
        host: &HostTensorAllocator,
        host_limit: usize,
        decide: impl FnOnce(ResidentCandidate<'_>) -> Result<StateDecision>,
    ) -> Result<Option<(PublishedResidentStep, VersionPin<TensorState>)>> {
        let Some(ready) = self.accepted(decide)? else {
            return Ok(None);
        };
        ready.state.admit_checkpoint(host_limit)?;
        let host = ready.state.download_checked(host, || {
            ready.ticket.ensure_active()?;
            Ok(())
        })?;
        ready.publish_backed(host).map(Some)
    }

    fn publish_backed<T, G>(self, backup: T) -> Result<(PublishedResidentStep, VersionPin<T, G>)> {
        let backup = Arc::new(backup);
        // Only the successful commit supplies a version. Never predict
        // an epoch or sample the latest head after releasing the ticket.
        let step = self.publish()?;
        let checkpoint = step.state.verified_replica(backup);
        Ok((step, checkpoint))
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
}

#[derive(Clone, Copy)]
pub(super) enum HandoffInput<'a> {
    Device(&'a ResidentState),
    Host(&'a VersionPin<TensorState>),
}

impl HandoffInput<'_> {
    fn transfer(self, target: &ResidentFeedbackSession, payload: &Payload) -> ResidentTransfer {
        let Payload { bytes, peak } = *payload;
        match self {
            Self::Host(_) => ResidentTransfer::Checkpoint {
                upload_bytes: bytes,
            },
            input if input.shares_with(target) => ResidentTransfer::Shared { bytes },
            Self::Device(_) => ResidentTransfer::ViaHost {
                bytes_per_direction: bytes,
                peak_staging_bytes: peak,
            },
        }
    }

    // A synchronous transfer still crosses one provider boundary per slot.
    // Recheck the caller's authority before each import. Even a shared
    // transfer needs a new representation identity for installation.
    fn replicate(
        self,
        target: &ResidentFeedbackSession,
        host_staging: usize,
        check: impl Fn() -> Result<()>,
    ) -> Result<ResidentState> {
        let mut values = Vec::with_capacity(target.layout.slots.len());
        for i in 0..target.layout.slots.len() {
            check()?;
            values.push(self.copy_slot(target, i, host_staging)?);
        }
        target.stream().ensure_idle()?;
        Ok(ResidentState {
            layout: target.layout.clone(),
            values,
        })
    }

    fn copy_slot(
        self,
        target: &ResidentFeedbackSession,
        i: usize,
        host_staging: usize,
    ) -> Result<PluginDeviceTensor> {
        self.import(target, i, host_staging).map_err(|source| {
            crate::SessionError::ResidentHandoff {
                slot: target.layout.spec.0.slots[i].name.clone(),
                source,
            }
        })
    }

    pub(super) fn shares_with(self, target: &ResidentFeedbackSession) -> bool {
        matches!(self, Self::Device(state)
            if target.stream().shares_runtime_with(&state.layout.stream))
    }

    // Growth and equal-profile transfers must import unchanged slots
    // from the same selected representation, with identical ownership.
    pub(super) fn import(
        self,
        target: &ResidentFeedbackSession,
        i: usize,
        host_staging: usize,
    ) -> nxrt_ep_api::Result<PluginDeviceTensor> {
        match self {
            Self::Host(pin) => target.upload_pinned_slot(pin, i),
            Self::Device(base) => {
                target
                    .stream()
                    .import_resident(&base.layout.stream, &base.values[i], host_staging)
            }
        }
    }
}

/// A complete, fenced representation of the original logical version.
/// Drop to discard it. Installation verifies the exact source again.
#[must_use = "install the replica, keep a read pin or discard the transfer"]
pub struct ResidentReplica<T = ResidentState, G = ResidentPublication> {
    expected: VersionPin<T, G>,
    state: ResidentState,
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
        let route = self.plan_handoff(replica)?;
        if !route.input.shares_with(self) {
            return Err(rejected(
                "resident replica belongs to a different runtime. Use a plan on its runtime or take_over_host with an upload budget".into(),
            ));
        }
        let state = route.input.replicate(self, 0, || {
            head.check_transfer(&source)?;
            Ok(())
        })?;
        Ok(head.transfer_to(&source, source.verified_replica(state))?)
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
        let route = self.plan_upload(checkpoint)?;
        route.transfer().admit(limits)?;
        let replica = route.input.replicate(self, 0, || Ok(()))?;
        Ok(checkpoint.verified_replica(replica))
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
            input: HandoffInput::Host(source),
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
    pub fn plan_handoff<'a>(&'a self, source: &'a ResidentPin) -> Result<ResidentHandoff<'a>> {
        let payload = self.handoff_payload(source.get())?;
        Ok(ResidentHandoff {
            expected: source,
            target: self,
            payload,
            input: HandoffInput::Device(source.get()),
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
    route: ResidentHandoff<'a, T, G>,
    head: &'a StateHandle<T, G>,
    host_staging: usize,
    values: Vec<PluginDeviceTensor>,
}

impl<'a> ResidentHandoff<'a> {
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
        self.input = HandoffInput::Host(checkpoint);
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
            host_staging: limits.host_staging,
            values: Vec::with_capacity(self.target.layout.slots.len()),
            route: self,
        })
    }

    /// Stage all slots synchronously. Use [Self::prefetch] to schedule the
    /// same transfers one slot at a time.
    pub fn stage(
        self,
        head: &'a StateHandle<T, G>,
        limits: ResidentTransferLimits,
    ) -> Result<ResidentReplica<T, G>> {
        let mut pending = self.prefetch(head, limits)?;
        loop {
            match pending.advance()? {
                ControlFlow::Continue(next) => pending = next,
                ControlFlow::Break(ready) => return Ok(ready),
            }
        }
    }
}

impl<T, G> ResidentPrefetch<'_, T, G> {
    /// Next schema slot and logical payload size in bytes. A shared route
    /// reuses the entire payload without copying it.
    pub fn next_slot(&self) -> (&str, usize) {
        let i = self.values.len();
        let bytes = match self.route.input {
            HandoffInput::Device(base) => base.values[i].byte_len(),
            HandoffInput::Host(pin) => pin.get().values[i].as_bytes().len(),
        };
        (&self.route.target.layout.spec.0.slots[i].name, bytes)
    }

    /// Import exactly one slot synchronously. The caller may yield between
    /// slots. Only a complete replica has installation authority. A failure
    /// consumes the partial destination, including previously imported slots.
    pub fn advance(mut self) -> Result<ControlFlow<ResidentReplica<T, G>, Self>> {
        let expected = self.route.expected;
        self.head.check_replica_source(expected)?;
        let i = self.values.len();
        let target = self.route.target;
        let tensor = self.route.input.copy_slot(target, i, self.host_staging)?;
        self.values.push(tensor);
        if self.values.len() < target.layout.slots.len() {
            return Ok(ControlFlow::Continue(self));
        }
        if matches!(self.route.input, HandoffInput::Host(_)) {
            target.stream().ensure_idle()?;
        }
        Ok(ControlFlow::Break(ResidentReplica {
            expected: expected.clone(),
            state: ResidentState {
                layout: target.layout.clone(),
                values: self.values,
            },
        }))
    }
}

impl<T, G> ResidentReplica<T, G> {
    /// Retain the fenced destination independently, without changing the
    /// head or keeping the old representation alive. A later handoff must
    /// recheck this pin against the then-current version.
    pub fn into_pin(self) -> Result<ResidentPin> {
        self.state.layout.stream.ensure_not_quarantined()?;
        Ok(self.expected.verified_replica(self.state))
    }
}

impl ResidentReplica<TensorState, ()> {
    /// Retire the Host aliases only if the exact uploaded version still
    /// owns an idle writer. Reuse the completed Device buffers directly.
    pub fn take_over(self, head: &StateHandle<TensorState>) -> Result<ResidentHandle> {
        self.state.layout.stream.ensure_idle()?;
        let replica = self.expected.verified_replica(self.state);
        Ok(head.transfer_to(&self.expected, replica)?)
    }
}

impl ResidentReplica {
    /// Keep the semantic epoch and existing readers. A writer that already
    /// reserved this version retains its base and may still commit.
    pub fn install(self, head: &ResidentHandle) -> Result<()> {
        // A later, independent submission may have lost its fence after staging.
        self.state.layout.stream.ensure_idle()?;
        Ok(head.install_verified_replica(&self.expected, self.state)?)
    }
}
