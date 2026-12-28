//! Every transfer and forward in a chain stays private to the original
//! write attempt. Only the chosen final successor acquires a version.
use super::*;
use crate::{
    HostTensorAllocator,
    state::{
        PendingInvocation, ResidentTransfer, ResidentTransferLimits, ResidentTransitionCost,
        SlotResults, StateHandle, StateInputs, TensorLink, VersionPin, WriteTicket,
    },
};
use nxrt_ep_api::state_region::FeedbackOutputs;

// Carry backing only. Version checks apply at entry from a published pin,
// while private successors always travel with the same consuming ticket.
enum Backing<T> {
    Pinned(Arc<T>),
    Private(T),
}

impl<T> Backing<T> {
    fn get(&self) -> &T {
        match self {
            Self::Pinned(pin) => pin,
            Self::Private(value) => value,
        }
    }
}

enum Input {
    Shared(Backing<FixedBundleVersion>),
    Checkpoint(Backing<StateSlots>),
    ViaHost(Backing<FixedBundleVersion>),
}

/// A checked route for one fixed-bundle transition under an existing writer.
/// Dropping this plan aborts the attempt. Save a cancellation handle before planning.
#[must_use = "inspect the transfer, then stage or submit a private transition"]
pub struct FixedBundleStep<'a, Source = FixedBundleVersion> {
    target: &'a mut FixedBundleProgram,
    ticket: WriteTicket<Source>,
    input: Input,
    transfer: ResidentTransfer,
}

impl FixedBundleProgram {
    /// Plan a first forward across programs without reading or uploading state.
    /// Inspect the route before admitting any copies. Use stage or submit
    /// directly for unmanaged local steps. This managed path consumes the
    /// reservation, including on failure. Retry from the expected version.
    pub fn plan_step(
        &mut self,
        ticket: WriteTicket<FixedBundleVersion>,
    ) -> Result<FixedBundleStep<'_>> {
        let base = Backing::Pinned(ticket.base().shared_value().clone());
        self.plan_device(ticket, base, 0)
    }

    /// Upload the entire Host slot group and run privately. The Host
    /// writer stays authoritative through upload and the first forward.
    /// Dispatch validates each named field before the provider sees it.
    pub fn plan_step_from_host(
        &mut self,
        ticket: WriteTicket<StateSlots>,
    ) -> Result<FixedBundleStep<'_, StateSlots>> {
        let base = ticket.base().shared_value().clone();
        self.plan_host(ticket, Backing::Pinned(base), 0)
    }

    pub(in crate::state) fn plan_private_host<T>(
        &mut self,
        ticket: WriteTicket<T>,
        slots: StateSlots,
        ordinary_bytes: usize,
    ) -> Result<FixedBundleStep<'_, T>> {
        self.plan_host(ticket, Backing::Private(slots), ordinary_bytes)
    }

    fn plan_host<T>(
        &mut self,
        ticket: WriteTicket<T>,
        slots: Backing<StateSlots>,
        ordinary_bytes: usize,
    ) -> Result<FixedBundleStep<'_, T>> {
        ticket.ensure_active()?;
        self.origin
            .upload_layout(slots.get(), self.storage.state_bytes)?;
        FixedBundleStep::new(self, ticket, Input::Checkpoint(slots), ordinary_bytes)
    }

    /// Recover from an exact Host pin even if the original device is
    /// inaccessible. Skip physical sharing and readback. Budget the upload
    /// and keep the original head until the first successful publication.
    pub fn plan_step_from_checkpoint(
        &mut self,
        ticket: WriteTicket<FixedBundleVersion>,
        checkpoint: &VersionPin<StateSlots>,
    ) -> Result<FixedBundleStep<'_>> {
        ticket.ensure_active()?;
        checkpoint.version().check(ticket.base().version())?;
        // Exact replicas retain the same logical schema. A permutation is
        // valid because the checkpoint binds fields by slot name.
        self.field_order(ticket.base().get())?;
        self.plan_host(
            ticket,
            Backing::Pinned(checkpoint.shared_value().clone()),
            0,
        )
    }

    /// Select only the supplied replica for sharing, standby or readback.
    /// The caller chooses a replica independent of the failed resource.
    /// A matching version alone cannot prove physical independence.
    pub fn plan_step_from_replica(
        &mut self,
        ticket: WriteTicket<FixedBundleVersion>,
        replica: &VersionPin<FixedBundleVersion>,
    ) -> Result<FixedBundleStep<'_>> {
        ticket.ensure_active()?;
        replica.version().check(ticket.base().version())?;
        self.plan_device(ticket, Backing::Pinned(replica.shared_value().clone()), 0)
    }

    fn plan_device<T>(
        &mut self,
        ticket: WriteTicket<T>,
        source: Backing<FixedBundleVersion>,
        ordinary_bytes: usize,
    ) -> Result<FixedBundleStep<'_, T>> {
        ticket.ensure_active()?;
        let input = if self.owns(source.get()) {
            Input::Shared(source)
        } else if let Some(shared) = self.import_bank(source.get())? {
            Input::Shared(Backing::Private(shared))
        } else if let Some(saved) = &source.get().standby {
            Input::Checkpoint(Backing::Pinned(saved.clone()))
        } else {
            Input::ViaHost(source)
        };
        FixedBundleStep::new(self, ticket, input, ordinary_bytes)
    }
}

impl<'a, Source> FixedBundleStep<'a, Source> {
    fn new(
        target: &'a mut FixedBundleProgram,
        ticket: WriteTicket<Source>,
        input: Input,
        ordinary_bytes: usize,
    ) -> Result<Self> {
        let bytes = target.storage.state_bytes;
        let shared = matches!(input, Input::Shared(_));
        let upload_bytes = ordinary_bytes.checked_add(if shared { 0 } else { bytes }).ok_or_else(|| rejected(
            "fixed Host inputs and state exceed the addressable range. Select a smaller profile".into()
        ))?;
        let transfer = if matches!(input, Input::Checkpoint(_)) {
            ResidentTransfer::Checkpoint { upload_bytes }
        } else if ordinary_bytes == 0 {
            ResidentTransfer::device(shared, bytes, bytes)
        } else {
            ResidentTransfer::Mixed(ResidentTransitionCost {
                upload_bytes,
                ..ResidentTransitionCost::device(shared, bytes)
            })
        };
        Ok(Self {
            target,
            ticket,
            input,
            transfer,
        })
    }

    /// State transfer plus any named ordinary inputs. Unmanaged positional
    /// feeds and provider-owned banks are outside this payload budget.
    pub fn transfer(&self) -> ResidentTransfer {
        self.transfer
    }

    /// Recover the original reservation before dispatch to restart from
    /// its base. This discards all private work in the chain.
    pub fn into_ticket(self) -> WriteTicket<Source> {
        self.ticket
    }

    /// The caller owns these private outputs and must discard them if publication
    /// fails. Use [Self::stage_preserving] to protect existing Host outputs.
    pub fn stage(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<ReadyFixedBundleStep<Source>> {
        self.prepare(host, limits, None)?.stage(inputs, outputs)
    }

    /// Once accepted, the submission retains every input lease through
    /// completion, including if the ticket is cancelled during dispatch.
    /// Use [Self::submit_preserving] to reserve protected Host outputs up front.
    pub fn submit(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundleStep<Source>> {
        self.prepare(host, limits, None)?.submit(inputs, ())
    }

    fn reserve_return(
        &self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
    ) -> Result<FixedHostReadback> {
        self.ticket.ensure_active()?;
        self.transfer().admit(limits)?;
        self.target.reserve_return(host, limits)
    }

    /// Run privately and return both the successor slots and ordinary
    /// outputs for Host chaining under this ticket. Budget host_return_bytes()
    /// for staging. The input bridge shares those allocations.
    pub fn stage_to_host(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingInvocation<Source>> {
        let mut destination = self.reserve_return(host, limits)?;
        let ready = self
            .prepare(host, limits, Some(&mut destination))?
            .stage(inputs, &mut destination.ordinary.views()?)?;
        destination.complete(ready.ticket, ready.candidate)
    }

    /// Reserve the complete Host result before submitting the forward.
    /// Wait or cancel as for a normal fixed submission. Finish takes no
    /// external buffers and returns the private Host invocation.
    pub fn submit_to_host(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundleStep<Source, FixedHostReadback>> {
        let mut destination = self.reserve_return(host, limits)?;
        self.prepare(host, limits, Some(&mut destination))?
            .submit(inputs, destination)
    }

    fn reserve_link(
        &self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
    ) -> Result<FixedOutputReadback> {
        self.ticket.ensure_active()?;
        self.transfer
            .admit_with_staging(limits, self.target.host_output_bytes()?)?;
        self.target.reserve_ordinary(host)
    }

    /// Stage named outputs on Host for a subsequent fixed step. Keep the
    /// private state resident. Budget the output payload plus any input bridge.
    pub fn stage_for_link(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<ReadyFixedBundleStep<Source, FixedOutputReadback>> {
        let mut outputs = self.reserve_link(host, limits)?;
        let ready = self.stage(host, limits, inputs, &mut outputs.views()?)?;
        ready.attach(outputs)
    }

    /// As [Self::stage_for_link], with deferred completion.
    pub fn submit_for_link(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundleStep<Source, FixedOutputReadback>> {
        let outputs = self.reserve_link(host, limits)?;
        self.prepare(host, limits, None)?.submit(inputs, outputs)
    }

    fn check_capacity(&mut self) -> Result<()> {
        // A known shortage should not trigger an expensive readback.
        // Actual acquisition at seed and dispatch remains authoritative.
        let required = if matches!(self.input, Input::Shared(_)) {
            1
        } else {
            2
        };
        if let Some(free) = self.target.availability()?
            && (free.free_banks < required || free.free_lanes == 0)
        {
            return Err(rejected(format!(
                "{} fixed transition needs {required} free banks and one lane, got {free:?}. Release pins, drain outstanding work or select another program",
                self.target.provider()
            )));
        }
        Ok(())
    }

    fn prepare(
        mut self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        reuse: Option<&mut FixedHostReadback>,
    ) -> Result<PreparedDispatch<'a, Source>> {
        self.ticket.ensure_active()?;
        self.transfer().admit(limits)?;
        self.check_capacity()?;
        self.ticket.ensure_active()?;
        let base = match self.input {
            Input::Shared(bank) => bank,
            Input::Checkpoint(slots) => {
                Backing::Private(self.target.upload(slots.get(), limits.device_inputs)?)
            }
            Input::ViaHost(source) => Backing::Private(match reuse {
                Some(scratch) => scratch.bridge(source.get(), self.target, &self.ticket)?,
                None => {
                    let saved = source.get().checkpoint(host, limits.host_staging)?;
                    self.ticket.ensure_active()?;
                    self.target.upload(&saved, limits.device_inputs)?
                }
            }),
        };
        self.ticket.ensure_active()?;
        Ok(PreparedDispatch {
            ticket: self.ticket,
            target: self.target,
            base,
        })
    }
}

struct PreparedDispatch<'a, Source> {
    ticket: WriteTicket<Source>,
    target: &'a mut FixedBundleProgram,
    base: Backing<FixedBundleVersion>,
}

impl<Source> PreparedDispatch<'_, Source> {
    fn stage(
        self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<ReadyFixedBundleStep<Source>> {
        let candidate = self.target.stage(self.base.get(), inputs, outputs)?;
        Ok(ReadyFixedBundleStep {
            ticket: self.ticket,
            candidate,
            outputs: (),
        })
    }

    fn submit<D>(
        self,
        inputs: &[TensorView],
        destination: D,
    ) -> Result<PendingFixedBundleStep<Source, D>> {
        let pending = self.target.submit(self.base.get(), inputs)?;
        Ok(PendingFixedBundleStep {
            ticket: self.ticket,
            pending,
            destination,
        })
    }
}

/// On drop, release the ticket before any potentially blocking device wait.
/// No public operation can reassign the result to a different attempt.
#[must_use = "finish the step or discard it to abort the write"]
pub struct PendingFixedBundleStep<Source = FixedBundleVersion, Destination = ()> {
    ticket: WriteTicket<Source>,
    pending: PendingFixedBundle,
    destination: Destination,
}

impl<Source, Destination> PendingFixedBundleStep<Source, Destination> {
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.pending.wait_timeout(timeout)
    }

    /// Abort before waiting for the provider. Report any retirement error.
    pub fn discard(self) -> Result<()> {
        drop(self.ticket);
        self.pending.discard()
    }

    /// Abort before transferring the wait. Both outcomes release the
    /// original head and retain only the provider's retirement resources.
    pub fn cancel_into_drain(self) -> std::result::Result<FixedBundleDrain, LocalFixedBundleDrain> {
        drop(self.ticket);
        self.pending.try_into_drain().map_err(LocalFixedBundleDrain)
    }
}

impl<Source> PendingFixedBundleStep<Source> {
    /// Wait for this forward and submit the next under the original ticket.
    /// Require direct sharing for the complete state and all ordinary inputs.
    /// On decline the attempt aborts. Use [Self::then_with_fallback] to
    /// allow bounded staging of this same result.
    pub fn then_resident(
        self,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
    ) -> Result<Self> {
        self.link(target, links, None).map(|(pending, _)| pending)
    }

    /// Prefer direct binding. Only on a capability decline, permit a Host
    /// bridge for the ordinary outputs and, if necessary, the state.
    /// Report the chosen edge's logical payloads including all readbacks.
    /// The limits cover this edge only. Never retry a failed forward.
    pub fn then_with_fallback(
        self,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
    ) -> Result<(Self, ResidentTransitionCost)> {
        self.link(target, links, Some((host, limits)))
    }

    fn link(
        self,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
        fallback: Option<(&HostTensorAllocator, ResidentTransferLimits)>,
    ) -> Result<(Self, ResidentTransitionCost)> {
        let (pending, indices) = self.preflight(|source| target.resident_inputs(source, links))?;
        let ReadyFixedBundleStep {
            ticket,
            candidate,
            outputs,
        } = pending.complete()?;
        let source = candidate.origin.clone();
        let mut step = target.plan_device(ticket, Backing::Private(candidate), 0)?;
        step.ticket.ensure_active()?;
        let input_bytes = step.target.origin.inputs.layout("input")?.bytes;
        let mut cost = ResidentTransitionCost::device(
            matches!(step.input, Input::Shared(_)),
            step.target.storage.state_bytes,
        );
        let reason = if let Input::Shared(base) = &step.input {
            // Check arithmetic before accepting work. Repeated links count
            // each logical consumer input even if they alias one output.
            let mut direct = cost;
            direct.include(ResidentTransitionCost::device(true, input_bytes))?;
            if let Some(pending) = step
                .target
                .kernel
                .submit_resident(&*base.get().value, &*outputs, &indices)
                .map_err(|e| step.target.origin.error("submit resident", e))?
            {
                return Ok((
                    Self {
                        ticket: step.ticket,
                        pending: PendingFixedBundle {
                            origin: step.target.origin.clone(),
                            pending,
                        },
                        destination: (),
                    },
                    direct,
                ));
            }
            "consumer cannot bind these ordinary outputs directly"
        } else {
            "incompatible state bank"
        };
        let Some((host, limits)) = fallback else {
            return Err(rejected(format!(
                "resident link from {} to {} declined: {reason}. Retry with then_with_fallback or submit_for_link",
                source.provider, step.target.origin.provider
            )));
        };
        step.ticket.ensure_active()?;
        let layout = source.outputs.layout("output")?;
        cost.include(ResidentTransitionCost {
            readback_bytes: layout.bytes,
            upload_bytes: input_bytes,
            ..Default::default()
        })?;
        // Ordinary outputs stay live throughout any state bridge. Unlike
        // sequential slot transfers, the two readbacks coexist at peak.
        cost.peak_staging_bytes = cost.readback_bytes;
        limits.check("fixed link", cost.peak_staging_bytes, cost.upload_bytes)?;
        // A local readback can itself release the only lane. For a
        // separate instance, check known shortages before copying. In
        // either case prepare checks again after releasing the lease.
        if !Arc::ptr_eq(&source, &step.target.origin) {
            step.check_capacity()?;
        }
        let mut staged = FixedOutputReadback::reserve(layout, host)?;
        step.ticket.ensure_active()?;
        outputs
            .read(&mut staged.views()?)
            .map_err(|e| source.error("read linked outputs", e))?;
        let pending = step.submit(host, limits, &staged.feeds(&indices)?)?;
        Ok((pending, cost))
    }

    // An invalid destination must give up the writer before draining
    // outstanding work, just like an explicit cancellation.
    fn preflight<T>(self, check: impl FnOnce(&Origin) -> Result<T>) -> Result<(Self, T)> {
        let validate = || {
            self.ticket.ensure_active()?;
            check(&self.pending.origin)
        };
        match validate() {
            Ok(value) => Ok((self, value)),
            Err(error) => {
                self.discard()?;
                Err(error)
            }
        }
    }

    // The producer may complete after a cancellation or writer replacement.
    // Recheck before reading a single output or borrowing its device lease.
    fn complete(self) -> Result<ReadyFixedBundleStep<Source, Box<dyn FeedbackOutputs>>> {
        let PendingFixedBundle { origin, pending } = self.pending;
        let result = pending
            .complete()
            .map_err(|e| origin.error("complete", e))?;
        self.ticket.ensure_active()?;
        Ok(ReadyFixedBundleStep {
            ticket: self.ticket,
            candidate: origin.version(result.state),
            outputs: result.outputs,
        })
    }

    /// Collect the final named ordinary outputs of any submitted chain
    /// under the original reservation. The byte ceiling covers this Host
    /// readback only. Keep state resident and return outputs only on commit.
    pub fn finish_named(
        self,
        host: &HostTensorAllocator,
        max_bytes: usize,
    ) -> Result<ReadyFixedBundleStep<Source, FixedOutputReadback>> {
        let (pending, layout) = self.preflight(|origin| {
            let layout = origin.outputs.layout("output")?;
            if layout.bytes > max_bytes {
                return Err(rejected(format!(
                    "fixed named outputs need {} Host bytes, limit {max_bytes}. Increase the output budget or supply private buffers",
                    layout.bytes
                )));
            }
            Ok(layout.clone())
        })?;
        let ReadyFixedBundleStep {
            ticket,
            candidate,
            outputs,
        } = pending.complete()?;
        let mut staged = FixedOutputReadback::reserve(&layout, host)?;
        ticket.ensure_active()?;
        outputs
            .read(&mut staged.views()?)
            .map_err(|e| candidate.origin.error("read named outputs", e))?;
        ticket.ensure_active()?;
        Ok(ReadyFixedBundleStep {
            ticket,
            candidate,
            outputs: staged,
        })
    }

    /// Finish into private outputs. Skip output delivery if cancellation
    /// already won. The final publication still checks for racing cancels.
    pub fn finish(self, outputs: &mut [TensorMut]) -> Result<ReadyFixedBundleStep<Source>> {
        if let Err(conflict) = self.ticket.ensure_active() {
            self.discard()?;
            return Err(conflict.into());
        }
        let candidate = self.pending.finish(outputs)?;
        Ok(ReadyFixedBundleStep {
            ticket: self.ticket,
            candidate,
            outputs: (),
        })
    }
}

impl<Source, Destination> PendingFixedBundleStep<Source, Destination> {
    fn split(self) -> (PendingFixedBundleStep<Source>, Destination) {
        (
            PendingFixedBundleStep {
                ticket: self.ticket,
                pending: self.pending,
                destination: (),
            },
            self.destination,
        )
    }
}

impl<Source> PendingFixedBundleStep<Source, FixedHostReadback> {
    pub fn finish(self) -> Result<PendingInvocation<Source>> {
        let (submitted, mut destination) = self.split();
        let ready = submitted.finish(&mut destination.ordinary.views()?)?;
        destination.complete(ready.ticket, ready.candidate)
    }
}

impl<Source> PendingFixedBundleStep<Source, FixedOutputReadback> {
    pub fn finish(self) -> Result<ReadyFixedBundleStep<Source, FixedOutputReadback>> {
        let (submitted, mut outputs) = self.split();
        submitted.finish(&mut outputs.views()?)?.attach(outputs)
    }
}

/// A cancelled submission whose provider needs to retire it locally.
/// As with the movable drain, drop can block and no outputs are accessible.
#[must_use = "wait for local retirement outside coordinator locks"]
pub struct LocalFixedBundleDrain(PendingFixedBundle);

impl LocalFixedBundleDrain {
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.0.wait_timeout(timeout)
    }

    pub fn wait(self) -> Result<()> {
        self.0.discard()
    }
}

/// A private successor bound to the attempt that produced it. Never expose
/// the raw version for a retry to publish under a different reservation.
#[must_use = "publish this step or drop it to abort the write"]
pub struct ReadyFixedBundleStep<Source = FixedBundleVersion, Outputs = ()> {
    ticket: WriteTicket<Source>,
    candidate: FixedBundleVersion,
    outputs: Outputs,
}

impl<Source> ReadyFixedBundleStep<Source, FixedOutputReadback> {
    /// Borrow the preceding ordinary outputs and extra feeds in consumer
    /// order. Negotiate state separately without publishing the intermediate.
    pub fn with_fixed<'a, R, E: From<crate::SessionError>>(
        self,
        target: &mut FixedBundleProgram,
        links: &[TensorLink<'_>],
        tensors: impl Into<StateInputs<'a>>,
        run: impl FnOnce(FixedBundleStep<'_, Source>, &[TensorView<'_>]) -> std::result::Result<R, E>,
    ) -> std::result::Result<R, E> {
        self.ticket
            .ensure_active()
            .map_err(crate::SessionError::from)?;
        TensorLink::with_fixed_inputs(
            &self.outputs.into_map(),
            target,
            links,
            tensors.into(),
            |target, bytes, inputs| {
                run(
                    target.plan_device(self.ticket, Backing::Private(self.candidate), bytes)?,
                    inputs,
                )
            },
        )?
    }
}

impl<Source> ReadyFixedBundleStep<Source> {
    fn attach(
        self,
        outputs: FixedOutputReadback,
    ) -> Result<ReadyFixedBundleStep<Source, FixedOutputReadback>> {
        self.ticket.ensure_active()?;
        Ok(ReadyFixedBundleStep {
            ticket: self.ticket,
            candidate: self.candidate,
            outputs,
        })
    }

    /// Continue on this or another program without publishing the intermediate
    /// bank. Inspect and admit the next transfer as for the initial step.
    pub fn plan_fixed(
        self,
        target: &mut FixedBundleProgram,
    ) -> Result<FixedBundleStep<'_, Source>> {
        target.plan_device(self.ticket, Backing::Private(self.candidate), 0)
    }

    /// Return the complete private successor to Host under the same ticket.
    /// The limit covers all fields, including an existing standby. Reuse
    /// that standby when available. Fixed outputs stay with their caller.
    pub fn into_host(
        self,
        host: &HostTensorAllocator,
        limit: usize,
    ) -> Result<PendingInvocation<Source>> {
        self.ticket.ensure_active()?;
        let slots = self.candidate.into_slots(host, limit)?;
        self.ticket.ensure_active()?;
        Ok(PendingInvocation::from_fixed(
            self.ticket,
            slots,
            Default::default(),
        ))
    }
}

impl<Source, Outputs> ReadyFixedBundleStep<Source, Outputs> {
    /// Prepare a complete recovery copy under the same reservation.
    pub fn with_host_standby(self, host: &HostTensorAllocator, limit: usize) -> Result<Self> {
        self.ticket.ensure_active()?;
        let candidate = self.candidate.with_host_standby(host, limit)?;
        self.ticket.ensure_active()?;
        Ok(Self {
            ticket: self.ticket,
            candidate,
            outputs: self.outputs,
        })
    }
}

impl ReadyFixedBundleStep<StateSlots> {
    /// Atomically retire the Host writer and publish the final device
    /// successor. No intermediate step becomes visible.
    pub fn publish_to_fixed(
        self,
    ) -> Result<(
        StateHandle<FixedBundleVersion>,
        VersionPin<FixedBundleVersion>,
    )> {
        Ok(self.ticket.publish_into(self.candidate)?)
    }
}

impl ReadyFixedBundleStep {
    /// The returned pin identifies exactly this commit, even after another write.
    pub fn publish(self) -> Result<VersionPin<FixedBundleVersion>> {
        Ok(self.ticket.publish_pinned(self.candidate)?)
    }
}

impl ReadyFixedBundleStep<FixedBundleVersion, FixedOutputReadback> {
    /// Commit once and return only the outputs associated with this pin.
    pub fn publish(self) -> Result<SlotResults<FixedBundleVersion>> {
        let (state, outputs) = self
            .outputs
            .commit(|| self.ticket.publish_pinned(self.candidate))?;
        Ok(SlotResults { state, outputs })
    }
}

impl ReadyFixedBundleStep<StateSlots, FixedOutputReadback> {
    /// Move the writer from Host to the final fixed program. A failed
    /// publication leaves the old writer and all its aliases intact.
    pub fn publish_to_fixed(
        self,
    ) -> Result<(
        StateHandle<FixedBundleVersion>,
        SlotResults<FixedBundleVersion>,
    )> {
        let ((writer, state), outputs) = self
            .outputs
            .commit(|| self.ticket.publish_into(self.candidate))?;
        Ok((writer, SlotResults { state, outputs }))
    }
}

/// A final fixed forward with exclusive access to the caller's output
/// handles. The provider only sees separate, governed Host allocations.
/// Drop to discard the state and all ordinary outputs together.
#[must_use = "finish and publish the protected step or drop it to preserve the old outputs"]
pub struct PreservedFixedBundleStep<'a, Step> {
    step: Step,
    outputs: OutputStage<'a>,
}

struct OutputStage<'a> {
    destination: &'a mut [crate::Tensor],
    staged: Vec<(checkpoint::Field, crate::PendingHostTensor)>,
}

impl<'a> OutputStage<'a> {
    fn reserve(
        destination: &'a mut [crate::Tensor],
        host: &HostTensorAllocator,
        transfer: ResidentTransfer,
        limits: ResidentTransferLimits,
    ) -> Result<Self> {
        let mut total = 0usize;
        for (index, output) in destination.iter().enumerate() {
            let bytes = output
                .try_as_host_bytes()
                .map_err(|source| SessionError::FixedOutputStaging { index, source })?;
            total = total.checked_add(bytes.len()).ok_or_else(|| {
                rejected("fixed output payload overflow. Reduce the output profile".into())
            })?;
        }
        transfer.admit_with_staging(limits, total)?;
        let staged = destination
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let field = checkpoint::Field::output(index, output)?;
                let tensor = host
                    .zeros(output.dtype, output.shape.clone())
                    .map_err(|source| SessionError::FixedOutputStaging { index, source })?;
                Ok((field, crate::PendingHostTensor::new(tensor)))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            destination,
            staged,
        })
    }

    fn views(&mut self) -> Result<Vec<TensorMut<'_>>> {
        self.staged
            .iter_mut()
            .map(|(field, tensor)| field.destination(tensor))
            .collect()
    }

    fn publish<T>(self, commit: impl FnOnce() -> Result<T>) -> Result<T> {
        // Reserve descriptor space before the commit. No copying, allocation,
        // provider calls or old tensor destructors between handle replacements.
        let mut replacements = Vec::with_capacity(self.staged.len());
        let result = commit()?;
        for (_, tensor) in self.staged {
            replacements.push(tensor.publish());
        }
        self.destination.swap_with_slice(&mut replacements);
        Ok(result)
    }
}

impl<Source> FixedBundleStep<'_, Source> {
    fn reserve_outputs<'a>(
        &self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        outputs: &'a mut [crate::Tensor],
    ) -> Result<OutputStage<'a>> {
        self.ticket.ensure_active()?;
        OutputStage::reserve(outputs, host, self.transfer(), limits)
    }

    /// Use existing dense Host tensors as destination descriptors. On
    /// success replace the handles, preserving all older aliases. Budget
    /// the full output payload plus transfer staging in limits.host_staging.
    pub fn stage_preserving<'a>(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
        outputs: &'a mut [crate::Tensor],
    ) -> Result<PreservedFixedBundleStep<'a, ReadyFixedBundleStep<Source>>> {
        let mut outputs = self.reserve_outputs(host, limits, outputs)?;
        let step = self.stage(host, limits, inputs, &mut outputs.views()?)?;
        Ok(PreservedFixedBundleStep { step, outputs })
    }

    /// Reserve all output staging before starting any transfer or submission.
    /// No caller buffer is passed to the asynchronous provider.
    pub fn submit_preserving<'a>(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
        outputs: &'a mut [crate::Tensor],
    ) -> Result<PreservedFixedBundleStep<'a, PendingFixedBundleStep<Source>>> {
        let outputs = self.reserve_outputs(host, limits, outputs)?;
        let step = self.submit(host, limits, inputs)?;
        Ok(PreservedFixedBundleStep { step, outputs })
    }
}

impl<'a, Source> PreservedFixedBundleStep<'a, PendingFixedBundleStep<Source>> {
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.step.wait_timeout(timeout)
    }

    pub fn discard(self) -> Result<()> {
        self.step.discard()
    }

    pub fn cancel_into_drain(self) -> std::result::Result<FixedBundleDrain, LocalFixedBundleDrain> {
        self.step.cancel_into_drain()
    }

    pub fn finish(mut self) -> Result<PreservedFixedBundleStep<'a, ReadyFixedBundleStep<Source>>> {
        let step = self.step.finish(&mut self.outputs.views()?)?;
        Ok(PreservedFixedBundleStep {
            step,
            outputs: self.outputs,
        })
    }
}

impl<Source> PreservedFixedBundleStep<'_, ReadyFixedBundleStep<Source>> {
    pub fn with_host_standby(self, host: &HostTensorAllocator, limit: usize) -> Result<Self> {
        Ok(Self {
            step: self.step.with_host_standby(host, limit)?,
            outputs: self.outputs,
        })
    }
}

impl PreservedFixedBundleStep<'_, ReadyFixedBundleStep> {
    pub fn publish(self) -> Result<VersionPin<FixedBundleVersion>> {
        self.outputs.publish(|| self.step.publish())
    }
}

impl PreservedFixedBundleStep<'_, ReadyFixedBundleStep<StateSlots>> {
    pub fn publish_to_fixed(
        self,
    ) -> Result<(
        StateHandle<FixedBundleVersion>,
        VersionPin<FixedBundleVersion>,
    )> {
        self.outputs.publish(|| self.step.publish_to_fixed())
    }
}
