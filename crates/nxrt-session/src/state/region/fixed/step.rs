//! A target input is private to the first forward. The original writer
//! publishes only a completed successor, never an intermediate upload.
use super::*;
use crate::{
    HostTensorAllocator,
    state::{ResidentTransfer, ResidentTransferLimits, StateHandle, VersionPin, WriteTicket},
};

enum Input {
    Shared(VersionPin<FixedBundleVersion>),
    Checkpoint(VersionPin<StateSlots>),
    ViaHost(VersionPin<FixedBundleVersion>),
}

/// A checked route for one fixed-bundle transition under an existing writer.
/// Dropping this plan aborts the attempt. Save a cancellation handle before planning.
#[must_use = "inspect the transfer, then stage or submit a private transition"]
pub struct FixedBundleStep<'a, Source = FixedBundleVersion> {
    target: &'a mut FixedBundleProgram,
    ticket: WriteTicket<Source>,
    input: Input,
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
        ticket.ensure_active()?;
        let input = self.device_input(ticket.base())?;
        Ok(FixedBundleStep {
            target: self,
            ticket,
            input,
        })
    }

    /// Upload the entire Host slot group and run privately. The Host
    /// writer stays authoritative through upload and the first forward.
    /// Dispatch validates each named field before the provider sees it.
    pub fn plan_step_from_host(
        &mut self,
        ticket: WriteTicket<StateSlots>,
    ) -> Result<FixedBundleStep<'_, StateSlots>> {
        ticket.ensure_active()?;
        self.origin
            .upload_layout(ticket.base().get(), self.storage.state_bytes)?;
        Ok(FixedBundleStep {
            target: self,
            input: Input::Checkpoint(ticket.base().clone()),
            ticket,
        })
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
        self.matches_slot_order(ticket.base().get())?;
        Ok(FixedBundleStep {
            target: self,
            ticket,
            input: Input::Checkpoint(checkpoint.clone()),
        })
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
        let input = self.device_input(replica)?;
        Ok(FixedBundleStep {
            target: self,
            ticket,
            input,
        })
    }

    fn device_input(&self, source: &VersionPin<FixedBundleVersion>) -> Result<Input> {
        Ok(if let Some(shared) = self.try_share(source)? {
            Input::Shared(shared)
        } else if let Some(saved) = source.host_standby() {
            Input::Checkpoint(saved)
        } else {
            Input::ViaHost(source.clone())
        })
    }
}

impl<Source> FixedBundleStep<'_, Source> {
    /// Logical transfer payload only. The pool already owns the destination
    /// banks. A fresh readback must stage the entire cut at once.
    pub fn transfer(&self) -> ResidentTransfer {
        let bytes = self.target.storage.state_bytes;
        match self.input {
            Input::Shared(_) => ResidentTransfer::Shared { bytes },
            Input::Checkpoint(_) => ResidentTransfer::Checkpoint {
                upload_bytes: bytes,
            },
            Input::ViaHost(_) => ResidentTransfer::ViaHost {
                bytes_per_direction: bytes,
                peak_staging_bytes: bytes,
            },
        }
    }

    /// Recover the reservation before dispatch to select an alternative.
    pub fn into_ticket(self) -> WriteTicket<Source> {
        self.ticket
    }

    /// Keep ordinary outputs private until the returned step is published.
    pub fn stage(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<ReadyFixedBundleStep<Source>> {
        let (ticket, candidate) = self.dispatch(host, limits, |target, base| {
            target.stage(base, inputs, outputs)
        })?;
        Ok(ReadyFixedBundleStep { ticket, candidate })
    }

    /// Once accepted, the submission retains every input lease through
    /// completion, including if the ticket is cancelled during dispatch.
    pub fn submit(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundleStep<Source>> {
        let (ticket, pending) =
            self.dispatch(host, limits, |target, base| target.submit(base, inputs))?;
        Ok(PendingFixedBundleStep { ticket, pending })
    }

    fn dispatch<T>(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        run: impl FnOnce(&mut FixedBundleProgram, &FixedBundleVersion) -> Result<T>,
    ) -> Result<(WriteTicket<Source>, T)> {
        self.ticket.ensure_active()?;
        self.transfer().admit(limits)?;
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
        self.ticket.ensure_active()?;
        let mut upload = |checkpoint: VersionPin<StateSlots>| {
            self.ticket.ensure_active()?;
            self.target.replicate(
                &checkpoint,
                FixedBundleUpload::DeviceOnly {
                    max_bytes: limits.device_inputs,
                },
            )
        };
        let base = match self.input {
            Input::Shared(pin) => pin,
            Input::Checkpoint(pin) => upload(pin)?,
            Input::ViaHost(source) => upload(source.host_checkpoint(host, limits.host_staging)?)?,
        };
        self.ticket.ensure_active()?;
        let result = run(self.target, base.get())?;
        Ok((self.ticket, result))
    }
}

/// On drop, release the ticket before any potentially blocking device wait.
/// No public operation can reassign the result to a different attempt.
#[must_use = "finish the step or discard it to abort the write"]
pub struct PendingFixedBundleStep<Source = FixedBundleVersion> {
    ticket: WriteTicket<Source>,
    pending: PendingFixedBundle,
}

impl<Source> PendingFixedBundleStep<Source> {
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
        })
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
pub struct ReadyFixedBundleStep<Source = FixedBundleVersion> {
    ticket: WriteTicket<Source>,
    candidate: FixedBundleVersion,
}

impl<Source> ReadyFixedBundleStep<Source> {
    /// Prepare a complete recovery copy under the same reservation.
    pub fn with_host_standby(self, host: &HostTensorAllocator, limit: usize) -> Result<Self> {
        self.ticket.ensure_active()?;
        let candidate = self.candidate.with_host_standby(host, limit)?;
        Ok(Self {
            ticket: self.ticket,
            candidate,
        })
    }
}

impl ReadyFixedBundleStep<StateSlots> {
    /// Atomically retire the Host writer and publish the first device
    /// successor. The uploaded input is never a visible intermediate head.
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
