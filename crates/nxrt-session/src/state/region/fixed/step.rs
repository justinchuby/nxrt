//! A target input is private to the first forward. The original writer
//! publishes only a completed successor, never an intermediate upload.
use super::*;
use crate::{
    HostTensorAllocator,
    state::{ResidentTransfer, ResidentTransferLimits, VersionPin, WriteTicket},
};

enum Input {
    Shared(VersionPin<FixedBundleVersion>),
    Checkpoint(VersionPin<StateSlots>),
    ViaHost,
}

/// A checked route for one fixed-bundle transition under an existing writer.
/// Dropping this plan leaves the ticket available for an explicit alternative.
#[must_use = "inspect the transfer, then stage or submit a private transition"]
pub struct FixedBundleStep<'a> {
    target: &'a mut FixedBundleProgram,
    ticket: &'a WriteTicket<FixedBundleVersion>,
    input: Input,
}

impl FixedBundleProgram {
    /// Plan a first forward across programs without reading or uploading state.
    /// Inspect the route before admitting any copies. Use stage or submit
    /// directly for subsequent local steps.
    pub fn plan_step<'a>(
        &'a mut self,
        ticket: &'a WriteTicket<FixedBundleVersion>,
    ) -> Result<FixedBundleStep<'a>> {
        ticket.ensure_active()?;
        let source = ticket.base();
        let input = if let Some(shared) = self.try_share(source)? {
            Input::Shared(shared)
        } else if let Some(saved) = source.host_standby() {
            Input::Checkpoint(saved)
        } else {
            Input::ViaHost
        };
        Ok(FixedBundleStep {
            target: self,
            ticket,
            input,
        })
    }
}

impl FixedBundleStep<'_> {
    /// Logical transfer payload only. The pool already owns the destination
    /// banks. A fresh readback must stage the entire cut at once.
    pub fn transfer(&self) -> ResidentTransfer {
        let bytes = self.target.storage.state_bytes;
        match self.input {
            Input::Shared(_) => ResidentTransfer::Shared { bytes },
            Input::Checkpoint(_) => ResidentTransfer::Checkpoint {
                upload_bytes: bytes,
            },
            Input::ViaHost => ResidentTransfer::ViaHost {
                bytes_per_direction: bytes,
                peak_staging_bytes: bytes,
            },
        }
    }

    /// Keep outputs private until the caller publishes the returned
    /// successor with the original ticket. Only ViaHost uses the allocator.
    pub fn stage(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<FixedBundleVersion> {
        self.dispatch(host, limits, |target, base| {
            target.stage(base, inputs, outputs)
        })
    }

    /// Once accepted, the submission retains every input lease through
    /// completion, including if the ticket is cancelled during dispatch.
    pub fn submit(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundle> {
        self.dispatch(host, limits, |target, base| target.submit(base, inputs))
    }

    fn dispatch<T>(
        self,
        host: &HostTensorAllocator,
        limits: ResidentTransferLimits,
        run: impl FnOnce(&mut FixedBundleProgram, &FixedBundleVersion) -> Result<T>,
    ) -> Result<T> {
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
        let checkpoint = match self.input {
            Input::Shared(pin) => return run(self.target, pin.get()),
            Input::Checkpoint(pin) => pin,
            Input::ViaHost => self
                .ticket
                .base()
                .host_checkpoint(host, limits.host_staging)?,
        };
        self.ticket.ensure_active()?;
        let base = self.target.replicate(
            &checkpoint,
            FixedBundleUpload::DeviceOnly {
                max_bytes: limits.device_inputs,
            },
        )?;
        drop(checkpoint);
        self.ticket.ensure_active()?;
        run(self.target, base.get())
    }
}
