//! Ordinary pipeline edges carry completed values without moving a state head.
use super::{
    PluginDeviceStream, PluginDeviceTensor, ResidentFeedbackSession, ResidentTransfer,
    ResidentTransferLimits, Result,
};
use nxrt_ep_api::abi::{DeviceInputSeed, StagedDeviceInput};

/// Exact port and source checked without transferring or reserving a stream.
pub struct ResidentInput<'target, 'source> {
    target: &'target ResidentFeedbackSession,
    input: usize,
    source: &'source PluginDeviceStream,
    value: &'source PluginDeviceTensor,
}

impl ResidentFeedbackSession {
    /// Route a completed value to an ordinary input by compiled graph index.
    /// This does not bind feedback or grant access to unpublished outputs.
    pub fn plan_input<'target, 'source>(
        &'target self,
        input: usize,
        source: &'source PluginDeviceStream,
        value: &'source PluginDeviceTensor,
    ) -> Result<ResidentInput<'target, 'source>> {
        self.check_ordinary_input(input)?;
        self.plan
            .resolve_resident(None)?
            .check_input_source(input, source, value)?;
        Ok(ResidentInput {
            target: self,
            input,
            source,
            value,
        })
    }
}

impl<'target> ResidentInput<'target, '_> {
    pub fn transfer(&self) -> ResidentTransfer {
        let bytes = self.value.byte_len();
        ResidentTransfer::device(
            self.target.stream().shares_runtime_with(self.source),
            bytes,
            bytes,
        )
    }

    /// Admit the complete route before sharing or synchronously reading.
    /// The returned value can outlive the producer and its output handle.
    pub fn stage(self, limits: ResidentTransferLimits) -> Result<StagedResidentInput<'target>> {
        let route = self.transfer();
        route.admit(limits)?;
        let stream = self.target.stream();
        let payload = if matches!(route, ResidentTransfer::Shared { .. }) {
            Payload::Shared(stream.import_resident(self.source, self.value, 0)?)
        } else {
            stream.ensure_idle()?;
            Payload::Upload(self.target.plan.stage_input(
                self.input,
                None,
                DeviceInputSeed::Readback(self.source, self.value, self.value.byte_len()),
                None,
            )?)
        };
        Ok(StagedResidentInput { stream, payload })
    }
}

enum Payload<'a> {
    Shared(PluginDeviceTensor),
    Upload(StagedDeviceInput<'a>),
}

/// A retained reader or one private Host copy. Drop to cancel before upload.
#[must_use = "finish the input or drop it to release its storage"]
pub struct StagedResidentInput<'a> {
    stream: &'a PluginDeviceStream,
    payload: Payload<'a>,
}

impl StagedResidentInput<'_> {
    /// Recheck the destination after any pause. Upload only across runtimes.
    pub fn finish(self) -> Result<PluginDeviceTensor> {
        match self.payload {
            Payload::Shared(value) => {
                self.stream.ensure_not_quarantined()?;
                Ok(value)
            }
            Payload::Upload(staged) => Ok(staged.upload(Some(self.stream), &mut None)?),
        }
    }
}
