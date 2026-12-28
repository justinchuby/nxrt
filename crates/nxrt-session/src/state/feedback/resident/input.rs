//! Ordinary pipeline edges carry completed values without moving a state head.
use super::{
    PluginDeviceStream, PluginDeviceTensor, ResidentFeedbackSession, ResidentTransfer,
    ResidentTransferLimits, ResidentTransitionCost, Result, transfer::ReservedInputs,
};
use nxrt_ep_api::abi::{DeviceInputSeed, DeviceInputWorkspace, StagedDeviceInput};

/// Exact port and source checked without transferring or reserving a stream.
pub struct ResidentInput<'target, 'source> {
    target: &'target ResidentFeedbackSession,
    input: usize,
    source: &'source PluginDeviceStream,
    value: &'source PluginDeviceTensor,
}

/// All ordinary feeds for one invocation in compiled graph order.
/// Producers retain their own state heads throughout planning and transfer.
pub struct ResidentInputs<'target, 'source> {
    target: &'target ResidentFeedbackSession,
    edges: Vec<ResidentInput<'target, 'source>>,
    cost: ResidentTransitionCost,
}

fn failure(input: usize, source: nxrt_ep_api::EpError) -> crate::SessionError {
    crate::SessionError::ResidentFeed { input, source }
}

impl ResidentFeedbackSession {
    /// Validate a complete set of ordinary inputs without reading any source.
    /// Supply (issuing stream, completed tensor) pairs in the same order
    /// as warmup and enqueue, omitting feedback ports.
    pub fn plan_inputs<'target, 'source>(
        &'target self,
        feeds: &[(&'source PluginDeviceStream, &'source PluginDeviceTensor)],
    ) -> Result<ResidentInputs<'target, 'source>> {
        self.check_feed_count(feeds.len())?;
        let mut edges = Vec::with_capacity(feeds.len());
        let mut cost = ResidentTransitionCost::default();
        let ports = self
            .layout
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.is_none());
        for ((input, _), &(source, value)) in ports.zip(feeds) {
            let edge = self.plan_input(input, source, value)?;
            cost.include(edge.cost())?;
            edges.push(edge);
        }
        Ok(ResidentInputs {
            target: self,
            edges,
            cost,
        })
    }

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
            .check_input_source(input, source, value)
            .map_err(|e| failure(input, e))?;
        Ok(ResidentInput {
            target: self,
            input,
            source,
            value,
        })
    }
}

impl ResidentInputs<'_, '_> {
    pub fn cost(&self) -> ResidentTransitionCost {
        self.cost
    }

    /// Reserve the complete destination and largest Host bridge before
    /// copying. On failure no partial set escapes. No writer is acquired.
    pub fn stage(self, limits: ResidentTransferLimits) -> Result<Vec<PluginDeviceTensor>> {
        limits.check(
            "feed set",
            self.cost.peak_staging_bytes,
            self.cost.upload_bytes,
        )?;
        if self.cost.upload_bytes == 0 {
            // Includes a feedback-only invocation. No workspace, loans
            // or destination stream reservation is needed for an empty set.
            return self
                .edges
                .into_iter()
                .map(|edge| {
                    let input = edge.input;
                    edge.share().map_err(|e| failure(input, e))
                })
                .collect();
        }
        for edge in &self.edges {
            edge.source
                .ensure_idle()
                .map_err(|e| failure(edge.input, e))?;
        }
        self.target.stream().ensure_idle()?;
        let mut reserved = self.target.reserve_transfers(
            self.edges.iter().map(|edge| (edge.input, edge.cost())),
            || Ok(()),
            failure,
        )?;
        self.edges
            .into_iter()
            .enumerate()
            .map(|(i, edge)| {
                let input = edge.input;
                let mut loan = reserved.device[i].take();
                edge.stage_in(&mut reserved.workspace)
                    .and_then(|stage| stage.finish_in(&mut reserved, &mut loan))
                    .map_err(|e| failure(input, e))
            })
            .collect()
    }
}

impl<'target> ResidentInput<'target, '_> {
    pub fn transfer(&self) -> ResidentTransfer {
        let bytes = self.value.byte_len();
        ResidentTransfer::device(self.shared(), bytes, bytes)
    }

    fn shared(&self) -> bool {
        self.target.stream().shares_runtime_with(self.source)
    }

    fn share(&self) -> nxrt_ep_api::Result<PluginDeviceTensor> {
        self.target
            .stream()
            .import_resident(self.source, self.value, 0)
    }

    fn cost(&self) -> ResidentTransitionCost {
        ResidentTransitionCost::device(self.shared(), self.value.byte_len())
    }

    /// Admit the complete route before sharing or synchronously reading.
    /// The returned value can outlive the producer and its output handle.
    pub fn stage(self, limits: ResidentTransferLimits) -> Result<StagedResidentInput<'target>> {
        self.transfer().admit(limits)?;
        Ok(self.stage_in(&mut None)?)
    }

    fn stage_in(
        self,
        workspace: &mut Option<DeviceInputWorkspace>,
    ) -> nxrt_ep_api::Result<StagedResidentInput<'target>> {
        let stream = self.target.stream();
        let payload = if self.shared() {
            Payload::Shared(self.share()?)
        } else {
            stream.ensure_idle()?;
            Payload::Upload(self.target.plan.stage_input(
                self.input,
                None,
                DeviceInputSeed::Readback(self.source, self.value, self.value.byte_len()),
                workspace.take(),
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
        Ok(self.finish_in(&mut ReservedInputs::default(), &mut None)?)
    }

    fn finish_in(
        self,
        reserved: &mut ReservedInputs,
        loan: &mut Option<super::PluginDeviceAllocation>,
    ) -> nxrt_ep_api::Result<PluginDeviceTensor> {
        match self.payload {
            Payload::Shared(value) => {
                self.stream.ensure_not_quarantined()?;
                Ok(value)
            }
            Payload::Upload(staged) => reserved.upload(staged, self.stream, loan),
        }
    }
}
