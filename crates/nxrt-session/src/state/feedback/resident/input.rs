//! Ordinary pipeline edges carry completed values without moving a state head.
use super::{
    PluginDeviceStream, PluginDeviceTensor, ResidentFeedbackSession, ResidentTransfer,
    ResidentTransferLimits, ResidentTransitionCost, Result, transfer::ReservedInputs,
};
use nxrt_ep_api::abi::{DeviceInputSeed, DeviceInputWorkspace, StagedDeviceInput};

/// One completed ordinary input. A Host owner must expose initialized,
/// dense, native-endian bytes and prevent recycling until its last drop.
/// Use [nxrt_ep_api::HostOutputBytes::retain_slice] for a subrange of a larger frame.
pub enum ResidentFeed<'a> {
    Device(&'a PluginDeviceStream, &'a PluginDeviceTensor),
    Host {
        dtype: nxrt_ir::DataType,
        shape: &'a [usize],
        bytes: nxrt_ep_api::HostOutputBytes,
    },
}

/// Exact port and source checked without transferring or reserving a stream.
pub struct ResidentInput<'target, 'source> {
    target: &'target ResidentFeedbackSession,
    input: usize,
    source: ResidentFeed<'source>,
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
    /// Supply completed feeds in the same order as warmup and enqueue,
    /// omitting feedback ports. The returned plan takes ownership of Host feeds.
    pub fn plan_inputs<'target, 'source>(
        &'target self,
        feeds: impl IntoIterator<Item = ResidentFeed<'source>, IntoIter: ExactSizeIterator>,
    ) -> Result<ResidentInputs<'target, 'source>> {
        let feeds = feeds.into_iter();
        self.check_feed_count(feeds.len())?;
        let mut edges = Vec::with_capacity(feeds.len());
        let mut cost = ResidentTransitionCost::default();
        let ports = self
            .layout
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.is_none());
        for ((input, _), source) in ports.zip(feeds) {
            let edge = self.plan_input(input, source)?;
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
        source: ResidentFeed<'source>,
    ) -> Result<ResidentInput<'target, 'source>> {
        self.check_ordinary_input(input)?;
        let plan = self.plan.resolve_resident(None)?;
        match &source {
            ResidentFeed::Device(stream, value) => plan.check_input_source(input, stream, value),
            ResidentFeed::Host {
                dtype,
                shape,
                bytes,
            } => plan.check_retained_input(input, *dtype, shape, bytes),
        }
        .map_err(|e| failure(input, e))?;
        Ok(ResidentInput {
            target: self,
            input,
            source,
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
            // All ports are nonempty. Only Device aliases can cost zero.
            return self
                .edges
                .into_iter()
                .map(|edge| {
                    let ResidentFeed::Device(stream, value) = edge.source else {
                        return Err(super::rejected(format!(
                            "Host input {} has no upload budget. Replan with its complete payload",
                            edge.input
                        )));
                    };
                    self.target
                        .stream()
                        .import_resident(stream, value, 0)
                        .map_err(|e| failure(edge.input, e))
                })
                .collect();
        }
        for edge in &self.edges {
            if let ResidentFeed::Device(stream, _) = &edge.source {
                stream.ensure_idle().map_err(|e| failure(edge.input, e))?;
            }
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
        match &self.source {
            ResidentFeed::Device(source, value) => ResidentTransfer::device(
                self.target.stream().shares_runtime_with(source),
                value.byte_len(),
                value.byte_len(),
            ),
            ResidentFeed::Host { .. } => ResidentTransfer::Mixed(self.cost()),
        }
    }

    fn cost(&self) -> ResidentTransitionCost {
        match &self.source {
            ResidentFeed::Device(source, value) => ResidentTransitionCost::device(
                self.target.stream().shares_runtime_with(source),
                value.byte_len(),
            ),
            ResidentFeed::Host { bytes, .. } => ResidentTransitionCost {
                upload_bytes: bytes.len(),
                ..Default::default()
            },
        }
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
        let payload = match self.source {
            ResidentFeed::Host { bytes, .. } => Payload::Host(self.target, self.input, bytes),
            ResidentFeed::Device(source, value) if stream.shares_runtime_with(source) => {
                Payload::Shared(stream.import_resident(source, value, 0)?)
            }
            ResidentFeed::Device(source, value) => {
                stream.ensure_idle()?;
                Payload::Upload(self.target.plan.stage_input(
                    self.input,
                    None,
                    DeviceInputSeed::Readback(source, value, value.byte_len()),
                    workspace.take(),
                )?)
            }
        };
        Ok(StagedResidentInput { stream, payload })
    }
}

enum Payload<'a> {
    Shared(PluginDeviceTensor),
    Upload(StagedDeviceInput<'a>),
    Host(
        &'a ResidentFeedbackSession,
        usize,
        nxrt_ep_api::HostOutputBytes,
    ),
}

/// A retained reader or one private Host copy. Drop to cancel before upload.
#[must_use = "finish the input or drop it to release its storage"]
pub struct StagedResidentInput<'a> {
    stream: &'a PluginDeviceStream,
    payload: Payload<'a>,
}

impl StagedResidentInput<'_> {
    /// Recheck the destination after any pause. Retain the upload source through completion.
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
            Payload::Host(target, input, bytes) => target
                .plan
                .resolve_resident(None)?
                .upload_retained_input(self.stream, input, bytes, loan),
        }
    }
}
