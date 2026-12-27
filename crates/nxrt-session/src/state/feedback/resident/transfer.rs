//! One transfer at a time for a replica, a candidate backup or a larger profile.
//! The owning operation supplies its own authority check and publication policy.
use super::super::growth::{PrefixFill, PrefixSource};
use super::handoff::HandoffInput;
use super::{
    PluginDeviceTensor, ResidentFeedbackSession, ResidentGrowthCost, ResidentState, Result,
};
use nxrt_ep_api::abi::StagedDeviceInput;
use std::ops::ControlFlow;

impl HandoffInput<'_> {
    // Schedule and admission derive from the same immutable source and fill.
    pub(super) fn slot_cost(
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
pub enum ResidentTransferStep {
    Share(usize),
    Readback(usize),
    Upload(usize),
}

/// Completed destination inputs and at most one private Host bridge.
/// No stream transaction crosses a yield. The caller owns any write ticket.
pub(super) struct Transfers<'a> {
    target: &'a ResidentFeedbackSession,
    values: Vec<PluginDeviceTensor>,
    staged: Option<StagedDeviceInput<'a>>,
}

impl<'a> Transfers<'a> {
    pub(super) fn new(target: &'a ResidentFeedbackSession) -> Self {
        Self {
            target,
            values: Vec::with_capacity(target.layout.slots.len()),
            staged: None,
        }
    }

    pub(super) fn slot(&self) -> usize {
        self.values.len()
    }

    pub(super) fn next(
        &self,
        source: HandoffInput<'_>,
        fill: Option<&PrefixFill<'_>>,
    ) -> (&str, ResidentTransferStep) {
        let i = self.slot();
        let cost = source.slot_cost(self.target, i, fill);
        let action = if cost.shared_bytes != 0 {
            ResidentTransferStep::Share(cost.shared_bytes)
        } else if cost.readback_bytes != 0 && self.staged.is_none() {
            ResidentTransferStep::Readback(cost.readback_bytes)
        } else {
            ResidentTransferStep::Upload(cost.upload_bytes)
        };
        (&self.target.layout.spec.0.slots[i].name, action)
    }

    pub(super) fn advance(
        mut self,
        source: HandoffInput<'_>,
        fill: Option<&PrefixFill<'_>>,
        check: impl Fn() -> Result<()>,
    ) -> Result<ControlFlow<ResidentState, Self>> {
        check()?;
        let target = self.target;
        let i = self.slot();
        let input = target.layout.slots[i].0.input;
        let failure = |source| crate::SessionError::ResidentHandoff {
            slot: target.layout.spec.0.slots[i].name.clone(),
            source,
        };
        let (_, action) = self.next(source, fill);
        if let ResidentTransferStep::Readback(bytes) = action {
            // A sibling may have lost a fence while this cursor was paused.
            // Avoid reading another slot for a failed destination.
            target.stream().ensure_idle().map_err(failure)?;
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
            check()?;
            return Ok(ControlFlow::Continue(self));
        }
        let transfer = if let Some(fill) = fill {
            target.stream().ensure_not_quarantined().map_err(failure)?;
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
            check()?;
            prepared.upload(Some(target.stream()))
        } else if let Some(staged) = self.staged.take() {
            staged.upload(Some(target.stream()))
        } else {
            // A zero staging limit permits only sharing or direct pinned upload.
            match source {
                HandoffInput::Host(pin) => target.upload_pinned_slot(pin, i),
                HandoffInput::Device(state) => {
                    target
                        .stream()
                        .import_resident(&state.layout.stream, &state.values[i], 0)
                }
            }
        };
        self.values.push(transfer.map_err(failure)?);
        check()?;
        if self.values.len() < target.layout.slots.len() {
            return Ok(ControlFlow::Continue(self));
        }
        Ok(ControlFlow::Break(ResidentState {
            layout: target.layout.clone(),
            values: self.values,
        }))
    }
}
