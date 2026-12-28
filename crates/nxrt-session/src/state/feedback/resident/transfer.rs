//! One transfer at a time for a replica, a candidate backup or a resized profile.
//! The owning operation supplies its own authority check and publication policy.
use super::super::growth::{PrefixFill, PrefixSource};
use super::handoff::HandoffInput;
use super::{
    PluginDeviceTensor, ResidentFeedbackSession, ResidentState, ResidentTransitionCost, Result,
};
use nxrt_ep_api::abi::{
    DeviceInputSeed, DeviceInputWorkspace, PluginDeviceAllocation, PluginDeviceStream,
    StagedDeviceInput,
};
use std::ops::ControlFlow;

impl HandoffInput<'_> {
    // Schedule and admission derive from the same immutable source and fill.
    pub(super) fn slot_cost(
        self,
        target: &ResidentFeedbackSession,
        i: usize,
        fill: Option<&PrefixFill<'_>>,
    ) -> ResidentTransitionCost {
        let mut cost = ResidentTransitionCost::default();
        if let Some(fill) = fill {
            if matches!(self, Self::Device(_)) {
                cost.readback_bytes = fill.readback_bytes();
            }
            cost.upload_bytes = fill.destination_bytes();
            cost.peak_staging_bytes = cost.upload_bytes.max(cost.readback_bytes);
        } else {
            match self {
                Self::Host(pin) => cost.upload_bytes = pin.values[i].as_bytes().len(),
                Self::Device(state) => {
                    cost = ResidentTransitionCost::device(
                        self.shares_with(target),
                        state.values[i].byte_len(),
                    );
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

#[derive(Default)]
pub(super) struct ReservedInputs {
    pub(super) device: Vec<Option<PluginDeviceAllocation>>,
    pub(super) workspace: Option<DeviceInputWorkspace>,
}

impl ReservedInputs {
    pub(super) fn upload(
        &mut self,
        staged: StagedDeviceInput<'_>,
        stream: &PluginDeviceStream,
        loan: &mut Option<PluginDeviceAllocation>,
    ) -> nxrt_ep_api::Result<PluginDeviceTensor> {
        if self.device.is_empty() {
            // A yielding cursor holds no capacity for a later slot.
            return staged.upload(Some(stream), loan);
        }
        let (value, workspace) = staged.upload_reusing(Some(stream), loan)?;
        self.workspace = Some(workspace);
        Ok(value)
    }
}

impl ResidentFeedbackSession {
    // Resident slots are nonempty. A zero upload means the destination
    // shares a completed tensor and needs no new backing.
    pub(super) fn reserve_inputs(
        &self,
        slot_cost: impl Fn(usize) -> ResidentTransitionCost,
        check: impl Fn() -> Result<()>,
    ) -> Result<ReservedInputs> {
        self.reserve_transfers(
            (0..self.layout.slots.len()).map(|i| (i, slot_cost(i))),
            check,
            |i, source| crate::SessionError::ResidentHandoff {
                slot: self.layout.spec.0.slots[i].name.clone(),
                source,
            },
        )
    }

    // The key identifies the port for diagnostics. Loans follow transfer
    // order, which need not match either graph's input indices.
    pub(super) fn reserve_transfers(
        &self,
        costs: impl Iterator<Item = (usize, ResidentTransitionCost)>,
        check: impl Fn() -> Result<()>,
        failure: impl Fn(usize, nxrt_ep_api::EpError) -> crate::SessionError,
    ) -> Result<ReservedInputs> {
        let mut peak = 0;
        let mut largest = 0;
        let device = costs
            .map(|(i, cost)| {
                check()?;
                if cost.peak_staging_bytes > peak {
                    peak = cost.peak_staging_bytes;
                    largest = i;
                }
                if cost.upload_bytes == 0 {
                    return Ok(None);
                }
                self.stream()
                    .allocate(cost.upload_bytes)
                    .map(Some)
                    .map_err(|source| failure(i, source))
            })
            .collect::<Result<_>>()?;
        let workspace = if peak == 0 {
            None
        } else {
            check()?;
            Some(
                self.plan
                    .reserve_input_workspace(peak)
                    .map_err(|source| failure(largest, source))?,
            )
        };
        Ok(ReservedInputs { device, workspace })
    }
}

/// Completed destination inputs and at most one private Host bridge.
/// No stream transaction crosses a yield. The caller owns any write ticket.
pub(super) struct Transfers<'a> {
    target: &'a ResidentFeedbackSession,
    values: Vec<PluginDeviceTensor>,
    reserved: ReservedInputs,
    staged: Option<StagedDeviceInput<'a>>,
}

impl<'a> Transfers<'a> {
    pub(super) fn new(target: &'a ResidentFeedbackSession) -> Self {
        Self {
            target,
            values: Vec::with_capacity(target.layout.slots.len()),
            reserved: ReservedInputs::default(),
            staged: None,
        }
    }

    // Eager operations retain every input. A yielding cursor instead
    // allocates on upload so it holds no future slots while paused.
    pub(super) fn reserve_all<'s>(
        &mut self,
        source_for: impl Fn(bool) -> HandoffInput<'s>,
        changes: &[Option<PrefixFill<'_>>],
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        if changes.is_empty()
            && let input @ HandoffInput::Device(state) = source_for(false)
        {
            if input.shares_with(self.target) {
                return Ok(());
            }
            // Resize already checks its source at admission. A bridge
            // should not reserve a full destination for an unreadable pin.
            state.layout.stream.ensure_idle()?;
        }
        self.reserved = self.target.reserve_inputs(
            |i| {
                let fill = changes.get(i).and_then(Option::as_ref);
                source_for(fill.is_some()).slot_cost(self.target, i, fill)
            },
            check,
        )?;
        Ok(())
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
            let mut repack;
            let initial = if let Some(fill) = fill {
                let seed = fill.seed().try_as_host_bytes()?;
                repack = |data: &mut [u8]| {
                    fill.write(PrefixSource::Staged(bytes), seed, data)
                        .map_err(|e| nxrt_ep_api::EpError::KernelFailed(e.to_string()))
                };
                DeviceInputSeed::Repack {
                    stream: &state.layout.stream,
                    tensor: &state.values[i],
                    bytes,
                    repack: &mut repack,
                }
            } else {
                DeviceInputSeed::Readback(&state.layout.stream, &state.values[i], bytes)
            };
            self.staged = Some(
                target
                    .plan
                    .stage_input(input, None, initial, self.reserved.workspace.take())
                    .map_err(failure)?,
            );
            check()?;
            return Ok(ControlFlow::Continue(self));
        }
        let mut loan = self.reserved.device.get_mut(i).and_then(Option::take);
        let transfer = if let Some(staged) = self.staged.take() {
            self.reserved.upload(staged, target.stream(), &mut loan)
        } else if let Some(fill) = fill {
            target.stream().ensure_not_quarantined().map_err(failure)?;
            let mut prepared = target
                .plan
                .stage_input(
                    input,
                    None,
                    DeviceInputSeed::Zeroed,
                    self.reserved.workspace.take(),
                )
                .map_err(failure)?;
            let data = match source {
                HandoffInput::Host(pin) => {
                    PrefixSource::Borrowed(pin.values[i].try_as_host_bytes()?)
                }
                HandoffInput::Device(_) => PrefixSource::Staged(fill.readback_bytes()),
            };
            fill.write(data, fill.seed().try_as_host_bytes()?, prepared.bytes_mut())
                .map_err(|e| failure(nxrt_ep_api::EpError::KernelFailed(e.to_string())))?;
            check()?;
            self.reserved.upload(prepared, target.stream(), &mut loan)
        } else {
            // A zero staging limit permits only sharing or direct pinned upload.
            match source {
                HandoffInput::Host(pin) => target.upload_slot(i, pin.retained_slot(i), &mut loan),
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
            recovery: None,
        }))
    }
}
