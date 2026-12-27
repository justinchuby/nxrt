//! Change a static profile and run its first step in one transaction.
//! The intermediate inputs never become a published representation.
use super::super::growth::{PrefixFill, PrefixGrowth, PrefixSource};
use super::{
    PendingResidentStep, PluginDeviceAllocation, PluginDeviceTensor, ReadyResidentStep,
    ResidentFeedbackSession, ResidentState, ResidentTicket, ResidentTransferLimits, Result,
    TensorState, VersionPin, rejected,
};
use std::sync::Arc;

/// Payload bytes for migration only. Existing checkpoints, seeds, graph
/// outputs, scratch and provider-private allocations are outside these counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentGrowthCost {
    pub shared_bytes: usize,
    pub readback_bytes: usize,
    /// Also the new Device input payload allocated by this plan.
    pub upload_bytes: usize,
    /// Largest Host payload, reused between readback and upload.
    pub peak_staging_bytes: usize,
}

#[must_use = "stage the growth or drop it to release the write ticket"]
pub struct ResidentGrowth<'a> {
    target: &'a ResidentFeedbackSession,
    ticket: ResidentTicket,
    checkpoint: Option<VersionPin<TensorState>>,
    changes: Vec<Option<PrefixFill<'a>>>,
    cost: ResidentGrowthCost,
}

#[must_use = "run the first destination step or drop it to abort growth"]
pub struct StagedResidentGrowth<'a> {
    target: &'a ResidentFeedbackSession,
    ticket: ResidentTicket,
    inputs: ResidentState,
}

fn overflow() -> crate::SessionError {
    rejected("resident growth payload overflow, select a smaller destination".into())
}

impl ResidentFeedbackSession {
    /// Plan an explicit Host bridge from the ticket's exact Device state.
    /// Both profiles must belong to the same spec and weight scope. Every
    /// changed slot needs a caller-proven live length and destination seed.
    pub fn plan_growth<'a>(
        &'a self,
        ticket: ResidentTicket,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        self.plan_growth_from(ticket, None, prefixes)
    }

    /// Use one exact Host checkpoint for every slot, including unchanged
    /// inputs. The old Device may have lost its fence. Its runtime need
    /// not be accessible, and no intermediate repair is published.
    pub fn plan_growth_from_checkpoint<'a>(
        &'a self,
        ticket: ResidentTicket,
        checkpoint: &VersionPin<TensorState>,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        self.plan_growth_from(ticket, Some(checkpoint), prefixes)
    }

    fn plan_growth_from<'a>(
        &'a self,
        ticket: ResidentTicket,
        checkpoint: Option<&VersionPin<TensorState>>,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<ResidentGrowth<'a>> {
        ticket.ensure_active()?;
        if let Some(saved) = checkpoint {
            // Only verified replicas retain the version across storage
            // types. This proves the schema, slot order and old extents.
            saved.version().check(ticket.base().version())?;
        }
        let base = ticket.base().get();
        let spec = &self.layout.spec;
        if !Arc::ptr_eq(&spec.0, &base.layout.spec.0) {
            return Err(rejected(
                "foreign resident growth source, bind both profiles with the same TensorStateSpec"
                    .into(),
            ));
        }
        if prefixes.is_empty() {
            return Err(rejected(
                "no growing Device slots, use plan_handoff for equal shapes".into(),
            ));
        }
        let mut changes: Vec<_> = base.values.iter().map(|_| None).collect();
        for prefix in prefixes {
            let i = spec.index(prefix.slot)?;
            if changes[i].is_some() {
                return Err(rejected(format!(
                    "duplicate growth for {:?}, specify each changed Device slot once",
                    prefix.slot
                )));
            }
            let slot = &spec.0.slots[i];
            slot.check(prefix.initializer)?;
            changes[i] = Some(PrefixFill::plan(
                prefix.slot,
                slot.dtype,
                &base.layout.slots[i].1,
                base.values[i].byte_len(),
                prefix.initializer,
                prefix.axis,
                prefix.live,
            )?);
        }
        let shared = checkpoint.is_none() && self.stream().shares_runtime_with(&base.layout.stream);
        let mut cost = ResidentGrowthCost::default();
        for (i, (_, shape)) in self.layout.slots.iter().enumerate() {
            let source = &base.layout.slots[i].1;
            let actual = changes[i].as_ref().map_or(source, |p| &p.seed().shape);
            if actual != shape {
                return Err(rejected(format!(
                    "resident growth slot {:?} would supply {actual:?}, expected {shape:?}. Declare every changed prefix with the exact destination initializer",
                    spec.0.slots[i].name
                )));
            }
            let old = base.values[i].byte_len();
            let (download, upload) = match &changes[i] {
                Some(p) => {
                    let download = if checkpoint.is_some() || p.copied_bytes() == 0 {
                        0
                    } else {
                        old
                    };
                    (download, p.destination_bytes())
                }
                None if checkpoint.is_some() => (0, old),
                None if shared => {
                    cost.shared_bytes = cost.shared_bytes.checked_add(old).ok_or_else(overflow)?;
                    continue;
                }
                None => (old, old),
            };
            cost.readback_bytes = cost
                .readback_bytes
                .checked_add(download)
                .ok_or_else(overflow)?;
            cost.upload_bytes = cost.upload_bytes.checked_add(upload).ok_or_else(overflow)?;
            // Unchanged checkpoint slots already own their upload bytes.
            if changes[i].is_some() || checkpoint.is_none() {
                cost.peak_staging_bytes = cost.peak_staging_bytes.max(upload);
            }
        }
        Ok(ResidentGrowth {
            target: self,
            ticket,
            checkpoint: checkpoint.cloned(),
            changes,
            cost,
        })
    }
}

impl<'a> ResidentGrowth<'a> {
    pub fn cost(&self) -> ResidentGrowthCost {
        self.cost
    }

    /// Reject insufficient budgets before the first provider call. Populate
    /// the destination one slot at a time, preserving both transfer owners
    /// in the provider's quarantine if completion cannot be established.
    pub fn stage(self, limits: ResidentTransferLimits) -> Result<StagedResidentGrowth<'a>> {
        self.ticket.ensure_active()?;
        limits.check(
            "growth",
            self.cost.peak_staging_bytes,
            self.cost.upload_bytes,
        )?;
        let host_staging_limit = limits.host_staging;
        let base = self.ticket.base().get();
        let source = &base.layout.stream;
        let target = self.target;
        if self.checkpoint.is_none() {
            source.ensure_idle()?;
        }
        target.stream().ensure_idle()?;
        let mut values = Vec::with_capacity(base.values.len());
        for (i, (value, change)) in base.values.iter().zip(self.changes).enumerate() {
            self.ticket.ensure_active()?;
            let input = target.layout.slots[i].0.input;
            let transfer = match (change, self.checkpoint.as_ref()) {
                (None, Some(pin)) => {
                    target
                        .plan
                        .upload_retained_input(input, pin.retained_slot(i), None)
                }
                (None, None) => target
                    .stream()
                    .import_resident(source, value, host_staging_limit),
                (Some(fill), saved) => {
                    let seed = fill.seed().try_as_host_bytes()?;
                    let (initial, data) = match saved {
                        Some(pin) => (
                            None,
                            PrefixSource::Borrowed(pin.get().values[i].try_as_host_bytes()?),
                        ),
                        None if fill.copied_bytes() == 0 => (None, PrefixSource::Borrowed(&[])),
                        None => (
                            Some((source, value)),
                            PrefixSource::Staged(value.byte_len()),
                        ),
                    };
                    target.plan.upload_input_with(input, None, initial, |out| {
                        fill.write(data, seed, out)
                            .map_err(|e| nxrt_ep_api::EpError::KernelFailed(e.to_string()))
                    })
                }
            };
            values.push(
                transfer.map_err(|source| crate::SessionError::ResidentHandoff {
                    slot: target.layout.spec.0.slots[i].name.clone(),
                    source,
                })?,
            );
        }
        self.ticket.ensure_active()?;
        Ok(StagedResidentGrowth {
            target,
            ticket: self.ticket,
            inputs: ResidentState {
                layout: target.layout.clone(),
                values,
            },
        })
    }
}

impl StagedResidentGrowth<'_> {
    /// Discover destination scratch and fence the first step. The caller
    /// must still publish the returned successor.
    pub fn warmup(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch_byte_limit: usize,
    ) -> Result<ReadyResidentStep> {
        self.target.warmup_from(
            self.ticket,
            Some(&self.inputs),
            feeds,
            outputs,
            scratch_byte_limit,
        )
    }

    /// Use known destination loans. Submitted reads retain their allocations
    /// until completion even when the original writer is cancelled.
    pub fn enqueue(
        self,
        feeds: &[&PluginDeviceTensor],
        outputs: &mut Vec<PluginDeviceAllocation>,
        scratch: &mut Vec<PluginDeviceAllocation>,
    ) -> Result<PendingResidentStep> {
        self.target
            .enqueue_from(self.ticket, Some(&self.inputs), feeds, outputs, scratch)
    }
}
