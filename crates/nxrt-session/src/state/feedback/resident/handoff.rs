//! Transfer immutable fixed Device feedback independently of a graph step.
use super::{ResidentFeedbackSession, ResidentState, Result, VersionPin, rejected};
use crate::state::StateHandle;
use std::sync::Arc;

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
}

/// Preflight tied to an immutable source and an exact destination plan.
/// No device calls, allocation or copying until [Self::stage].
pub struct ResidentHandoff<'a> {
    source: &'a VersionPin<ResidentState>,
    target: &'a ResidentFeedbackSession,
    transfer: ResidentTransfer,
}

/// A complete, fenced representation of the original logical version.
/// Drop to discard it. Installation verifies the exact source again.
#[must_use = "install the replica or discard the transfer"]
pub struct ResidentReplica {
    source: VersionPin<ResidentState>,
    state: ResidentState,
}

impl ResidentFeedbackSession {
    /// Match slots by their shared schema, independently of the two graphs'
    /// port orders. Equal labels or a common device ordinal grant no access.
    pub fn plan_handoff<'a>(
        &'a self,
        source: &'a VersionPin<ResidentState>,
    ) -> Result<ResidentHandoff<'a>> {
        let base = source.get();
        if !Arc::ptr_eq(&base.layout.spec.0, &self.layout.spec.0) {
            return Err(rejected("foreign resident handoff spec. Bind both plans with the same TensorStateSpec and weight group".into()));
        }
        let mut bytes = 0usize;
        let mut peak = 0;
        for (i, (_, dims)) in self.layout.slots.iter().enumerate() {
            let actual = &base.layout.slots[i].1;
            if actual != dims {
                return Err(rejected(format!(
                    "resident handoff slot {:?} has shape {actual:?}, expected {dims:?}. Select matching static profiles or convert explicitly",
                    self.layout.spec.0.slots[i].name
                )));
            }
            let len = base.values[i].byte_len();
            bytes = bytes.checked_add(len).ok_or_else(|| {
                rejected(
                    "resident handoff payload exceeds addressable bytes. Select a smaller profile"
                        .into(),
                )
            })?;
            peak = peak.max(len);
        }
        let transfer = if self.stream().shares_runtime_with(&base.layout.stream) {
            ResidentTransfer::Shared { bytes }
        } else {
            ResidentTransfer::ViaHost {
                bytes_per_direction: bytes,
                peak_staging_bytes: peak,
            }
        };
        Ok(ResidentHandoff {
            source,
            target: self,
            transfer,
        })
    }
}

impl ResidentHandoff<'_> {
    pub fn transfer(&self) -> ResidentTransfer {
        self.transfer
    }

    /// Zero requires direct sharing. Reject an insufficient budget for any
    /// slot before starting the first copy. The target remains private.
    pub fn stage(self, host_staging_limit: usize) -> Result<ResidentReplica> {
        if let ResidentTransfer::ViaHost {
            peak_staging_bytes, ..
        } = self.transfer
            && peak_staging_bytes > host_staging_limit
        {
            return Err(rejected(format!(
                "resident handoff needs {peak_staging_bytes} Host staging bytes, limit {host_staging_limit}. Use the same runtime or raise the staging limit"
            )));
        }
        let base = self.source.get();
        let mut values = Vec::with_capacity(base.values.len());
        for (i, tensor) in base.values.iter().enumerate() {
            let slot = &base.layout.spec.0.slots[i].name;
            values.push(
                self.target
                    .stream()
                    .import_resident(&base.layout.stream, tensor, host_staging_limit)
                    .map_err(|source| crate::SessionError::ResidentHandoff {
                        slot: slot.clone(),
                        source,
                    })?,
            );
        }
        Ok(ResidentReplica {
            source: self.source.clone(),
            state: ResidentState {
                layout: self.target.layout.clone(),
                values,
            },
        })
    }
}

impl ResidentReplica {
    /// Keep the semantic epoch and existing readers. A writer that already
    /// reserved this version retains its base and may still commit.
    pub fn install(self, head: &StateHandle<ResidentState>) -> Result<()> {
        // A later, independent submission may have lost its fence after staging.
        self.state.layout.stream.ensure_idle()?;
        Ok(head.install_verified_replica(&self.source, self.state)?)
    }
}
