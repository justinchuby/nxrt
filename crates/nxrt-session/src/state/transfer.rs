//! Shared admission for resident tensor and fixed bundle transfers.
use super::{Result, rejected};

/// Per-transfer payload ceilings in bytes. The default permits sharing
/// existing buffers only. Provider-private storage is outside these counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentTransferLimits {
    /// Maximum simultaneous Host staging across the whole transfer.
    pub host_staging: usize,
    /// Total new Device input bytes across the entire destination.
    pub device_inputs: usize,
}

impl ResidentTransferLimits {
    pub(super) fn check(self, operation: &str, peak: usize, total: usize) -> Result<()> {
        if peak > self.host_staging || total > self.device_inputs {
            return Err(rejected(format!(
                "resident {operation} needs {peak} Host staging bytes and {total} new Device input bytes, limits {} and {}. Increase the budgets or choose a smaller profile",
                self.host_staging, self.device_inputs
            )));
        }
        Ok(())
    }
}

/// Payloads for a complete, lossless transfer in schema order. Host bridges
/// copy the payload once in each direction. Peak staging depends on the route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentTransfer {
    Shared {
        bytes: usize,
    },
    ViaHost {
        bytes_per_direction: usize,
        peak_staging_bytes: usize,
    },
    /// Upload directly from a retained Host checkpoint. No source Device
    /// access or additional Host staging is required.
    Checkpoint {
        upload_bytes: usize,
    },
}

impl ResidentTransfer {
    pub(super) fn device(shared: bool, bytes: usize, peak: usize) -> Self {
        if shared {
            Self::Shared { bytes }
        } else {
            Self::ViaHost {
                bytes_per_direction: bytes,
                peak_staging_bytes: peak,
            }
        }
    }

    pub(super) fn admit(self, limits: ResidentTransferLimits) -> Result<()> {
        self.admit_with_staging(limits, 0)
    }

    pub(super) fn admit_with_staging(
        self,
        limits: ResidentTransferLimits,
        retained: usize,
    ) -> Result<()> {
        let (operation, peak, device) = match self {
            Self::Shared { .. } => ("shared handoff", 0, 0),
            Self::ViaHost {
                peak_staging_bytes,
                bytes_per_direction,
            } => ("handoff", peak_staging_bytes, bytes_per_direction),
            Self::Checkpoint { upload_bytes } => ("checkpoint upload", 0, upload_bytes),
        };
        let peak = peak.checked_add(retained).ok_or_else(|| rejected(
            "combined handoff and output staging size overflow. Reduce the output or state profile".into()
        ))?;
        limits.check(operation, peak, device)
    }
}
