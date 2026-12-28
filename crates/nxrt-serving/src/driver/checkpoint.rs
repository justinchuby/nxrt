//! Private, finite transport for a single observed session revision.
use super::SessionRecoveryPoint;
use anyhow::Context;
use nxrt_engine::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use std::io::{Read, Seek, Write};

/// Where a migration or recovery point retains its encoded state.
/// Refusal never changes tiers or starts a second capture.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SessionTransferStorage {
    /// Retain one buffer under the source Engine's Host and process limits.
    #[default]
    Host,
    /// Use a private temporary file under the configured Disk spill limit.
    Disk,
}

enum Backing {
    Host(Vec<u8>),
    Disk(std::fs::File),
}

pub(super) struct CheckpointPayload {
    // Dispose of backing before releasing its grant, including on encode failure.
    backing: Backing,
    admission: ProcessorExternalAdmission,
    remaining: u64,
}

impl CheckpointPayload {
    pub(super) fn new(
        scope: &ProcessorAllocationScope,
        storage: SessionTransferStorage,
        bytes: u64,
    ) -> anyhow::Result<Self> {
        let (backing, admission) = match storage {
            SessionTransferStorage::Host => {
                let len = usize::try_from(bytes)
                    .context("checkpoint exceeds Host address space, choose Disk storage")?;
                let admission = scope.reserve_external(bytes, ProcessorAllocationRole::SemanticState)
                    .context("reserve Host checkpoint, release retained points or select authorized Disk storage")?;
                let mut data = Vec::new();
                data.try_reserve_exact(len).context(
                    "allocate session checkpoint, free Host memory or select Disk storage",
                )?;
                anyhow::ensure!(
                    data.capacity() == len,
                    "Host checkpoint allocation exceeds the admitted {bytes} bytes, choose Disk storage"
                );
                (Backing::Host(data), admission)
            }
            SessionTransferStorage::Disk => {
                let admission = scope.reserve_checkpoint_disk(bytes)?;
                let file = tempfile::tempfile().context("open private session checkpoint, check temporary directory permissions or select Host storage")?;
                (Backing::Disk(file), admission)
            }
        };
        Ok(Self {
            backing,
            admission,
            remaining: bytes,
        })
    }

    pub(super) fn complete(self) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.remaining == 0,
            "checkpoint is missing {} bytes, discard the transfer and check the encoder",
            self.remaining
        );
        Ok(self)
    }

    pub(super) fn check_funding(&self, engine: &nxrt_engine::Engine) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.admission.is_funded_by(engine),
            "parked checkpoint belongs to another memory authority, reload under the original Host, Disk and process budgets"
        );
        Ok(())
    }

    pub(super) fn reader(&self) -> anyhow::Result<Box<dyn Read + '_>> {
        match &self.backing {
            Backing::Host(data) => Ok(Box::new(data.as_slice())),
            Backing::Disk(file) => {
                let mut file = file;
                file.rewind()
                    .context("rewind session checkpoint before import")?;
                Ok(Box::new(file))
            }
        }
    }

    #[cfg(test)]
    pub(super) fn truncate(&mut self, size: usize) -> std::io::Result<()> {
        match &mut self.backing {
            Backing::Host(data) => data.truncate(size),
            Backing::Disk(file) => file.set_len(size as u64)?,
        }
        Ok(())
    }
}

impl Write for CheckpointPayload {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() as u64 > self.remaining {
            return Err(std::io::Error::other(
                "checkpoint exceeds its declared length, discard the transfer and check the encoder",
            ));
        }
        let written = match &mut self.backing {
            Backing::Host(buffer) => buffer.write(data)?,
            Backing::Disk(file) => file.write(data)?,
        };
        self.remaining -= written as u64;
        Ok(written)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.backing {
            Backing::Host(_) => Ok(()),
            Backing::Disk(file) => file.flush(),
        }
    }
}

impl SessionRecoveryPoint {
    /// Encoded bytes retained once across all clones, excluding filesystem
    /// blocks, allocator metadata and transient codec workspace.
    pub fn retained_bytes(&self) -> u64 {
        self.0.payload.admission.bytes()
    }

    pub fn storage(&self) -> SessionTransferStorage {
        match self.0.payload.backing {
            Backing::Host(_) => SessionTransferStorage::Host,
            Backing::Disk(_) => SessionTransferStorage::Disk,
        }
    }
}

#[test]
fn incomplete_host_checkpoint_refunds_capacity_before_retry() -> anyhow::Result<()> {
    let scope = ProcessorAllocationScope::standalone(7);
    let reserve = || CheckpointPayload::new(&scope, SessionTransferStorage::Host, 7);
    let mut first = reserve()?;
    first.write_all(b"cut")?;
    assert!(first.write_all(b"overflow").is_err());
    assert!(reserve().is_err());
    assert!(first.complete().is_err());
    let mut retry = reserve()?;
    retry.write_all(b"healthy")?;
    let point = retry.complete()?;
    for _ in 0..2 {
        let mut data = Vec::new();
        point.reader()?.read_to_end(&mut data)?;
        assert_eq!(data, b"healthy");
    }
    Ok(())
}
