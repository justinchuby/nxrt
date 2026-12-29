//! Private, finite transport for a single observed session revision.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::Context;
use std::io::{Read, Seek, Write};
use std::sync::Mutex;

/// Where a migration or recovery point retains its encoded state.
/// Refusal never changes tiers or starts a second capture.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SessionTransferStorage {
    /// Retain one buffer under the source Engine's Host and process limits.
    #[default]
    Host,
    /// Use a private temporary file under the configured Disk spill limit.
    Disk,
    /// Pin immutable slots within one managed worker factory. Only the
    /// remaining workflow state and checked inventory occupy a Host buffer.
    /// The workflow byte limit covers encoded and pinned logical bytes.
    SharedSlots,
    /// Pin the same immutable frame across compatible in-process reloads.
    /// Reuse versions bound to the same owners and copy other slots exactly.
    /// The original grants remain live until the last pin drops.
    MigratableSlots,
}

enum Backing {
    Host(Vec<u8>),
    Disk(Mutex<std::fs::File>),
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
            SessionTransferStorage::Host
            | SessionTransferStorage::SharedSlots
            | SessionTransferStorage::MigratableSlots => {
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
                (Backing::Disk(Mutex::new(file)), admission)
            }
        };
        Ok(Self {
            backing,
            admission,
            remaining: bytes,
        })
    }

    pub(super) fn complete(mut self) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.remaining == 0,
            "checkpoint is missing {} bytes, discard the transfer and check the encoder",
            self.remaining
        );
        self.flush()
            .context("flush complete checkpoint before admitting a reader")?;
        Ok(self)
    }

    pub(super) fn check_funding(&self, engine: &crate::Engine) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.admission.is_funded_by(engine),
            "checkpoint belongs to another memory authority, reload under the original Host, Disk and process budgets"
        );
        Ok(())
    }

    pub(super) fn retained_bytes(&self) -> u64 {
        self.admission.bytes()
    }

    pub(super) fn storage(&self) -> SessionTransferStorage {
        match &self.backing {
            Backing::Host(_) => SessionTransferStorage::Host,
            Backing::Disk(_) => SessionTransferStorage::Disk,
        }
    }

    // A retained file has one seek position. Keep rewind and the entire
    // decode under one guard, even outside a serving worker's lease.
    pub(super) fn read_with<T>(
        &self,
        decode: impl FnOnce(&mut dyn Read) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        match &self.backing {
            Backing::Host(data) => decode(&mut data.as_slice()),
            Backing::Disk(file) => read_disk(file, decode),
        }
    }

    #[cfg(feature = "workflow-test-support")]
    pub(super) fn truncate(&mut self, size: usize) -> std::io::Result<()> {
        match &mut self.backing {
            Backing::Host(data) => data.truncate(size),
            Backing::Disk(file) => disk_writer(file)?.set_len(size as u64)?,
        }
        Ok(())
    }
}

fn read_disk<T>(
    file: &Mutex<std::fs::File>,
    decode: impl FnOnce(&mut dyn Read) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let mut file = file.try_lock().map_err(|_| anyhow::anyhow!(
        "checkpoint Disk reader busy or poisoned, finish the previous restore or capture a fresh checkpoint"
    ))?;
    file.rewind()
        .context("rewind session checkpoint before import")?;
    decode(&mut *file)
}

fn disk_writer(file: &mut Mutex<std::fs::File>) -> std::io::Result<&mut std::fs::File> {
    file.get_mut()
        .map_err(|_| std::io::Error::other("checkpoint file lock poisoned, discard the transfer"))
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
            Backing::Disk(file) => disk_writer(file)?.write(data)?,
        };
        self.remaining -= written as u64;
        Ok(written)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.backing {
            Backing::Host(_) => Ok(()),
            Backing::Disk(file) => disk_writer(file)?.flush(),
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
        point.read_with(|reader| Ok(reader.read_to_end(&mut data)?))?;
        assert_eq!(data, b"healthy");
    }
    Ok(())
}

#[test]
fn disk_restore_holds_one_cursor_and_rewinds_after_failure() -> anyhow::Result<()> {
    let mut backing = tempfile::tempfile()?;
    backing.write_all(b"previous turn")?;
    let file = Mutex::new(backing);
    let failed: anyhow::Result<()> = read_disk(&file, |reader| {
        let mut first = [0; 8];
        reader.read_exact(&mut first)?;
        assert_eq!(&first, b"previous");
        let busy = read_disk(&file, |_| Ok(())).unwrap_err();
        assert!(busy.to_string().contains("busy"), "{busy:#}");
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest)?;
        assert_eq!(rest, b" turn");
        anyhow::bail!("refused after decode")
    });
    assert_eq!(failed.unwrap_err().to_string(), "refused after decode");
    let mut retry = Vec::new();
    read_disk(&file, |reader| Ok(reader.read_to_end(&mut retry)?))?;
    assert_eq!(retry, b"previous turn");
    Ok(())
}
