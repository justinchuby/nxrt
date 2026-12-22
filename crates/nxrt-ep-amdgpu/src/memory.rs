use std::{
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{
    DeviceBuffer, DevicePtr, EpError, Result, SealedDeviceAllocation, abi::ForeignDeviceGovernor,
};
use nxrt_ir::DeviceId;
use nxrt_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, DeviceAllocator, DeviceKey, MemoryError,
    MemoryRole, ProviderContextIdentity, ReleaseAccounting, Tier,
};
use nxrt_memory_governor::{
    AllocationPublication, AllocationRequest, AllocationStepError, ManagedAllocation,
    ProcessMemoryManager, RegisteredMemoryHolder, ScopedMemoryBinding,
};

use crate::hip::{CopyFailure, CopyKind, HipDevice};

const UPLOAD_CHUNK_BYTES: usize = 1024 * 1024;

struct HipAllocator {
    hip: Arc<HipDevice>,
    key: DeviceKey,
}

impl std::fmt::Debug for HipAllocator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HipAllocator")
            .field("device", &self.key)
            .finish()
    }
}

impl DeviceAllocator for HipAllocator {
    fn device(&self) -> DeviceKey {
        self.key
    }

    fn allocate(
        &self,
        bytes: usize,
        align: usize,
    ) -> std::result::Result<NonNull<u8>, MemoryError> {
        let ptr = self
            .hip
            .allocate(bytes)
            .map_err(|error| MemoryError::AllocationFailed {
                tier: "Device",
                requested: bytes as u64,
                reason: error.to_string(),
            })?;
        if !ptr.as_ptr().addr().is_multiple_of(align) {
            let reason = format!("HIP allocation does not meet {align}-byte alignment");
            // SAFETY: this newly allocated pointer has not escaped.
            if let Err(error) = unsafe { self.hip.free(ptr.as_ptr()) } {
                return Err(MemoryError::AllocationOwnershipRetained {
                    tier: "Device",
                    requested: bytes as u64,
                    reason: format!("{reason}; cleanup failed: {error}"),
                    outcome: Box::new(AllocationReleaseOutcome::completion_unknown(
                        ptr.as_ptr().addr(),
                        bytes,
                        align,
                    )),
                });
            }
            return Err(MemoryError::AllocationFailed {
                tier: "Device",
                requested: bytes as u64,
                reason,
            });
        }
        Ok(ptr.cast())
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        let release = self.hip.select().and_then(|_selection| {
            self.hip.synchronize_selected()?;
            // SAFETY: the binding supplies its exact owning allocation.
            unsafe { self.hip.free(ptr.as_ptr().cast()) }
        });
        match release {
            Ok(()) => AllocationReleaseOutcome::complete(ReleaseAccounting::eager(bytes as u64)),
            Err(error) => {
                tracing::error!(%error, bytes, "retaining HIP allocation and its charge after unconfirmed release");
                AllocationReleaseOutcome::completion_unknown(ptr.as_ptr().addr(), bytes, align)
            }
        }
    }
}

pub(crate) struct GovernedMemory {
    binding: ScopedMemoryBinding,
    holder: RegisteredMemoryHolder,
    device: DeviceId,
    allocator: Arc<HipAllocator>,
    upload: Mutex<UploadState>,
}

#[derive(Default)]
struct UploadState {
    staging: Vec<u8>,
    pending: bool,
}

impl Drop for UploadState {
    fn drop(&mut self) {
        if self.pending {
            // A failed HIP fence cannot prove that the queued copy stopped
            // reading these bytes. Keep the bounded chunk alive.
            std::mem::forget(std::mem::take(&mut self.staging));
        }
    }
}

impl UploadState {
    fn prepare(&mut self, bytes: usize) -> Result<()> {
        if self.pending {
            return Err(memory_error(
                "previous sealed upload did not complete; recreate the AMD GPU provider",
            ));
        }
        self.staging.clear();
        self.staging.try_reserve_exact(bytes).map_err(|error| {
            memory_error(format!(
                "cannot prepare {bytes}-byte sealed upload staging: {error}"
            ))
        })
    }
}

impl GovernedMemory {
    pub(crate) fn new(
        hip: Arc<HipDevice>,
        device: DeviceId,
        governor: ForeignDeviceGovernor,
    ) -> Result<Self> {
        let key = DeviceKey::device(governor.ordinal());
        let manager = ProcessMemoryManager::new().map_err(memory_error)?;
        let allocator = Arc::new(HipAllocator { hip, key });
        let context = manager
            .register_provider_context(key, "AMD HIP stream", allocator.clone())
            .map_err(memory_error)?;
        let authority = manager
            .register_authority(
                key,
                "Native host Device governor",
                Arc::new(()),
                Arc::new(governor),
            )
            .map_err(memory_error)?;
        let mechanism = manager
            .register_allocator(&context, &authority, "HIP", allocator.clone())
            .map_err(memory_error)?;
        let binding = manager.bind_registered(&mechanism).map_err(memory_error)?;
        let holder = manager
            .register_holder(&authority, "AMD GPU plugin", None)
            .map_err(memory_error)?;
        Ok(Self {
            binding,
            holder,
            device,
            allocator,
            upload: Mutex::default(),
        })
    }

    pub(crate) fn context(&self) -> ProviderContextIdentity {
        self.binding.identity().provider_context()
    }

    fn request(&self, bytes: usize, align: usize, role: MemoryRole) -> AllocationRequest {
        AllocationRequest::managed(
            bytes,
            align,
            Tier::Device,
            role,
            self.holder.clone(),
            bytes.max(1) as u64,
        )
    }

    fn publication(bytes: usize) -> AllocationPublication {
        let charged = bytes.max(1) as u64;
        AllocationPublication {
            charged_bytes: charged,
            process_reserved_bytes: charged,
            physical_bytes: None,
            mapped_bytes: None,
            unattributed_bytes: 0,
            shared_physical: None,
        }
    }

    pub(crate) fn allocate(
        &self,
        bytes: usize,
        align: usize,
        role: MemoryRole,
    ) -> Result<DeviceBuffer> {
        let owner = self
            .binding
            .allocate(self.request(bytes, align, role), Self::publication(bytes))
            .map_err(memory_error)?;
        Ok(DeviceBuffer::from_managed_allocation(
            Box::new(owner),
            self.device,
        ))
    }

    pub(crate) fn seal(
        &self,
        bytes: usize,
        align: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        validate_upload_ranges(bytes, parts)?;
        let staging_bytes = parts
            .iter()
            .map(|(_, part)| part.len())
            .max()
            .unwrap_or(0)
            .min(UPLOAD_CHUNK_BYTES);
        self.upload
            .lock()
            .map_err(|_| {
                memory_error("sealed upload state is poisoned; recreate the AMD GPU provider")
            })?
            .prepare(0)?;
        let owner = self.binding.allocate_with(
            self.request(bytes, align, MemoryRole::Weights),
            |transaction| transaction.allocate_owning(),
            |owner| {
                let mut upload = self.upload.lock().map_err(|_| AllocationStepError::new(
                    "sealed upload state is poisoned; recreate the AMD GPU provider",
                ))?;
                upload.prepare(staging_bytes)
                    .map_err(|error| AllocationStepError::new(error.to_string()))?;
                for &(offset, part) in parts {
                    for (index, chunk) in part.chunks(UPLOAD_CHUNK_BYTES).enumerate() {
                        let start = offset + index * UPLOAD_CHUNK_BYTES;
                        upload.staging.clear();
                        upload.staging.extend_from_slice(chunk);
                        upload.pending = true;
                        let destination = owner.as_ptr().as_ptr().wrapping_add(start).cast();
                        // SAFETY: checked parts bound this chunk in the new owning
                        // allocation. Staging is retained even if completion fails.
                        let copied = unsafe {
                            self.allocator.hip.copy_with_completion(
                                upload.staging.as_ptr().cast(), destination, chunk.len(), CopyKind::HostToDevice,
                            )
                        };
                        match copied {
                            Ok(()) => upload.pending = false,
                            Err(CopyFailure::Settled(error)) => {
                                upload.pending = false;
                                upload.staging = Vec::new();
                                return Err(AllocationStepError::new(format!(
                                    "sealed HIP upload at byte {start} failed: {error}",
                                )));
                            }
                            Err(CopyFailure::CompletionUnknown(error)) => {
                                return Err(AllocationStepError::retained(format!(
                                    "sealed HIP upload at byte {start} did not complete: {error}; retain the arena and staging until completion is proven",
                                )));
                            }
                        }
                    }
                }
                upload.staging = Vec::new();
                Ok(Self::publication(bytes))
            },
        ).map_err(memory_error)?;
        Ok(Arc::new(Sealed {
            owner: Some(owner),
            device: self.device,
            runtime_identity: Arc::as_ptr(&self.allocator.hip) as usize,
        }))
    }
}

fn validate_upload_ranges(bytes: usize, parts: &[(usize, &[u8])]) -> Result<()> {
    let mut previous_end = 0;
    for &(offset, part) in parts {
        previous_end = offset.checked_add(part.len())
            .filter(|&end| offset >= previous_end && end <= bytes)
            .ok_or_else(|| memory_error(format!(
                "sealed upload range {offset}+{} overlaps or exceeds the {bytes}-byte arena; supply ordered disjoint ranges",
                part.len()
            )))?;
    }
    Ok(())
}

struct Sealed {
    owner: Option<ManagedAllocation>,
    device: DeviceId,
    runtime_identity: usize,
}

impl Sealed {
    fn owner(&self) -> &ManagedAllocation {
        self.owner
            .as_ref()
            .expect("sealed owner lives until teardown")
    }
}

impl SealedDeviceAllocation for Sealed {
    fn ptr(&self) -> DevicePtr {
        DevicePtr(self.owner().as_ptr().as_ptr().cast())
    }
    fn len(&self) -> usize {
        self.owner().len()
    }
    fn device(&self) -> DeviceId {
        self.device
    }
    fn provider_context(&self) -> ProviderContextIdentity {
        self.allocation_identity().binding().provider_context()
    }
    fn allocation_identity(&self) -> AllocationIdentity {
        self.owner().identity()
    }
    fn runtime_identity(&self) -> usize {
        self.runtime_identity
    }
}

impl Drop for Sealed {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take()
            && let Err(error) = release_managed(owner)
        {
            tracing::error!(%error, "could not retire sealed AMD GPU weights");
        }
    }
}

pub(crate) fn release_managed(owner: ManagedAllocation) -> Result<()> {
    let outcome = owner.release_now().map_err(memory_error)?;
    if outcome.is_complete() {
        Ok(())
    } else {
        Err(memory_error(format!(
            "release did not settle: {outcome:?}; the allocation remains charged"
        )))
    }
}

fn memory_error(error: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU governed allocation: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_upload_rejects_bad_ranges_before_allocation() {
        assert!(validate_upload_ranges(12, &[(0, &[1, 2]), (8, &[3, 4])]).is_ok());
        assert!(validate_upload_ranges(12, &[(0, &[1, 2]), (1, &[3, 4])]).is_err());
        assert!(validate_upload_ranges(12, &[(11, &[1, 2])]).is_err());
        assert!(validate_upload_ranges(usize::MAX, &[(usize::MAX, &[1])]).is_err());
    }

    #[test]
    fn uncertain_upload_refuses_staging_reuse() {
        let mut upload = UploadState {
            staging: vec![1, 2, 3],
            pending: true,
        };
        assert!(upload.prepare(8).is_err());
        assert_eq!(upload.staging, [1, 2, 3]);
        upload.pending = false;
        assert!(upload.prepare(8).is_ok());
    }
}
