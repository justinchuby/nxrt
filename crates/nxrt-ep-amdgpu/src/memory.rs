use std::{ptr::NonNull, sync::Arc};

use nxrt_ep_api::{DeviceBuffer, EpError, Result, abi::ForeignDeviceGovernor};
use nxrt_ir::DeviceId;
use nxrt_memory_api::{
    AllocationReleaseOutcome, DeviceAllocator, DeviceKey, MemoryError, MemoryRole,
    ProviderContextIdentity, ReleaseAccounting, Tier,
};
use nxrt_memory_governor::{
    AllocationPublication, AllocationRequest, ManagedAllocation, ProcessMemoryManager,
    RegisteredMemoryHolder, ScopedMemoryBinding,
};

use crate::hip::HipDevice;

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
            .register_allocator(&context, &authority, "HIP", allocator)
            .map_err(memory_error)?;
        let binding = manager.bind_registered(&mechanism).map_err(memory_error)?;
        let holder = manager
            .register_holder(&authority, "AMD GPU plugin", None)
            .map_err(memory_error)?;
        Ok(Self {
            binding,
            holder,
            device,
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
