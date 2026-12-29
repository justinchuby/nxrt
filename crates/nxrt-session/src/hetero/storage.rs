//! Ownership and retirement of allocations, readback ports and shared backing.

use super::*;

// Both forms stay inside the same resident until the last consumer retires.
// Failed Host completion quarantines either through TransferRecovery.
pub(super) enum ResidentStorage {
    Allocation(DeviceBuffer),
    Readback(nxrt_ep_api::abi::PluginHostReadback),
}

pub(super) struct ResidentValue {
    pub(super) owner: Arc<dyn ExecutionProvider>,
    pub(super) storage: Option<ResidentStorage>,
    // Retire the borrowed handle before the physical storage and its grant.
    pub(super) shared: Option<Arc<SharedBacking>>,
}

impl ResidentValue {
    pub(super) fn allocate(
        boundary: &BoundaryLayout,
        owner: Arc<dyn ExecutionProvider>,
    ) -> Result<Self> {
        let layout = boundary.allocation;
        let committed = 0..layout.size();
        let buffer = owner.allocate_committed(
            layout.size(),
            layout.align(),
            std::slice::from_ref(&committed),
        )?;
        Ok(Self {
            owner,
            storage: Some(ResidentStorage::Allocation(buffer)),
            shared: None,
        })
    }

    pub(super) fn mirror(
        port: nxrt_ep_api::abi::PluginHostReadback,
        layout: &BoundaryLayout,
        private: bool,
    ) -> Result<Self> {
        if port.buffer().len() != layout.bytes {
            return Err(SessionError::Internal(format!(
                "Device mirror has {} bytes for {:?} {:?}. Check the compiled output geometry",
                port.buffer().len(),
                layout.dtype,
                layout.shape
            )));
        }
        let (owner, storage) = if private {
            (port.provider().clone(), ResidentStorage::Readback(port))
        } else {
            let (owner, buffer) = port.into_parts();
            (owner, ResidentStorage::Allocation(buffer))
        };
        Ok(Self {
            owner,
            storage: Some(storage),
            shared: None,
        })
    }

    pub(super) fn buffer(&self) -> &DeviceBuffer {
        match self.storage.as_ref().expect("live region buffer") {
            ResidentStorage::Allocation(buffer) => buffer,
            ResidentStorage::Readback(port) => port.buffer(),
        }
    }

    pub(super) fn buffer_mut(&mut self) -> &mut DeviceBuffer {
        let Some(ResidentStorage::Allocation(buffer)) = &mut self.storage else {
            unreachable!("only a fresh region allocation can be a writable destination")
        };
        buffer
    }

    /// Publish an ordinary contiguous partition output or its completed Host
    /// mirror. No views, initializers or persistent workspaces enter this path.
    ///
    /// # Safety
    /// All producers and consumers must have finished, the logical bytes must
    /// be initialized for this layout and no binding may retain the allocation.
    pub(super) unsafe fn publish(mut self, layout: BoundaryLayout) -> Result<Tensor> {
        let buffer = self.buffer();
        if buffer.len() < layout.bytes {
            return Err(SessionError::Internal(format!(
                "cannot publish {} bytes from a {} byte region buffer. Check the compiled output layout",
                layout.bytes,
                buffer.len()
            )));
        }
        if buffer.device().is_host_accessible()
            && buffer.device() == self.owner.device_id()
            && !buffer.is_borrowed()
            && layout.allocation.size() == buffer.len()
            && let Some(ResidentStorage::Allocation(owned)) = self
                .storage
                .take_if(|storage| matches!(storage, ResidentStorage::Allocation(_)))
        {
            // SAFETY: allocate_committed supplied this exact, owned, contiguous
            // buffer. Completion is the caller's obligation. Taking it disarms
            // both release and Drop and keeps its original allocator alive.
            return Ok(unsafe {
                Tensor::from_owned_buffer(
                    Arc::clone(&self.owner),
                    layout.dtype,
                    layout.shape,
                    owned,
                )
            });
        }
        // SAFETY: the caller established completion. The resident still owns
        // the source and will retire it after this synchronous copy.
        let tensor = unsafe {
            Tensor::copy_from_device_buffer(&self.owner, self.buffer(), layout.dtype, layout.shape)?
        };
        self.retire(None)?;
        Ok(tensor)
    }

    pub(super) fn retire(mut self, workspace: Option<&mut DeviceWorkspace>) -> Result<()> {
        match self.storage.take() {
            Some(ResidentStorage::Allocation(buffer)) => self.owner.deallocate(buffer)?,
            Some(ResidentStorage::Readback(port)) => {
                if let Some(workspace) = workspace {
                    workspace.bindings.ports.reclaim_readback(port);
                }
            }
            None => {}
        }
        Ok(())
    }
}

impl Drop for ResidentValue {
    fn drop(&mut self) {
        if let Some(ResidentStorage::Allocation(buffer)) = self.storage.take() {
            let _ = self.owner.deallocate(buffer);
        }
    }
}

pub(super) enum RegionValue {
    Buffer(ResidentValue),
    Opaque(nxrt_ep_api::abi::PluginDeviceTensor),
    // Synchronous execution and retained replay return a completed
    // download that can serve multiple consumers.
    Readback(Option<nxrt_ep_api::abi::PluginHostReadback>),
    Strings(Tensor),
    FixedOutput {
        sequence_start: usize,
        call: usize,
        output: usize,
    },
}

impl RegionValue {
    pub(super) fn buffer_owner(&self) -> Option<&ResidentValue> {
        match self {
            Self::Buffer(resident) => Some(resident),
            _ => None,
        }
    }

    pub(super) fn release(self, workspace: Option<&mut DeviceWorkspace>) -> Result<()> {
        match (self, workspace) {
            (Self::Buffer(resident), workspace) => return resident.retire(workspace),
            (Self::Opaque(tensor), Some(workspace)) => {
                workspace.bindings.ports.reclaim(tensor);
            }
            _ => {}
        }
        Ok(())
    }
}
