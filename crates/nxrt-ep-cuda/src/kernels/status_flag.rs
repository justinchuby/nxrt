use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use nxrt_ep_api::{EpError, Result};
use nxrt_memory_api::MemoryRole;

use crate::runtime::{CudaRuntime, NativeDeviceAllocation};

pub(super) struct StatusFlag(Mutex<NativeDeviceAllocation>);

impl StatusFlag {
    pub(super) fn new(runtime: &Arc<CudaRuntime>) -> Result<Self> {
        Ok(Self(Mutex::new(NativeDeviceAllocation::allocate(
            runtime,
            size_of::<u32>(),
            MemoryRole::Workspace { step_scoped: false },
        )?)))
    }

    pub(super) fn detect(
        &self,
        runtime: &CudaRuntime,
        op: &str,
        launch: impl FnOnce(CUdeviceptr) -> Result<()>,
    ) -> Result<bool> {
        let flag = self.0.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "{op}: status lock was poisoned; rebuild the session"
            ))
        })?;
        let mut bytes = [0; size_of::<u32>()];
        // SAFETY: this invocation exclusively owns a live, u32-sized flag
        // throughout both copies and until the device launch completes.
        unsafe { runtime.htod(&bytes, flag.ptr()) }?;
        launch(flag.ptr())?;
        // SAFETY: the locked flag remains live and dtoh drains the compute
        // stream before copying its bytes, even when eager sync is deferred.
        unsafe { runtime.dtoh(&mut bytes, flag.ptr()) }?;
        Ok(u32::from_ne_bytes(bytes) != 0)
    }
}
