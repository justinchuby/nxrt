//! Device-resident ONNX Gather with a scalar validation status.

use std::{
    ffi::c_void,
    sync::{Arc, LazyLock, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::gather::device::{SOURCE as DEVICE_SOURCE, Spec, THREADS};
use nxrt_ir::DeviceId;

use crate::hip::{HipDevice, HipKernel, StatusFlag, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{DEVICE_SOURCE}\0"));

pub(crate) struct Gather {
    spec: Spec,
    kernel: Arc<HipKernel>,
    device: DeviceId,
    status: Mutex<StatusFlag>,
}

impl Gather {
    pub(crate) fn new(
        spec: Spec,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            spec,
            kernel,
            device,
            status: Mutex::new(StatusFlag::new(hip)?),
        })
    }
}

impl Kernel for Gather {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU Gather: bind data, indices and one output".into(),
            ));
        };
        let mut geometry = self.spec.bind(data, indices, output, self.device)?;
        if geometry.selected == 0 {
            return Ok(());
        }
        let mut flag = self.status.lock().map_err(|_| {
            EpError::KernelFailed(
                "AMD GPU Gather: validation status lock was poisoned; rebuild the session".into(),
            )
        })?;
        let mut status = flag.reset()?;
        let mut src = data.data_ptr::<c_void>();
        let mut ids = indices.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let blocks = geometry.blocks();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut ids),
            ptr_arg(&mut dst),
            ptr_arg(&mut geometry.extent),
            ptr_arg(&mut geometry.inner),
            ptr_arg(&mut geometry.selected),
            ptr_arg(&mut geometry.elements),
            ptr_arg(&mut geometry.data_bytes),
            ptr_arg(&mut geometry.index_bytes),
            ptr_arg(&mut status),
        ];
        // SAFETY: binding validation checks extents and disjoint buffers; the
        // kernel checks indices before reading data, and the launch is synchronous.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }?;
        geometry.check_status(flag.is_set()?)
    }
}
