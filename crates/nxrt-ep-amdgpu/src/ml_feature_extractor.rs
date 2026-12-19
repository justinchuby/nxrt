use std::{
    ffi::c_void,
    sync::{Arc, LazyLock, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::device::{DeviceExtraction, EXTRACT_SOURCE, THREADS};
use nxrt_ir::DeviceId;

use crate::hip::{HipDevice, HipKernel, StatusFlag, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{EXTRACT_SOURCE}\0"));

pub(crate) struct Extract {
    kernel: Arc<HipKernel>,
    device: DeviceId,
    status: Mutex<StatusFlag>,
}

impl Extract {
    pub(crate) fn new(
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            kernel,
            device,
            status: Mutex::new(StatusFlag::new(hip)?),
        })
    }
}

impl Kernel for Extract {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU ArrayFeatureExtractor: bind data, indices, and one output".into(),
            ));
        };
        let mut geometry = DeviceExtraction::from_views(data, indices, output, self.device)?;
        if geometry.selected == 0 {
            return Ok(());
        }
        let mut src = data.data_ptr::<c_void>();
        let mut ids = indices.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut flag = self.status.lock().map_err(|_| {
            EpError::KernelFailed(
                "AMD GPU ArrayFeatureExtractor: status lock was poisoned; rebuild the session"
                    .into(),
            )
        })?;
        let mut status = flag.reset()?;
        let blocks = geometry.blocks();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut ids),
            ptr_arg(&mut dst),
            ptr_arg(&mut geometry.features),
            ptr_arg(&mut geometry.selected),
            ptr_arg(&mut geometry.output_elements),
            ptr_arg(&mut geometry.word_bytes),
            ptr_arg(&mut status),
        ];
        // SAFETY: the ABI matches the validated views, the kernel checks indices
        // before loading data, and the locked flag spans the synchronous launch.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }?;
        geometry.check_status(flag.is_set()?)
    }
}
