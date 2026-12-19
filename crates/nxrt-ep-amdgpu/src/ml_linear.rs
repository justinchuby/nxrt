use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_linear::device::{
    LinearGeometry, LinearProgram, SOURCE as DEVICE_SOURCE, THREADS,
};
use nxrt_ir::DeviceId;

use crate::hip::{HipDevice, HipKernel, ImmutableAllocation, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{DEVICE_SOURCE}\0"));

pub(crate) struct Linear {
    kernel: Arc<HipKernel>,
    table: ImmutableAllocation,
    labels: Option<ImmutableAllocation>,
    geometry: LinearGeometry,
    device: DeviceId,
}

impl Linear {
    pub(crate) fn new(
        program: LinearProgram<'_>,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            kernel,
            geometry: program.geometry()?,
            table: ImmutableAllocation::upload(hip.clone(), &program.parameter_bytes()?)?,
            labels: program
                .label_bytes()?
                .map(|bytes| ImmutableAllocation::upload(hip, &bytes))
                .transpose()?,
            device,
        })
    }
}

impl Kernel for Linear {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [input] = inputs else {
            return Err(EpError::KernelFailed(
                "AMD GPU ML linear model: bind one numeric input".into(),
            ));
        };
        let mut launch = self.geometry.dispatch(input, outputs, self.device)?;
        if launch.blocks == 0 {
            return Ok(());
        }
        let (output, label_slot) = outputs
            .split_last_mut()
            .expect("checked linear output arity");
        let mut label_output = label_slot
            .first_mut()
            .map_or(ptr::null_mut(), |view| view.data_ptr_mut::<c_void>());
        let mut labels = self
            .labels
            .as_ref()
            .map_or(ptr::null(), ImmutableAllocation::as_ptr);
        let mut src = input.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut weights = self.table.as_ptr();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut weights),
            ptr_arg(&mut label_output),
            ptr_arg(&mut labels),
            ptr_arg(&mut launch.rows),
            ptr_arg(&mut launch.features),
            ptr_arg(&mut launch.scored),
            ptr_arg(&mut launch.columns),
            ptr_arg(&mut launch.supports),
            ptr_arg(&mut launch.dtype),
            ptr_arg(&mut launch.transform),
            ptr_arg(&mut launch.kernel_kind),
            ptr_arg(&mut launch.classes),
            ptr_arg(&mut launch.classifier_policy),
        ];
        // SAFETY: checked views and immutable weights span the synchronous dispatch;
        // the normalization path has one shared score per target.
        unsafe {
            self.kernel
                .launch_with_shared(launch.blocks, THREADS, launch.shared_bytes, &mut args)
        }
    }
}
