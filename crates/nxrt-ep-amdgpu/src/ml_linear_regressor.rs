use std::{
    ffi::c_void,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_linear::device::{
    REGRESSION_SOURCE, RegressionGeometry, RegressionProgram, THREADS,
};
use nxrt_ir::DeviceId;

use crate::hip::{HipDevice, HipKernel, ImmutableAllocation, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{REGRESSION_SOURCE}\0"));

pub(crate) struct Regression {
    kernel: Arc<HipKernel>,
    table: ImmutableAllocation,
    geometry: RegressionGeometry,
    device: DeviceId,
}

impl Regression {
    pub(crate) fn new(
        program: RegressionProgram<'_>,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            kernel,
            geometry: program.geometry()?,
            table: ImmutableAllocation::upload(hip, &program.parameter_bytes()?)?,
            device,
        })
    }
}

impl Kernel for Regression {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU LinearRegressor: bind one input and output".into(),
            ));
        };
        let mut launch = self.geometry.dispatch(input, output, self.device)?;
        if launch.blocks == 0 {
            return Ok(());
        }
        let mut src = input.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut weights = self.table.as_ptr();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut weights),
            ptr_arg(&mut launch.rows),
            ptr_arg(&mut launch.features),
            ptr_arg(&mut launch.targets),
            ptr_arg(&mut launch.dtype),
            ptr_arg(&mut launch.transform),
        ];
        // SAFETY: checked views and immutable weights span the synchronous dispatch;
        // the normalization path has one shared score per target.
        unsafe {
            self.kernel
                .launch_with_shared(launch.blocks, THREADS, launch.shared_bytes, &mut args)
        }
    }
}
