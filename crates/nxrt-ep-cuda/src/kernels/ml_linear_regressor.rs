use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_linear::device::{
    REGRESSION_SOURCE, RegressionGeometry, RegressionProgram, THREADS,
};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::{
    error::driver_err,
    runtime::{CudaRuntime, NativeDeviceAllocation, cuptr},
};

pub struct RegressionFactory(pub Arc<CudaRuntime>);

impl KernelFactory for RegressionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        RegressionProgram::parse(node, opset)
            .and_then(|program| program.geometry()?.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let program = RegressionProgram::parse(node, node.local_opset().unwrap_or(1))?;
        let geometry = program.geometry()?;
        let bytes = program.parameter_bytes()?;
        let table = NativeDeviceAllocation::allocate(&self.0, bytes.len(), MemoryRole::Weights)?;
        // SAFETY: immutable bytes and their disjoint destination span the full table.
        unsafe { self.0.htod(&bytes, table.ptr()) }?;
        Ok(Box::new(Regression {
            runtime: self.0.clone(),
            geometry,
            table,
        }))
    }
}

struct Regression {
    runtime: Arc<CudaRuntime>,
    geometry: RegressionGeometry,
    table: NativeDeviceAllocation,
}

impl Kernel for Regression {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported("CUDA LinearRegressor synchronizes its device dispatch")
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA LinearRegressor: bind one input and output".into(),
            ));
        };
        let launch =
            self.geometry
                .dispatch(input, output, DeviceId::cuda(self.runtime.ordinal()))?;
        if launch.blocks == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA LinearRegressor synchronizes its device dispatch; execute it eagerly".into(),
            ));
        }
        let src = cuptr(input.data_ptr::<u8>().cast::<c_void>());
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let weights = self.table.ptr();
        let function = self.runtime.nvrtc_function(
            "ml_linear_regressor",
            REGRESSION_SOURCE,
            "ml_linear_regressor",
        )?;
        let stream = self.runtime.stream();
        let mut kernel = stream.launch_builder(&function);
        kernel
            .arg(&src)
            .arg(&dst)
            .arg(&weights)
            .arg(&launch.rows)
            .arg(&launch.features)
            .arg(&launch.targets)
            .arg(&launch.dtype)
            .arg(&launch.transform);
        // SAFETY: validated views and the immutable table are live until stream
        // completion, and shared bytes cover the normalization row when used.
        unsafe {
            kernel.launch(LaunchConfig {
                grid_dim: (launch.blocks, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: launch.shared_bytes,
            })
        }
        .map_err(|error| driver_err("launch CUDA LinearRegressor", error))?;
        self.runtime.synchronize()
    }
}
