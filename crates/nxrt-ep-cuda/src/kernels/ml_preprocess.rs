//! Device-resident ONNX ML tensor preprocessing.

use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_preprocess::{Operation, device::SOURCE};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

pub struct PreprocessFactory(pub Arc<CudaRuntime>);

impl KernelFactory for PreprocessFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        Operation::parse(node)
            .and_then(|op| op.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let op = Operation::parse(node)?;
        let bytes = op.device_parameters();
        let parameters = NativeDeviceAllocation::allocate(
            &self.0,
            bytes.len(),
            MemoryRole::Workspace { step_scoped: false },
        )?;
        // SAFETY: this immutable table owns the entire upload range until the
        // synchronous copy completes.
        unsafe { self.0.htod(&bytes, parameters.ptr()) }?;
        Ok(Box::new(Preprocess {
            runtime: self.0.clone(),
            op,
            parameters,
        }))
    }
}

struct Preprocess {
    runtime: Arc<CudaRuntime>,
    op: Operation,
    parameters: NativeDeviceAllocation,
}

impl Kernel for Preprocess {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::unsupported(
            "CUDA ML preprocessing currently synchronizes device execution",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA ML preprocessing: bind one input and one output".into(),
            ));
        };
        let device = DeviceId::cuda(self.runtime.ordinal());
        let geometry = self.op.device_geometry(x, y, device)?;
        if geometry.elements == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA ML preprocessing requires eager execution; disable graph capture".into(),
            ));
        }
        let src = cuptr(x.data_ptr::<u8>().cast());
        let dst = cuptr(y.data_ptr_mut::<u8>().cast_const().cast());
        let parameters = self.parameters.ptr();
        let function = self
            .runtime
            .nvrtc_function("ml_preprocess", SOURCE, "ml_preprocess")?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&src)
            .arg(&dst)
            .arg(&parameters)
            .arg(&geometry.elements)
            .arg(&geometry.features)
            .arg(&geometry.dtype);
        // SAFETY: binding validation covers every dense element and the buffers
        // and immutable parameters live through stream completion.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (geometry.work_items.div_ceil(128).min(65_535) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch CUDA ML preprocessing", error))?;
        self.runtime.synchronize()
    }
}
