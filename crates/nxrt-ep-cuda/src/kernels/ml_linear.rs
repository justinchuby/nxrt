use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_linear::device::{LinearGeometry, LinearProgram, SOURCE, THREADS};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::{
    error::driver_err,
    runtime::{CudaRuntime, NativeDeviceAllocation, cuptr},
};

pub struct LinearFactory(pub Arc<CudaRuntime>);

impl KernelFactory for LinearFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        LinearProgram::parse(node, opset)
            .and_then(|program| program.geometry()?.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let program = LinearProgram::parse(node, node.local_opset().unwrap_or(1))?;
        let geometry = program.geometry()?;
        let upload = |bytes: Vec<u8>| -> Result<NativeDeviceAllocation> {
            let table =
                NativeDeviceAllocation::allocate(&self.0, bytes.len(), MemoryRole::Weights)?;
            // SAFETY: immutable bytes and their disjoint destination span the full table.
            unsafe { self.0.htod(&bytes, table.ptr()) }?;
            Ok(table)
        };
        Ok(Box::new(Linear {
            runtime: self.0.clone(),
            geometry,
            table: upload(program.parameter_bytes()?)?,
            labels: program.label_bytes()?.map(upload).transpose()?,
        }))
    }
}

struct Linear {
    runtime: Arc<CudaRuntime>,
    geometry: LinearGeometry,
    table: NativeDeviceAllocation,
    labels: Option<NativeDeviceAllocation>,
}

impl Kernel for Linear {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported("CUDA ML linear models synchronize their device dispatch")
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [input] = inputs else {
            return Err(EpError::KernelFailed(
                "CUDA ML linear model: bind one numeric input".into(),
            ));
        };
        let launch =
            self.geometry
                .dispatch(input, outputs, DeviceId::cuda(self.runtime.ordinal()))?;
        if launch.blocks == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA ML linear models synchronize their device dispatch; execute eagerly".into(),
            ));
        }
        let (output, label_slot) = outputs
            .split_last_mut()
            .expect("checked linear output arity");
        let label_output = label_slot.first_mut().map_or(0, |labels| {
            cuptr(labels.data_ptr_mut::<u8>().cast_const().cast::<c_void>())
        });
        let labels = self.labels.as_ref().map_or(0, NativeDeviceAllocation::ptr);
        let src = cuptr(input.data_ptr::<u8>().cast::<c_void>());
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let weights = self.table.ptr();
        let function = self
            .runtime
            .nvrtc_function("ml_linear", SOURCE, "ml_linear")?;
        let stream = self.runtime.stream();
        let mut kernel = stream.launch_builder(&function);
        kernel
            .arg(&src)
            .arg(&dst)
            .arg(&weights)
            .arg(&label_output)
            .arg(&labels)
            .arg(&launch.rows)
            .arg(&launch.features)
            .arg(&launch.scored)
            .arg(&launch.columns)
            .arg(&launch.supports)
            .arg(&launch.dtype)
            .arg(&launch.transform)
            .arg(&launch.kernel_kind)
            .arg(&launch.classes)
            .arg(&launch.classifier_policy);
        // SAFETY: validated views and the immutable table are live until stream
        // completion, and shared bytes cover the normalization row when used.
        unsafe {
            kernel.launch(LaunchConfig {
                grid_dim: (launch.blocks, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: launch.shared_bytes,
            })
        }
        .map_err(|error| driver_err("launch CUDA ML linear model", error))?;
        self.runtime.synchronize()
    }
}
