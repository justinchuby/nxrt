//! Device-resident traversal for ONNX ML TreeEnsemble-5.

use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::tree_ensemble::device::{DeviceForest, Geometry};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

pub struct TreeEnsembleFactory(pub Arc<CudaRuntime>);

impl KernelFactory for TreeEnsembleFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        DeviceForest::parse(node)
            .and_then(|forest| forest.geometry().admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let forest = DeviceForest::parse(node)?;
        let bytes = forest.encode()?;
        let table = NativeDeviceAllocation::allocate(
            &self.0,
            bytes.len(),
            MemoryRole::Workspace { step_scoped: false },
        )?;
        // SAFETY: the retained device storage covers the immutable table and
        // the host bytes live through the synchronous transfer.
        unsafe { self.0.htod(&bytes, table.ptr()) }?;
        Ok(Box::new(Traversal {
            runtime: self.0.clone(),
            table,
            geometry: forest.geometry(),
        }))
    }
}

struct Traversal {
    runtime: Arc<CudaRuntime>,
    table: NativeDeviceAllocation,
    geometry: Geometry,
}

impl Kernel for Traversal {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::unsupported(
            "CUDA TreeEnsemble uses synchronized device traversal",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA TreeEnsemble: bind one input and one output".into(),
            ));
        };
        let device = DeviceId::cuda(self.runtime.ordinal());
        let [lanes, features, targets] = self.geometry.validate_io(x, y, device)?;
        if lanes == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA TreeEnsemble: device traversal currently requires eager execution".into(),
            ));
        }
        let src = cuptr(x.data_ptr::<u8>().cast());
        let dst = cuptr(y.data_ptr_mut::<u8>().cast_const().cast());
        let table = self.table.ptr();
        let work = self.geometry.traversal_work_items(lanes);
        let key = match self.geometry.dtype() {
            DataType::Float16 => "ml_tree_ensemble_f16",
            DataType::Float32 => "ml_tree_ensemble_f32",
            DataType::Float64 => "ml_tree_ensemble_f64",
            dtype => {
                return Err(EpError::KernelFailed(format!(
                    "CUDA TreeEnsemble cannot launch for {dtype:?}; use Float16, Float32, or Float64"
                )));
            }
        };
        let function =
            self.runtime
                .nvrtc_function(key, self.geometry.cuda_hip_source(), "tree_ensemble")?;
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&src)
            .arg(&dst)
            .arg(&table)
            .arg(&lanes)
            .arg(&features)
            .arg(&targets);
        // SAFETY: the buffers are aligned, disjoint, validated and retained
        // through synchronization; parsing checked all tree/leaf references.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (work.div_ceil(128).min(65_535) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch CUDA TreeEnsemble", error))?;
        self.runtime.synchronize()
    }
}
