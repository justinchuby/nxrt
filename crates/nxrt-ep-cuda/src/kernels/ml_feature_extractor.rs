use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::device::{
    DeviceExtraction, EXTRACT_SOURCE, THREADS, admit_device_extractor, check_extractor,
};
use nxrt_ir::{DataType, DeviceId, Node, Shape};

use super::status_flag::StatusFlag;
use crate::{
    error::driver_err,
    runtime::{CudaRuntime, cuptr},
};

pub struct ExtractFactory(pub Arc<CudaRuntime>);

impl KernelFactory for ExtractFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        admit_device_extractor(node, opset, shapes, dtypes)
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        check_extractor(node, node.local_opset().unwrap_or(1))?;
        Ok(Box::new(Extract {
            runtime: self.0.clone(),
            status: StatusFlag::new(&self.0)?,
        }))
    }
}

struct Extract {
    runtime: Arc<CudaRuntime>,
    status: StatusFlag,
}

impl Kernel for Extract {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "CUDA ArrayFeatureExtractor checks indices with synchronous status readback",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA ArrayFeatureExtractor: bind data, indices, and one output".into(),
            ));
        };
        let geometry = DeviceExtraction::from_views(
            data,
            indices,
            output,
            DeviceId::cuda(self.runtime.ordinal()),
        )?;
        if geometry.selected == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed("CUDA ArrayFeatureExtractor checks indices with synchronous status readback; execute it eagerly".into()));
        }
        let src = cuptr(data.data_ptr::<u8>().cast::<c_void>());
        let ids = cuptr(indices.data_ptr::<i64>().cast::<c_void>());
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let function = self.runtime.nvrtc_function(
            "ml_extract_features",
            EXTRACT_SOURCE,
            "ml_extract_features",
        )?;
        let stream = self.runtime.stream();
        let invalid =
            self.status
                .detect(&self.runtime, "CUDA ArrayFeatureExtractor", |status| {
                    let mut launch = stream.launch_builder(&function);
                    launch
                        .arg(&src)
                        .arg(&ids)
                        .arg(&dst)
                        .arg(&geometry.features)
                        .arg(&geometry.selected)
                        .arg(&geometry.output_elements)
                        .arg(&geometry.word_bytes)
                        .arg(&status);
                    // SAFETY: the checked views match the ABI, the kernel checks indices
                    // before loading data, and the flag remains borrowed through synchronization.
                    unsafe {
                        launch.launch(LaunchConfig {
                            grid_dim: (geometry.blocks(), 1, 1),
                            block_dim: (THREADS, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(|error| driver_err("launch CUDA ArrayFeatureExtractor", error))?;
                    Ok(())
                })?;
        geometry.check_status(invalid)
    }
}
