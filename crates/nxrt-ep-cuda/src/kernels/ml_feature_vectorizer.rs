use std::{ffi::c_void, sync::Arc};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::{
    FeatureWidths,
    device::{DeviceVectorization, THREADS, VECTORIZE_SOURCE, read_vectorizer},
};
use nxrt_ir::{DataType, DeviceId, Node, Shape};

use crate::{
    error::driver_err,
    runtime::{CudaRuntime, cuptr},
};

pub struct VectorizeFactory(pub Arc<CudaRuntime>);

impl KernelFactory for VectorizeFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        read_vectorizer(node, opset)
            .and_then(|widths| widths.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Vectorize {
            runtime: self.0.clone(),
            widths: read_vectorizer(node, node.local_opset().unwrap_or(1))?,
        }))
    }
}

struct Vectorize {
    runtime: Arc<CudaRuntime>,
    widths: FeatureWidths,
}

impl Kernel for Vectorize {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported("CUDA FeatureVectorizer synchronizes its segment launches")
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "CUDA FeatureVectorizer: bind one Float32 output".into(),
            ));
        };
        let geometry = DeviceVectorization::from_views(
            &self.widths,
            inputs,
            output,
            DeviceId::cuda(self.runtime.ordinal()),
        )?;
        if output.numel() == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA FeatureVectorizer synchronizes its launches; execute it eagerly".into(),
            ));
        }
        let function = self.runtime.nvrtc_function(
            "ml_vectorize_features",
            VECTORIZE_SOURCE,
            "ml_vectorize_features",
        )?;
        let stream = self.runtime.stream();
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let dispatch = || -> Result<()> {
            for (input, segment) in inputs.iter().zip(&geometry.segments) {
                let src = cuptr(input.data_ptr::<u8>().cast::<c_void>());
                let mut launch = stream.launch_builder(&function);
                launch
                    .arg(&src)
                    .arg(&dst)
                    .arg(&segment.input_width)
                    .arg(&geometry.output_width)
                    .arg(&segment.output_offset)
                    .arg(&segment.capacity)
                    .arg(&segment.elements)
                    .arg(&geometry.dtype);
                // SAFETY: all views are checked before dispatch. Each launch writes
                // its disjoint output columns, and the views live through synchronization.
                unsafe {
                    launch.launch(LaunchConfig {
                        grid_dim: (segment.blocks(), 1, 1),
                        block_dim: (THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("launch CUDA FeatureVectorizer", error))?;
            }
            Ok(())
        };
        let enqueued = dispatch();
        let completion = self.runtime.synchronize();
        enqueued.and(completion)
    }
}
