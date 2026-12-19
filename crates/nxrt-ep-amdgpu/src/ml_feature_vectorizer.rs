use std::{
    ffi::c_void,
    sync::{Arc, LazyLock},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::{
    FeatureWidths,
    device::{DeviceVectorization, THREADS, VECTORIZE_SOURCE},
};
use nxrt_ir::DeviceId;

use crate::hip::{HipKernel, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{VECTORIZE_SOURCE}\0"));

pub(crate) struct Vectorize {
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) widths: FeatureWidths,
}

impl Kernel for Vectorize {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "AMD GPU FeatureVectorizer: bind one Float32 output".into(),
            ));
        };
        let mut geometry =
            DeviceVectorization::from_views(&self.widths, inputs, output, self.device)?;
        if output.numel() == 0 {
            return Ok(());
        }
        let mut dst = output.data_ptr_mut::<c_void>();
        for (input, segment) in inputs.iter().zip(&mut geometry.segments) {
            let mut src = input.data_ptr::<c_void>();
            let blocks = segment.blocks();
            let mut args = [
                ptr_arg(&mut src),
                ptr_arg(&mut dst),
                ptr_arg(&mut segment.input_width),
                ptr_arg(&mut geometry.output_width),
                ptr_arg(&mut segment.output_offset),
                ptr_arg(&mut segment.capacity),
                ptr_arg(&mut segment.elements),
                ptr_arg(&mut geometry.dtype),
            ];
            // SAFETY: validated views remain borrowed through each synchronous
            // launch, and only the segment's disjoint output columns are written.
            unsafe { self.kernel.launch(blocks, THREADS, &mut args) }?;
        }
        Ok(())
    }
}
