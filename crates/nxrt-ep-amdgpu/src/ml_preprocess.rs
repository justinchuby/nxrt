//! Device-resident ONNX ML tensor preprocessing through HIPRTC.

use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_preprocess::{Operation, device::SOURCE as DEVICE_SOURCE};
use nxrt_ir::{DataType, DeviceId, Shape, TensorLayout};

use crate::hip::{HipDevice, HipKernel, ImmutableAllocation, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{DEVICE_SOURCE}\0"));

pub(crate) fn admit(
    op: &Operation,
    shapes: &[Shape],
    dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Result<()> {
    op.admit(shapes, dtypes)?;
    let ([shape], [layout]) = (shapes, layouts) else {
        return Err(EpError::KernelFailed(
            "AMD GPU ML preprocessing: supply one input layout".into(),
        ));
    };
    if layout.strides.is_some()
        && !nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
    {
        return Err(EpError::KernelFailed(
            "AMD GPU ML preprocessing requires contiguous input; materialize strided tensors before binding".into(),
        ));
    }
    Ok(())
}

pub(crate) struct Preprocess {
    device: DeviceId,
    kernel: Arc<HipKernel>,
    op: Operation,
    parameters: ImmutableAllocation,
}

impl Preprocess {
    pub(crate) fn new(
        op: Operation,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        let parameters = ImmutableAllocation::upload(hip, &op.device_parameters())?;
        Ok(Self {
            device,
            kernel,
            op,
            parameters,
        })
    }
}

impl Kernel for Preprocess {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU ML preprocessing: bind one input and one output".into(),
            ));
        };
        let mut geometry = self.op.device_geometry(x, y, self.device)?;
        if geometry.elements == 0 {
            return Ok(());
        }
        let mut src = x.data_ptr::<c_void>();
        let mut dst = y.data_ptr_mut::<c_void>();
        let mut table = self.parameters.as_ptr();
        let blocks = geometry.work_items.div_ceil(128).min(65_535) as u32;
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut table),
            ptr_arg(&mut geometry.elements),
            ptr_arg(&mut geometry.features),
            ptr_arg(&mut geometry.dtype),
        ];
        // SAFETY: binding validation covers every dense element and the buffers
        // and immutable parameters live through stream completion.
        unsafe { self.kernel.launch(blocks, 128, &mut args) }
    }
}
