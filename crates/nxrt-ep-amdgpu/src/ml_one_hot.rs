use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, LazyLock, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::one_hot_encoder::{
    check_device_unknown_category,
    device::{NumericSpec, SOURCE as DEVICE_SOURCE, launch_geometry, validate_device_io},
};
use nxrt_ir::{DataType, DeviceId, Shape, TensorLayout};

use crate::hip::{HipDevice, HipKernel, ImmutableAllocation, StatusFlag, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{DEVICE_SOURCE}\0"));

pub(crate) fn admit(shapes: &[Shape], dtypes: &[DataType], layouts: &[TensorLayout]) -> Result<()> {
    NumericSpec::validate_dtype(dtypes)?;
    let ([shape], [layout]) = (shapes, layouts) else {
        return Err(EpError::KernelFailed(
            "AMD GPU OneHotEncoder: bind one input with shape and layout metadata".into(),
        ));
    };
    if layout.strides.is_some()
        && !nxrt_ir::as_static_shape(shape).is_some_and(|shape| layout.is_contiguous(&shape))
    {
        return Err(EpError::KernelFailed(
            "AMD GPU OneHotEncoder: materialize noncontiguous input before binding".into(),
        ));
    }
    Ok(())
}

pub(crate) struct OneHot {
    device: DeviceId,
    kernel: Arc<HipKernel>,
    dictionary: ImmutableAllocation,
    status: Option<Mutex<StatusFlag>>,
    entries: u64,
    width: u64,
}

impl OneHot {
    pub(crate) fn new(
        spec: NumericSpec<'_>,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        let (entries, bytes) = spec.dictionary();
        let status = spec
            .requires_status()
            .then(|| StatusFlag::new(hip.clone()).map(Mutex::new))
            .transpose()?;
        let dictionary = ImmutableAllocation::upload(hip, &bytes)?;
        Ok(Self {
            device,
            kernel,
            dictionary,
            status,
            entries,
            width: spec.width(),
        })
    }
}

impl Kernel for OneHot {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU OneHotEncoder: bind one input and output".into(),
            ));
        };
        let mut elements = validate_device_io(input, output, self.device, self.width)?;
        if elements == 0 {
            return Ok(());
        }
        let mut src = input.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut table = self.dictionary.as_ptr();
        let mut entries = self.entries;
        let mut width = self.width;
        let mut dtype = input.dtype.to_onnx() as u32;
        let (blocks, threads) = launch_geometry(elements, width);
        let mut flag = self
            .status
            .as_ref()
            .map(|status| {
                status.lock().map_err(|_| {
                    EpError::KernelFailed(
                        "AMD GPU OneHotEncoder: status lock was poisoned; rebuild the session"
                            .into(),
                    )
                })
            })
            .transpose()?;
        let mut status = match flag.as_mut() {
            Some(flag) => flag.reset()?,
            None => ptr::null_mut(),
        };
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut table),
            ptr_arg(&mut elements),
            ptr_arg(&mut entries),
            ptr_arg(&mut width),
            ptr_arg(&mut dtype),
            ptr_arg(&mut status),
        ];
        // SAFETY: the ABI matches the shared kernel and all bounded views and
        // the immutable dictionary remain borrowed until the HIP launch completes.
        unsafe { self.kernel.launch(blocks, threads, &mut args) }?;
        match flag.as_mut() {
            Some(flag) => check_device_unknown_category(flag.is_set()?),
            None => Ok(()),
        }
    }
}
