use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ep_ops::one_hot_encoder::{
    check_device_unknown_category,
    device::{NumericSpec, SOURCE, launch_geometry, validate_device_io},
};
use nxrt_ir::{DataType, DeviceId, Node, Shape};
use nxrt_memory_api::MemoryRole;

use crate::error::driver_err;
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

pub struct OneHotFactory(pub Arc<CudaRuntime>);

impl KernelFactory for OneHotFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        NumericSpec::parse(node, opset)
            .and_then(|_| NumericSpec::validate_dtype(dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = NumericSpec::parse(node, node.local_opset().unwrap_or(1))?;
        let (entries, bytes) = spec.dictionary();
        let dictionary = NativeDeviceAllocation::allocate(
            &self.0,
            bytes.len(),
            MemoryRole::Workspace { step_scoped: false },
        )?;
        // SAFETY: the owned device allocation covers the full immutable table.
        unsafe { self.0.htod(&bytes, dictionary.ptr()) }?;
        let status = spec
            .requires_status()
            .then(|| {
                NativeDeviceAllocation::allocate(
                    &self.0,
                    size_of::<u32>(),
                    MemoryRole::Workspace { step_scoped: false },
                )
                .map(Mutex::new)
            })
            .transpose()?;
        Ok(Box::new(OneHot {
            runtime: self.0.clone(),
            dictionary,
            status,
            entries,
            width: spec.width(),
        }))
    }
}

struct OneHot {
    runtime: Arc<CudaRuntime>,
    dictionary: NativeDeviceAllocation,
    status: Option<Mutex<NativeDeviceAllocation>>,
    entries: u64,
    width: u64,
}

impl Kernel for OneHot {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::unsupported(
            "CUDA OneHotEncoder uses a synchronized device lookup; run it eagerly",
        )
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "CUDA OneHotEncoder: bind one input and output".into(),
            ));
        };
        let elements = validate_device_io(
            input,
            output,
            DeviceId::cuda(self.runtime.ordinal()),
            self.width,
        )?;
        if elements == 0 {
            return Ok(());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "CUDA OneHotEncoder uses a synchronized device lookup; run it eagerly".into(),
            ));
        }
        let src = cuptr(input.data_ptr::<u8>().cast::<c_void>());
        let dst = cuptr(output.data_ptr_mut::<u8>().cast_const().cast::<c_void>());
        let table = self.dictionary.ptr();
        let dtype = input.dtype.to_onnx() as u32;
        let (blocks, threads) = launch_geometry(elements, self.width);
        let function = self
            .runtime
            .nvrtc_function("ml_one_hot", SOURCE, "ml_one_hot")?;
        let flag = self
            .status
            .as_ref()
            .map(|status| {
                status.lock().map_err(|_| {
                    EpError::KernelFailed(
                        "CUDA OneHotEncoder: status lock was poisoned; rebuild the session".into(),
                    )
                })
            })
            .transpose()?;
        let mut status_bytes = [0; size_of::<u32>()];
        let status = flag.as_ref().map_or(0, |flag| flag.ptr());
        if flag.is_some() {
            // SAFETY: the locked allocation is live, exclusive, and exactly one u32.
            unsafe { self.runtime.htod(&status_bytes, status) }?;
        }
        let stream = self.runtime.stream();
        let mut launch = stream.launch_builder(&function);
        launch
            .arg(&src)
            .arg(&dst)
            .arg(&table)
            .arg(&elements)
            .arg(&self.entries)
            .arg(&self.width)
            .arg(&dtype)
            .arg(&status);
        // SAFETY: the ABI matches the shared kernel and the validated disjoint views
        // and immutable dictionary remain borrowed through synchronization.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch CUDA OneHotEncoder", error))?;
        self.runtime.synchronize()?;
        if flag.is_some() {
            // SAFETY: synchronization completed, and the locked flag remains live.
            unsafe { self.runtime.dtoh(&mut status_bytes, status) }?;
        }
        check_device_unknown_category(u32::from_ne_bytes(status_bytes) != 0)
    }
}
