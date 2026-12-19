//! Device-resident traversal for ONNX ML TreeEnsemble-5 through HIPRTC.

use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::tree_ensemble::device::{
    CUDA_HIP_DOUBLE_SOURCE, CUDA_HIP_FLOAT_SOURCE, CUDA_HIP_HALF_SOURCE, DeviceForest, Geometry,
};
use nxrt_ir::{DeviceId, Node};

use crate::hip::{HipDevice, HipKernel, ImmutableAllocation, ptr_arg};

pub(crate) static FLOAT_SOURCE: LazyLock<String> =
    LazyLock::new(|| format!("{CUDA_HIP_FLOAT_SOURCE}\0"));
pub(crate) static DOUBLE_SOURCE: LazyLock<String> =
    LazyLock::new(|| format!("{CUDA_HIP_DOUBLE_SOURCE}\0"));
pub(crate) static HALF_SOURCE: LazyLock<String> =
    LazyLock::new(|| format!("{CUDA_HIP_HALF_SOURCE}\0"));

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "TreeEnsemble"
}

pub(crate) fn parse(node: &Node, opset: u64) -> Result<DeviceForest> {
    if opset != 5 || !node.overload.is_empty() {
        return Err(EpError::KernelFailed(format!(
            "AMD GPU TreeEnsemble requires the standard ML operator at opset 5, got {opset}; run opset conversion"
        )));
    }
    DeviceForest::parse(node)
}

pub(crate) struct Traversal {
    device: DeviceId,
    kernel: Arc<HipKernel>,
    table: ImmutableAllocation,
    geometry: Geometry,
}

impl Traversal {
    pub(crate) fn new(
        forest: DeviceForest,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            device,
            kernel,
            table: ImmutableAllocation::upload(hip, &forest.encode()?)?,
            geometry: forest.geometry(),
        })
    }
}

impl Kernel for Traversal {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU TreeEnsemble: bind one tensor input and one output".into(),
            ));
        };
        let [mut lanes, mut features, mut targets] =
            self.geometry.validate_io(input, output, self.device)?;
        if lanes == 0 {
            return Ok(());
        }
        let mut src = input.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let mut table = self.table.as_ptr();
        let work = self.geometry.traversal_work_items(lanes);
        let blocks = work.div_ceil(128).min(65_535) as u32;
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut dst),
            ptr_arg(&mut table),
            ptr_arg(&mut lanes),
            ptr_arg(&mut features),
            ptr_arg(&mut targets),
        ];
        // SAFETY: the validated buffers and immutable program remain live
        // through the synchronous launch, and the parameters match the entry point.
        unsafe { self.kernel.launch(blocks, 128, &mut args) }
    }
}
