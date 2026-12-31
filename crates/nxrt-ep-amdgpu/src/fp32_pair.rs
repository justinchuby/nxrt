#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use nxrt_ep_api::{EpError, Result};
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
use nxrt_ir::{DataType, Shape, TensorLayout, Value};
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};
const THREADS: u32 = 256;

pub(crate) fn unsupported(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU {op}: {reason}"))
}

pub(crate) fn check_inputs(
    op: &str,
    shapes: &[Shape],
    dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Result<()> {
    let ([lhs, rhs], [lhs_layout, rhs_layout]) = (shapes, layouts) else {
        return Err(unsupported(
            op,
            "supply shape and layout metadata for both inputs",
        ));
    };
    if dtypes != [DataType::Float32; 2] {
        return Err(unsupported(
            op,
            format!("input types {dtypes:?} are unsupported; bind two FP32 inputs"),
        ));
    }
    if lhs.is_empty() || lhs != rhs {
        return Err(unsupported(
            op,
            format!(
                "input shapes {lhs:?} and {rhs:?} must have equal, known nonzero rank and identical extents or symbols; use another provider for broadcasting"
            ),
        ));
    }
    let concrete = nxrt_ir::as_static_shape(lhs);
    if [lhs_layout, rhs_layout]
        .iter()
        .any(|layout| !nxrt_ir::LayoutConstraint::Contiguous.accepts(layout, lhs))
    {
        return Err(unsupported(
            op,
            "materialize noncontiguous inputs before binding",
        ));
    }
    if let Some(shape) = concrete {
        geometry(op, &shape)?;
    }
    Ok(())
}

pub(crate) fn check_values(op: &str, lhs: &Value, rhs: &Value) -> Result<()> {
    let (Some(lhs_shape), Some(rhs_shape)) = (lhs.tensor_shape(), rhs.tensor_shape()) else {
        return Err(unsupported(op, "supply ranked tensor metadata"));
    };
    check_inputs(
        op,
        &[lhs_shape.clone(), rhs_shape.clone()],
        &[lhs.dtype(), rhs.dtype()],
        &[lhs.layout.clone(), rhs.layout.clone()],
    )
}

fn geometry(op: &str, shape: &[usize]) -> Result<(u64, u32)> {
    let bytes = nxrt_ir::checked_expected_bytes(DataType::Float32, shape)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            unsupported(
                op,
                format!("shape {shape:?} exceeds addressable FP32 storage; split the input"),
            )
        })?;
    let elements = bytes / size_of::<f32>();
    let blocks = elements
        .div_ceil(THREADS as usize)
        .min((u32::MAX / THREADS) as usize);
    Ok((elements as u64, blocks as u32))
}

#[cfg(target_os = "linux")]
pub(crate) struct Fp32Pair {
    pub(crate) op: &'static str,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) retained: Option<(GraphApi, usize)>,
}

#[cfg(target_os = "linux")]
impl Fp32Pair {
    pub(crate) fn replay_width(&self) -> Option<usize> {
        self.retained
            .filter(|_| self.kernel.replay_supported())
            .map(|(_, width)| width)
    }

    fn check_replay_geometry(&self, shape: &[usize], elements: u64) -> Result<()> {
        if let Some((_, width)) = self.retained
            && (shape.last() != Some(&width) || elements == 0)
        {
            return Err(unsupported(
                self.op,
                format!(
                    "bind nonempty retained FP32 rows with compiled width {width}, got {shape:?}"
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Kernel for Fp32Pair {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [lhs, rhs] = inputs else {
            return Err(unsupported(self.op, "bind two inputs"));
        };
        if !lhs.present
            || !rhs.present
            || lhs.dtype != DataType::Float32
            || rhs.dtype != DataType::Float32
            || lhs.shape.is_empty()
            || lhs.shape != rhs.shape
        {
            return Err(unsupported(
                self.op,
                format!("bind equal non-scalar FP32 inputs; got {lhs:?} and {rhs:?}"),
            ));
        }
        let (elements, _) = geometry(self.op, lhs.shape)?;
        self.check_replay_geometry(lhs.shape, elements)?;
        Ok(Some(vec![lhs.shape.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.retained.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.retained.is_some() {
            return Err(unsupported(
                self.op,
                "direct execution is disabled for this retained kernel",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for Fp32Pair {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let (api, _) = self
            .retained
            .ok_or_else(|| unsupported(self.op, "ordinary execution cannot record"))?;
        InvocationGraph::for_partition(&self.kernel, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if self.retained.is_none() || !recording.is_retained() {
            return Err(unsupported(
                self.op,
                "use the certified Native retained operand route",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

#[cfg(target_os = "linux")]
impl Fp32Pair {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([lhs, rhs], [out]) = (inputs, outputs) else {
            return Err(unsupported(self.op, "bind two inputs and one output"));
        };
        if lhs.shape.is_empty() || lhs.shape != rhs.shape || lhs.shape != out.shape {
            return Err(unsupported(
                self.op,
                format!(
                    "bind equal non-scalar input and output shapes; got {:?}, {:?} and {:?}",
                    lhs.shape, rhs.shape, out.shape
                ),
            ));
        }
        let (mut elements, blocks) = geometry(self.op, out.shape)?;
        self.check_replay_geometry(out.shape, elements)?;
        lhs.validate()?;
        rhs.validate()?;
        out.validate()?;
        if [lhs, rhs].iter().any(|view| {
            view.device != self.device || view.dtype != DataType::Float32 || !view.is_contiguous()
        }) || out.device != self.device
            || out.dtype != DataType::Float32
            || !out.is_contiguous()
            || (elements != 0 && (lhs.is_absent() || rhs.is_absent() || out.is_absent()))
        {
            return Err(unsupported(
                self.op,
                format!(
                    "bind dense FP32 tensors on {:?}; received {:?}/{:?}/{:?} on {:?}/{:?}/{:?}",
                    self.device,
                    lhs.dtype,
                    rhs.dtype,
                    out.dtype,
                    lhs.device,
                    rhs.device,
                    out.device
                ),
            ));
        }
        if elements == 0 {
            return Ok(());
        }
        let mut a = lhs.data_ptr::<c_void>();
        let mut b = rhs.data_ptr::<c_void>();
        let mut y = out.data_ptr_mut::<c_void>();
        if [a, b, y]
            .iter()
            .any(|p| !p.addr().is_multiple_of(align_of::<f32>()))
        {
            return Err(unsupported(self.op, "bind naturally aligned FP32 buffers"));
        }
        if [(a, lhs.byte_size()), (b, rhs.byte_size())]
            .iter()
            .any(|(p, bytes)| overlaps(p.addr(), *bytes, y.addr(), out.byte_size()))
        {
            return Err(unsupported(
                self.op,
                "bind output storage disjoint from both inputs",
            ));
        }
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut y),
            ptr_arg(&mut elements),
        ];
        if let Some(recording) = recording {
            // SAFETY: The stock kernel ABI is unchanged. Native owns both
            // operands and the disjoint output through fence or quarantine.
            return unsafe {
                self.kernel
                    .record_graph_node(recording, self.op, blocks, THREADS, &mut args)
            };
        }
        // SAFETY: Tensor geometry, device, and disjointness were checked above;
        // these borrows last through the synchronized launch.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, SymbolId};

    #[test]
    fn dense_batch_strides_are_checked_on_both_residual_inputs() {
        let shape = vec![Dim::Symbolic(SymbolId(0)), 19.into()];
        let inputs = [shape.clone(), shape];
        let dense = TensorLayout::strided(vec![19, 1]);
        let check = |layouts: &[TensorLayout]| {
            check_inputs("Add", &inputs, &[DataType::Float32; 2], layouts)
        };
        assert!(check(&[dense.clone(), dense.clone()]).is_ok());
        let padded = TensorLayout::strided(vec![20, 1]);
        assert!(check(&[padded.clone(), dense.clone()]).is_err());
        assert!(check(&[dense, padded]).is_err());
    }

    #[test]
    fn residual_add_requires_proven_equal_fp32_shapes() {
        let shape = vec![
            Dim::Symbolic(SymbolId(0)),
            Dim::Symbolic(SymbolId(1)),
            Dim::Static(19),
        ];
        let layouts = [TensorLayout::contiguous(), TensorLayout::contiguous()];
        let fp32 = [DataType::Float32; 2];
        assert!(check_inputs("Add", &[shape.clone(), shape.clone()], &fp32, &layouts).is_ok());
        let mut unproven = shape.clone();
        unproven[1] = Dim::Symbolic(SymbolId(2));
        assert!(check_inputs("Add", &[shape.clone(), unproven], &fp32, &layouts).is_err());
        let bias = vec![Dim::Static(19)];
        assert!(check_inputs("Add", &[shape.clone(), bias], &fp32, &layouts).is_err());
        assert!(
            check_inputs(
                "Add",
                &[shape.clone(), shape],
                &[DataType::Int32; 2],
                &layouts
            )
            .is_err()
        );
    }
}
