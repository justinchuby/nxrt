use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 128;
pub(crate) const SOURCE: &str = concat!(include_str!("softmax.hip"), "\0");

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Softmax"
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 Softmax: {reason}"))
}

#[derive(Clone, Copy)]
pub(crate) struct Spec {
    axis: i64,
}

#[derive(Debug, PartialEq, Eq)]
struct Geometry {
    slices: u64,
    width: u64,
    inner: u64,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(invalid(
                "use the standard opset-29 schema with one input and output",
            ));
        }
        let axis = match node.attributes.len() {
            0 => -1,
            1 => match node.attr("axis") {
                Some(Attribute::Int(axis)) => *axis,
                _ => {
                    return Err(invalid(
                        "supply an integer axis or omit it for the last axis",
                    ));
                }
            },
            _ => return Err(invalid("supply only the standard integer axis attribute")),
        };
        Ok(Self { axis })
    }

    fn axis(self, rank: usize) -> Result<usize> {
        nxrt_ir::try_resolve_axis(self.axis, rank).ok_or_else(|| {
            invalid(format_args!(
                "axis {} is invalid for rank {rank}; bind rank >= 1 with axis in [-rank, rank)",
                self.axis
            ))
        })
    }

    pub(crate) fn admit(
        self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let ([shape], [dtype @ (DataType::Float32 | DataType::Float64)], [layout]) =
            (shapes, dtypes, layouts)
        else {
            return Err(invalid(format_args!(
                "bind one dense Float32 or Float64 input, got {dtypes:?} with shapes {shapes:?}"
            )));
        };
        self.axis(shape.len())?;
        let concrete = nxrt_ir::as_static_shape(shape);
        if layout.strides.is_some()
            && !concrete
                .as_ref()
                .is_some_and(|shape| layout.is_contiguous(shape))
        {
            return Err(invalid("materialize noncontiguous input before binding"));
        }
        if let Some(shape) = concrete {
            self.geometry(&shape, *dtype)?;
        }
        Ok(())
    }

    fn geometry(self, shape: &[usize], dtype: DataType) -> Result<Option<Geometry>> {
        let axis = self.axis(shape.len())?;
        if shape.contains(&0) {
            return Ok(None);
        }
        let limit = || {
            invalid(format_args!(
                "{dtype:?} shape {shape:?} exceeds addressable dense storage; reduce the dimensions"
            ))
        };
        let width = shape[axis];
        let bytes = nxrt_ir::checked_expected_bytes(dtype, shape)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(limit)?;
        Ok(Some(Geometry {
            slices: (bytes / dtype.byte_size() / width) as u64,
            width: width as u64,
            inner: nxrt_ir::checked_numel(&shape[axis + 1..]).ok_or_else(limit)? as u64,
        }))
    }
}

pub(crate) struct Softmax {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for Softmax {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid("bind one input and one output"));
        };
        let dtype = input.dtype;
        if !matches!(dtype, DataType::Float32 | DataType::Float64)
            || output.dtype != dtype
            || input.shape != output.shape
            || input.device != self.device
            || output.device != self.device
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(invalid(format_args!(
                "bind dense Float32 or Float64 input and matching output on {:?}; got {:?} {:?} and {:?} {:?}",
                self.device, dtype, input.shape, output.dtype, output.shape
            )));
        }
        input.validate()?;
        output.validate()?;
        let Some(Geometry {
            mut slices,
            mut width,
            mut inner,
        }) = self.spec.geometry(input.shape, dtype)?
        else {
            return Ok(());
        };
        let mut source = input.data_ptr::<c_void>();
        let mut destination = output.data_ptr_mut::<c_void>();
        if !source.addr().is_multiple_of(dtype.byte_size())
            || !destination.addr().is_multiple_of(dtype.byte_size())
            || overlaps(
                source.addr(),
                input.byte_size(),
                destination.addr(),
                output.byte_size(),
            )
        {
            return Err(invalid(
                "bind disjoint element-aligned input and output storage",
            ));
        }
        let mut wide = u32::from(dtype == DataType::Float64);
        let mut args = [
            ptr_arg(&mut source),
            ptr_arg(&mut destination),
            ptr_arg(&mut slices),
            ptr_arg(&mut width),
            ptr_arg(&mut inner),
            ptr_arg(&mut wide),
        ];
        let blocks = slices.min(65_535) as u32;
        let shared = THREADS * dtype.byte_size() as u32;
        // SAFETY: the validated spans are disjoint, live through the synchronous
        // launch, and sized for the same axis geometry as the HIP arguments.
        unsafe {
            self.kernel
                .launch_with_shared(blocks, THREADS, shared, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_geometry_preserves_strided_slices_and_empty_shapes() {
        let spec = Spec { axis: -2 };
        assert_eq!(
            spec.geometry(&[2, 257, 3], DataType::Float64).unwrap(),
            Some(Geometry {
                slices: 6,
                width: 257,
                inner: 3
            })
        );
        assert_eq!(spec.geometry(&[2, 0, 3], DataType::Float32).unwrap(), None);
        assert!(spec.geometry(&[3], DataType::Float64).is_err());
        assert!(spec.geometry(&[usize::MAX, 2], DataType::Float64).is_err());
    }
}
