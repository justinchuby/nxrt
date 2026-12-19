use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, Shape, TensorLayout};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const THREADS: u32 = 128;
pub(crate) const SOURCE: &str = concat!(include_str!("argmax.hip"), "\0");

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "ArgMax"
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 ArgMax: {reason}"))
}

#[derive(Clone, Copy)]
pub(crate) struct Spec {
    axis: i64,
    keepdims: bool,
    select_last: bool,
}

#[derive(Debug, PartialEq, Eq)]
struct Geometry {
    output: Vec<usize>,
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
        let mut spec = Self {
            axis: 0,
            keepdims: true,
            select_last: false,
        };
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("axis", Attribute::Int(axis)) => spec.axis = *axis,
                ("keepdims", Attribute::Int(value @ (0 | 1))) => spec.keepdims = *value == 1,
                ("select_last_index", Attribute::Int(value @ (0 | 1))) => {
                    spec.select_last = *value == 1
                }
                _ => {
                    return Err(invalid(format_args!(
                        "invalid {name}={value:?}; use integer axis and 0 or 1 for keepdims and select_last_index"
                    )));
                }
            }
        }
        Ok(spec)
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
        let axis = self.axis(shape.len())?;
        if shape[axis].as_static() == Some(0) {
            return Err(invalid("bind a nonempty reduced axis"));
        }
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

    fn geometry(self, shape: &[usize], dtype: DataType) -> Result<Geometry> {
        let axis = self.axis(shape.len())?;
        let width = shape[axis];
        if width == 0 {
            return Err(invalid("bind a nonempty reduced axis"));
        }
        let mut output = shape.to_vec();
        if self.keepdims {
            output[axis] = 1;
        } else {
            output.remove(axis);
        }
        let limit = || {
            invalid(format_args!(
                "shape {shape:?} exceeds addressable dense storage; reduce the dimensions"
            ))
        };
        nxrt_ir::checked_expected_bytes(dtype, shape)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(limit)?;
        let bytes = nxrt_ir::checked_expected_bytes(DataType::Int64, &output)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(limit)?;
        Ok(Geometry {
            output,
            slices: (bytes / size_of::<i64>()) as u64,
            width: width as u64,
            inner: nxrt_ir::checked_numel(&shape[axis + 1..]).ok_or_else(limit)? as u64,
        })
    }
}

pub(crate) struct ArgMax {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for ArgMax {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid("bind one input and one output"));
        };
        let dtype = input.dtype;
        if !matches!(dtype, DataType::Float32 | DataType::Float64)
            || output.dtype != DataType::Int64
            || input.device != self.device
            || output.device != self.device
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(invalid(format_args!(
                "bind dense Float32 or Float64 input and Int64 output on {:?}; got {dtype:?} and {:?}",
                self.device, output.dtype
            )));
        }
        input.validate()?;
        output.validate()?;
        let Geometry {
            output: shape,
            mut slices,
            mut width,
            mut inner,
        } = self.spec.geometry(input.shape, dtype)?;
        if output.shape != shape {
            return Err(invalid(format_args!(
                "bind output shaped {shape:?}, got {:?}",
                output.shape
            )));
        }
        if slices == 0 {
            return Ok(());
        }
        let mut source = input.data_ptr::<c_void>();
        let mut destination = output.data_ptr_mut::<c_void>();
        if !source.addr().is_multiple_of(dtype.byte_size())
            || !destination.addr().is_multiple_of(size_of::<i64>())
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
        let mut select_last = u32::from(self.spec.select_last);
        let mut args = [
            ptr_arg(&mut source),
            ptr_arg(&mut destination),
            ptr_arg(&mut slices),
            ptr_arg(&mut width),
            ptr_arg(&mut inner),
            ptr_arg(&mut wide),
            ptr_arg(&mut select_last),
        ];
        let blocks = slices.div_ceil(u64::from(THREADS)).min(65_535) as u32;
        // SAFETY: the validated spans are disjoint, dense, and sized for the
        // checked axis geometry; both buffers live through synchronization.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_axis_and_keepdims_preserve_slice_geometry() {
        let mut spec = Spec {
            axis: -2,
            keepdims: false,
            select_last: false,
        };
        assert_eq!(
            spec.geometry(&[2, 5, 3], DataType::Float32).unwrap(),
            Geometry {
                output: vec![2, 3],
                slices: 6,
                width: 5,
                inner: 3
            }
        );
        spec.keepdims = true;
        assert_eq!(
            spec.geometry(&[0, 5, 3], DataType::Float64).unwrap().output,
            [0, 1, 3]
        );
        assert!(spec.geometry(&[2, 0, 3], DataType::Float64).is_err());
    }
}
