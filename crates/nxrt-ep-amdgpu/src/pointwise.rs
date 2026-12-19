//! Device-side casts and broadcast arithmetic for the ONNX opset-29 path.

use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::arithmetic::broadcast_effective_strides;
use nxrt_ir::{Attribute, DataType, DeviceId, Node, Shape, TensorLayout, broadcast_shapes};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const MAX_RANK: usize = 8;
const THREADS: u32 = 256;

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Cast,
    Add,
    Div,
}

#[repr(u32)]
enum Kind {
    CastF64,
    CastI32,
    CastI64,
    AddF32,
    AddF64,
    DivF32,
    DivF64,
    DenseAddF32,
}

fn dense_add<T: PartialEq>(kind: &Kind, left: &[T], right: &[T]) -> bool {
    matches!(kind, Kind::AddF32) && left == right
}

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| {
    let mut source = format!("#define NXRT_POINTWISE_MAX_RANK {MAX_RANK}\n");
    for (name, value) in [
        ("NXRT_CAST_F64", Kind::CastF64),
        ("NXRT_CAST_I32", Kind::CastI32),
        ("NXRT_CAST_I64", Kind::CastI64),
        ("NXRT_ADD_F32", Kind::AddF32),
        ("NXRT_ADD_F64", Kind::AddF64),
        ("NXRT_DIV_F32", Kind::DivF32),
        ("NXRT_DIV_F64", Kind::DivF64),
        ("NXRT_DENSE_ADD_F32", Kind::DenseAddF32),
    ] {
        source.push_str(&format!("#define {name} {}\n", value as u32));
    }
    source.push_str(concat!(include_str!("pointwise.hip"), "\0"));
    source
});

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "Cast" | "Add" | "Div")
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU pointwise: {detail}"))
}

impl Op {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(invalid(format_args!(
                "{} requires the standard opset-29 schema and one output; run standard opset conversion",
                node.op_type,
            )));
        }
        match node.op_type.as_str() {
            "Cast" if matches!(node.inputs(), [Some(_)]) => {
                if node.attr("to").and_then(Attribute::as_int)
                    != Some(i64::from(DataType::Float32.to_onnx()))
                    || node.attributes.keys().any(|key| key != "to")
                {
                    return Err(invalid(
                        "Cast only supports to=Float32 with no other attributes",
                    ));
                }
                Ok(Self::Cast)
            }
            "Add" | "Div"
                if matches!(node.inputs(), [Some(_), Some(_)]) && node.attributes.is_empty() =>
            {
                Ok(if node.op_type == "Add" {
                    Self::Add
                } else {
                    Self::Div
                })
            }
            _ => Err(invalid(format_args!(
                "bind the required inputs with standard {} attributes",
                node.op_type
            ))),
        }
    }

    fn kind(self, dtypes: &[DataType]) -> Result<(Kind, DataType)> {
        use DataType::{Float32, Float64, Int32, Int64};
        let binding = match (self, dtypes) {
            (Self::Cast, [Float64]) => (Kind::CastF64, Float32),
            (Self::Cast, [Int32]) => (Kind::CastI32, Float32),
            (Self::Cast, [Int64]) => (Kind::CastI64, Float32),
            (Self::Add, [Float32, Float32]) => (Kind::AddF32, Float32),
            (Self::Add, [Float64, Float64]) => (Kind::AddF64, Float64),
            (Self::Div, [Float32, Float32]) => (Kind::DivF32, Float32),
            (Self::Div, [Float64, Float64]) => (Kind::DivF64, Float64),
            (Self::Cast, _) => {
                return Err(invalid(format_args!(
                    "Cast to Float32 needs one Float64, Int32, or Int64 input, got {dtypes:?}",
                )));
            }
            (_, _) => {
                return Err(invalid(format_args!(
                    "Add and Div require two inputs of the same Float32 or Float64 dtype, got {dtypes:?}",
                )));
            }
        };
        Ok(binding)
    }

    fn arity(self) -> usize {
        if matches!(self, Self::Cast) { 1 } else { 2 }
    }

    pub(crate) fn admit(
        self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let (kind, _) = self.kind(dtypes)?;
        if shapes.len() != self.arity() || layouts.len() != self.arity() {
            return Err(invalid("supply shape and layout metadata for each input"));
        }
        for (shape, layout) in shapes.iter().zip(layouts) {
            if layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape).is_some_and(|s| layout.is_contiguous(&s))
            {
                return Err(invalid("materialize noncontiguous inputs before binding"));
            }
        }
        if let [a, b] = shapes {
            if dense_add(&kind, a, b) {
                return Ok(());
            }
            if a.len().max(b.len()) > MAX_RANK {
                return Err(invalid(format_args!(
                    "broadcast rank exceeds {MAX_RANK}; reshape the operands or select another EP"
                )));
            }
            if let (Some(a), Some(b)) = (nxrt_ir::as_static_shape(a), nxrt_ir::as_static_shape(b)) {
                broadcast_shapes(&a, &b)?;
            }
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Default)]
struct Broadcast {
    dims: [u64; MAX_RANK],
    left: [u64; MAX_RANK],
    right: [u64; MAX_RANK],
    rank: u64,
}

impl Broadcast {
    fn encode(left: &[usize], right: &[usize], out: &[usize]) -> Result<Self> {
        if out.len() > MAX_RANK || broadcast_shapes(left, right)? != out {
            return Err(invalid(format_args!(
                "bind the broadcast output shape of {left:?} and {right:?} at rank <= {MAX_RANK}, got {out:?}"
            )));
        }
        let lhs = broadcast_effective_strides(left, out)?;
        let rhs = broadcast_effective_strides(right, out)?;
        let mut layout = Self {
            rank: out.len() as u64,
            ..Self::default()
        };
        for (axis, &dimension) in out.iter().enumerate() {
            layout.dims[axis] = dimension as u64;
            layout.left[axis] = lhs[axis] as u64;
            layout.right[axis] = rhs[axis] as u64;
        }
        Ok(layout)
    }
}

pub(crate) struct Pointwise {
    pub(crate) op: Op,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
}

impl Kernel for Pointwise {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([y], [left, ..]) = (outputs, inputs) else {
            return Err(invalid("bind input operands and one output"));
        };
        let (mut kind, dtype, right) = match inputs {
            [left] => {
                let (kind, dtype) = self.op.kind(&[left.dtype])?;
                (kind, dtype, None)
            }
            [left, right] => {
                let (kind, dtype) = self.op.kind(&[left.dtype, right.dtype])?;
                (kind, dtype, Some(right))
            }
            _ => return Err(invalid("bind one input for Cast or two for Add and Div")),
        };
        let mut layout = if let Some(right) = right {
            if dense_add(&kind, left.shape, right.shape) && y.shape == left.shape {
                kind = Kind::DenseAddF32;
                Broadcast::default()
            } else {
                Broadcast::encode(left.shape, right.shape, y.shape)?
            }
        } else if left.shape == y.shape {
            Broadcast::default()
        } else {
            return Err(invalid(format_args!(
                "Cast must preserve shape {:?}, got {:?}",
                left.shape, y.shape
            )));
        };
        let count = y.validate()?;
        if y.dtype != dtype || y.device != self.device || y.is_absent() || !y.is_contiguous() {
            return Err(invalid(format_args!(
                "bind a dense, present {dtype:?} output on {:?}",
                self.device
            )));
        }
        let mut dst = y.data_ptr_mut::<c_void>();
        for input in inputs {
            input.validate()?;
            if input.device != self.device || input.is_absent() || !input.is_contiguous() {
                return Err(invalid(format_args!(
                    "bind dense, present inputs on {:?}; received {:?} storage on {:?}",
                    self.device, input.dtype, input.device,
                )));
            }
            if count != 0 {
                let src = input.data_ptr::<c_void>();
                if !src.addr().is_multiple_of(input.dtype.byte_size())
                    || !dst.addr().is_multiple_of(dtype.byte_size())
                    || overlaps(src.addr(), input.byte_size(), dst.addr(), y.byte_size())
                {
                    return Err(invalid(
                        "bind element-aligned input and output buffers with no overlap",
                    ));
                }
            }
        }
        if count == 0 {
            return Ok(());
        }
        let mut a = left.data_ptr::<c_void>();
        let mut b = right.map_or(std::ptr::null(), |view| view.data_ptr::<c_void>());
        let mut count = count as u64;
        let mut kind = kind as u32;
        let blocks = count.div_ceil(u64::from(THREADS)).min(65_535) as u32;
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut dst),
            ptr_arg(&mut count),
            ptr_arg(&mut kind),
            ptr_arg(&mut layout),
        ];
        // SAFETY: element sizes, dense extents, broadcast strides and disjoint
        // device buffers were validated; launch borrows all storage until completion.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_encodes_interleaved_and_scalar_expansion() {
        let layout = Broadcast::encode(&[2, 1, 3], &[4, 1], &[2, 4, 3]).unwrap();
        assert_eq!(layout.rank, 3);
        assert_eq!(&layout.left[..3], &[3, 0, 1]);
        assert_eq!(&layout.right[..3], &[0, 1, 0]);
        let with_scalar = Broadcast::encode(&[2, 3], &[], &[2, 3]).unwrap();
        assert_eq!(&with_scalar.right[..2], &[0, 0]);
        assert!(Broadcast::encode(&[2, 1, 3], &[4, 1], &[2, 1, 3]).is_err());
    }

    #[test]
    fn flat_add_requires_equal_fp32_shapes_and_preserves_generic_routes() {
        use nxrt_ir::{Dim, SymbolId};

        let lhs = vec![Dim::Symbolic(SymbolId(0)); MAX_RANK + 1];
        let layouts = [TensorLayout::contiguous(), TensorLayout::contiguous()];
        assert!(
            Op::Add
                .admit(
                    &[lhs.clone(), lhs.clone()],
                    &[DataType::Float32; 2],
                    &layouts
                )
                .is_ok()
        );
        assert!(
            Op::Add
                .admit(&[lhs.clone(), lhs], &[DataType::Float64; 2], &layouts)
                .is_err()
        );
        let left = [Dim::Static(2), Dim::Static(3)];
        let right = [Dim::Static(3)];
        assert!(!dense_add(&Kind::AddF32, &left, &right));
        assert!(!dense_add(&Kind::AddF64, &left, &left));
        for dtype in [DataType::Float32, DataType::Float64] {
            assert!(
                Op::Add
                    .admit(&[left.to_vec(), right.to_vec()], &[dtype; 2], &layouts)
                    .is_ok()
            );
        }
    }
}
