//! Device-side casts and broadcast arithmetic for the ONNX opset-29 path.

use std::ffi::{CStr, c_void};
use std::sync::{Arc, LazyLock};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ep_ops::arithmetic::broadcast_effective_strides;
use nxrt_ir::{Attribute, DataType, DeviceId, Node, Shape, TensorLayout, broadcast_shapes};

use crate::hip::{HipKernel, overlaps, ptr_arg};

const MAX_RANK: usize = 8;
const MAX_INPUTS: usize = 3;
const THREADS: u32 = 256;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    Cast(DataType),
    Add,
    Sub,
    Mul,
    Div,
    Abs,
    Sigmoid,
    Log,
    Sqrt,
    Less,
    Equal,
    Where,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Module {
    Arithmetic,
    DeviceMath,
}

impl Module {
    pub(crate) fn source(self) -> &'static str {
        static ARITHMETIC: LazyLock<String> = LazyLock::new(|| Module::Arithmetic.build_source());
        static DEVICE_MATH: LazyLock<String> = LazyLock::new(|| Module::DeviceMath.build_source());
        match self {
            Self::Arithmetic => &ARITHMETIC,
            Self::DeviceMath => &DEVICE_MATH,
        }
    }

    pub(crate) fn entrypoint(self) -> &'static CStr {
        match self {
            Self::Arithmetic => c"pointwise",
            Self::DeviceMath => c"pointwise_math",
        }
    }
}

#[repr(u32)]
enum Kind {
    CastF64,
    CastI32,
    CastI64,
    CastF32ToF16,
    CastF16ToF32,
    AddF32,
    AddF64,
    DivF32,
    DivF64,
    DenseAddF32,
    SubF32,
    SubF64,
    AbsF32,
    AbsF64,
    SigmoidF32,
    SigmoidF64,
    LessF32,
    LessF64,
    WhereF32,
    WhereF64,
    MulF32,
    MulF64,
    LogF32,
    LogF64,
    SqrtF32,
    SqrtF64,
    EqualF32,
    EqualF64,
    AddF32LeftVector,
    AddF32RightVector,
}

fn fast_add<'a, T: PartialEq>(
    kind: &Kind,
    left: &'a [T],
    right: &'a [T],
) -> Option<(Kind, &'a [T])> {
    if !matches!(kind, Kind::AddF32) {
        return None;
    }
    if left == right {
        Some((Kind::DenseAddF32, left))
    } else if left.len() == 1 && right.len() > 1 && left.last() == right.last() {
        Some((Kind::AddF32LeftVector, right))
    } else if right.len() == 1 && left.len() > 1 && left.last() == right.last() {
        Some((Kind::AddF32RightVector, left))
    } else {
        None
    }
}

impl Module {
    fn build_source(self) -> String {
        let mut source = format!(
            "#define NXRT_POINTWISE_MAX_RANK {MAX_RANK}\n#define NXRT_POINTWISE_MAX_INPUTS {MAX_INPUTS}\n"
        );
        if self == Self::DeviceMath {
            source.push_str("#define NXRT_POINTWISE_DEVICE_MATH\n");
        }
        for (name, value) in [
            ("NXRT_CAST_F64", Kind::CastF64),
            ("NXRT_CAST_I32", Kind::CastI32),
            ("NXRT_CAST_I64", Kind::CastI64),
            ("NXRT_CAST_F32_TO_F16", Kind::CastF32ToF16),
            ("NXRT_CAST_F16_TO_F32", Kind::CastF16ToF32),
            ("NXRT_ADD_F32", Kind::AddF32),
            ("NXRT_ADD_F64", Kind::AddF64),
            ("NXRT_DIV_F32", Kind::DivF32),
            ("NXRT_DIV_F64", Kind::DivF64),
            ("NXRT_DENSE_ADD_F32", Kind::DenseAddF32),
            ("NXRT_SUB_F32", Kind::SubF32),
            ("NXRT_SUB_F64", Kind::SubF64),
            ("NXRT_ABS_F32", Kind::AbsF32),
            ("NXRT_ABS_F64", Kind::AbsF64),
            ("NXRT_SIGMOID_F32", Kind::SigmoidF32),
            ("NXRT_SIGMOID_F64", Kind::SigmoidF64),
            ("NXRT_LESS_F32", Kind::LessF32),
            ("NXRT_LESS_F64", Kind::LessF64),
            ("NXRT_WHERE_F32", Kind::WhereF32),
            ("NXRT_WHERE_F64", Kind::WhereF64),
            ("NXRT_MUL_F32", Kind::MulF32),
            ("NXRT_MUL_F64", Kind::MulF64),
            ("NXRT_LOG_F32", Kind::LogF32),
            ("NXRT_LOG_F64", Kind::LogF64),
            ("NXRT_SQRT_F32", Kind::SqrtF32),
            ("NXRT_SQRT_F64", Kind::SqrtF64),
            ("NXRT_EQUAL_F32", Kind::EqualF32),
            ("NXRT_EQUAL_F64", Kind::EqualF64),
            ("NXRT_ADD_F32_LEFT_VECTOR", Kind::AddF32LeftVector),
            ("NXRT_ADD_F32_RIGHT_VECTOR", Kind::AddF32RightVector),
        ] {
            source.push_str(&format!("#define {name} {}\n", value as u32));
        }
        source.push_str(concat!(include_str!("pointwise.hip"), "\0"));
        source
    }
}

pub(crate) fn matches(node: &Node) -> bool {
    (node.is_default_domain() && node.op_type == "Cast") || named_op(node).is_some()
}

fn named_op(node: &Node) -> Option<Op> {
    if !node.is_default_domain() {
        return None;
    }
    Some(match node.op_type.as_str() {
        "Add" => Op::Add,
        "Sub" => Op::Sub,
        "Mul" => Op::Mul,
        "Div" => Op::Div,
        "Abs" => Op::Abs,
        "Sigmoid" => Op::Sigmoid,
        "Log" => Op::Log,
        "Sqrt" => Op::Sqrt,
        "Less" => Op::Less,
        "Equal" => Op::Equal,
        "Where" => Op::Where,
        _ => return None,
    })
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU pointwise: {detail}"))
}

impl Op {
    pub(crate) fn module(self) -> Module {
        match self {
            Self::Sigmoid | Self::Log | Self::Sqrt => Module::DeviceMath,
            Self::Cast(_)
            | Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Abs
            | Self::Less
            | Self::Equal
            | Self::Where => Module::Arithmetic,
        }
    }

    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        let op = if node.is_default_domain() && node.op_type == "Cast" {
            let target = node
                .attr("to")
                .and_then(Attribute::as_int)
                .and_then(|value| i32::try_from(value).ok())
                .and_then(DataType::from_onnx);
            match target {
                Some(target @ (DataType::Float16 | DataType::Float32))
                    if node.attributes.len() == 1 =>
                {
                    Self::Cast(target)
                }
                _ => {
                    return Err(invalid(format_args!(
                        "Cast requires to=Float16 or to=Float32 with no other attributes, got {:?}; use another provider for other Cast targets or options",
                        node.attributes
                    )));
                }
            }
        } else if let Some(op) = named_op(node) {
            op
        } else {
            return Err(invalid(format_args!(
                "{} is not a supported standard pointwise operator",
                node.op_type
            )));
        };
        if opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(invalid(format_args!(
                "{} requires the standard opset-29 schema and one output; run standard opset conversion",
                node.op_type,
            )));
        }
        if node.inputs().len() != op.arity() || node.inputs().iter().any(Option::is_none) {
            return Err(invalid(format_args!(
                "{} requires {} present input(s)",
                node.op_type,
                op.arity()
            )));
        }
        if !matches!(op, Self::Cast(_)) && !node.attributes.is_empty() {
            return Err(invalid(format_args!(
                "{} does not accept attributes at opset 29",
                node.op_type
            )));
        }
        Ok(op)
    }

    fn kind(self, dtypes: &[DataType]) -> Result<(Kind, DataType)> {
        use DataType::{Bool, Float16, Float32, Float64, Int32, Int64};
        let binding = match (self, dtypes) {
            (Self::Cast(Float32), [Float64]) => (Kind::CastF64, Float32),
            (Self::Cast(Float32), [Int32]) => (Kind::CastI32, Float32),
            (Self::Cast(Float32), [Int64]) => (Kind::CastI64, Float32),
            (Self::Cast(Float32), [Float16]) => (Kind::CastF16ToF32, Float32),
            (Self::Cast(Float16), [Float32]) => (Kind::CastF32ToF16, Float16),
            (Self::Add, [Float32, Float32]) => (Kind::AddF32, Float32),
            (Self::Add, [Float64, Float64]) => (Kind::AddF64, Float64),
            (Self::Div, [Float32, Float32]) => (Kind::DivF32, Float32),
            (Self::Div, [Float64, Float64]) => (Kind::DivF64, Float64),
            (Self::Sub, [Float32, Float32]) => (Kind::SubF32, Float32),
            (Self::Sub, [Float64, Float64]) => (Kind::SubF64, Float64),
            (Self::Mul, [Float32, Float32]) => (Kind::MulF32, Float32),
            (Self::Mul, [Float64, Float64]) => (Kind::MulF64, Float64),
            (Self::Abs, [Float32]) => (Kind::AbsF32, Float32),
            (Self::Abs, [Float64]) => (Kind::AbsF64, Float64),
            (Self::Sigmoid, [Float32]) => (Kind::SigmoidF32, Float32),
            (Self::Sigmoid, [Float64]) => (Kind::SigmoidF64, Float64),
            (Self::Log, [Float32]) => (Kind::LogF32, Float32),
            (Self::Log, [Float64]) => (Kind::LogF64, Float64),
            (Self::Sqrt, [Float32]) => (Kind::SqrtF32, Float32),
            (Self::Sqrt, [Float64]) => (Kind::SqrtF64, Float64),
            (Self::Less, [Float32, Float32]) => (Kind::LessF32, Bool),
            (Self::Less, [Float64, Float64]) => (Kind::LessF64, Bool),
            (Self::Equal, [Float32, Float32]) => (Kind::EqualF32, Bool),
            (Self::Equal, [Float64, Float64]) => (Kind::EqualF64, Bool),
            (Self::Where, [Bool, Float32, Float32]) => (Kind::WhereF32, Float32),
            (Self::Where, [Bool, Float64, Float64]) => (Kind::WhereF64, Float64),
            (Self::Cast(target), _) => {
                return Err(invalid(format_args!(
                    "Cast to {target:?} does not support input types {dtypes:?}; bind Float32 for Float16 output or Float16, Float64, Int32, or Int64 for Float32 output",
                )));
            }
            (_, _) => {
                return Err(invalid(format_args!(
                    "{self:?} needs Float32 or Float64 data operands of the same dtype (and a Bool condition for Where), got {dtypes:?}",
                )));
            }
        };
        Ok(binding)
    }

    fn arity(self) -> usize {
        match self {
            Self::Cast(_) | Self::Abs | Self::Sigmoid | Self::Log | Self::Sqrt => 1,
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Less | Self::Equal => 2,
            Self::Where => 3,
        }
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
        if matches!(shapes, [a, b] if fast_add(&kind, a, b).is_some()) {
            return Ok(());
        }
        if self.arity() > 1 {
            if shapes.iter().any(|shape| shape.len() > MAX_RANK) {
                return Err(invalid(format_args!(
                    "broadcast rank exceeds {MAX_RANK}; reshape the operands or select another EP"
                )));
            }
            if let Some(concrete) = shapes
                .iter()
                .map(|shape| nxrt_ir::as_static_shape(shape))
                .collect::<Option<Vec<_>>>()
            {
                Broadcast::output_shape(&concrete.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
            }
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Default)]
struct Broadcast {
    dims: [u64; MAX_RANK],
    strides: [[u64; MAX_RANK]; MAX_INPUTS],
    rank: u64,
}

impl Broadcast {
    fn output_shape(inputs: &[&[usize]]) -> Result<Vec<usize>> {
        let [first, second, rest @ ..] = inputs else {
            return Err(invalid("broadcast requires at least two operands"));
        };
        rest.iter()
            .try_fold(broadcast_shapes(first, second)?, |shape, next| {
                Ok(broadcast_shapes(&shape, next)?)
            })
    }

    fn encode(inputs: &[&[usize]], out: &[usize]) -> Result<Self> {
        if out.len() > MAX_RANK || Self::output_shape(inputs)? != out {
            return Err(invalid(format_args!(
                "bind the broadcast output shape of {inputs:?} at rank <= {MAX_RANK}, got {out:?}"
            )));
        }
        let mut layout = Self {
            rank: out.len() as u64,
            ..Self::default()
        };
        for (dim, &extent) in layout.dims.iter_mut().zip(out) {
            *dim = extent as u64;
        }
        for (strides, input) in layout.strides.iter_mut().zip(inputs) {
            for (dst, src) in strides
                .iter_mut()
                .zip(broadcast_effective_strides(input, out)?)
            {
                *dst = src as u64;
            }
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
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if inputs.len() != self.op.arity() || inputs.iter().any(|input| !input.present) {
            return Err(invalid("bind all pointwise input operands"));
        }
        let dtypes = inputs.iter().map(|input| input.dtype).collect::<Vec<_>>();
        let (kind, dtype) = self.op.kind(&dtypes)?;
        let output = match inputs {
            [input] => input.shape.to_vec(),
            [left, right] if let Some((_, shape)) = fast_add(&kind, left.shape, right.shape) => {
                shape.to_vec()
            }
            _ => {
                let shapes = inputs.iter().map(|input| input.shape).collect::<Vec<_>>();
                let output = Broadcast::output_shape(&shapes)?;
                if output.len() > MAX_RANK {
                    return Err(invalid(format_args!(
                        "broadcast rank exceeds {MAX_RANK}; reshape the operands"
                    )));
                }
                output
            }
        };
        nxrt_ir::checked_expected_bytes(dtype, &output)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| invalid(format_args!("output {dtype:?} shape {output:?} exceeds addressable storage; reduce the dimensions")))?;
        Ok(Some(vec![output]))
    }

    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([y], [left, ..]) = (outputs, inputs) else {
            return Err(invalid("bind input operands and one output"));
        };
        let (mut kind, dtype) = match inputs {
            [left] => self.op.kind(&[left.dtype])?,
            [left, right] => self.op.kind(&[left.dtype, right.dtype])?,
            [left, right, third] => self.op.kind(&[left.dtype, right.dtype, third.dtype])?,
            _ => {
                return Err(invalid(
                    "bind the operands required by the pointwise operator",
                ));
            }
        };
        let mut layout = match inputs {
            [_] if y.shape == left.shape => Broadcast::default(),
            [_] => {
                return Err(invalid(format_args!(
                    "{:?} must preserve shape {:?}, got {:?}",
                    self.op, left.shape, y.shape
                )));
            }
            [_, right]
                if let Some((specialized, shape)) = fast_add(&kind, left.shape, right.shape)
                    && y.shape == shape =>
            {
                kind = specialized;
                let mut layout = Broadcast::default();
                layout.dims[0] = shape.last().copied().unwrap_or(1) as u64;
                layout
            }
            _ => {
                let mut shapes = [&[][..]; MAX_INPUTS];
                for (shape, input) in shapes.iter_mut().zip(inputs) {
                    *shape = input.shape;
                }
                Broadcast::encode(&shapes[..inputs.len()], y.shape)?
            }
        };
        let count = y.validate()?;
        if y.dtype != dtype || y.device != self.device || y.is_absent() || !y.is_contiguous() {
            return Err(invalid(format_args!(
                "bind a dense, present {dtype:?} output on {:?}",
                self.device
            )));
        }
        let mut dst = y.data_ptr_mut::<c_void>();
        let mut pointers = [std::ptr::null(); MAX_INPUTS];
        for (ptr, input) in pointers.iter_mut().zip(inputs) {
            input.validate()?;
            if input.device != self.device || input.is_absent() || !input.is_contiguous() {
                return Err(invalid(format_args!(
                    "bind dense, present inputs on {:?}; received {:?} storage on {:?}",
                    self.device, input.dtype, input.device,
                )));
            }
            *ptr = input.data_ptr::<c_void>();
            if count != 0 {
                let src = *ptr;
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
        let [mut a, mut b, mut c] = pointers;
        let mut count = count as u64;
        let mut kind = kind as u32;
        let blocks = count.div_ceil(u64::from(THREADS)).min(65_535) as u32;
        let mut args = [
            ptr_arg(&mut a),
            ptr_arg(&mut b),
            ptr_arg(&mut c),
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
    fn cast_to_binary16_does_not_admit_other_inputs_or_options() {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "Cast",
            vec![Some(nxrt_ir::ValueId(0))],
            vec![nxrt_ir::ValueId(1)],
        );
        node.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float16.to_onnx())),
        );
        let op = Op::parse(&node, 29).unwrap();
        assert!(op.kind(&[DataType::Float32]).is_ok());
        assert!(op.kind(&[DataType::Float64]).is_err());
        assert!(op.kind(&[DataType::Int32]).is_err());
        node.attributes.insert("saturate".into(), Attribute::Int(0));
        assert!(Op::parse(&node, 29).is_err());
    }

    #[test]
    fn broadcast_encodes_interleaved_and_scalar_expansion() {
        let layout = Broadcast::encode(&[&[2, 1, 3], &[4, 1]], &[2, 4, 3]).unwrap();
        assert_eq!(layout.rank, 3);
        assert_eq!(&layout.strides[0][..3], &[3, 0, 1]);
        assert_eq!(&layout.strides[1][..3], &[0, 1, 0]);
        let with_scalar = Broadcast::encode(&[&[2, 3], &[]], &[2, 3]).unwrap();
        assert_eq!(&with_scalar.strides[1][..2], &[0, 0]);
        assert!(Broadcast::encode(&[&[2, 1, 3], &[4, 1]], &[2, 1, 3]).is_err());
    }

    #[test]
    fn ternary_broadcast_preserves_condition_and_value_strides() {
        let layout = Broadcast::encode(&[&[2, 1], &[3], &[1]], &[2, 3]).unwrap();
        assert_eq!(&layout.strides[0][..2], &[1, 0]);
        assert_eq!(&layout.strides[1][..2], &[0, 1]);
        assert_eq!(&layout.strides[2][..2], &[0, 0]);
        assert!(Broadcast::encode(&[&[2, 2], &[3], &[1]], &[2, 3]).is_err());
        assert!(Op::Where.kind(&[DataType::Float32; 3]).is_err());
    }

    #[test]
    fn fp32_add_specializes_equal_and_trailing_vector_shapes() {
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
        assert!(matches!(
            fast_add(&Kind::AddF32, &left, &right),
            Some((Kind::AddF32RightVector, shape)) if shape == left
        ));
        assert!(matches!(
            fast_add(&Kind::AddF32, &right, &left),
            Some((Kind::AddF32LeftVector, shape)) if shape == left
        ));
        assert!(fast_add(&Kind::AddF32, &left, &[Dim::Static(1)]).is_none());
        assert!(fast_add(&Kind::AddF64, &left, &left).is_none());
        for dtype in [DataType::Float32, DataType::Float64] {
            assert!(
                Op::Add
                    .admit(&[left.to_vec(), right.to_vec()], &[dtype; 2], &layouts)
                    .is_ok()
            );
        }
    }
}
