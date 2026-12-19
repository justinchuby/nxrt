use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Shape, TensorLayout, Value};

use crate::hip::{HipKernel, overlaps, ptr_arg};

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
    check_inputs_with(op, shapes, dtypes, layouts, false)
}

pub(crate) fn check_add_inputs(
    op: &str,
    shapes: &[Shape],
    dtypes: &[DataType],
    layouts: &[TensorLayout],
) -> Result<()> {
    check_inputs_with(op, shapes, dtypes, layouts, true)
}

fn check_inputs_with(
    op: &str,
    shapes: &[Shape],
    dtypes: &[DataType],
    layouts: &[TensorLayout],
    allow_trailing_vector: bool,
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
    let mode = if allow_trailing_vector {
        PairMode::for_add(lhs, rhs)
    } else {
        Some(PairMode::Equal)
    };
    let result = mode
        .and_then(|mode| mode.output_shape(lhs, rhs))
        .ok_or_else(|| {
            let expected = if allow_trailing_vector {
                "equal non-scalar shapes or one trailing-axis vector with a matching extent"
            } else {
                "equal non-scalar shapes"
            };
            unsupported(
                op,
                format!("cannot bind input shapes {lhs:?} and {rhs:?}; use {expected}"),
            )
        })?;
    if [(lhs, lhs_layout), (rhs, rhs_layout)]
        .iter()
        .any(|(shape, layout)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape)
                    .as_ref()
                    .is_some_and(|shape| layout.is_contiguous(shape))
        })
    {
        return Err(unsupported(
            op,
            "materialize noncontiguous inputs before binding",
        ));
    }
    if let Some(shape) = nxrt_ir::as_static_shape(result) {
        geometry(op, &shape)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PairMode {
    Equal,
    LeftVector,
    RightVector,
}

impl PairMode {
    pub(crate) fn for_add<T: PartialEq>(lhs: &[T], rhs: &[T]) -> Option<Self> {
        [Self::Equal, Self::LeftVector, Self::RightVector]
            .into_iter()
            .find(|mode| mode.output_shape(lhs, rhs).is_some())
    }

    fn output_shape<'a, T: PartialEq>(self, lhs: &'a [T], rhs: &'a [T]) -> Option<&'a [T]> {
        match self {
            Self::Equal if !lhs.is_empty() && lhs == rhs => Some(lhs),
            Self::LeftVector if lhs.len() == 1 && rhs.len() > 1 && lhs.last() == rhs.last() => {
                Some(rhs)
            }
            Self::RightVector if rhs.len() == 1 && lhs.len() > 1 && lhs.last() == rhs.last() => {
                Some(lhs)
            }
            _ => None,
        }
    }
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

pub(crate) struct Fp32Pair {
    pub(crate) op: &'static str,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) mode: PairMode,
}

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
        {
            return Err(unsupported(
                self.op,
                format!("bind two present FP32 inputs; got {lhs:?} and {rhs:?}"),
            ));
        }
        let shape = self.mode.output_shape(lhs.shape, rhs.shape).ok_or_else(|| {
            unsupported(self.op, format!("shapes {:?} and {:?} do not match compiled {:?} operands; rebind compatible FP32 inputs", lhs.shape, rhs.shape, self.mode))
        })?;
        geometry(self.op, shape)?;
        Ok(Some(vec![shape.to_vec()]))
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([lhs, rhs], [out]) = (inputs, outputs) else {
            return Err(unsupported(self.op, "bind two inputs and one output"));
        };
        if self.mode.output_shape(lhs.shape, rhs.shape) != Some(out.shape) {
            return Err(unsupported(
                self.op,
                format!(
                    "bind input and output shapes for compiled {:?} operands; got {:?}, {:?} and {:?}",
                    self.mode, lhs.shape, rhs.shape, out.shape
                ),
            ));
        }
        let (mut elements, blocks) = geometry(self.op, out.shape)?;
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
        // SAFETY: Tensor geometry, device, and disjointness were checked above;
        // these borrows last through the synchronized launch.
        unsafe {
            if self.mode == PairMode::Equal {
                self.kernel.launch(blocks, THREADS, &mut args)
            } else {
                let mut width = *out.shape.last().expect("non-scalar output") as u64;
                let mut vector_on_left = i32::from(self.mode == PairMode::LeftVector);
                let [a, b, y, n] = args;
                self.kernel.launch(
                    blocks,
                    THREADS,
                    &mut [
                        a,
                        b,
                        y,
                        n,
                        ptr_arg(&mut width),
                        ptr_arg(&mut vector_on_left),
                    ],
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, SymbolId};

    #[test]
    fn fp32_pair_requires_proven_equal_shapes() {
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

    #[test]
    fn add_admits_only_proven_equal_or_trailing_vector_shapes() {
        let x = vec![
            Dim::Symbolic(SymbolId(0)),
            Dim::Symbolic(SymbolId(1)),
            Dim::Static(19),
        ];
        let vector = vec![Dim::Static(19)];
        let layouts = [TensorLayout::contiguous(), TensorLayout::contiguous()];
        let fp32 = [DataType::Float32; 2];
        for (lhs, rhs, mode) in [
            (&x, &vector, PairMode::RightVector),
            (&vector, &x, PairMode::LeftVector),
        ] {
            assert_eq!(PairMode::for_add(lhs, rhs), Some(mode));
            assert_eq!(mode.output_shape(lhs, rhs), Some(x.as_slice()));
            assert!(check_add_inputs("Add", &[lhs.clone(), rhs.clone()], &fp32, &layouts).is_ok());
        }
        for bias in [
            vec![Dim::Static(1)],
            vec![Dim::Static(1), Dim::Static(19)],
            vec![Dim::Symbolic(SymbolId(2))],
            vec![],
        ] {
            assert!(check_add_inputs("Add", &[x.clone(), bias], &fp32, &layouts).is_err());
        }
        let concrete = [2, 0, 19];
        assert_eq!(
            PairMode::RightVector.output_shape(&concrete, &[19]),
            Some(concrete.as_slice())
        );
        assert_eq!(geometry("Add", &concrete).unwrap(), (0, 0));
    }
}
