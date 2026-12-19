//! Portable geometry and CUDA/HIP source for device-resident ONNX Gather.

use nxrt_ep_api::{EpError, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

pub const SOURCE: &str = include_str!("gather.h");
pub const THREADS: u32 = 256;

pub fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Gather"
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("device Gather: {reason}"))
}

pub struct Spec {
    axis: i64,
}

impl Spec {
    pub fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || !(1..=29).contains(&opset)
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node.attributes.keys().any(|name| name != "axis")
        {
            return Err(invalid(
                "use the standard Gather schema with a data tensor, indices and one output",
            ));
        }
        let axis = match node.attr("axis") {
            None => 0,
            Some(value) => value
                .as_int()
                .ok_or_else(|| invalid("set axis as an INT attribute"))?,
        };
        Ok(Self { axis })
    }

    fn axis(&self, rank: usize) -> Result<usize> {
        nxrt_ir::try_resolve_axis(self.axis, rank).ok_or_else(|| {
            invalid(format_args!(
                "axis {} is out of range for data rank {rank}",
                self.axis
            ))
        })
    }

    fn check_dtypes(data: DataType, indices: DataType) -> Result<()> {
        if !matches!(data.bit_size(), 16 | 32 | 64)
            || matches!(data, DataType::Undefined | DataType::String)
            || !matches!(indices, DataType::Int32 | DataType::Int64)
        {
            return Err(invalid(format_args!(
                "bind fixed-width 16-, 32-, or 64-bit data and signed Int32 or Int64 indices, got {data:?} and {indices:?}"
            )));
        }
        Ok(())
    }

    pub fn admit(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let ([data, _], [data_dtype, index_dtype], [_, _]) = (shapes, dtypes, layouts) else {
            return Err(invalid(
                "bind types, shapes and layouts for data and indices",
            ));
        };
        self.axis(data.len())?;
        Self::check_dtypes(*data_dtype, *index_dtype)?;
        if shapes.iter().zip(layouts).any(|(shape, layout)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape)
                    .is_some_and(|shape| layout.is_contiguous(&shape))
        }) {
            return Err(invalid(
                "materialize noncontiguous data and indices before binding",
            ));
        }
        Ok(())
    }

    pub fn bind(
        &self,
        data: &TensorView<'_>,
        indices: &TensorView<'_>,
        output: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<Geometry> {
        Self::check_dtypes(data.dtype, indices.dtype)?;
        let axis = self.axis(data.shape.len())?;
        let mut shape = data.shape[..axis].to_vec();
        shape.extend_from_slice(indices.shape);
        shape.extend_from_slice(&data.shape[axis + 1..]);
        if output.shape != shape {
            return Err(invalid(format_args!(
                "bind output shape {shape:?}, got {:?}",
                output.shape
            )));
        }
        crate::dense_device::validate_bindings(
            "Gather", data, output, device, data.dtype, data.dtype,
        )?;
        let selected = crate::dense_device::validate_bindings(
            "Gather",
            indices,
            output,
            device,
            indices.dtype,
            data.dtype,
        )?;
        let extent = data.shape[axis];
        if extent > i64::MAX as usize {
            return Err(invalid(
                "reduce the indexed extent to fit signed Int64 indices",
            ));
        }
        let inner = nxrt_ir::checked_numel(&data.shape[axis + 1..])
            .ok_or_else(|| invalid("reduce the size of the indexed slice"))?;
        let elements = nxrt_ir::checked_numel(&shape)
            .ok_or_else(|| invalid("reduce the Gather output element count"))?;
        Ok(Geometry {
            extent: extent as u64,
            inner: inner as u64,
            selected: selected as u64,
            elements: elements as u64,
            data_bytes: data.dtype.byte_size() as u32,
            index_bytes: indices.dtype.byte_size() as u32,
        })
    }
}

pub struct Geometry {
    pub extent: u64,
    pub inner: u64,
    pub selected: u64,
    pub elements: u64,
    pub data_bytes: u32,
    pub index_bytes: u32,
}

impl Geometry {
    pub fn blocks(&self) -> u32 {
        self.elements
            .max(self.selected)
            .div_ceil(u64::from(THREADS))
            .min(65_535) as u32
    }

    pub fn check_status(&self, invalid_index: bool) -> Result<()> {
        if invalid_index {
            return Err(invalid(format_args!(
                "an index is out of range for axis dim {}; supply an index within the table",
                self.extent
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Owned;

    #[test]
    fn gather_validates_rank_expansion_and_checks_indices_for_empty_output() {
        let spec = Spec { axis: -2 };
        let x = Owned::i64(&[2, 3, 2], &[0; 12]);
        let indices = Owned::i32(&[2, 2], &[0, -1, 0, 1]);
        let mut y = Owned::i64(&[2, 2, 2, 2], &[0; 16]);
        let device = x.view().device;
        let geometry = spec
            .bind(&x.view(), &indices.view(), &mut y.view_mut(), device)
            .unwrap();
        assert_eq!(
            (
                geometry.extent,
                geometry.inner,
                geometry.selected,
                geometry.elements
            ),
            (3, 2, 4, 16)
        );
        let mut wrong = Owned::i64(&[2, 4, 2], &[0; 16]);
        assert!(
            spec.bind(&x.view(), &indices.view(), &mut wrong.view_mut(), device)
                .err()
                .unwrap()
                .to_string()
                .contains("[2, 2, 2, 2]")
        );

        let x = Owned::i64(&[0, 3, 2], &[]);
        let mut y = Owned::i64(&[0, 2, 2, 2], &[]);
        let geometry = spec
            .bind(&x.view(), &indices.view(), &mut y.view_mut(), device)
            .unwrap();
        assert_eq!(geometry.elements, 0);
        assert_ne!(geometry.blocks(), 0, "indices still need device validation");
    }
}
