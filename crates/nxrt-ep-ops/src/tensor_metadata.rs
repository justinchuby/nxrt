//! Host implementations of ONNX queries that read tensor descriptors, not elements.

use nxrt_ep_api::kernel::check_arity;
use nxrt_ep_api::tensor::host::{validate_host_output, write_dense_bytes};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node,
    shape_transform::{element_count, is_descriptor_query, shape_axes, shape_bounds},
};

pub struct ShapeFactory;

impl KernelFactory for ShapeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TensorMetadataQuery::shape(node)?))
    }
}

pub struct SizeFactory;

impl KernelFactory for SizeFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TensorMetadataQuery::Size))
    }
}

#[derive(Clone, Copy)]
pub enum TensorMetadataQuery {
    Shape { start: i64, end: Option<i64> },
    Size,
}

impl TensorMetadataQuery {
    pub fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !is_descriptor_query(node, opset) {
            return None;
        }
        match node.op_type.as_str() {
            "Shape" => Self::shape(node).ok(),
            "Size" => Some(Self::Size),
            _ => None,
        }
    }

    fn shape(node: &Node) -> Result<Self> {
        let (start, end) = shape_bounds(node).map_err(EpError::KernelFailed)?;
        Ok(Self::Shape { start, end })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Shape { .. } => "Shape",
            Self::Size => "Size",
        }
    }
}

impl Kernel for TensorMetadataQuery {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.name();
        check_arity(op, inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        input.validate()?;
        validate_host_output(op, output)?;
        if output.dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "{op}: output must be Int64, got {:?}; allocate the output as Int64",
                output.dtype
            )));
        }
        match *self {
            Self::Shape { start, end } => {
                let dims = &input.shape
                    [shape_axes(input.shape.len(), start, end).map_err(EpError::KernelFailed)?];
                if output.shape != [dims.len()] {
                    return Err(EpError::KernelFailed(format!(
                        "Shape: output shape {:?} must be [{}]; allocate it for the selected dimensions",
                        output.shape,
                        dims.len()
                    )));
                }
                let mut stack = [[0; 8]; 8];
                let mut heap = Vec::new();
                let words = match stack.get_mut(..dims.len()) {
                    Some(words) => words,
                    None => {
                        heap.try_reserve_exact(dims.len()).map_err(|error| {
                            EpError::KernelFailed(format!(
                                "Shape: cannot encode {} dimensions: {error}; reduce the input rank",
                                dims.len()
                            ))
                        })?;
                        heap.resize(dims.len(), [0; 8]);
                        heap.as_mut_slice()
                    }
                };
                for (&dim, word) in dims.iter().zip(words.iter_mut()) {
                    *word = i64::try_from(dim)
                        .map_err(|_| {
                            EpError::KernelFailed(format!(
                                "Shape: dimension {dim} exceeds i64::MAX; reduce that extent"
                            ))
                        })?
                        .to_le_bytes();
                }
                write_dense_bytes(output, words.as_flattened())
            }
            Self::Size => {
                if !output.shape.is_empty() {
                    return Err(EpError::KernelFailed(format!(
                        "Size: output must be a rank-0 scalar, got shape {:?}",
                        output.shape
                    )));
                }
                let count = element_count(input.shape).map_err(EpError::KernelFailed)?;
                write_dense_bytes(output, &count.to_le_bytes())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Owned;

    #[test]
    fn shape_writes_high_rank_dimensions_in_logical_order_to_a_strided_output() {
        let input = Owned::zeros(DataType::Float32, &[2, 1, 3, 1, 1, 1, 1, 1, 1]);
        let mut output = Owned::i64(&[17], &[-1; 17]).with_view(&[9], &[2]);
        TensorMetadataQuery::Shape {
            start: i64::MIN,
            end: Some(i64::MAX),
        }
        .execute(&[input.view()], &mut [output.view_mut()])
        .unwrap();
        assert_eq!(
            output.to_i64(),
            [2, -1, 1, -1, 3, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1]
        );
    }
}
