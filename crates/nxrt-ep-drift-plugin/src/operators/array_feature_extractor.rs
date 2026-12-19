use std::sync::Arc;

use nxrt_ep_api::tensor::host::to_dense_i64;
use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::{Extraction, admit_extractor, checked_feature_indices};
use nxrt_ir::{DataType, Node, Shape};

use super::{Backend, word_gather::WordGather};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "ai.onnx.ml" && opset >= 1 && node.op_type == "ArrayFeatureExtractor"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ArrayFeatureExtractor: {reason}"))
}

fn data_width(dtype: DataType) -> Option<usize> {
    match dtype {
        DataType::Float32 | DataType::Int32 => Some(4),
        DataType::Float64 | DataType::Int64 => Some(8),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    admit_extractor(node, shapes, dtypes)?;
    if data_width(dtypes[0]).is_none() {
        return Err(failure("device gather requires fixed-width numeric data"));
    }
    Ok(())
}

pub(super) fn prepare(backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(ExtractFeatures(WordGather::new(backend)))
}

struct ExtractFeatures(WordGather);

impl Kernel for ExtractFeatures {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(failure("expects data, indices and one output"));
        };
        let width = data_width(data.dtype).ok_or_else(|| failure("unsupported data dtype"))?;
        if data.is_absent()
            || indices.is_absent()
            || output.is_absent()
            || indices.dtype != DataType::Int64
            || output.dtype != data.dtype
            || !data.is_contiguous()
            || !indices.is_contiguous()
            || !output.is_contiguous()
            || !data.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expects dense host numeric data, INT64 indices, and an output matching the data dtype",
            ));
        }
        data.validate()?;
        let selected = indices.validate()?;
        output.validate()?;
        let extraction = Extraction::new(data.shape, selected)?;
        if output.shape != extraction.output_shape {
            return Err(failure(format_args!(
                "output shape {:?} must be {:?}",
                output.shape, extraction.output_shape,
            )));
        }
        let lookup = checked_feature_indices(to_dense_i64(indices)?, extraction.features)?
            .into_iter()
            .enumerate()
            .map(|(slot, index)| {
                i32::try_from(index).map_err(|_| {
                    failure(format_args!(
                        "indices[{slot}]={index} exceeds the GPU index range"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if extraction.outer == 0 || lookup.is_empty() {
            return Ok(());
        }
        // SAFETY: nonempty validated contiguous host buffers live through the synchronous gather.
        let data = unsafe { std::slice::from_raw_parts(data.data_ptr::<u8>(), data.byte_size()) };
        let output_len = output.byte_size();
        let output =
            unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), output_len) };
        self.0.run(
            data,
            output,
            [extraction.outer, extraction.features, 1],
            &lookup,
            width,
        )
    }
}
