//! Shared CUDA/HIP contracts for fixed-width ONNX ML feature extraction.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use super::{EXTRACT, Extraction, VECTOR_DTYPES, admit_extractor, check_extract_node, invalid};

pub const EXTRACT_SOURCE: &str = include_str!("extract.h");
pub const THREADS: u32 = 256;

pub fn matches_extractor(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == EXTRACT
}

pub fn check_extractor(node: &Node, opset: u64) -> Result<()> {
    check_extract_node(node)?;
    if !(1..=5).contains(&opset) {
        return Err(invalid(
            EXTRACT,
            format_args!(
                "use the feature extractor under ML opset import 1 through 5, got {opset}"
            ),
        ));
    }
    Ok(())
}

pub fn admit_device_extractor(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> Result<()> {
    check_extractor(node, opset)?;
    admit_extractor(node, shapes, dtypes)?;
    if !matches!(dtypes, [dtype, DataType::Int64] if VECTOR_DTYPES.contains(dtype)) {
        return Err(invalid(
            EXTRACT,
            "device lookup requires fixed-width numeric data and Int64 indices",
        ));
    }
    Ok(())
}

pub fn check_dense_layouts(shapes: &[Shape], layouts: &[TensorLayout]) -> Result<()> {
    let ([data, indices], [data_layout, indices_layout]) = (shapes, layouts) else {
        return Err(invalid(
            EXTRACT,
            "bind data and indices with tensor layout metadata",
        ));
    };
    if [(data, data_layout), (indices, indices_layout)]
        .iter()
        .any(|(shape, layout)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape)
                    .is_some_and(|shape| layout.is_contiguous(&shape))
        })
    {
        return Err(invalid(
            EXTRACT,
            "materialize strided data and indices before binding",
        ));
    }
    Ok(())
}

pub struct DeviceExtraction {
    pub features: u64,
    pub selected: u64,
    pub output_elements: u64,
    pub word_bytes: u32,
}

impl DeviceExtraction {
    pub fn from_views(
        data: &TensorView<'_>,
        indices: &TensorView<'_>,
        output: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<Self> {
        if !VECTOR_DTYPES.contains(&data.dtype) {
            return Err(invalid(
                EXTRACT,
                format_args!(
                    "device lookup requires fixed-width numeric data, got {:?}",
                    data.dtype
                ),
            ));
        }
        crate::dense_device::validate_bindings(
            EXTRACT, data, output, device, data.dtype, data.dtype,
        )?;
        let selected = crate::dense_device::validate_bindings(
            EXTRACT,
            indices,
            output,
            device,
            DataType::Int64,
            data.dtype,
        )?;
        let extraction = Extraction::new(data.shape, selected)?;
        if output.shape != extraction.output_shape {
            return Err(invalid(
                EXTRACT,
                format_args!(
                    "bind output shape {:?}, got {:?}",
                    extraction.output_shape, output.shape
                ),
            ));
        }
        let output_elements = extraction.outer.checked_mul(selected).ok_or_else(|| {
            invalid(
                EXTRACT,
                "selected feature count exceeds the supported output extent",
            )
        })?;
        Ok(Self {
            features: extraction.features as u64,
            selected: selected as u64,
            output_elements: output_elements as u64,
            word_bytes: data.dtype.byte_size() as u32,
        })
    }

    pub fn blocks(&self) -> u32 {
        self.output_elements
            .max(self.selected)
            .div_ceil(THREADS.into())
            .min(65_535) as u32
    }

    pub fn check_status(&self, invalid_index: bool) -> Result<()> {
        if invalid_index {
            return Err(invalid(
                EXTRACT,
                format_args!(
                    "indices contain a value outside 0..{}; supply nonnegative, in-range feature indices",
                    self.features
                ),
            ));
        }
        Ok(())
    }
}
