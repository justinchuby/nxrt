//! Shared CUDA/HIP contracts for fixed-width ONNX ML feature processing.

use nxrt_ep_api::{Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Node, Shape, TensorLayout};

use super::{
    EXTRACT, Extraction, FeatureWidths, VECTOR, VECTOR_DTYPES, VectorInputs, admit_extractor,
    check_extract_node, invalid,
};

pub const EXTRACT_SOURCE: &str = include_str!("extract.h");
pub const VECTORIZE_SOURCE: &str = include_str!("vectorize.h");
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

pub fn matches_vectorizer(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == VECTOR
}

pub fn read_vectorizer(node: &Node, opset: u64) -> Result<FeatureWidths> {
    if !(1..=5).contains(&opset) {
        return Err(invalid(
            VECTOR,
            format_args!("use ML opset import 1 through 5, got {opset}"),
        ));
    }
    FeatureWidths::read(node)
}

pub fn check_dense_vectorizer_layouts(shapes: &[Shape], layouts: &[TensorLayout]) -> Result<()> {
    if shapes.len() != layouts.len()
        || shapes.iter().zip(layouts).any(|(shape, layout)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape)
                    .is_some_and(|shape| layout.is_contiguous(&shape))
        })
    {
        return Err(invalid(
            VECTOR,
            "bind contiguous input tensors with shape and layout metadata",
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

pub struct DeviceVectorization {
    pub output_width: u64,
    pub dtype: u32,
    pub segments: Vec<FeatureSegment>,
}

pub struct FeatureSegment {
    pub input_width: u64,
    pub output_offset: u64,
    pub capacity: u64,
    pub elements: u64,
}

impl FeatureSegment {
    pub fn blocks(&self) -> u32 {
        self.elements.div_ceil(THREADS.into()).min(65_535) as u32
    }
}

impl DeviceVectorization {
    pub fn from_views(
        widths: &FeatureWidths,
        inputs: &[TensorView<'_>],
        output: &mut TensorMut<'_>,
        device: DeviceId,
    ) -> Result<Self> {
        let VectorInputs {
            rows,
            actual_widths,
            dtype,
        } = widths.input_geometry(inputs)?;
        widths.check_vector_output(rows, output)?;
        let mut output_offset = 0;
        let mut segments = Vec::with_capacity(inputs.len());
        for ((view, actual), &capacity) in inputs.iter().zip(actual_widths).zip(widths.capacities())
        {
            crate::dense_device::validate_bindings(
                VECTOR,
                view,
                output,
                device,
                dtype,
                DataType::Float32,
            )?;
            let elements = rows.checked_mul(capacity).ok_or_else(|| {
                invalid(
                    VECTOR,
                    "feature segment exceeds the supported output extent",
                )
            })?;
            segments.push(FeatureSegment {
                input_width: actual as u64,
                output_offset: output_offset as u64,
                capacity: capacity as u64,
                elements: elements as u64,
            });
            output_offset += capacity;
        }
        Ok(Self {
            output_width: widths.output() as u64,
            dtype: dtype.to_onnx() as u32,
            segments,
        })
    }
}
