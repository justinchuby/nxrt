//! Portable ONNX ML tensor feature selection and vectorization.

use nxrt_ep_api::tensor::host::{
    checked_dense_byte_len, to_dense_bytes, to_dense_i64, write_dense_bytes,
};
use nxrt_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use nxrt_ir::{DataType, Node, Shape, checked_numel};

pub mod device;

pub const VECTOR_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];
pub const EXTRACT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
    DataType::String,
];

const EXTRACT: &str = "ArrayFeatureExtractor";
const VECTOR: &str = "FeatureVectorizer";

fn invalid(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

fn standard_ml(node: &Node, op: &str) -> bool {
    node.domain() == "ai.onnx.ml" && node.overload.is_empty() && node.op_type == op
}

fn check_extract_node(node: &Node) -> Result<()> {
    if !standard_ml(node, EXTRACT)
        || !node.attributes.is_empty()
        || !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return Err(invalid(
            EXTRACT,
            "bind ML data, INT64 indices, and one output without attributes",
        ));
    }
    Ok(())
}

pub fn admit_extractor(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    check_extract_node(node)?;
    let ([data, _], [dtype, DataType::Int64]) = (shapes, dtypes) else {
        return Err(invalid(
            EXTRACT,
            "bind data and INT64 indices with shape metadata",
        ));
    };
    if data.is_empty() || !EXTRACT_DTYPES.contains(dtype) {
        return Err(invalid(
            EXTRACT,
            format_args!(
                "data must be numeric or string with a trailing feature axis, got {dtype:?} of rank {}",
                data.len()
            ),
        ));
    }
    Ok(())
}

pub struct Extraction {
    pub features: usize,
    pub outer: usize,
    pub output_shape: Vec<usize>,
}

impl Extraction {
    pub fn new(shape: &[usize], selected: usize) -> Result<Self> {
        let (&features, prefix) = shape
            .split_last()
            .ok_or_else(|| invalid(EXTRACT, "data must have a trailing feature axis"))?;
        let outer = checked_numel(prefix)
            .ok_or_else(|| invalid(EXTRACT, "data shape exceeds the supported row count"))?;
        let mut output_shape = if prefix.is_empty() {
            vec![1]
        } else {
            prefix.to_vec()
        };
        output_shape.push(selected);
        Ok(Self {
            features,
            outer,
            output_shape,
        })
    }
}

pub fn checked_feature_indices(
    raw: impl IntoIterator<Item = i64>,
    features: usize,
) -> Result<Vec<usize>> {
    raw.into_iter().enumerate().map(|(slot, raw)| {
        usize::try_from(raw).ok().filter(|&index| index < features)
            .ok_or_else(|| invalid(EXTRACT, format_args!("indices[{slot}]={raw} is outside 0..{features}; supply an in-range feature index")))
    }).collect()
}

pub struct FeatureExtractorFactory;

impl KernelFactory for FeatureExtractorFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        admit_extractor(node, shapes, dtypes)
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        check_extract_node(node)?;
        Ok(Box::new(FeatureExtractor))
    }
}

struct FeatureExtractor;

impl Kernel for FeatureExtractor {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x, indices], [y]) = (inputs, outputs) else {
            return Err(invalid(
                EXTRACT,
                "bind numeric data, INT64 indices, and one output",
            ));
        };
        if !VECTOR_DTYPES.contains(&x.dtype)
            || indices.dtype != DataType::Int64
            || y.dtype != x.dtype
        {
            return Err(invalid(
                EXTRACT,
                "raw execution requires matching numeric data/output and INT64 indices",
            ));
        }
        let indices = to_dense_i64(indices)?;
        let extraction = Extraction::new(x.shape, indices.len())?;
        if y.shape != extraction.output_shape {
            return Err(invalid(
                EXTRACT,
                format_args!(
                    "bind output shape {:?}, got {:?}",
                    extraction.output_shape, y.shape
                ),
            ));
        }
        let indices = checked_feature_indices(indices, extraction.features)?;
        let width = x.dtype.byte_size();
        let input = to_dense_bytes(x)?;
        let mut output = reserve_bytes(EXTRACT, y.shape, width)?;
        if !indices.is_empty() {
            for row in 0..extraction.outer {
                for &index in &indices {
                    let start = (row * extraction.features + index) * width;
                    output.extend_from_slice(&input[start..start + width]);
                }
            }
        }
        write_dense_bytes(y, &output)
    }

    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let [
            HostKernelInput::Strings(data),
            HostKernelInput::Raw {
                dtype: DataType::Int64,
                shape,
                bytes,
            },
        ] = inputs
        else {
            return Err(invalid(
                EXTRACT,
                "bind managed string data and INT64 indices",
            ));
        };
        if checked_numel(data.shape) != Some(data.values.len())
            || nxrt_ir::checked_expected_bytes(DataType::Int64, shape) != Some(bytes.len())
        {
            return Err(invalid(
                EXTRACT,
                "data or index storage does not match the declared shape",
            ));
        }
        let extraction = Extraction::new(data.shape, bytes.len() / 8)?;
        let raw = bytes
            .chunks_exact(8)
            .map(|value| i64::from_le_bytes(value.try_into().expect("eight bytes")));
        let indices = checked_feature_indices(raw, extraction.features)?;
        let size = checked_numel(&extraction.output_shape)
            .ok_or_else(|| invalid(EXTRACT, "output shape exceeds the supported element count"))?;
        let mut selected = Vec::new();
        selected.try_reserve_exact(size).map_err(|error| invalid(EXTRACT, format_args!("cannot allocate {size} selected strings ({error}); reduce the number of indices")))?;
        if !indices.is_empty() {
            for row in 0..extraction.outer {
                for &index in &indices {
                    selected.push(data.values[row * extraction.features + index].clone());
                }
            }
        }
        Ok(vec![HostKernelOutput {
            shape: extraction.output_shape,
            data: HostKernelData::Strings(selected),
        }])
    }
}

#[derive(Debug)]
pub struct FeatureWidths {
    capacities: Vec<usize>,
    output: usize,
}

struct VectorInputs {
    rows: usize,
    actual_widths: Vec<usize>,
    dtype: DataType,
}

impl FeatureWidths {
    pub fn capacities(&self) -> &[usize] {
        &self.capacities
    }

    pub fn output(&self) -> usize {
        self.output
    }

    pub fn read(node: &Node) -> Result<Self> {
        if !standard_ml(node, VECTOR)
            || node.inputs().is_empty()
            || node.inputs().iter().any(Option::is_none)
            || !matches!(node.outputs(), [Some(_)])
            || node.attributes.len() != 1
        {
            return Err(invalid(
                VECTOR,
                "bind one or more inputs, one output, and inputdimensions",
            ));
        }
        let raw = node
            .attr("inputdimensions")
            .and_then(|a| a.as_ints())
            .filter(|values| values.len() == node.inputs().len())
            .ok_or_else(|| {
                invalid(
                    VECTOR,
                    "inputdimensions must declare one positive width per input",
                )
            })?;
        let mut output = 0usize;
        let mut capacities = Vec::with_capacity(raw.len());
        for (i, &width) in raw.iter().enumerate() {
            let width = usize::try_from(width)
                .ok()
                .filter(|&n| n != 0)
                .ok_or_else(|| {
                    invalid(
                        VECTOR,
                        format_args!(
                            "inputdimensions[{i}]={width} is not a representable positive width"
                        ),
                    )
                })?;
            output = output.checked_add(width).ok_or_else(|| {
                invalid(
                    VECTOR,
                    "total feature width overflows; reduce inputdimensions",
                )
            })?;
            capacities.push(width);
        }
        Ok(Self { capacities, output })
    }

    pub fn admit(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        if shapes.len() != self.capacities.len()
            || dtypes.len() != shapes.len()
            || !dtypes.first().is_some_and(|dtype| {
                VECTOR_DTYPES.contains(dtype) && dtypes.iter().all(|d| d == dtype)
            })
        {
            return Err(invalid(
                VECTOR,
                "bind one tensor per declared width with a shared Float32, Float64, Int32 or Int64 dtype",
            ));
        }
        let mut rows = None;
        for (i, shape) in shapes.iter().enumerate() {
            let (batch, width) = match shape.as_slice() {
                [width] => (Some(1), width),
                [batch, width] => (batch.as_static(), width),
                _ => {
                    return Err(invalid(
                        VECTOR,
                        format_args!("input {i} must have rank one or two"),
                    ));
                }
            };
            if width.as_static() == Some(0) {
                return Err(invalid(
                    VECTOR,
                    format_args!("input {i} needs a nonempty feature axis"),
                ));
            }
            if let Some(batch) = batch {
                if rows.is_some_and(|rows| rows != batch) {
                    return Err(invalid(
                        VECTOR,
                        format_args!(
                            "input {i} has {batch} rows; all inputs must have the same row count"
                        ),
                    ));
                }
                rows = Some(batch);
            }
        }
        Ok(())
    }

    fn input_geometry(&self, inputs: &[TensorView<'_>]) -> Result<VectorInputs> {
        let [first, ..] = inputs else {
            return Err(invalid(VECTOR, "bind at least one numeric input"));
        };
        if inputs.len() != self.capacities.len() || !VECTOR_DTYPES.contains(&first.dtype) {
            return Err(invalid(
                VECTOR,
                "bind one numeric tensor per declared width",
            ));
        }
        let mut actual_widths = Vec::with_capacity(inputs.len());
        let mut rows = None;
        for (i, view) in inputs.iter().enumerate() {
            let (batch, width) = match view.shape {
                [width] => (1, *width),
                [batch, width] => (*batch, *width),
                _ => {
                    return Err(invalid(
                        VECTOR,
                        format_args!("input {i} must have rank one or two"),
                    ));
                }
            };
            if view.dtype != first.dtype || width == 0 || rows.is_some_and(|r| r != batch) {
                return Err(invalid(
                    VECTOR,
                    format_args!(
                        "input {i} must share the input dtype and row count and have a nonempty feature axis"
                    ),
                ));
            }
            view.validate()?;
            actual_widths.push(width);
            rows = Some(batch);
        }
        Ok(VectorInputs {
            rows: rows.expect("validated nonempty inputs"),
            actual_widths,
            dtype: first.dtype,
        })
    }

    fn check_vector_output(&self, rows: usize, output: &TensorMut<'_>) -> Result<()> {
        if output.dtype != DataType::Float32 || output.shape != [rows, self.output] {
            return Err(invalid(
                VECTOR,
                format_args!("bind Float32 output with shape [{rows}, {}]", self.output),
            ));
        }
        Ok(())
    }
}

pub struct FeatureVectorizerFactory;

impl KernelFactory for FeatureVectorizerFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        FeatureWidths::read(node)
            .and_then(|widths| widths.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(FeatureWidths::read(node)?))
    }
}

impl Kernel for FeatureWidths {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let [output] = outputs else {
            return Err(invalid(VECTOR, "bind input tensors and one Float32 output"));
        };
        let VectorInputs {
            rows,
            actual_widths,
            dtype,
        } = self.input_geometry(inputs)?;
        self.check_vector_output(rows, output)?;
        let out_width = size_of::<f32>();
        let mut bytes = reserve_bytes(VECTOR, output.shape, out_width)?;
        bytes.resize(checked_dense_byte_len(output.shape, out_width)?.1, 0);
        let in_width = dtype.byte_size();
        let mut column = 0;
        for ((view, actual), &capacity) in inputs.iter().zip(actual_widths).zip(&self.capacities) {
            let data = to_dense_bytes(view)?;
            let kept = actual.min(capacity);
            for row in 0..rows {
                let src = row * actual * in_width;
                let dst = (row * self.output + column) * out_width;
                if view.dtype == DataType::Float32 {
                    let copied = kept * out_width;
                    bytes[dst..dst + copied].copy_from_slice(&data[src..src + copied]);
                } else {
                    let source = &data[src..src + kept * in_width];
                    for (i, value) in source.chunks_exact(in_width).enumerate() {
                        let number = match view.dtype {
                            DataType::Float64 => {
                                f64::from_le_bytes(value.try_into().expect("eight bytes")) as f32
                            }
                            DataType::Int64 => {
                                i64::from_le_bytes(value.try_into().expect("eight bytes")) as f32
                            }
                            _ => i32::from_le_bytes(value.try_into().expect("four bytes")) as f32,
                        };
                        let at = dst + i * out_width;
                        bytes[at..at + out_width].copy_from_slice(&number.to_le_bytes());
                    }
                }
            }
            column += capacity;
        }
        write_dense_bytes(output, &bytes)
    }
}

fn reserve_bytes(op: &str, shape: &[usize], width: usize) -> Result<Vec<u8>> {
    let bytes = checked_dense_byte_len(shape, width)?.1;
    let mut output = Vec::new();
    output.try_reserve_exact(bytes).map_err(|error| {
        invalid(
            op,
            format_args!(
                "cannot stage {bytes} bytes ({error}); reduce the batch or output feature count"
            ),
        )
    })?;
    Ok(output)
}
