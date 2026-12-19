//! Portable contracts and Host kernels for ONNX ML tensor preprocessing.

use nxrt_ep_api::tensor::host::{to_dense_bytes, write_dense_bytes};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{Attribute, DataType, Node, Shape};

pub mod device;

pub const DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];
pub const OPS: &[&str] = &["Binarizer", "Normalizer", "Scaler", "Imputer"];

pub fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "ai.onnx.ml"
        && node.overload.is_empty()
        && opset >= 1
        && OPS.contains(&node.op_type.as_str())
}

#[derive(Clone, Copy)]
pub enum Norm {
    Max,
    L1,
    L2,
}

pub enum Operation {
    Binarizer(f32),
    Normalizer(Norm),
    Scaler { offset: Vec<f32>, scale: Vec<f32> },
    Imputer(Imputation),
}

pub enum Imputation {
    Float { sentinel: f32, values: Vec<f32> },
    Integer { sentinel: i64, values: Vec<i64> },
}

impl Imputation {
    pub fn count(&self) -> usize {
        match self {
            Self::Float { values, .. } => values.len(),
            Self::Integer { values, .. } => values.len(),
        }
    }
}

#[derive(Clone, Copy)]
pub enum IntegerThreshold {
    Always,
    Never,
    GreaterThan(i64),
}

/// Interpret an integer comparison without rounding the input to Float32.
pub fn integer_threshold(threshold: f32, dtype: DataType) -> IntegerThreshold {
    let exclusive_end = if dtype == DataType::Int32 {
        2_147_483_648.0
    } else {
        9_223_372_036_854_775_808.0
    };
    if threshold.is_nan() || threshold >= exclusive_end {
        IntegerThreshold::Never
    } else if threshold < -exclusive_end {
        IntegerThreshold::Always
    } else {
        IntegerThreshold::GreaterThan(threshold.floor() as i64)
    }
}

fn invalid(op: &str, detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{op}: {detail}"))
}

impl Operation {
    pub fn parse(node: &Node) -> Result<Self> {
        let op = node.op_type.as_str();
        let err = |reason| invalid(op, reason);
        if !matches(node, 1)
            || !matches!(node.inputs(), [Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(err(
                "bind a standard ai.onnx.ml preprocessing op with one input and one output",
            ));
        }
        let known = match op {
            "Binarizer" => &["threshold"][..],
            "Normalizer" => &["norm"][..],
            "Imputer" => &[
                "imputed_value_floats",
                "imputed_value_int64s",
                "replaced_value_float",
                "replaced_value_int64",
            ][..],
            _ => &["offset", "scale"][..],
        };
        if let Some(name) = node
            .attributes
            .keys()
            .find(|name| !known.contains(&name.as_str()))
        {
            return Err(invalid(
                op,
                format_args!("remove unknown attribute {name:?}"),
            ));
        }
        let float = |name| match node.attr(name) {
            None => Ok(0.0),
            Some(Attribute::Float(value)) => Ok(*value),
            _ => Err(invalid(op, format_args!("supply {name} as a float"))),
        };
        match op {
            "Binarizer" => Ok(Self::Binarizer(float("threshold")?)),
            "Normalizer" => {
                let norm = node.attr("norm").map_or(Some("MAX"), Attribute::as_str);
                Ok(Self::Normalizer(match norm {
                    Some("MAX") => Norm::Max,
                    Some("L1") => Norm::L1,
                    Some("L2") => Norm::L2,
                    _ => return Err(err("set norm to MAX, L1 or L2")),
                }))
            }
            "Imputer" => {
                let imputation = match (
                    node.attr("imputed_value_floats"),
                    node.attr("imputed_value_int64s"),
                ) {
                    (Some(Attribute::Floats(values)), None)
                        if !values.is_empty() && node.attr("replaced_value_int64").is_none() =>
                    {
                        Imputation::Float {
                            sentinel: float("replaced_value_float")?,
                            values: values.clone(),
                        }
                    }
                    (None, Some(Attribute::Ints(values)))
                        if !values.is_empty() && node.attr("replaced_value_float").is_none() =>
                    {
                        let sentinel = match node.attr("replaced_value_int64") {
                            None => 0,
                            Some(Attribute::Int(value)) => *value,
                            _ => return Err(err("supply replaced_value_int64 as an integer")),
                        };
                        Imputation::Integer {
                            sentinel,
                            values: values.clone(),
                        }
                    }
                    _ => {
                        return Err(err(
                            "specify one nonempty imputed value list and a matching optional replaced value",
                        ));
                    }
                };
                Ok(Self::Imputer(imputation))
            }
            _ => {
                let list = |name, default| match node.attr(name) {
                    None => Ok(vec![default]),
                    Some(Attribute::Floats(values)) if !values.is_empty() => Ok(values.clone()),
                    _ => Err(invalid(
                        op,
                        format_args!("supply {name} as a nonempty float list"),
                    )),
                };
                Ok(Self::Scaler {
                    offset: list("offset", 0.0)?,
                    scale: list("scale", 1.0)?,
                })
            }
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Binarizer(_) => "Binarizer",
            Self::Normalizer(_) => "Normalizer",
            Self::Scaler { .. } => "Scaler",
            Self::Imputer(_) => "Imputer",
        }
    }

    pub fn output_dtype(&self, input: DataType) -> DataType {
        match self {
            Self::Binarizer(_) | Self::Imputer(_) => input,
            _ => DataType::Float32,
        }
    }

    pub fn admit(&self, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let ([shape], [dtype]) = (shapes, dtypes) else {
            return Err(invalid(
                self.name(),
                "bind one input with shape and dtype metadata",
            ));
        };
        self.validate(
            *dtype,
            shape.len(),
            shape
                .last()
                .and_then(|d| d.as_static())
                .or_else(|| shape.is_empty().then_some(1)),
        )
    }

    pub fn validate(&self, dtype: DataType, rank: usize, features: Option<usize>) -> Result<()> {
        let op = self.name();
        if !DTYPES.contains(&dtype) {
            return Err(invalid(
                op,
                format_args!("expected Float32, Float64, Int32 or Int64 input, got {dtype:?}"),
            ));
        }
        if matches!(self, Self::Normalizer(_) | Self::Imputer(_)) && !(1..=2).contains(&rank) {
            return Err(invalid(
                op,
                format_args!("requires rank one or two, got rank {rank}"),
            ));
        }
        let width = |name, count| {
            if let Some(features) = features
                && count != 1
                && count != features
            {
                Err(invalid(
                    op,
                    format_args!(
                        "{name} has {count} values; supply one or {features} per-feature values"
                    ),
                ))
            } else {
                Ok(())
            }
        };
        match self {
            Self::Scaler { offset, scale } => {
                width("offset", offset.len())?;
                width("scale", scale.len())?;
                if offset.len() != 1 && scale.len() != 1 && offset.len() != scale.len() {
                    return Err(invalid(
                        op,
                        "per-feature offset and scale must have the same width",
                    ));
                }
            }
            Self::Imputer(imputation) => {
                width("imputed values", imputation.count())?;
                match (imputation, dtype) {
                    (Imputation::Float { .. }, DataType::Float32 | DataType::Float64)
                    | (Imputation::Integer { .. }, DataType::Int64) => {}
                    (Imputation::Integer { sentinel, values }, DataType::Int32) => {
                        if i32::try_from(*sentinel).is_err()
                            || values.iter().any(|&v| i32::try_from(v).is_err())
                        {
                            return Err(invalid(
                                op,
                                "imputed and replaced values must fit the Int32 input",
                            ));
                        }
                    }
                    _ => {
                        return Err(invalid(
                            op,
                            "imputed and replaced values must match the input's numeric kind",
                        ));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub struct PreprocessFactory;

impl KernelFactory for PreprocessFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        Operation::parse(node)
            .and_then(|op| op.admit(shapes, dtypes))
            .err()
            .map(|error| error.to_string())
    }

    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Operation::parse(node)?))
    }
}

impl Kernel for Operation {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([x], [y]) = (inputs, outputs) else {
            return Err(invalid(self.name(), "bind one input and one output"));
        };
        let features = x.shape.last().copied().unwrap_or(1);
        self.validate(x.dtype, x.shape.len(), Some(features))?;
        if y.shape != x.shape || y.dtype != self.output_dtype(x.dtype) {
            return Err(invalid(
                self.name(),
                format_args!(
                    "bind output with shape {:?} and dtype {:?}",
                    x.shape,
                    self.output_dtype(x.dtype)
                ),
            ));
        }
        let mut data = to_dense_bytes(x)?;
        if data.is_empty() {
            return write_dense_bytes(y, &[]);
        }
        let width = x.dtype.byte_size();
        match self {
            Self::Binarizer(threshold) => {
                let integral = integer_threshold(*threshold, x.dtype);
                for value in data.chunks_exact_mut(width) {
                    let exceeds = match x.dtype {
                        DataType::Float32 | DataType::Float64 => {
                            read_feature(x.dtype, value) > f64::from(*threshold)
                        }
                        _ => {
                            let number = read_integer(x.dtype, value);
                            match integral {
                                IntegerThreshold::Always => true,
                                IntegerThreshold::Never => false,
                                IntegerThreshold::GreaterThan(threshold) => number > threshold,
                            }
                        }
                    };
                    write_indicator(value, x.dtype, exceeds);
                }
                write_dense_bytes(y, &data)
            }
            Self::Imputer(imputation) => {
                for (i, element) in data.chunks_exact_mut(width).enumerate() {
                    let feature = i % features % imputation.count();
                    match imputation {
                        Imputation::Float { sentinel, values } => {
                            let value = read_feature(x.dtype, element);
                            if value == f64::from(*sentinel)
                                || (value.is_nan() && sentinel.is_nan())
                            {
                                let replacement = values[feature];
                                if x.dtype == DataType::Float64 {
                                    element.copy_from_slice(&f64::from(replacement).to_le_bytes());
                                } else {
                                    element.copy_from_slice(&replacement.to_le_bytes());
                                }
                            }
                        }
                        Imputation::Integer { sentinel, values } => {
                            if read_integer(x.dtype, element) == *sentinel {
                                let replacement = values[feature];
                                if x.dtype == DataType::Int64 {
                                    element.copy_from_slice(&replacement.to_le_bytes());
                                } else {
                                    element.copy_from_slice(&(replacement as i32).to_le_bytes());
                                }
                            }
                        }
                    }
                }
                write_dense_bytes(y, &data)
            }
            Self::Scaler { offset, scale } => {
                let mut out = Vec::new();
                let round = feature_rounding(x.dtype);
                for (i, value) in data.chunks_exact(width).enumerate() {
                    let feature = i % features;
                    let centered = round(
                        read_feature(x.dtype, value) - f64::from(offset[feature % offset.len()]),
                    );
                    let result = centered * f64::from(scale[feature % scale.len()]);
                    out.extend((result as f32).to_le_bytes());
                }
                write_dense_bytes(y, &out)
            }
            Self::Normalizer(kind) => {
                let row_bytes = features * width;
                let mut out = Vec::new();
                let round = feature_rounding(x.dtype);
                for row in data.chunks_exact(row_bytes) {
                    let values = || {
                        row.chunks_exact(width)
                            .map(|value| read_feature(x.dtype, value))
                    };
                    let norm = match kind {
                        Norm::Max => values().fold(f64::NEG_INFINITY, |a, b| {
                            if a.is_nan() || b.is_nan() {
                                f64::NAN
                            } else {
                                a.max(b)
                            }
                        }),
                        Norm::L1 => values().fold(0.0, |sum, value| round(sum + value.abs())),
                        Norm::L2 => values()
                            .fold(0.0, |sum, value| round(sum + round(value * value)))
                            .sqrt(),
                    };
                    let norm = round(norm);
                    for value in values() {
                        out.extend(
                            (if norm == 0.0 { value } else { value / norm } as f32).to_le_bytes(),
                        );
                    }
                }
                write_dense_bytes(y, &out)
            }
        }
    }
}

fn feature_rounding(dtype: DataType) -> impl Fn(f64) -> f64 {
    move |value| {
        if dtype == DataType::Float64 {
            value
        } else {
            f64::from(value as f32)
        }
    }
}

fn read_feature(dtype: DataType, value: &[u8]) -> f64 {
    match dtype {
        DataType::Float64 => f64::from_le_bytes(value.try_into().expect("eight bytes")),
        DataType::Float32 => f64::from(f32::from_le_bytes(value.try_into().expect("four bytes"))),
        _ => f64::from(read_integer(dtype, value) as f32),
    }
}

fn read_integer(dtype: DataType, value: &[u8]) -> i64 {
    if dtype == DataType::Int64 {
        i64::from_le_bytes(value.try_into().expect("eight bytes"))
    } else {
        i64::from(i32::from_le_bytes(value.try_into().expect("four bytes")))
    }
}

fn write_indicator(value: &mut [u8], dtype: DataType, set: bool) {
    match dtype {
        DataType::Float32 => value.copy_from_slice(&f32::from(u8::from(set)).to_le_bytes()),
        DataType::Float64 => value.copy_from_slice(&f64::from(u8::from(set)).to_le_bytes()),
        DataType::Int64 => value.copy_from_slice(&i64::from(set).to_le_bytes()),
        _ => value.copy_from_slice(&i32::from(set).to_le_bytes()),
    }
}
