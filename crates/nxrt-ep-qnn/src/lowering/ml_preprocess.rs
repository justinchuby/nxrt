//! Static QNN lowerings for ML tensor preprocessing.

use nxrt_ep_ops::ml_preprocess::{
    Imputation, IntegerThreshold, Norm, Operation, integer_threshold,
};
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64,
    Qnn_DataType_t,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn lower(runtime: &QnnRuntime, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let backend = runtime.backend();
    let unsupported = |reason: String| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason,
    };
    let op = Operation::parse(node).map_err(|error| unsupported(error.to_string()))?;
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported("bind one numeric input and output".into()));
    };
    let dtype = graph.value(*input).dtype();
    let output_dtype = op.output_dtype(dtype);
    if dtype == DataType::Int64 && backend != QnnBackendKind::Gpu {
        return Err(unsupported(
            "Int64 preprocessing requires Adreno; choose that backend or another provider with Int64 tensor support".into(),
        ));
    }
    if output_dtype == DataType::Float32
        && (backend != QnnBackendKind::Gpu
            || runtime.config().gpu.precision != GpuPrecision::UserProvided)
    {
        return Err(unsupported(
            "Float32 preprocessing requires Adreno in user-provided precision mode; choose that mode or a provider preserving Float32".into(),
        ));
    }
    let data_type = raw_dtype(dtype).ok_or_else(|| {
        unsupported(format!(
            "cannot lower {dtype:?} preprocessing on QNN; use a provider supporting that precision"
        ))
    })?;
    let out_type = raw_dtype(output_dtype).ok_or_else(|| {
        unsupported(format!(
            "cannot bind {output_dtype:?} preprocessing output on QNN"
        ))
    })?;
    let dims = require_static_dims(backend, graph, *input)?;
    if dims.is_empty()
        || dims.contains(&0)
        || dims != require_static_dims(backend, graph, *output)?
        || graph.value(*output).dtype() != output_dtype
    {
        return Err(unsupported(format!(
            "specialize to matching nonempty static input/output shapes and bind {output_dtype:?} output"
        )));
    }
    op.validate(dtype, dims.len(), dims.last().map(|&n| n as usize))
        .map_err(|error| unsupported(error.to_string()))?;
    let element_bytes = dtype.byte_size().max(output_dtype.byte_size()) as u32;
    if dims
        .iter()
        .try_fold(element_bytes, |bytes, &dim| bytes.checked_mul(dim))
        .is_none()
    {
        return Err(unsupported(
            "reduce the input shape to fit QNN's 32-bit preprocessing buffer sizes".into(),
        ));
    }

    let onnx = |value_id, data_type| LoweredTensor::OnnxValue {
        value_id,
        data_type,
        dims: dims.clone(),
        quant: QuantEncoding::None,
    };
    let x = onnx(*input, data_type);
    let y = onnx(*output, out_type);
    let mut lower = Stages {
        dims: &dims,
        node,
        ops: Vec::new(),
    };
    match op {
        Operation::Binarizer(threshold) => {
            let (condition, zero, one) = if matches!(dtype, DataType::Int32 | DataType::Int64) {
                let condition = match integer_threshold(threshold, dtype) {
                    IntegerThreshold::Always => lower.compare("ElementWiseEqual", x.clone(), x),
                    IntegerThreshold::Never => lower.compare("ElementWiseNotEqual", x.clone(), x),
                    IntegerThreshold::GreaterThan(bound) => {
                        let bound = lower.ints("threshold", dtype, &[bound]);
                        lower.compare("ElementWiseGreater", x, bound)
                    }
                };
                (
                    condition,
                    lower.ints("zero", dtype, &[0]),
                    lower.ints("one", dtype, &[1]),
                )
            } else {
                let threshold = lower.floats("threshold", &[threshold]);
                (
                    lower.compare("ElementWiseGreater", x, threshold),
                    lower.floats("zero", &[0.0]),
                    lower.floats("one", &[1.0]),
                )
            };
            lower.emit(
                "ElementWiseSelect",
                vec![condition, one, zero],
                y,
                Vec::new(),
            );
        }
        Operation::Imputer(imputation) => {
            let (condition, replacement) = match imputation {
                Imputation::Float { sentinel, values } if sentinel.is_nan() => (
                    lower.compare("ElementWiseNotEqual", x.clone(), x.clone()),
                    lower.floats("replacement", &values),
                ),
                Imputation::Float { sentinel, values } => {
                    let sentinel = lower.floats("sentinel", &[sentinel]);
                    (
                        lower.compare("ElementWiseEqual", x.clone(), sentinel),
                        lower.floats("replacement", &values),
                    )
                }
                Imputation::Integer { sentinel, values } => {
                    let sentinel = lower.ints("sentinel", dtype, &[sentinel]);
                    (
                        lower.compare("ElementWiseEqual", x.clone(), sentinel),
                        lower.ints("replacement", dtype, &values),
                    )
                }
            };
            lower.emit(
                "ElementWiseSelect",
                vec![condition, replacement, x],
                y,
                Vec::new(),
            );
        }
        Operation::Scaler { offset, scale } => {
            let x = lower.float_features(x, dtype);
            let offset = lower.floats("offset", &offset);
            let scale = lower.floats("scale", &scale);
            let centered = lower.float_stage("ElementWiseSubtract", vec![x, offset]);
            lower.emit("ElementWiseMultiply", vec![centered, scale], y, Vec::new());
        }
        Operation::Normalizer(norm) => {
            let x = lower.float_features(x, dtype);
            let mut reduced_dims = dims.clone();
            let axis = reduced_dims.len() - 1;
            reduced_dims[axis] = 1;
            let (reduce_op, terms) = match norm {
                Norm::Max => ("ReduceMax", x.clone()),
                Norm::L1 => (
                    "ReduceSum",
                    lower.float_stage("ElementWiseAbs", vec![x.clone()]),
                ),
                Norm::L2 => (
                    "ReduceSum",
                    lower.float_stage("ElementWiseMultiply", vec![x.clone(), x.clone()]),
                ),
            };
            let mut denominator = lower.stage(
                reduce_op,
                vec![terms],
                QNN_DATATYPE_FLOAT_32,
                &reduced_dims,
                vec![
                    QnnParamSpec::TensorU32 {
                        name: "axes",
                        dims: vec![1],
                        values: vec![axis as u32],
                    },
                    QnnParamSpec::ScalarBool {
                        name: "keep_dims",
                        value: true,
                    },
                ],
            );
            if matches!(norm, Norm::L2) {
                denominator = lower.stage(
                    "ElementWiseSquareRoot",
                    vec![denominator],
                    QNN_DATATYPE_FLOAT_32,
                    &reduced_dims,
                    Vec::new(),
                );
            }
            let zero = lower.floats("zero", &[0.0]);
            let one = lower.floats("one", &[1.0]);
            let is_zero = lower.stage(
                "ElementWiseEqual",
                vec![denominator.clone(), zero],
                QNN_DATATYPE_BOOL_8,
                &reduced_dims,
                Vec::new(),
            );
            let denominator = lower.stage(
                "ElementWiseSelect",
                vec![is_zero, one, denominator],
                QNN_DATATYPE_FLOAT_32,
                &reduced_dims,
                Vec::new(),
            );
            lower.emit("ElementWiseDivide", vec![x, denominator], y, Vec::new());
        }
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: lower.ops,
    })
}

fn raw_dtype(dtype: DataType) -> Option<Qnn_DataType_t> {
    match dtype {
        DataType::Float32 => Some(QNN_DATATYPE_FLOAT_32),
        DataType::Int32 => Some(QNN_DATATYPE_INT_32),
        DataType::Int64 => Some(QNN_DATATYPE_INT_64),
        _ => None,
    }
}

struct Stages<'a> {
    dims: &'a [u32],
    node: &'a Node,
    ops: Vec<LoweredQnnOp>,
}

impl Stages<'_> {
    fn constant<const N: usize>(
        &self,
        name: &str,
        data_type: Qnn_DataType_t,
        values: impl IntoIterator<Item = [u8; N]>,
    ) -> LoweredTensor {
        let bytes: Vec<_> = values.into_iter().flatten().collect();
        let mut dims = vec![1; self.dims.len()];
        *dims.last_mut().expect("nonempty rank checked at admission") = (bytes.len() / N) as u32;
        LoweredTensor::StaticConstant {
            name: format!("qnn_{}_ml_{name}", self.node.id().0),
            data_type,
            dims,
            quant: QuantEncoding::None,
            bytes,
        }
    }

    fn floats(&self, name: &str, values: &[f32]) -> LoweredTensor {
        self.constant(
            name,
            QNN_DATATYPE_FLOAT_32,
            values.iter().map(|x| x.to_le_bytes()),
        )
    }

    fn ints(&self, name: &str, dtype: DataType, values: &[i64]) -> LoweredTensor {
        if dtype == DataType::Int64 {
            self.constant(
                name,
                QNN_DATATYPE_INT_64,
                values.iter().map(|x| x.to_le_bytes()),
            )
        } else {
            self.constant(
                name,
                QNN_DATATYPE_INT_32,
                values.iter().map(|&x| (x as i32).to_le_bytes()),
            )
        }
    }

    fn emit(
        &mut self,
        kind: &'static str,
        inputs: Vec<LoweredTensor>,
        output: LoweredTensor,
        params: Vec<QnnParamSpec>,
    ) {
        self.ops.push(LoweredQnnOp {
            name: format!("qnn_{}_ml_op_{}", self.node.id().0, self.ops.len()),
            qnn_op_type: kind,
            inputs,
            outputs: vec![output],
            params,
        });
    }

    fn stage(
        &mut self,
        kind: &'static str,
        inputs: Vec<LoweredTensor>,
        data_type: Qnn_DataType_t,
        dims: &[u32],
        params: Vec<QnnParamSpec>,
    ) -> LoweredTensor {
        let output = LoweredTensor::Internal {
            name: format!("qnn_{}_ml_result_{}", self.node.id().0, self.ops.len()),
            data_type,
            dims: dims.to_vec(),
            quant: QuantEncoding::None,
        };
        self.emit(kind, inputs, output.clone(), params);
        output
    }

    fn compare(&mut self, kind: &'static str, a: LoweredTensor, b: LoweredTensor) -> LoweredTensor {
        self.stage(kind, vec![a, b], QNN_DATATYPE_BOOL_8, self.dims, Vec::new())
    }

    fn float_stage(&mut self, kind: &'static str, inputs: Vec<LoweredTensor>) -> LoweredTensor {
        self.stage(kind, inputs, QNN_DATATYPE_FLOAT_32, self.dims, Vec::new())
    }

    fn float_features(&mut self, input: LoweredTensor, dtype: DataType) -> LoweredTensor {
        if dtype == DataType::Float32 {
            input
        } else {
            self.float_stage("Cast", vec![input])
        }
    }
}
