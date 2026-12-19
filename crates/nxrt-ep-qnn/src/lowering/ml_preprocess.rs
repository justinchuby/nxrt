//! Static QNN lowerings for ML tensor preprocessing.

use nxrt_ep_ops::ml_preprocess::{
    Imputation, IntegerThreshold, Norm, Operation, integer_threshold,
};
use nxrt_ir::{DataType, Graph, Node};

use super::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, ml_scores::reduce_axis,
    require_static_dims,
};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64, QNN_DATATYPE_INT_32,
    QNN_DATATYPE_INT_64, Qnn_DataType_t,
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
    let wide = dtype == DataType::Float64;
    if dtype == DataType::Int64 && backend != QnnBackendKind::Gpu {
        return Err(unsupported(
            "Int64 preprocessing requires Adreno; choose that backend or another provider with Int64 tensor support".into(),
        ));
    }
    if (wide || output_dtype == DataType::Float32)
        && (backend != QnnBackendKind::Gpu
            || runtime.config().gpu.precision != GpuPrecision::UserProvided)
    {
        return Err(unsupported(
            "floating preprocessing requires Adreno in user-provided precision mode; choose that mode or a provider preserving the floating precision".into(),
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
    const MAX_ORDERED_FEATURES: u32 = 512;
    if wide
        && matches!(op, Operation::Normalizer(Norm::L1 | Norm::L2))
        && let Some(&features) = dims.last()
        && features > MAX_ORDERED_FEATURES
    {
        return Err(unsupported(format!(
            "ordered Float64 normalization has {features} features, exceeding QNN's {MAX_ORDERED_FEATURES}-feature graph expansion limit; choose a provider with a native wide reduction"
        )));
    }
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
        float_type: if wide {
            QNN_DATATYPE_FLOAT_64
        } else {
            QNN_DATATYPE_FLOAT_32
        },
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
            let x = lower.float_features(x);
            let offset = lower.floats("offset", &offset);
            let scale = lower.floats("scale", &scale);
            let centered = lower.float_stage("ElementWiseSubtract", vec![x, offset]);
            lower.emit_float_result("ElementWiseMultiply", vec![centered, scale], y);
        }
        Operation::Normalizer(norm) => {
            let x = lower.float_features(x);
            let mut reduced_dims = dims.clone();
            let axis = reduced_dims.len() - 1;
            reduced_dims[axis] = 1;
            let mut denominator = match norm {
                Norm::Max if wide => lower.wide_max(x.clone(), &reduced_dims),
                Norm::Max => lower.reduce("ReduceMax", x.clone(), &reduced_dims),
                Norm::L1 | Norm::L2 => {
                    let terms = if matches!(norm, Norm::L1) {
                        lower.float_stage("ElementWiseAbs", vec![x.clone()])
                    } else {
                        lower.float_stage("ElementWiseMultiply", vec![x.clone(), x.clone()])
                    };
                    if wide {
                        lower.ordered_sum(terms, &reduced_dims)
                    } else {
                        lower.reduce("ReduceSum", terms, &reduced_dims)
                    }
                }
            };
            if matches!(norm, Norm::L2) {
                denominator = lower.stage(
                    "ElementWiseSquareRoot",
                    vec![denominator],
                    lower.float_type,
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
                vec![is_zero.clone(), one, denominator],
                lower.float_type,
                &reduced_dims,
                Vec::new(),
            );
            if wide {
                let quotient = lower.float_stage("ElementWiseDivide", vec![x.clone(), denominator]);
                let values = lower.float_stage("ElementWiseSelect", vec![is_zero, x, quotient]);
                lower.emit("Cast", vec![values], y, Vec::new());
            } else {
                lower.emit("ElementWiseDivide", vec![x, denominator], y, Vec::new());
            }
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
        DataType::Float64 => Some(QNN_DATATYPE_FLOAT_64),
        DataType::Int32 => Some(QNN_DATATYPE_INT_32),
        DataType::Int64 => Some(QNN_DATATYPE_INT_64),
        _ => None,
    }
}

struct Stages<'a> {
    dims: &'a [u32],
    node: &'a Node,
    float_type: Qnn_DataType_t,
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
        if self.float_type == QNN_DATATYPE_FLOAT_64 {
            self.constant(
                name,
                self.float_type,
                values.iter().map(|&x| f64::from(x).to_le_bytes()),
            )
        } else {
            self.constant(
                name,
                self.float_type,
                values.iter().map(|x| x.to_le_bytes()),
            )
        }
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
        self.stage(kind, inputs, self.float_type, self.dims, Vec::new())
    }

    fn float_features(&mut self, input: LoweredTensor) -> LoweredTensor {
        if input.data_type() == self.float_type {
            input
        } else {
            self.float_stage("Cast", vec![input])
        }
    }

    fn emit_float_result(
        &mut self,
        kind: &'static str,
        inputs: Vec<LoweredTensor>,
        output: LoweredTensor,
    ) {
        if output.data_type() == self.float_type {
            self.emit(kind, inputs, output, Vec::new());
        } else {
            let wide = self.float_stage(kind, inputs);
            self.emit("Cast", vec![wide], output, Vec::new());
        }
    }

    fn reduce(
        &mut self,
        kind: &'static str,
        input: LoweredTensor,
        reduced: &[u32],
    ) -> LoweredTensor {
        self.stage(
            kind,
            vec![input],
            self.float_type,
            reduced,
            reduce_axis((reduced.len() - 1) as u32),
        )
    }

    fn ordered_sum(&mut self, terms: LoweredTensor, reduced: &[u32]) -> LoweredTensor {
        let axis = self.dims.len() - 1;
        let mut sum = None;
        for column in 0..self.dims[axis] {
            let indices = LoweredTensor::StaticConstant {
                name: format!("qnn_{}_ml_norm_index_{column}", self.node.id().0),
                data_type: QNN_DATATYPE_INT_32,
                dims: vec![1],
                quant: QuantEncoding::None,
                bytes: (column as i32).to_le_bytes().to_vec(),
            };
            let term = self.stage(
                "Gather",
                vec![terms.clone(), indices],
                self.float_type,
                reduced,
                vec![QnnParamSpec::ScalarI32 {
                    name: "axis",
                    value: axis as i32,
                }],
            );
            sum = Some(match sum {
                None => term,
                Some(sum) => self.stage(
                    "ElementWiseAdd",
                    vec![sum, term],
                    self.float_type,
                    reduced,
                    Vec::new(),
                ),
            });
        }
        sum.expect("nonempty feature width validated")
    }

    fn wide_max(&mut self, input: LoweredTensor, reduced: &[u32]) -> LoweredTensor {
        let nan = self.compare("ElementWiseNotEqual", input.clone(), input.clone());
        let neg_inf = self.floats("max_masked", &[f32::NEG_INFINITY]);
        let numeric = self.float_stage("ElementWiseSelect", vec![nan.clone(), neg_inf, input]);
        let max = self.reduce("ReduceMax", numeric, reduced);

        // A backend may ignore NaNs during ReduceMax; propagate them explicitly.
        let zero = self.floats("max_valid", &[0.0]);
        let one = self.floats("max_invalid", &[1.0]);
        let flags = self.float_stage("ElementWiseSelect", vec![nan, one, zero.clone()]);
        let flag = self.reduce("ReduceMax", flags, reduced);
        let invalid = self.stage(
            "ElementWiseGreater",
            vec![flag, zero],
            QNN_DATATYPE_BOOL_8,
            reduced,
            Vec::new(),
        );
        let nan = self.floats("max_nan", &[f32::NAN]);
        self.stage(
            "ElementWiseSelect",
            vec![invalid, nan, max],
            self.float_type,
            reduced,
            Vec::new(),
        )
    }
}
