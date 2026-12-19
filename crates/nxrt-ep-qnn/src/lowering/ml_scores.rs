//! Shared QNN primitives for static ONNX ML score matrices.

use nxrt_ep_ops::score_transform::{SOFTMAX_ZERO_EPSILON, softmax_zero_f16_cutoff};
use nxrt_ir::Node;
use nxrt_ir::linear_regressor::Transform;
use nxrt_ir::ml_probit::{self, Binary, Unary};

use super::{LoweredQnnOp, LoweredTensor, QnnParamSpec, RuntimeCheck};
use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64,
    Qnn_DataType_t,
};
use crate::shared_context::QuantEncoding;

pub(super) struct ScoreOps<'a> {
    node: &'a Node,
    backend: QnnBackendKind,
    prefix: &'static str,
    data_type: Qnn_DataType_t,
    batch: u32,
    targets: u32,
    pub ops: Vec<LoweredQnnOp>,
}

impl<'a> ScoreOps<'a> {
    pub fn new(
        node: &'a Node,
        backend: QnnBackendKind,
        prefix: &'static str,
        data_type: Qnn_DataType_t,
        batch: u32,
        targets: u32,
    ) -> Self {
        Self {
            node,
            backend,
            prefix,
            data_type,
            batch,
            targets,
            ops: Vec::new(),
        }
    }

    pub fn transform(
        &mut self,
        kind: Transform,
        score: LoweredTensor,
        output: LoweredTensor,
    ) -> Result<()> {
        match kind {
            Transform::None if score == output => {}
            Transform::None => {
                return Err(QnnError::UnsupportedOp {
                    backend: self.backend,
                    node: self.node.name.clone(),
                    op_type: self.node.op_type.clone(),
                    domain: self.node.domain().into(),
                    reason: "bind the untransformed score directly to its QNN output".into(),
                });
            }
            Transform::Logistic if self.data_type == QNN_DATATYPE_FLOAT_64 => {
                let result =
                    super::ml_linear::wide_logistic(self, score, false, output.data_type());
                self.bind_result("LOGISTIC", result, output)?;
            }
            Transform::Logistic => self.emit("Sigmoid", vec![score], output, Vec::new()),
            Transform::Softmax | Transform::SoftmaxZero
                if self.data_type == QNN_DATATYPE_FLOAT_64 =>
            {
                super::ml_linear::wide_softmax(
                    self,
                    score,
                    output,
                    matches!(kind, Transform::SoftmaxZero),
                );
            }
            Transform::Softmax => self.emit("Softmax", vec![score], output, softmax_parameters()),
            Transform::SoftmaxZero => self.softmax_zero(score, output),
            Transform::Probit if self.data_type == QNN_DATATYPE_FLOAT_64 => {
                self.wide_probit(score, output)?;
            }
            Transform::Probit => {
                let result = ml_probit::lower(
                    &mut ProbitQnn {
                        dtype: self.data_type,
                        builder: self,
                        constants: 0,
                    },
                    &score,
                )?;
                self.bind_result("PROBIT", result, output)?;
            }
        }
        Ok(())
    }

    fn bind_result(
        &mut self,
        transform: &str,
        result: LoweredTensor,
        output: LoweredTensor,
    ) -> Result<()> {
        let Some(last) = self.ops.last_mut().filter(|op| {
            op.outputs.as_slice() == std::slice::from_ref(&result)
                && result.data_type() == output.data_type()
                && result.dims() == output.dims()
        }) else {
            return Err(QnnError::UnsupportedOp {
                backend: self.backend,
                node: self.node.name.clone(),
                op_type: self.node.op_type.clone(),
                domain: self.node.domain().into(),
                reason: format!(
                    "could not bind the final {transform} tensor to the QNN score output; check the declared output dtype and shape"
                ),
            });
        };
        last.outputs[0] = output;
        Ok(())
    }

    pub fn wide_probit(&mut self, score: LoweredTensor, output: LoweredTensor) -> Result<()> {
        let quantile = ml_probit::lower_wide(
            &mut ProbitQnn {
                dtype: QNN_DATATYPE_FLOAT_64,
                builder: self,
                constants: 0,
            },
            &score,
        )?;
        if output.data_type() == QNN_DATATYPE_FLOAT_64 {
            self.bind_result("PROBIT", quantile, output)
        } else {
            self.emit("Cast", vec![quantile], output, Vec::new());
            Ok(())
        }
    }

    fn softmax_zero(&mut self, score: LoweredTensor, output: LoweredTensor) {
        let cutoff = if self.data_type == QNN_DATATYPE_FLOAT_16 {
            softmax_zero_f16_cutoff().to_f64()
        } else {
            SOFTMAX_ZERO_EPSILON
        };
        let epsilon = self.constant("mask_cutoff".into(), 1, [cutoff]);
        let neg_inf = self.constant("masked_score".into(), 1, [f64::NEG_INFINITY]);
        let inf = self.constant("nonfinite_score".into(), 1, [f64::INFINITY]);
        let nan = self.constant("invalid_row".into(), 1, [f64::NAN]);
        let zero = self.constant("safe_row".into(), 1, [0.0]);

        let magnitude = self.internal_op(
            "ElementWiseAbs",
            vec![score.clone()],
            self.data_type,
            self.targets,
            Vec::new(),
        );
        let masked = self.internal_op(
            "ElementWiseLessEqual",
            vec![magnitude, epsilon],
            QNN_DATATYPE_BOOL_8,
            self.targets,
            Vec::new(),
        );
        let logits = self.select(masked, neg_inf, score.clone());

        // Mark NaN rows before reduction and keep invalid rows out of backend Softmax.
        let has_nan = self.internal_op(
            "ElementWiseNotEqual",
            vec![score.clone(), score],
            QNN_DATATYPE_BOOL_8,
            self.targets,
            Vec::new(),
        );
        let for_maximum = self.select(has_nan, inf.clone(), logits.clone());
        let maximum = self.internal_op(
            "ReduceMax",
            vec![for_maximum],
            self.data_type,
            1,
            vec![
                QnnParamSpec::TensorU32 {
                    name: "axes",
                    dims: vec![1],
                    values: vec![1],
                },
                QnnParamSpec::ScalarBool {
                    name: "keep_dims",
                    value: true,
                },
            ],
        );
        let magnitude = self.internal_op(
            "ElementWiseAbs",
            vec![maximum],
            self.data_type,
            1,
            Vec::new(),
        );
        let valid = self.compare("ElementWiseLess", magnitude, inf);
        let safe = self.select(valid.clone(), logits, zero);
        let normalized = self.internal_op(
            "Softmax",
            vec![safe],
            self.data_type,
            self.targets,
            softmax_parameters(),
        );
        self.emit(
            "ElementWiseSelect",
            vec![valid, normalized, nan],
            output,
            Vec::new(),
        );
    }

    pub fn name(&self, suffix: &str) -> String {
        format!(
            "qnn_{}_{prefix}_{suffix}",
            self.node.id().0,
            prefix = self.prefix
        )
    }

    pub fn constant(
        &self,
        suffix: String,
        columns: u32,
        values: impl IntoIterator<Item = f64>,
    ) -> LoweredTensor {
        if self.data_type == QNN_DATATYPE_FLOAT_64 {
            return super::ml_linear::wide_table(self, &suffix, columns, values);
        }
        let bytes = if self.data_type == QNN_DATATYPE_FLOAT_16 {
            values
                .into_iter()
                .flat_map(|x| half::f16::from_f64(x).to_le_bytes())
                .collect()
        } else {
            values
                .into_iter()
                .flat_map(|x| (x as f32).to_le_bytes())
                .collect()
        };
        LoweredTensor::StaticConstant {
            name: self.name(&suffix),
            data_type: self.data_type,
            dims: vec![1, columns],
            quant: QuantEncoding::None,
            bytes,
        }
    }

    pub fn internal(&self, data_type: Qnn_DataType_t, rows: u32, columns: u32) -> LoweredTensor {
        self.internal_shaped(data_type, vec![rows, columns])
    }

    pub fn internal_shaped(&self, data_type: Qnn_DataType_t, dims: Vec<u32>) -> LoweredTensor {
        LoweredTensor::Internal {
            name: self.name(&format!("result_{}", self.ops.len())),
            data_type,
            dims,
            quant: QuantEncoding::None,
        }
    }

    pub fn emit(
        &mut self,
        qnn_op_type: &'static str,
        inputs: Vec<LoweredTensor>,
        output: LoweredTensor,
        params: Vec<QnnParamSpec>,
    ) {
        self.ops.push(LoweredQnnOp {
            name: self.name(&format!("op_{}", self.ops.len())),
            qnn_op_type,
            params,
            inputs,
            outputs: vec![output],
        });
    }

    pub fn internal_op(
        &mut self,
        kind: &'static str,
        inputs: Vec<LoweredTensor>,
        dtype: Qnn_DataType_t,
        cols: u32,
        params: Vec<QnnParamSpec>,
    ) -> LoweredTensor {
        let output = self.internal(dtype, self.batch, cols);
        self.emit(kind, inputs, output.clone(), params);
        output
    }

    pub fn compare(
        &mut self,
        kind: &'static str,
        a: LoweredTensor,
        b: LoweredTensor,
    ) -> LoweredTensor {
        self.internal_op(kind, vec![a, b], QNN_DATATYPE_BOOL_8, 1, Vec::new())
    }

    pub fn reject_if_any(&mut self, mask: LoweredTensor, check: RuntimeCheck) {
        let constant = |name, value: f32| LoweredTensor::StaticConstant {
            name: self.name(name),
            data_type: QNN_DATATYPE_FLOAT_32,
            dims: vec![1, 1],
            quant: QuantEncoding::None,
            bytes: value.to_le_bytes().to_vec(),
        };
        let flags = self.internal_op(
            "ElementWiseSelect",
            vec![
                mask,
                constant("status_one", 1.0),
                constant("status_zero", 0.0),
            ],
            QNN_DATATYPE_FLOAT_32,
            1,
            Vec::new(),
        );
        self.emit(
            "ReduceMax",
            vec![flags],
            LoweredTensor::RuntimeStatus {
                node: self.node.id(),
                check,
            },
            reduce_axis(0),
        );
    }

    pub fn select(
        &mut self,
        mask: LoweredTensor,
        yes: LoweredTensor,
        no: LoweredTensor,
    ) -> LoweredTensor {
        self.internal_op(
            "ElementWiseSelect",
            vec![mask, yes, no],
            self.data_type,
            self.targets,
            Vec::new(),
        )
    }
}

pub(super) fn reduce_axis(axis: u32) -> Vec<QnnParamSpec> {
    vec![
        QnnParamSpec::TensorU32 {
            name: "axes",
            dims: vec![1],
            values: vec![axis],
        },
        QnnParamSpec::ScalarBool {
            name: "keep_dims",
            value: true,
        },
    ]
}

fn softmax_parameters() -> Vec<QnnParamSpec> {
    vec![
        QnnParamSpec::ScalarU32 {
            name: "axis",
            value: 1,
        },
        QnnParamSpec::ScalarF32 {
            name: "beta",
            value: 1.0,
        },
    ]
}

struct ProbitQnn<'b, 'node> {
    builder: &'b mut ScoreOps<'node>,
    dtype: Qnn_DataType_t,
    constants: usize,
}

impl ProbitQnn<'_, '_> {
    fn emit(
        &mut self,
        kind: &'static str,
        dtype: Qnn_DataType_t,
        inputs: Vec<LoweredTensor>,
    ) -> LoweredTensor {
        let rows = inputs.iter().map(|t| t.dims()[0]).max().unwrap_or(1);
        let columns = inputs.iter().map(|t| t.dims()[1]).max().unwrap_or(1);
        let output = self.builder.internal(dtype, rows, columns);
        self.builder.emit(kind, inputs, output.clone(), Vec::new());
        output
    }
}

impl<Scalar: Into<f64>> ml_probit::Builder<Scalar> for ProbitQnn<'_, '_> {
    type Value = LoweredTensor;
    type Error = QnnError;

    fn constant(&mut self, value: Scalar) -> Result<LoweredTensor> {
        let name = format!("probit_constant_{}", self.constants);
        self.constants += 1;
        let value = value.into();
        Ok(if self.dtype == QNN_DATATYPE_FLOAT_64 {
            super::ml_linear::wide_table(self.builder, &name, 1, [value])
        } else {
            self.builder.constant(name, 1, [value])
        })
    }

    fn unary(&mut self, op: Unary, input: &LoweredTensor) -> Result<LoweredTensor> {
        let name = match op {
            Unary::Log => "ElementWiseLog",
            Unary::Sqrt => "ElementWiseSquareRoot",
        };
        Ok(self.emit(name, self.dtype, vec![input.clone()]))
    }

    fn binary(
        &mut self,
        op: Binary,
        left: &LoweredTensor,
        right: &LoweredTensor,
    ) -> Result<LoweredTensor> {
        let (name, dtype) = match op {
            Binary::Add => ("ElementWiseAdd", self.dtype),
            Binary::Sub => ("ElementWiseSubtract", self.dtype),
            Binary::Mul => ("ElementWiseMultiply", self.dtype),
            Binary::Div => ("ElementWiseDivide", self.dtype),
            Binary::Less => ("ElementWiseLess", QNN_DATATYPE_BOOL_8),
            Binary::Equal => ("ElementWiseEqual", QNN_DATATYPE_BOOL_8),
        };
        Ok(self.emit(name, dtype, vec![left.clone(), right.clone()]))
    }

    fn select(
        &mut self,
        condition: &LoweredTensor,
        yes: &LoweredTensor,
        no: &LoweredTensor,
    ) -> Result<LoweredTensor> {
        Ok(self.emit(
            "ElementWiseSelect",
            self.dtype,
            vec![condition.clone(), yes.clone(), no.clone()],
        ))
    }
}
