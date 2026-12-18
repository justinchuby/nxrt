//! Lower small static ML trees to QNN comparison and selection graphs.

use std::collections::HashMap;

use nxrt_ep_ops::score_transform::probit_plan::{self, Binary, Unary};
use nxrt_ep_ops::score_transform::{SOFTMAX_ZERO_EPSILON, softmax_zero_f16_cutoff};
use nxrt_ep_ops::tree_ensemble::{Branch, Compare, Forest, PostTransform};
use nxrt_ir::{DataType, Graph, Node};

use super::{LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, require_static_dims};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_32,
    Qnn_DataType_t,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "TreeEnsemble"
}

pub(super) fn lower(runtime: &QnnRuntime, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let backend = runtime.backend();
    let unsupported = |reason: String| QnnError::UnsupportedOp {
        backend,
        node: node.name.clone(),
        op_type: node.op_type.clone(),
        domain: node.domain().into(),
        reason,
    };
    if graph.effective_opset(node) != Some(5) || !node.overload.is_empty() {
        return Err(unsupported(
            "use the standard ML TreeEnsemble at opset 5".into(),
        ));
    }
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported(
            "bind one feature tensor and one score output".into(),
        ));
    };
    let forest = Forest::parse(node).map_err(|error| unsupported(error.to_string()))?;
    let dtype = forest.dtype();
    let data_type = match dtype {
        DataType::Float16 => QNN_DATATYPE_FLOAT_16,
        DataType::Float32
            if backend == QnnBackendKind::Gpu
                && runtime.config().gpu.precision == GpuPrecision::UserProvided =>
        {
            QNN_DATATYPE_FLOAT_32
        }
        _ => {
            return Err(unsupported(format!(
                "{dtype:?} trees require explicit FP16 tensors on HTP or user-provided FP32 precision on Adreno; use a provider that preserves the tree's precision"
            )));
        }
    };
    if graph.value(*input).dtype() != dtype || graph.value(*output).dtype() != dtype {
        return Err(unsupported(format!(
            "features and scores must match the {dtype:?} tree tensors"
        )));
    }
    if !forest.sums() {
        return Err(unsupported(
            "this QNN lowering supports SUM aggregation; use a traversal-based EP for other modes"
                .into(),
        ));
    }
    let input_dims = require_static_dims(backend, graph, *input)?;
    let output_dims = require_static_dims(backend, graph, *output)?;
    let [batch, features] = input_dims.as_slice() else {
        return Err(unsupported(
            "specialize features to static [batch, features]".into(),
        ));
    };
    let targets = u32::try_from(forest.targets())
        .map_err(|_| unsupported("reduce n_targets to fit a QNN tensor extent".into()))?;
    if *batch == 0 || *features == 0 || output_dims != [*batch, targets] {
        return Err(unsupported(
            "bind nonempty [batch, features] and [batch, n_targets] tensors".into(),
        ));
    }
    // At most five ops for a threshold split (including its feature and
    // missing-value mask); each membership entry costs a comparison and a select.
    const MAX_OPS: usize = 256;
    const MAX_CONSTANT_SCORES: usize = 4096;
    let post_transform = forest.post_transform();
    let within_budget = forest
        .postorder()
        .try_fold(forest.roots().len(), |cost, (_, split)| {
            let compares = match &split.compare {
                Compare::Threshold(..) => 1,
                Compare::Membership(values) => values.len(),
            };
            cost.checked_add(compares.checked_mul(2)?.checked_add(3)?)
                .filter(|&cost| cost <= MAX_OPS)
        })
        .is_some();
    if !within_budget
        || forest.leaves().len().saturating_mul(forest.targets()) > MAX_CONSTANT_SCORES
    {
        return Err(unsupported(format!(
            "tree exceeds the QNN expansion budget ({MAX_OPS} ops or {MAX_CONSTANT_SCORES} constant scores); use a traversal-based EP"
        )));
    }

    let batch = *batch;
    let features = *features;
    let onnx = |value_id, dims| LoweredTensor::OnnxValue {
        value_id,
        data_type,
        dims,
        quant: QuantEncoding::None,
    };
    let x = onnx(*input, input_dims);
    let y = onnx(*output, output_dims);
    let mut builder = TreeOps {
        node,
        data_type,
        batch,
        targets,
        ops: Vec::new(),
    };
    let mut columns = HashMap::new();
    let mut leaves = HashMap::new();
    let mut splits: HashMap<_, LoweredTensor> = HashMap::new();
    let zero = builder.constant("zero".into(), 1, [0.0]);

    for (id, split) in forest.postorder() {
        let mut resolve = |branch| match branch {
            Branch::Interior(index) => splits[&index].clone(),
            Branch::Leaf(index) => leaves
                .entry(index)
                .or_insert_with(|| {
                    let (target, weight) = forest.leaves()[index];
                    builder.constant(
                        format!("leaf_{index}"),
                        targets,
                        (0..forest.targets())
                            .map(|column| if column == target { weight } else { 0.0 }),
                    )
                })
                .clone(),
        };
        let yes = resolve(split.yes);
        let no = resolve(split.no);
        if matches!((split.yes, split.no), (Branch::Leaf(a), Branch::Leaf(b)) if a == b) {
            splits.insert(id, yes);
            continue;
        }
        let feature = i32::try_from(split.feature)
            .ok()
            .filter(|&column| (column as u32) < features)
            .ok_or_else(|| {
                unsupported(format!(
                    "split {id} needs feature {} but the input width is {features}",
                    split.feature
                ))
            })?;
        let (column, is_nan) = columns.entry(feature).or_insert_with(|| {
            let column = if features == 1 {
                x.clone()
            } else {
                let indices = LoweredTensor::StaticConstant {
                    name: builder.name(&format!("feature_{feature}")),
                    data_type: QNN_DATATYPE_INT_32,
                    dims: vec![1],
                    quant: QuantEncoding::None,
                    bytes: feature.to_le_bytes().to_vec(),
                };
                builder.internal_op(
                    "Gather",
                    vec![x.clone(), indices],
                    data_type,
                    1,
                    vec![QnnParamSpec::ScalarI32 {
                        name: "axis",
                        value: 1,
                    }],
                )
            };
            let is_nan = builder.compare("ElementWiseNotEqual", column.clone(), column.clone());
            (column, is_nan)
        });
        let selected = match &split.compare {
            Compare::Threshold(mode, threshold) => {
                const COMPARATORS: [&str; 6] = [
                    "ElementWiseLessEqual",
                    "ElementWiseLess",
                    "ElementWiseGreaterEqual",
                    "ElementWiseGreater",
                    "ElementWiseEqual",
                    "ElementWiseNotEqual",
                ];
                let threshold = builder.constant(format!("threshold_{id}"), 1, [*threshold]);
                let mask =
                    builder.compare(COMPARATORS[usize::from(*mode)], column.clone(), threshold);
                builder.select(mask, yes.clone(), no.clone())
            }
            Compare::Membership(values) => {
                let mut selected = no.clone();
                for (i, &member) in values.iter().enumerate() {
                    let member = builder.constant(format!("member_{id}_{i}"), 1, [member]);
                    let mask = builder.compare("ElementWiseEqual", column.clone(), member);
                    selected = builder.select(mask, yes.clone(), selected);
                }
                selected
            }
        };
        let missing = if split.missing { yes } else { no };
        splits.insert(id, builder.select(is_nan.clone(), missing, selected));
    }
    if columns.is_empty() {
        return Err(unsupported("constant-only forests have no feature-dependent QNN computation; use a provider with constant tree support".into()));
    }

    let mut score = zero;
    let mut rows = 1;
    for (i, root) in forest.roots().iter().enumerate() {
        let vote = &splits[root];
        rows = rows.max(vote.dims()[0]);
        let next = if i + 1 == forest.roots().len() && post_transform == PostTransform::None {
            y.clone()
        } else {
            builder.internal(data_type, rows, targets)
        };
        builder.emit(
            "ElementWiseAdd",
            vec![score, vote.clone()],
            next.clone(),
            Vec::new(),
        );
        score = next;
    }
    match post_transform {
        PostTransform::None => {}
        PostTransform::Logistic => builder.emit("Sigmoid", vec![score], y, Vec::new()),
        PostTransform::Softmax => builder.emit("Softmax", vec![score], y, softmax_parameters()),
        PostTransform::SoftmaxZero => builder.softmax_zero(score, y),
        PostTransform::Probit => {
            let result = probit_plan::lower(
                &mut ProbitQnn {
                    builder: &mut builder,
                    constants: 0,
                },
                &score,
            )?;
            let Some(last) = builder
                .ops
                .last_mut()
                .filter(|op| op.outputs.as_slice() == std::slice::from_ref(&result))
            else {
                return Err(unsupported(
                    "could not bind the final PROBIT tensor to the QNN tree output".into(),
                ));
            };
            last.outputs[0] = y;
        }
    }
    if builder.ops.len() > MAX_OPS {
        return Err(unsupported(format!(
            "tree and score transform exceed the QNN expansion budget of {MAX_OPS} ops; use a traversal-based EP"
        )));
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: builder.ops,
    })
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

struct TreeOps<'a> {
    node: &'a Node,
    data_type: Qnn_DataType_t,
    batch: u32,
    targets: u32,
    ops: Vec<LoweredQnnOp>,
}

struct ProbitQnn<'b, 'node> {
    builder: &'b mut TreeOps<'node>,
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

impl probit_plan::Builder for ProbitQnn<'_, '_> {
    type Value = LoweredTensor;
    type Error = QnnError;

    fn constant(&mut self, value: f32) -> Result<LoweredTensor> {
        let name = format!("probit_constant_{}", self.constants);
        self.constants += 1;
        Ok(self.builder.constant(name, 1, [f64::from(value)]))
    }

    fn unary(&mut self, op: Unary, input: &LoweredTensor) -> Result<LoweredTensor> {
        let name = match op {
            Unary::Log => "ElementWiseLog",
            Unary::Sqrt => "ElementWiseSquareRoot",
        };
        Ok(self.emit(name, self.builder.data_type, vec![input.clone()]))
    }

    fn binary(
        &mut self,
        op: Binary,
        left: &LoweredTensor,
        right: &LoweredTensor,
    ) -> Result<LoweredTensor> {
        let (name, dtype) = match op {
            Binary::Add => ("ElementWiseAdd", self.builder.data_type),
            Binary::Sub => ("ElementWiseSubtract", self.builder.data_type),
            Binary::Mul => ("ElementWiseMultiply", self.builder.data_type),
            Binary::Div => ("ElementWiseDivide", self.builder.data_type),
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
            self.builder.data_type,
            vec![condition.clone(), yes.clone(), no.clone()],
        ))
    }
}

impl TreeOps<'_> {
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

    fn name(&self, suffix: &str) -> String {
        format!("qnn_{}_tree_{suffix}", self.node.id().0)
    }

    fn constant(
        &self,
        suffix: String,
        columns: u32,
        values: impl IntoIterator<Item = f64>,
    ) -> LoweredTensor {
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

    fn internal(&self, data_type: Qnn_DataType_t, rows: u32, columns: u32) -> LoweredTensor {
        LoweredTensor::Internal {
            name: self.name(&format!("result_{}", self.ops.len())),
            data_type,
            dims: vec![rows, columns],
            quant: QuantEncoding::None,
        }
    }

    fn emit(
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

    fn internal_op(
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

    fn compare(&mut self, kind: &'static str, a: LoweredTensor, b: LoweredTensor) -> LoweredTensor {
        self.internal_op(kind, vec![a, b], QNN_DATATYPE_BOOL_8, 1, Vec::new())
    }

    fn select(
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
