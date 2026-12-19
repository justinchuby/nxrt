//! Lower small static ML trees to QNN comparison and selection graphs.

use std::collections::HashMap;

use nxrt_ep_ops::tree_ensemble::{Aggregation, Branch, Compare, Forest, PostTransform};
use nxrt_ir::linear_regressor::Transform;
use nxrt_ir::{DataType, Graph, Node};

use super::{
    LoweredTensor, LoweredUnit, QnnParamSpec, ml_linear::wide_table, ml_scores::ScoreOps,
    require_static_dims, tile_multiples,
};
use crate::config::{GpuPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_64,
    QNN_DATATYPE_INT_32,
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
    let mut forest = Forest::parse(node).map_err(|error| unsupported(error.to_string()))?;
    let dtype = forest.dtype();
    let adreno = backend == QnnBackendKind::Gpu
        && runtime.config().gpu.precision == GpuPrecision::UserProvided;
    let data_type = match dtype {
        DataType::Float16 => QNN_DATATYPE_FLOAT_16,
        DataType::Float32 if adreno => QNN_DATATYPE_FLOAT_32,
        DataType::Float64 if adreno => QNN_DATATYPE_FLOAT_64,
        _ => {
            return Err(unsupported(format!(
                "{dtype:?} trees require explicit FP16 tensors or user-provided precision on Adreno for Float32/Float64; use a provider that preserves the tree's precision"
            )));
        }
    };
    if graph.value(*input).dtype() != dtype || graph.value(*output).dtype() != dtype {
        return Err(unsupported(format!(
            "features and scores must match the {dtype:?} tree tensors"
        )));
    }
    let average_divisor = match forest.try_prescale_exact_average() {
        Ok(()) => None,
        Err(_) if matches!(dtype, DataType::Float16 | DataType::Float32) && adreno => {
            Some(forest.roots().len() as f64)
        }
        Err(error) => return Err(unsupported(error.to_string())),
    };
    let vote_type = if average_divisor.is_some() {
        QNN_DATATYPE_FLOAT_64
    } else {
        data_type
    };
    let finite_max = match dtype {
        DataType::Float16 => half::f16::MAX.to_f64(),
        DataType::Float32 => f64::from(f32::MAX),
        _ => f64::MAX,
    };
    let (initial, comparator) = match forest.aggregation() {
        Aggregation::Sum | Aggregation::Average => (0.0, None),
        Aggregation::Min => (finite_max, Some("ElementWiseLess")),
        Aggregation::Max => (-finite_max, Some("ElementWiseGreater")),
    };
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
    let score_bytes = if average_divisor.is_some() {
        size_of::<f64>() as u32
    } else {
        dtype.byte_size() as u32
    };
    if [
        (*features, dtype.byte_size() as u32),
        (targets, score_bytes),
    ]
    .into_iter()
    .any(|(width, bytes)| {
        batch
            .checked_mul(width)
            .and_then(|n| n.checked_mul(bytes))
            .is_none()
    }) {
        return Err(unsupported(format!(
            "reduce the batch, features, or targets to fit QNN's 32-bit {dtype:?} tree buffer sizes"
        )));
    }
    // At most five ops for a threshold split (including its feature and
    // missing-value mask); each membership entry costs a comparison and a select.
    const MAX_OPS: usize = 256;
    const MAX_CONSTANT_SCORES: usize = 4096;
    let post_transform = forest.post_transform();
    // Wide softmax uses one Gather per term and an ordered Add chain.
    let score_cost = if dtype == DataType::Float64
        && matches!(
            post_transform,
            PostTransform::Softmax | PostTransform::SoftmaxZero
        ) {
        forest.targets().saturating_mul(2)
    } else {
        0
    };
    let within_budget = forest
        .postorder()
        .try_fold(
            score_cost.saturating_add(forest.roots().len().saturating_mul(
                1 + usize::from(comparator.is_some()) + 2 * usize::from(average_divisor.is_some()),
            )),
            |cost, (_, split)| {
                let compares = match &split.compare {
                    Compare::Threshold(..) => 1,
                    Compare::Membership(values) => values.len(),
                };
                cost.checked_add(compares.checked_mul(2)?.checked_add(3)?)
                    .filter(|&cost| cost <= MAX_OPS)
            },
        )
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
    let mut builder = ScoreOps::new(node, backend, "tree", data_type, batch, targets);
    let mut columns = HashMap::new();
    let mut leaves = HashMap::new();
    let mut splits: HashMap<_, LoweredTensor> = HashMap::new();
    let seed = builder.constant("seed".into(), 1, [initial]);
    let select_vote = |builder: &mut ScoreOps<'_>, mask, yes, no| {
        builder.internal_op(
            "ElementWiseSelect",
            vec![mask, yes, no],
            vote_type,
            targets,
            Vec::new(),
        )
    };

    for (id, split) in forest.postorder() {
        let mut resolve = |branch| match branch {
            Branch::Interior(index) => splits[&index].clone(),
            Branch::Leaf(index) => leaves
                .entry(index)
                .or_insert_with(|| {
                    let (target, weight) = forest.leaves()[index];
                    let name = format!("leaf_{index}");
                    if let Some(divisor) = average_divisor {
                        // -0.0 is a no-op for both signed zeros on targets without a vote.
                        let votes = (0..forest.targets()).map(|column| {
                            if column == target {
                                weight / divisor
                            } else {
                                -0.0
                            }
                        });
                        wide_table(&builder, &name, targets, votes)
                    } else {
                        let votes = (0..forest.targets())
                            .map(|column| if column == target { weight } else { initial });
                        builder.constant(name, targets, votes)
                    }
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
                select_vote(&mut builder, mask, yes.clone(), no.clone())
            }
            Compare::Membership(values) => {
                let mut selected = no.clone();
                for (i, &member) in values.iter().enumerate() {
                    let member = builder.constant(format!("member_{id}_{i}"), 1, [member]);
                    let mask = builder.compare("ElementWiseEqual", column.clone(), member);
                    selected = select_vote(&mut builder, mask, yes.clone(), selected);
                }
                selected
            }
        };
        let missing = if split.missing { yes } else { no };
        splits.insert(
            id,
            select_vote(&mut builder, is_nan.clone(), missing, selected),
        );
    }
    let mut score = seed;
    let mut rows = 1;
    for (i, root) in forest.roots().iter().enumerate() {
        let vote = &splits[root];
        rows = rows.max(vote.dims()[0]);
        let bind_next = |builder: &ScoreOps<'_>| {
            if i + 1 == forest.roots().len()
                && rows == batch
                && post_transform == PostTransform::None
            {
                y.clone()
            } else {
                builder.internal(data_type, rows, targets)
            }
        };
        if average_divisor.is_some() {
            let wide_score = builder.internal_shaped(QNN_DATATYPE_FLOAT_64, score.dims().to_vec());
            builder.emit("Cast", vec![score], wide_score.clone(), Vec::new());
            let sum = builder.internal(QNN_DATATYPE_FLOAT_64, rows, targets);
            builder.emit(
                "ElementWiseAdd",
                vec![wide_score, vote.clone()],
                sum.clone(),
                Vec::new(),
            );
            score = bind_next(&builder);
            builder.emit("Cast", vec![sum], score.clone(), Vec::new());
            continue;
        }
        let mask = comparator.map(|comparator| {
            // Strict comparisons ignore NaN weights and retain the prior winner on ties.
            let mask = builder.internal(QNN_DATATYPE_BOOL_8, rows, targets);
            builder.emit(
                comparator,
                vec![vote.clone(), score.clone()],
                mask.clone(),
                Vec::new(),
            );
            mask
        });
        let next = bind_next(&builder);
        if let Some(mask) = mask {
            builder.emit(
                "ElementWiseSelect",
                vec![mask, vote.clone(), score],
                next.clone(),
                Vec::new(),
            );
        } else {
            builder.emit(
                "ElementWiseAdd",
                vec![score, vote.clone()],
                next.clone(),
                Vec::new(),
            );
        }
        score = next;
    }
    if rows != batch {
        let expanded = if post_transform == PostTransform::None {
            y.clone()
        } else {
            builder.internal(data_type, batch, targets)
        };
        builder.emit(
            "Tile",
            vec![score],
            expanded.clone(),
            tile_multiples(vec![batch, 1]),
        );
        score = expanded;
    }
    let transform = match post_transform {
        PostTransform::None => Transform::None,
        PostTransform::Logistic => Transform::Logistic,
        PostTransform::Softmax => Transform::Softmax,
        PostTransform::SoftmaxZero => Transform::SoftmaxZero,
        PostTransform::Probit => Transform::Probit,
    };
    builder.transform(transform, score, y)?;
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
