//! Revision history for the ONNX ML domain, independent of the standard opset.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::convert::Infallible;

use nxrt_ir::ml_probit::{self, Binary, Unary};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId};

use super::{
    AdaptResult, ConvertError, OpAdapter, OpsetDomain, VersionConverter, adapters::initializer,
};

mod legacy_probit;

pub(super) fn revisions(op: &str) -> Option<&'static [u32]> {
    Some(match op {
        "ArrayFeatureExtractor"
        | "Binarizer"
        | "CastMap"
        | "CategoryMapper"
        | "DictVectorizer"
        | "FeatureVectorizer"
        | "Imputer"
        | "LinearClassifier"
        | "LinearRegressor"
        | "Normalizer"
        | "OneHotEncoder"
        | "Scaler"
        | "SVMClassifier"
        | "SVMRegressor"
        | "ZipMap" => &[1],
        "LabelEncoder" => &[1, 2, 4],
        "TreeEnsembleClassifier" | "TreeEnsembleRegressor" => &[1, 3, 5],
        "TreeEnsemble" => &[5],
        _ => return None,
    })
}

pub(super) fn register(converter: &mut VersionConverter) {
    for (from, to) in [(1, 2), (3, 4)] {
        converter.register(LabelEncoder { from, to });
    }
    converter.register(TreeRegressor);
    converter.register(TreeClassifier);
}

struct TreeRegressor;

impl OpAdapter for TreeRegressor {
    fn source(&self) -> (&str, &str, u32) {
        (OpsetDomain::Ml.name(), "TreeEnsembleRegressor", 4)
    }

    fn target_version(&self) -> u32 {
        5
    }

    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError> {
        Ok(regressor_replacement(node, graph)
            .unwrap_or_else(|reason| AdaptResult::Incompatible { reason }))
    }
}

fn regressor_replacement(node: &Node, graph: &mut Graph) -> Result<AdaptResult, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return Err(
            "TreeEnsembleRegressor requires one feature tensor and one score output".into(),
        );
    };
    let targets = node
        .attr("n_targets")
        .and_then(Attribute::as_int)
        .filter(|&n| n > 0)
        .ok_or("TreeEnsembleRegressor conversion requires a positive n_targets")?;
    let precision = tree_precision(node, graph, *input)?;
    let (native_transform, standard_transform, proof) = match node.attr("post_transform") {
        None => (0, None, None),
        Some(transform) => match transform.as_str() {
            Some("NONE") => (0, None, None),
            Some("SOFTMAX") if targets > 1 => (1, Some(RegressorTransform::Softmax), None),
            Some("LOGISTIC") if targets > 1 => (
                2,
                Some(if precision == TreePrecision::Float64 {
                    RegressorTransform::LegacyLogistic
                } else {
                    RegressorTransform::Sigmoid
                }),
                None,
            ),
            Some("SOFTMAX_ZERO") if targets > 1 => (
                3,
                (precision == TreePrecision::Float64).then_some(RegressorTransform::MaskedSoftmax),
                Some(ScoreRangeProof::SoftmaxZero),
            ),
            Some("PROBIT") => (
                4,
                (precision == TreePrecision::Float64).then_some(RegressorTransform::LegacyProbit),
                Some(ScoreRangeProof::Probit),
            ),
            _ => return Err(
                "TreeEnsembleRegressor conversion supports NONE, proven PROBIT, and multi-target LOGISTIC, SOFTMAX, or proven SOFTMAX_ZERO; retain ML opset 3 for other legacy transform profiles".into(),
            ),
        },
    };
    let (aggregate, average) = match node.attr("aggregate_function") {
        None => (1, false),
        Some(value) => match value.as_str() {
            Some("SUM") => (1, false),
            Some("AVERAGE") => (1, true),
            Some("MIN") => (2, false),
            Some("MAX") => (3, false),
            _ => {
                return Err(
                    "TreeEnsembleRegressor aggregate_function must be SUM, AVERAGE, MIN or MAX"
                        .into(),
                );
            }
        },
    };
    let wide_post_transform = precision == TreePrecision::Float64 && standard_transform.is_some();
    let base = if node.attr("base_values").is_some() || node.attr("base_values_as_tensor").is_some()
    {
        let values = precision.read_values(node, "base_values", "base_values_as_tensor")?;
        if i64::try_from(values.len()).ok() != Some(targets) {
            return Err("TreeEnsembleRegressor requires one base value per target".into());
        }
        Some(values)
    } else {
        None
    };
    if (average || base.is_some()) && graph.opset_import("").is_none_or(|version| version < 13) {
        return Err("TreeEnsembleRegressor conversion with averaging or base values requires a standard ONNX import of at least 13 for Div or Add; upgrade the standard domain first".into());
    }
    if proof.is_some() && (aggregate != 1 || average || base.is_some()) {
        return Err("legacy PROBIT and SOFTMAX_ZERO conversion requires SUM without base values; retain ML opset 3 for other score pipelines".into());
    }
    let mut encoded = tree_attributes(
        node,
        precision,
        TreeScores::Regressor {
            targets,
            aggregate,
            proof,
            require_target_coverage: wide_post_transform && base.is_some(),
        },
    )?;
    let score_ops = average || base.is_some();
    if !score_ops && !wide_post_transform {
        if native_transform != 0 {
            encoded
                .attributes
                .insert("post_transform".into(), Attribute::Int(native_transform));
        }
        if precision == TreePrecision::Float32 {
            let mut converted = graph.node_mut(node.id());
            converted.set_op_type("TreeEnsemble");
            *converted.attributes_mut() = encoded.attributes;
            return Ok(AdaptResult::Rewritten);
        }
    }
    let mut replacement_nodes = Vec::new();
    let feature_input = precision.feature_input(graph, *input, &mut replacement_nodes);
    let cast = precision == TreePrecision::Float64;
    let transform = standard_transform.filter(|_| score_ops || wide_post_transform);
    let mut remaining = [average, base.is_some(), cast, transform.is_some()]
        .into_iter()
        .filter(|&stage| stage)
        .count();
    let mut next = |graph: &mut Graph, dtype| {
        if remaining == 0 {
            *output
        } else {
            remaining -= 1;
            typed_like(graph, *output, dtype)
        }
    };
    let mut score = next(graph, precision.dtype());
    replacement_nodes.push(ensemble_node(
        node,
        feature_input,
        score,
        encoded.attributes,
    ));
    if average {
        // Legacy averaging divides once, by the number of original trees,
        // never by the number of v5 replicas used to preserve individual votes.
        let divisor = initializer(
            graph,
            precision.tensor(vec![], vec![encoded.original_trees as f64]),
        );
        let averaged = next(graph, precision.dtype());
        replacement_nodes.push(Node::new(
            NodeId(0),
            "Div",
            vec![Some(score), Some(divisor)],
            vec![averaged],
        ));
        score = averaged;
    }
    if let Some(base) = base {
        let offset = initializer(graph, precision.tensor(vec![base.len()], base));
        let adjusted = next(graph, precision.dtype());
        replacement_nodes.push(Node::new(
            NodeId(0),
            "Add",
            vec![Some(score), Some(offset)],
            vec![adjusted],
        ));
        score = adjusted;
    }
    if cast {
        // Legacy score transforms consume Float32 logits even with Float64 votes.
        let narrowed = next(graph, DataType::Float32);
        replacement_nodes.push(cast_node(score, narrowed, DataType::Float32));
        score = narrowed;
    }
    if let Some(transform) = transform {
        let result = next(graph, DataType::Float32);
        transform.append(graph, score, result, &mut replacement_nodes);
    }
    Ok(AdaptResult::Decomposed { replacement_nodes })
}

#[derive(Clone, Copy)]
enum RegressorTransform {
    Softmax,
    MaskedSoftmax,
    Sigmoid,
    LegacyLogistic,
    LegacyProbit,
}

const LEGACY_SOFTMAX_ZERO_CUTOFF: f32 = 1e-7;

impl RegressorTransform {
    fn append(self, graph: &mut Graph, score: ValueId, output: ValueId, nodes: &mut Vec<Node>) {
        match self {
            Self::Softmax => nodes.push(axis_one_softmax(score, output)),
            Self::MaskedSoftmax => {
                let cutoff =
                    initializer(graph, f32_tensor(vec![1], vec![LEGACY_SOFTMAX_ZERO_CUTOFF]));
                let excluded = initializer(graph, f32_tensor(vec![1], vec![f32::NEG_INFINITY]));
                let magnitude = typed_like(graph, score, DataType::Float32);
                let active = typed_like(graph, score, DataType::Bool);
                let logits = typed_like(graph, score, DataType::Float32);
                // The range proof excludes small nonzero votes and guarantees
                // a positive active score, so masking exact zeros preserves the
                // legacy denominator and avoids the all-masked case.
                for (op, inputs, out) in [
                    ("Abs", vec![Some(score)], magnitude),
                    ("Less", vec![Some(cutoff), Some(magnitude)], active),
                    (
                        "Where",
                        vec![Some(active), Some(score), Some(excluded)],
                        logits,
                    ),
                ] {
                    nodes.push(Node::new(NodeId(0), op, inputs, vec![out]));
                }
                nodes.push(axis_one_softmax(logits, output));
            }
            Self::Sigmoid => nodes.push(Node::new(
                NodeId(0),
                "Sigmoid",
                vec![Some(score)],
                vec![output],
            )),
            Self::LegacyLogistic => {
                let zero = initializer(graph, f32_tensor(vec![1], vec![0.0]));
                let one = initializer(graph, f32_tensor(vec![1], vec![1.0]));
                let magnitude = typed_like(graph, score, DataType::Float32);
                let positive = typed_like(graph, score, DataType::Float32);
                let negative = typed_like(graph, score, DataType::Float32);
                let is_negative = typed_like(graph, score, DataType::Bool);
                // Legacy negative scores subtract the rounded positive sigmoid
                // from one, rather than evaluating a stable negative sigmoid.
                for (op, inputs, out) in [
                    ("Abs", vec![Some(score)], magnitude),
                    ("Sigmoid", vec![Some(magnitude)], positive),
                    ("Sub", vec![Some(one), Some(positive)], negative),
                    ("Less", vec![Some(score), Some(zero)], is_negative),
                    (
                        "Where",
                        vec![Some(is_negative), Some(negative), Some(positive)],
                        output,
                    ),
                ] {
                    nodes.push(Node::new(NodeId(0), op, inputs, vec![out]));
                }
            }
            Self::LegacyProbit => ProbitOnnx {
                graph,
                logits: score,
                nodes,
            }
            .append_legacy(output),
        }
    }
}

fn axis_one_softmax(input: ValueId, output: ValueId) -> Node {
    let mut node = Node::new(NodeId(0), "Softmax", vec![Some(input)], vec![output]);
    node.attributes.insert("axis".into(), Attribute::Int(1));
    node
}

fn typed_like(graph: &mut Graph, input: ValueId, dtype: DataType) -> ValueId {
    let shape = graph.value(input).tensor_shape().cloned();
    let ranked = shape.is_some();
    let output = graph.create_value(dtype, shape.unwrap_or_default());
    if !ranked {
        graph.mark_value_shape_unknown(output);
    }
    output
}

fn cast_node(input: ValueId, output: ValueId, dtype: DataType) -> Node {
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
    cast
}

fn ensemble_node(
    source: &Node,
    input: ValueId,
    output: ValueId,
    attributes: HashMap<String, Attribute>,
) -> Node {
    let mut ensemble = Node::new(NodeId(0), "TreeEnsemble", vec![Some(input)], vec![output]);
    ensemble.set_domain(OpsetDomain::Ml.name());
    ensemble.name.clone_from(&source.name);
    ensemble.attributes = attributes;
    ensemble
}

fn f32_tensor(dims: Vec<usize>, data: Vec<f32>) -> TensorData {
    TensorData::from_raw(
        DataType::Float32,
        dims,
        data.into_iter().flat_map(f32::to_le_bytes).collect(),
    )
}

fn read_f32s(node: &Node, name: &str, tensor_name: &str) -> Result<Vec<f32>, String> {
    match (node.attr(name), node.attr(tensor_name)) {
        (Some(Attribute::Floats(data)), None) => Ok(data.clone()),
        (None, Some(Attribute::Tensor(t)))
            if t.dtype == DataType::Float32
                && t.dims.len() == 1
                && t.dims[0].checked_mul(4) == Some(t.data.len()) =>
        {
            Ok(t.data
                .as_slice()
                .chunks_exact(4)
                .map(|s| f32::from_le_bytes(s.try_into().expect("four bytes")))
                .collect())
        }
        _ => Err(format!(
            "{} requires exactly one Float32 {name} or {tensor_name} vector; retain ML opset 3 for other representations",
            node.op_type
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TreePrecision {
    Float32,
    IntegerFeatures,
    Float64,
}

fn tree_precision(node: &Node, graph: &Graph, input: ValueId) -> Result<TreePrecision, String> {
    let dtype = graph.value(input).tensor_dtype();
    let precision = match dtype {
        Some(DataType::Float32) => return Ok(TreePrecision::Float32),
        Some(DataType::Int32 | DataType::Int64) => TreePrecision::IntegerFeatures,
        Some(DataType::Float64) => TreePrecision::Float64,
        _ => {
            return Err(format!(
                "{} conversion requires Float32, Float64, Int32, or Int64 features; retain ML opset 3 for other input precision",
                node.op_type
            ));
        }
    };
    if graph.opset_import("").is_none_or(|version| version < 13) {
        return Err(format!(
            "{} conversion for {dtype:?} features requires a standard ONNX import of at least 13 for Cast; upgrade the standard domain first",
            node.op_type
        ));
    }
    Ok(precision)
}

impl TreePrecision {
    fn dtype(self) -> DataType {
        match self {
            Self::Float32 | Self::IntegerFeatures => DataType::Float32,
            Self::Float64 => DataType::Float64,
        }
    }

    fn feature_input(self, graph: &mut Graph, input: ValueId, nodes: &mut Vec<Node>) -> ValueId {
        if self != Self::IntegerFeatures {
            return input;
        }
        let output = typed_like(graph, input, DataType::Float32);
        nodes.push(cast_node(input, output, DataType::Float32));
        output
    }

    fn read_values(self, node: &Node, name: &str, tensor_name: &str) -> Result<Vec<f64>, String> {
        if self == Self::Float64
            && let (None, Some(Attribute::Tensor(t))) = (node.attr(name), node.attr(tensor_name))
            && t.dtype == DataType::Float64
        {
            if t.dims.len() != 1 || t.dims[0].checked_mul(8) != Some(t.data.len()) {
                return Err(format!(
                    "{} requires {tensor_name} to be a dense rank-one Float64 tensor with matching storage",
                    node.op_type
                ));
            }
            return Ok(t
                .data
                .as_slice()
                .chunks_exact(8)
                .map(|s| f64::from_le_bytes(s.try_into().expect("eight bytes")))
                .collect());
        }
        read_f32s(node, name, tensor_name).map(|values| values.into_iter().map(f64::from).collect())
    }

    fn tensor(self, dims: Vec<usize>, data: Vec<f64>) -> TensorData {
        match self {
            Self::Float64 => TensorData::from_raw(
                DataType::Float64,
                dims,
                data.into_iter().flat_map(f64::to_le_bytes).collect(),
            ),
            Self::Float32 | Self::IntegerFeatures => TensorData::from_raw(
                DataType::Float32,
                dims,
                data.into_iter()
                    .flat_map(|x| (x as f32).to_le_bytes())
                    .collect(),
            ),
        }
    }
}

struct TreeEncoding {
    attributes: HashMap<String, Attribute>,
    original_trees: usize,
}

#[derive(Clone, Copy)]
struct LegacyRow {
    mode: u8,
    feature: i64,
    threshold: f64,
    missing: i64,
    // Both child IDs index the source nodes before replication.
    children: [usize; 2],
}

struct EncodedRow {
    split: LegacyRow,
    child_indices: [i64; 2],
    leaf_flags: [i64; 2],
}

#[derive(Clone, Copy)]
enum TreeScores<'a> {
    Regressor {
        targets: i64,
        aggregate: i64,
        proof: Option<ScoreRangeProof>,
        require_target_coverage: bool,
    },
    Multiclass {
        classes: i64,
        base: Option<&'a [f32]>,
        transform: Option<ClassifierTransform>,
    },
    Binary(BinaryScores),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BinaryScores {
    Probability,
    Logistic,
}

#[derive(Clone, Copy)]
enum ScoreRangeProof {
    Probit,
    SoftmaxZero,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassifierTransform {
    Logistic,
    Softmax,
    SoftmaxZero,
    Probit,
}

fn tree_attributes(
    node: &Node,
    precision: TreePrecision,
    scores: TreeScores<'_>,
) -> Result<TreeEncoding, String> {
    let (prefix, target_count, aggregate) = match scores {
        TreeScores::Regressor {
            targets, aggregate, ..
        } => ("target", targets, aggregate),
        TreeScores::Multiclass { classes, .. } => ("class", classes, 1),
        TreeScores::Binary(_) => ("class", 1, 1),
    };
    let op = node.op_type.as_str();
    let ints = |name| {
        node.attr(name)
            .and_then(Attribute::as_ints)
            .ok_or_else(|| format!("{op} requires literal {name}"))
    };
    let values = |name, tensor_name| precision.read_values(node, name, tensor_name);
    let tree_ids = ints("nodes_treeids")?;
    let node_ids = ints("nodes_nodeids")?;
    let features = ints("nodes_featureids")?;
    let true_ids = ints("nodes_truenodeids")?;
    let false_ids = ints("nodes_falsenodeids")?;
    let splits = values("nodes_values", "nodes_values_as_tensor")?;
    let Some(Attribute::Strings(modes)) = node.attr("nodes_modes") else {
        return Err(format!("{op} requires literal nodes_modes"));
    };
    let n = tree_ids.len();
    let missing = if node.attr("nodes_missing_value_tracks_true").is_some() {
        ints("nodes_missing_value_tracks_true")?.to_vec()
    } else {
        vec![0; n]
    };
    if n == 0
        || [
            node_ids.len(),
            features.len(),
            true_ids.len(),
            false_ids.len(),
            splits.len(),
            modes.len(),
            missing.len(),
        ]
        .iter()
        .any(|&len| len != n)
        || missing.iter().any(|flag| !matches!(flag, 0 | 1))
    {
        return Err(format!(
            "{op} nodes_* vectors must have matching nonzero lengths and valid missing-value flags"
        ));
    }
    if precision == TreePrecision::IntegerFeatures && matches!(scores, TreeScores::Regressor { .. })
    {
        // Legacy regressor evaluators can compare integers without narrowing.
        // Rounded integers outside this open interval cannot cross a split inside it.
        const EXACT_INTEGER_EDGE: f64 = 16_777_216.0;
        if let Some((id, threshold)) =
            modes
                .iter()
                .zip(&splits)
                .enumerate()
                .find_map(|(id, (mode, &threshold))| {
                    (mode.as_slice() != b"LEAF"
                        && threshold.is_finite()
                        && threshold.abs() >= EXACT_INTEGER_EDGE)
                        .then_some((id, threshold))
                })
        {
            return Err(format!(
                "{op} integer split {id} threshold {threshold} is outside the safe Float32 comparison interval; retain ML opset 3 to avoid changing which leaf an integer reaches"
            ));
        }
    }
    let tree_name = format!("{prefix}_treeids");
    let node_name = format!("{prefix}_nodeids");
    let ids_name = format!("{prefix}_ids");
    let weight_name = format!("{prefix}_weights");
    let weight_tensor_name = format!("{prefix}_weights_as_tensor");
    let target_trees = ints(tree_name.as_str())?;
    let target_nodes = ints(node_name.as_str())?;
    let targets = ints(ids_name.as_str())?;
    let weights = values(weight_name.as_str(), weight_tensor_name.as_str())?;
    if [target_trees.len(), target_nodes.len(), targets.len()]
        .iter()
        .any(|&len| len != weights.len())
    {
        return Err(format!(
            "{op} {prefix}_* vectors must have matching lengths"
        ));
    }
    if let TreeScores::Binary(layout) = scores {
        let valid_weights = weights.iter().all(|&weight| {
            weight.is_finite() && (layout == BinaryScores::Logistic || weight >= 0.0)
        });
        if targets.is_empty() || targets.iter().any(|&target| target != 0) || !valid_weights {
            let profile = match layout {
                BinaryScores::Probability => "probability",
                BinaryScores::Logistic => "LOGISTIC",
            };
            return Err(format!(
                "{op} binary {profile} conversion requires votes only for class ID 0 and finite weights (nonnegative for probability scores); retain ML opset 3 for other binary layouts"
            ));
        }
    }
    if targets
        .iter()
        .any(|&target| !(0..target_count).contains(&target))
    {
        return Err(format!("{op} {prefix}_ids must lie in 0..{target_count}"));
    }
    if matches!(scores, TreeScores::Multiclass { .. })
        && (targets
            .first()
            .is_none_or(|first| targets.iter().all(|target| target == first))
            || weights.iter().any(|weight| !weight.is_finite()))
    {
        return Err(format!(
            "{op} conversion requires multiple observed class IDs and finite score weights for a multiclass layout"
        ));
    }
    let mut nodes = HashMap::new();
    let mut trees = BTreeMap::<i64, Vec<usize>>::new();
    let mut local_index = Vec::with_capacity(n);
    for (i, (&tree, &id)) in tree_ids.iter().zip(node_ids).enumerate() {
        if tree < 0 || id < 0 || nodes.insert((tree, id), i).is_some() {
            return Err(format!("{op} needs unique nonnegative node IDs per tree"));
        }
        let rows = trees.entry(tree).or_default();
        local_index.push(rows.len());
        rows.push(i);
    }
    let mut votes = vec![Vec::new(); n];
    for (i, (&tree, &id)) in target_trees.iter().zip(target_nodes).enumerate() {
        let row = nodes
            .get(&(tree, id))
            .copied()
            .filter(|&row| modes[row] == b"LEAF")
            .ok_or_else(|| {
                format!("{op} weight {i} references a nonleaf or missing node {id} in tree {tree}")
            })?;
        votes[row].push((targets[i], weights[i]));
    }
    let mut legacy = Vec::with_capacity(n);
    let branch = |tree, id| {
        nodes
            .get(&(tree, id))
            .copied()
            .ok_or_else(|| format!("{op} tree {tree} references missing child {id}"))
    };
    for i in 0..n {
        let (mode, feature, children) = match modes[i].as_slice() {
            b"LEAF" => {
                if votes[i].is_empty() {
                    return Err(format!(
                        "{op} tree {} leaf {} has no weights",
                        tree_ids[i], node_ids[i]
                    ));
                }
                (0, 0, [i, i])
            }
            mode => {
                let code = match mode {
                    b"BRANCH_LEQ" => 0,
                    b"BRANCH_LT" => 1,
                    b"BRANCH_GTE" => 2,
                    b"BRANCH_GT" => 3,
                    b"BRANCH_EQ" => 4,
                    b"BRANCH_NEQ" => 5,
                    _ => {
                        return Err(format!("{op} has an unsupported mode at node {i}"));
                    }
                };
                if features[i] < 0 {
                    return Err(format!("{op} node {i} has a negative feature ID"));
                }
                (
                    code,
                    features[i],
                    [
                        branch(tree_ids[i], true_ids[i])?,
                        branch(tree_ids[i], false_ids[i])?,
                    ],
                )
            }
        };
        legacy.push(LegacyRow {
            mode,
            feature,
            children,
            threshold: splits[i],
            missing: missing[i],
        });
    }
    let mut visit = vec![0; n];
    for rows in trees.values() {
        let mut pending = vec![(rows[0], false)];
        while let Some((id, exit)) = pending.pop() {
            if exit {
                visit[id] = 2;
            } else if visit[id] == 1 {
                return Err(format!(
                    "{op} tree contains a cycle at node {} in tree {}",
                    node_ids[id], tree_ids[id]
                ));
            } else if visit[id] == 0 {
                visit[id] = 1;
                pending.push((id, true));
                for child in legacy[id].children {
                    if votes[child].is_empty() {
                        pending.push((child, false));
                    }
                }
            }
        }
    }
    if let TreeScores::Multiclass {
        classes,
        base,
        transform,
    } = scores
    {
        if precision == TreePrecision::Float64 {
            let bounds = exact_classifier_score_bounds(&trees, &votes, classes, base)?;
            if let Some(transform) = transform {
                validate_wide_classifier_label_order(&bounds, transform)?;
            }
        } else if let Some(base) = base {
            validate_class_base_order(&trees, &votes, base)?;
        } else if matches!(
            transform,
            Some(ClassifierTransform::Logistic | ClassifierTransform::Softmax)
        ) {
            validate_class_coverage(&trees, &votes, classes)?;
        }
    }
    if let TreeScores::Binary(layout) = scores {
        match layout {
            BinaryScores::Probability if precision == TreePrecision::Float64 => {
                exact_classifier_score_bounds(&trees, &votes, 1, None)?;
            }
            BinaryScores::Probability => {}
            BinaryScores::Logistic => validate_binary_logistic(&trees, &votes)?,
        }
    }
    if precision == TreePrecision::Float64
        && let TreeScores::Regressor {
            targets,
            aggregate: 2 | 3,
            ..
        } = scores
    {
        validate_wide_extrema(&trees, &votes, targets)?;
    }
    if let TreeScores::Regressor {
        targets,
        require_target_coverage: true,
        ..
    } = scores
        && i64::try_from(guaranteed_targets(&trees, &votes).len()).ok() != Some(targets)
    {
        return Err("Float64 score transforms with base values need a guaranteed vote for every target; retain ML opset 3 when legacy evaluators can disagree on a missing target's base value".into());
    }
    // v5 has one vote at each leaf. Replicate each tree once per vote ordinal
    // and keep the original ordering of trees and votes (not grouped by target).
    // A missing ordinal contributes the reduction's identity to target 0.
    let stages = |rows: &[usize]| rows.iter().map(|&row| votes[row].len()).max().unwrap_or(0);
    let expanded = trees.values().try_fold(0usize, |total, rows| {
        total.checked_add(rows.len().checked_mul(stages(rows))?)
    });
    let limit = nxrt_loader::OnnxLoadLimits::default().expanded_nodes.get();
    let capacity = expanded.filter(|&rows| rows <= limit).ok_or_else(|| {
        format!("{op} v5 vote replication exceeds the {limit}-row expansion limit; retain ML opset 3 or reduce the source ensemble")
    })?;
    if let TreeScores::Regressor {
        targets,
        proof: Some(proof),
        ..
    } = scores
    {
        validate_score_ranges(&trees, &votes, targets, None, proof)?;
    }
    if let TreeScores::Multiclass {
        classes,
        base,
        transform: Some(transform),
    } = scores
    {
        let proof = match transform {
            ClassifierTransform::SoftmaxZero => Some(ScoreRangeProof::SoftmaxZero),
            ClassifierTransform::Probit => Some(ScoreRangeProof::Probit),
            ClassifierTransform::Logistic | ClassifierTransform::Softmax => None,
        };
        if let Some(proof) = proof {
            // A guaranteed positive class excludes absent zero scores from
            // the legacy classifier's winning-label decision.
            validate_score_ranges(&trees, &votes, classes, base, proof)?;
        }
    }
    let finite_max = if precision == TreePrecision::Float64 {
        f64::MAX
    } else {
        f64::from(f32::MAX)
    };
    let identity = match aggregate {
        2 => finite_max,
        3 => -finite_max,
        _ => 0.0,
    };
    let mut all_rows = Vec::with_capacity(capacity);
    let mut all_targets = Vec::new();
    let mut all_weights = Vec::new();
    let mut all_roots = Vec::new();
    let mut leaf_index = vec![0i64; n];
    for rows in trees.values() {
        for stage in 0..stages(rows) {
            let offset = all_rows.len();
            all_roots.push(offset as i64);
            for &row in rows.iter().filter(|&&row| !votes[row].is_empty()) {
                let (target, weight) = votes[row].get(stage).copied().unwrap_or((0, identity));
                leaf_index[row] = all_targets.len() as i64;
                all_targets.push(target);
                all_weights.push(weight);
            }
            for &row in rows {
                let split = legacy[row];
                let leaf_flags = split
                    .children
                    .map(|child| i64::from(!votes[child].is_empty()));
                let child_indices = split.children.map(|child| {
                    if votes[child].is_empty() {
                        (offset + local_index[child]) as i64
                    } else {
                        leaf_index[child]
                    }
                });
                all_rows.push(EncodedRow {
                    split,
                    child_indices,
                    leaf_flags,
                });
            }
        }
    }
    let floats = |data: Vec<f64>| Attribute::Tensor(precision.tensor(vec![data.len()], data));
    let attributes = [
        ("n_targets", Attribute::Int(target_count)),
        ("aggregate_function", Attribute::Int(aggregate)),
        ("tree_roots", Attribute::Ints(all_roots)),
        (
            "nodes_featureids",
            Attribute::Ints(all_rows.iter().map(|row| row.split.feature).collect()),
        ),
        (
            "nodes_modes",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Uint8,
                vec![capacity],
                all_rows.iter().map(|row| row.split.mode).collect(),
            )),
        ),
        (
            "nodes_splits",
            floats(all_rows.iter().map(|row| row.split.threshold).collect()),
        ),
        (
            "nodes_truenodeids",
            Attribute::Ints(all_rows.iter().map(|row| row.child_indices[0]).collect()),
        ),
        (
            "nodes_falsenodeids",
            Attribute::Ints(all_rows.iter().map(|row| row.child_indices[1]).collect()),
        ),
        (
            "nodes_trueleafs",
            Attribute::Ints(all_rows.iter().map(|row| row.leaf_flags[0]).collect()),
        ),
        (
            "nodes_falseleafs",
            Attribute::Ints(all_rows.iter().map(|row| row.leaf_flags[1]).collect()),
        ),
        (
            "nodes_missing_value_tracks_true",
            Attribute::Ints(all_rows.iter().map(|row| row.split.missing).collect()),
        ),
        ("leaf_targetids", Attribute::Ints(all_targets)),
        ("leaf_weights", floats(all_weights)),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect();
    Ok(TreeEncoding {
        attributes,
        original_trees: trees.len(),
    })
}

#[derive(Clone, Copy, Default)]
struct ScoreBounds {
    lower: f64,
    upper: f64,
    magnitude: f64,
    additions: usize,
}

fn validate_score_ranges(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
    targets: i64,
    base: Option<&[f32]>,
    proof: ScoreRangeProof,
) -> Result<(), String> {
    let mut forest = HashMap::<i64, ScoreBounds>::new();
    let mut tree = HashMap::<i64, (ScoreBounds, usize)>::new();
    let mut leaf = HashMap::<i64, (f64, f64, usize)>::new();
    for rows in trees.values() {
        tree.clear();
        let mut leaves = 0;
        for &row in rows.iter().filter(|&&row| !votes[row].is_empty()) {
            leaves += 1;
            leaf.clear();
            for &(target, weight) in &votes[row] {
                if !weight.is_finite() {
                    return Err("legacy score range cannot be proved with nonfinite weights; retain ML opset 3".into());
                }
                if weight != 0.0 {
                    let (sum, mag, additions) = leaf.entry(target).or_default();
                    *sum += weight;
                    *mag += weight.abs();
                    *additions += 1;
                }
            }
            for (&target, &(sum, magnitude, additions)) in &leaf {
                tree.entry(target)
                    .and_modify(|(bounds, count)| {
                        bounds.lower = bounds.lower.min(sum);
                        bounds.upper = bounds.upper.max(sum);
                        bounds.magnitude = bounds.magnitude.max(magnitude);
                        bounds.additions = bounds.additions.max(additions);
                        *count += 1;
                    })
                    .or_insert((
                        ScoreBounds {
                            lower: sum,
                            upper: sum,
                            magnitude,
                            additions,
                        },
                        1,
                    ));
            }
        }
        for (&target, &(bounds, count)) in &tree {
            let total = forest.entry(target).or_default();
            total.lower += if count == leaves {
                bounds.lower
            } else {
                bounds.lower.min(0.0)
            };
            total.upper += if count == leaves {
                bounds.upper
            } else {
                bounds.upper.max(0.0)
            };
            total.magnitude += bounds.magnitude;
            total.additions += bounds.additions;
        }
    }
    if let Some(base) = base {
        for (target, &offset) in base.iter().enumerate() {
            if offset == 0.0 {
                continue;
            }
            let offset = f64::from(offset);
            let total = forest.entry(target as i64).or_default();
            total.lower += offset;
            total.upper += offset;
            total.magnitude += offset.abs();
            total.additions += 1;
        }
    }
    let mut definitely_positive = false;
    for (target, bounds) in &forest {
        // Bound Float32 roundoff even if a legacy evaluator merges per-tree
        // partial sums instead of accumulating individual votes in order.
        let error = 2.0 * bounds.additions as f64 * f64::from(f32::EPSILON);
        let margin = bounds.magnitude * error / (1.0 - error);
        if error >= 1.0 || bounds.magnitude + margin > f64::from(f32::MAX) {
            return Err(format!(
                "target {target} can overflow legacy Float32 scores; retain ML opset 3"
            ));
        }
        let low = bounds.lower - margin;
        let high = bounds.upper + margin;
        match proof {
            ScoreRangeProof::Probit => {
                let argument = |p: f64| 2.0 * p as f32 - 1.0;
                if argument(low) <= -1.0 || argument(high) >= 1.0 {
                    return Err(format!(
                        "legacy PROBIT target {target} is not provably inside (0, 1) after Float32 rounding; retain ML opset 3"
                    ));
                }
            }
            ScoreRangeProof::SoftmaxZero => {
                let cutoff = f64::from(LEGACY_SOFTMAX_ZERO_CUTOFF);
                if low > cutoff {
                    definitely_positive = true;
                } else if high >= -cutoff {
                    return Err(format!(
                        "legacy SOFTMAX_ZERO target {target} can enter the near-zero interval; retain ML opset 3"
                    ));
                }
            }
        }
    }
    match proof {
        ScoreRangeProof::Probit if i64::try_from(forest.len()).ok() != Some(targets) => {
            Err("legacy PROBIT can leave a target at zero without votes; retain ML opset 3".into())
        }
        ScoreRangeProof::SoftmaxZero if !definitely_positive => {
            Err("legacy SOFTMAX_ZERO needs a provably positive unmasked score in every row; retain ML opset 3 for all-masked or underflow-prone rows".into())
        }
        _ => Ok(()),
    }
}

fn validate_class_base_order(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
    base: &[f32],
) -> Result<(), String> {
    // Legacy runtimes seed the sum with the base or add it afterwards.
    // The orders agree when a nonzero base can meet at most one nonzero vote.
    let mut previous_trees = HashSet::new();
    let mut tree_classes = HashSet::new();
    let mut leaf_classes = HashSet::new();
    for rows in trees.values() {
        tree_classes.clear();
        for &row in rows {
            leaf_classes.clear();
            for &(class, weight) in &votes[row] {
                if weight != 0.0 && base[class as usize] != 0.0 {
                    if previous_trees.contains(&class) || !leaf_classes.insert(class) {
                        return Err(format!(
                            "classifier base_values[{class}] can be combined with multiple nonzero votes; retain ML opset 3 because legacy base order can affect rounding"
                        ));
                    }
                    tree_classes.insert(class);
                }
            }
        }
        previous_trees.extend(tree_classes.iter().copied());
    }
    Ok(())
}

fn guaranteed_targets(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
) -> HashSet<i64> {
    let mut covered = HashSet::new();
    for rows in trees.values() {
        let mut leaf_votes = rows
            .iter()
            .map(|&row| &votes[row])
            .filter(|v| !v.is_empty());
        if let Some(first) = leaf_votes.next() {
            let mut common: HashSet<_> = first.iter().map(|&(class, _)| class).collect();
            for leaf in leaf_votes {
                if common.is_empty() {
                    break;
                }
                let present: HashSet<_> = leaf.iter().map(|&(class, _)| class).collect();
                common.retain(|class| present.contains(class));
            }
            covered.extend(common);
        }
    }
    covered
}

fn validate_class_coverage(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
    classes: i64,
) -> Result<(), String> {
    if i64::try_from(guaranteed_targets(trees, votes).len()).ok() != Some(classes) {
        return Err("classifier post-transform requires explicit base values or a guaranteed vote for every class; retain ML opset 3 when absent scores can change the winning class".into());
    }
    Ok(())
}

fn validate_wide_extrema(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
    targets: i64,
) -> Result<(), String> {
    // Legacy evaluators disagree on absent extrema, NaN votes, and zero ties.
    // A guaranteed finite, unambiguous vote makes the v5 sentinel unobservable.
    if i64::try_from(guaranteed_targets(trees, votes).len()).ok() != Some(targets) {
        return Err("Float64 MIN/MAX needs a guaranteed vote for every target; retain ML opset 3 when a target can be absent".into());
    }
    for (row, entries) in votes.iter().enumerate() {
        if targets == 1 && entries.len() > 1 {
            return Err(format!(
                "Float64 MIN/MAX leaf row {row} has multiple votes for a single target; retain ML opset 3 to preserve legacy single-target aggregation"
            ));
        }
        for &(target, weight) in entries {
            if !weight.is_finite() || weight.to_bits() == (-0.0f64).to_bits() {
                return Err(format!(
                    "Float64 MIN/MAX leaf row {row}, target {target}, has a nonfinite or negative-zero weight; retain ML opset 3 to preserve the legacy result"
                ));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct ExactF32Sum {
    // An absolute magnitude bound measured in units of 2^exponent.
    units: u64,
    exponent: i32,
}

impl ExactF32Sum {
    fn from_vote(vote: f64) -> Option<Self> {
        let value = vote as f32;
        if !vote.is_finite() || f64::from(value) != vote || vote.to_bits() == (-0.0f64).to_bits() {
            return None;
        }
        let bits = value.abs().to_bits();
        if bits == 0 {
            return Some(Self::default());
        }
        let biased = (bits >> 23) as i32;
        let significand = if biased == 0 {
            bits
        } else {
            (bits & 0x7f_ffff) | 0x80_0000
        };
        let shift = significand.trailing_zeros();
        Some(Self {
            units: u64::from(significand >> shift),
            exponent: biased.max(1) - 150 + shift as i32,
        })
    }

    fn combine(self, other: Self, mutually_exclusive: bool) -> Option<Self> {
        if other.units == 0 {
            return Some(self);
        }
        if self.units == 0 {
            return Some(other);
        }
        let exponent = self.exponent.min(other.exponent);
        let aligned = |sum: Self| {
            sum.units
                .checked_mul(1u64.checked_shl((sum.exponent - exponent) as u32)?)
        };
        let a = aligned(self)?;
        let b = aligned(other)?;
        let units = if mutually_exclusive {
            a.max(b)
        } else {
            a.checked_add(b)?
        };
        (units <= (1 << 24) && (units as f64) * 2f64.powi(exponent) <= f64::from(f32::MAX))
            .then_some(Self { units, exponent })
    }
}

fn exact_classifier_score_bounds(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
    classes: i64,
    base: Option<&[f32]>,
) -> Result<HashMap<i64, ExactF32Sum>, String> {
    if base.is_none() && i64::try_from(guaranteed_targets(trees, votes).len()).ok() != Some(classes)
    {
        return Err("classifier conversion needs base values or a guaranteed vote for every class; retain ML opset 3 when absent scores can change the label".into());
    }
    let update = |sums: &mut HashMap<i64, ExactF32Sum>, target, bound, alternatives| {
        let sum = sums.entry(target).or_default();
        *sum = sum.combine(bound, alternatives).ok_or_else(|| {
            format!("classifier class {target} can require rounding during Float32 accumulation; retain ML opset 3 to preserve label selection")
        })?;
        Ok::<(), String>(())
    };
    let mut forest = HashMap::new();
    let mut tree = HashMap::new();
    let mut leaf = HashMap::new();
    // Bound the sum of absolute votes on any path, on a common dyadic grid.
    // Every partial sum then fits in Float32 regardless of accumulation order.
    for rows in trees.values() {
        tree.clear();
        for &row in rows {
            leaf.clear();
            for &(target, vote) in &votes[row] {
                let bound = ExactF32Sum::from_vote(vote).filter(|bound| {
                    // A nonzero dyadic on this grid cannot be flushed to zero.
                    bound.units == 0 || bound.exponent >= -126
                }).ok_or_else(|| format!(
                    "classifier class {target} has a weight outside the exact Float32 normal score grid; retain ML opset 3 to preserve label selection"
                ))?;
                update(&mut leaf, target, bound, false)?;
            }
            for (&target, &bound) in &leaf {
                update(&mut tree, target, bound, true)?;
            }
        }
        for (&target, &bound) in &tree {
            update(&mut forest, target, bound, false)?;
        }
    }
    if let Some(base) = base {
        for (target, &vote) in base.iter().enumerate() {
            let bound = ExactF32Sum::from_vote(f64::from(vote))
                .filter(|bound| bound.units == 0 || bound.exponent >= -126)
                .ok_or_else(|| format!(
                    "classifier class {target} has a base value outside the exact Float32 normal score grid; retain ML opset 3"
                ))?;
            update(&mut forest, target as i64, bound, false)?;
        }
    }
    Ok(forest)
}

const CLASSIFIER_ROUNDING_MARGIN: f64 = 32.0 * f32::EPSILON as f64;

fn validate_binary_logistic(
    trees: &BTreeMap<i64, Vec<usize>>,
    votes: &[Vec<(i64, f64)>],
) -> Result<(), String> {
    let bounds = exact_classifier_score_bounds(trees, votes, 1, None)?;
    // Both evaluators transform [-margin, margin]. ONNX Runtime uses a 0.5
    // threshold for nonnegative weights, while the reference picks the first
    // largest transformed score. Bound any positive margin from below by
    // both the sum of per-tree minima and the smallest positive leaf sum.
    if votes.iter().flatten().all(|&(_, weight)| weight >= 0.0) {
        let mut smallest_positive_leaf = f64::INFINITY;
        let mut lower = 0.0;
        for rows in trees.values() {
            let mut smallest_leaf = f64::INFINITY;
            for &row in rows.iter().filter(|&&row| !votes[row].is_empty()) {
                let margin = votes[row].iter().map(|&(_, weight)| weight).sum::<f64>();
                smallest_leaf = smallest_leaf.min(margin);
                if margin > 0.0 {
                    smallest_positive_leaf = smallest_positive_leaf.min(margin);
                }
            }
            lower += smallest_leaf;
        }
        if lower.max(smallest_positive_leaf) <= 0.5 {
            return Err("binary LOGISTIC can disagree at the legacy 0.5 label threshold; retain ML opset 3 unless nonnegative votes prove margins are zero or above 0.5".into());
        }
    }

    if let Some(bound) = bounds.get(&0).filter(|bound| bound.units != 0) {
        // The narrowest gap is between the sigmoid of the smallest nonzero
        // margin and its negation. Saturation at large margins cannot tie them.
        let step = 2f64.powi(bound.exponent);
        let separation = -(-step).exp_m1() / (1.0 + (-step).exp());
        if separation < CLASSIFIER_ROUNDING_MARGIN {
            return Err("binary LOGISTIC can round opposite margins to a tie and change the legacy label; retain ML opset 3".into());
        }
    }
    Ok(())
}

fn validate_wide_classifier_label_order(
    bounds: &HashMap<i64, ExactF32Sum>,
    transform: ClassifierTransform,
) -> Result<(), String> {
    let active = bounds.values().filter(|bound| bound.units != 0);
    let grid = active.clone().map(|bound| bound.exponent).min();
    let spacing = grid.map_or(f64::INFINITY, |exponent| 2f64.powi(exponent));
    // At least this much separation survives the transform before rounding.
    // Softmax compares each term to the maximum term of one, with a shared
    // denominator. Logistic needs an absolute separation across its range.
    let separation = match transform {
        ClassifierTransform::Logistic => {
            let magnitude = active
                .map(|bound| (bound.units as f64) * 2f64.powi(bound.exponent))
                .fold(0.0, f64::max);
            spacing * (-magnitude).exp() * 0.25
        }
        ClassifierTransform::Softmax | ClassifierTransform::SoftmaxZero => -(-spacing).exp_m1(),
        ClassifierTransform::Probit => {
            return if grid.is_some_and(legacy_probit::has_separate_scores) {
                Ok(())
            } else {
                Err("Float64 classifier PROBIT needs a provably separated probability grid; retain ML opset 3 when legacy scores can tie near the center".into())
            };
        }
    };
    // Leave headroom for Float32 primitive errors, including the final divide
    // or the legacy negative-logistic subtraction.
    if separation < CLASSIFIER_ROUNDING_MARGIN {
        return Err("Float64 classifier post-transform can round distinct class scores to a tie and change the legacy label; retain ML opset 3".into());
    }
    Ok(())
}

struct TreeClassifier;

impl OpAdapter for TreeClassifier {
    fn source(&self) -> (&str, &str, u32) {
        (OpsetDomain::Ml.name(), "TreeEnsembleClassifier", 4)
    }

    fn target_version(&self) -> u32 {
        5
    }

    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError> {
        Ok(classifier_replacement(node, graph)
            .unwrap_or_else(|reason| AdaptResult::Incompatible { reason }))
    }
}

fn classifier_replacement(node: &Node, graph: &mut Graph) -> Result<AdaptResult, String> {
    let ([Some(input)], [Some(labels), Some(scores)]) = (node.inputs(), node.outputs()) else {
        return Err(
            "TreeEnsembleClassifier requires one feature tensor and both label and score outputs"
                .into(),
        );
    };
    if graph.opset_import("").is_none_or(|version| version < 13) {
        return Err("TreeEnsembleClassifier conversion requires a standard ONNX import of at least 13 for score expansion and label selection; upgrade the standard domain first".into());
    }
    let precision = tree_precision(node, graph, *input)?;
    enum Labels<'a> {
        Integers(&'a [i64]),
        Strings(&'a [Vec<u8>]),
    }
    let (count, label_mapping) = match (
        node.attr("classlabels_int64s"),
        node.attr("classlabels_strings"),
    ) {
        (Some(Attribute::Ints(classes)), None) => (classes.len(), Labels::Integers(classes)),
        (None, Some(Attribute::Strings(classes))) => (classes.len(), Labels::Strings(classes)),
        _ => return Err("TreeEnsembleClassifier requires exactly one classlabels_int64s or classlabels_strings list".into()),
    };
    let class_count = i64::try_from(count).map_err(|_| "class label count exceeds INT64")?;
    let base = if node.attr("base_values").is_some() || node.attr("base_values_as_tensor").is_some()
    {
        let wide_base = precision.read_values(node, "base_values", "base_values_as_tensor")?;
        let base: Vec<_> = wide_base.iter().map(|&value| value as f32).collect();
        if base.len() != count
            || base.iter().zip(wide_base).any(|(&value, source)| {
                !value.is_finite()
                    || value.to_bits() == (-0.0f32).to_bits()
                    || f64::from(value) != source
            })
        {
            return Err("classifier base_values must contain one finite, exactly Float32-representable value per class, with no negative zero; retain ML opset 3 for other representations".into());
        }
        Some(base)
    } else {
        None
    };
    let transform = match node.attr("post_transform") {
        None => None,
        Some(transform) => match transform.as_str() {
            Some("NONE") => None,
            Some("LOGISTIC") => Some(ClassifierTransform::Logistic),
            Some("SOFTMAX") => Some(ClassifierTransform::Softmax),
            Some("SOFTMAX_ZERO") => Some(ClassifierTransform::SoftmaxZero),
            Some("PROBIT") => Some(ClassifierTransform::Probit),
            _ => return Err(
                "TreeEnsembleClassifier conversion supports NONE, LOGISTIC, SOFTMAX, and range-proven SOFTMAX_ZERO or PROBIT; retain ML opset 3 for other post-transforms".into()
            ),
        },
    };
    let layout = match (class_count, base.as_deref(), transform) {
        (2, None, None) => TreeScores::Binary(BinaryScores::Probability),
        (2, None, Some(ClassifierTransform::Logistic)) => TreeScores::Binary(BinaryScores::Logistic),
        (2, _, _) => return Err("binary tree classifier conversion requires no base values and NONE or label-stable LOGISTIC scores; retain ML opset 3 for other binary score layouts".into()),
        (3.., _, _) => TreeScores::Multiclass {
            classes: class_count,
            base: base.as_deref(),
            transform,
        },
        _ => return Err("TreeEnsembleClassifier requires at least two explicit class labels for conversion; retain ML opset 3 for implicit binary labels".into()),
    };
    let encoded = tree_attributes(node, precision, layout)?;
    let batch = graph
        .value(*input)
        .tensor_shape()
        .and_then(|shape| shape.first().copied());
    let indices = graph.create_value(DataType::Int64, batch.into_iter().collect());
    if batch.is_none() {
        graph.mark_value_shape_unknown(indices);
    }
    let mut matrix = |width| {
        let value = graph.create_value(
            DataType::Float32,
            batch
                .map(|dim| vec![dim, nxrt_ir::Dim::Static(width)])
                .unwrap_or_default(),
        );
        if batch.is_none() {
            graph.mark_value_shape_unknown(value);
        }
        value
    };
    let logits = if transform.is_some() {
        matrix(count)
    } else {
        *scores
    };
    let binary_logistic = matches!(layout, TreeScores::Binary(BinaryScores::Logistic));
    let (ensemble_output, complement) = if matches!(layout, TreeScores::Binary(_)) {
        (matrix(1), Some(matrix(1)))
    } else if base.is_some() {
        (matrix(count), None)
    } else {
        (logits, None)
    };
    let mut replacement_nodes = Vec::new();
    let feature_input = precision.feature_input(graph, *input, &mut replacement_nodes);
    let leaf_output = if precision == TreePrecision::Float64 {
        typed_like(graph, ensemble_output, DataType::Float64)
    } else {
        ensemble_output
    };
    replacement_nodes.push(ensemble_node(
        node,
        feature_input,
        leaf_output,
        encoded.attributes,
    ));
    if leaf_output != ensemble_output {
        replacement_nodes.push(cast_node(leaf_output, ensemble_output, DataType::Float32));
    }
    if let Some(complement) = complement {
        // The serialized class-0 votes carry the positive class score.
        let offset = if binary_logistic { 0.0 } else { 1.0 };
        let offset = initializer(graph, f32_tensor(vec![], vec![offset]));
        replacement_nodes.push(Node::new(
            NodeId(0),
            "Sub",
            vec![Some(offset), Some(ensemble_output)],
            vec![complement],
        ));
        // Broadcast the two score columns without requiring a data-movement kernel.
        let positive_column = initializer(
            graph,
            TensorData::from_raw(DataType::Bool, vec![2], vec![0, 1]),
        );
        replacement_nodes.push(Node::new(
            NodeId(0),
            "Where",
            vec![
                Some(positive_column),
                Some(ensemble_output),
                Some(complement),
            ],
            vec![logits],
        ));
    }
    if let Some(base) = base {
        let offset = initializer(graph, f32_tensor(vec![count], base));
        replacement_nodes.push(Node::new(
            NodeId(0),
            "Add",
            vec![Some(ensemble_output), Some(offset)],
            vec![logits],
        ));
    }
    match (precision, transform) {
        (_, Some(ClassifierTransform::Logistic)) if binary_logistic => {
            RegressorTransform::LegacyLogistic.append(
                graph,
                logits,
                *scores,
                &mut replacement_nodes,
            );
        }
        (TreePrecision::Float64, Some(kind)) => {
            let transform = match kind {
                ClassifierTransform::Logistic => RegressorTransform::LegacyLogistic,
                ClassifierTransform::Softmax => RegressorTransform::Softmax,
                ClassifierTransform::SoftmaxZero => RegressorTransform::MaskedSoftmax,
                ClassifierTransform::Probit => RegressorTransform::LegacyProbit,
            };
            transform.append(graph, logits, *scores, &mut replacement_nodes);
        }
        (_, None) => {}
        (_, Some(ClassifierTransform::Logistic)) => replacement_nodes.push(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(logits)],
            vec![*scores],
        )),
        (_, Some(kind @ (ClassifierTransform::Softmax | ClassifierTransform::SoftmaxZero))) => {
            let score_input = if kind == ClassifierTransform::SoftmaxZero {
                let mask = typed_like(graph, logits, DataType::Bool);
                let masked_scores = typed_like(graph, logits, DataType::Float32);
                let zero = initializer(graph, f32_tensor(vec![], vec![0.0]));
                let excluded = initializer(graph, f32_tensor(vec![], vec![f32::NEG_INFINITY]));
                replacement_nodes.push(Node::new(
                    NodeId(0),
                    "Equal",
                    vec![Some(logits), Some(zero)],
                    vec![mask],
                ));
                replacement_nodes.push(Node::new(
                    NodeId(0),
                    "Where",
                    vec![Some(mask), Some(excluded), Some(logits)],
                    vec![masked_scores],
                ));
                masked_scores
            } else {
                logits
            };
            let mut score_transform =
                Node::new(NodeId(0), "Softmax", vec![Some(score_input)], vec![*scores]);
            score_transform
                .attributes
                .insert("axis".into(), Attribute::Int(1));
            replacement_nodes.push(score_transform);
        }
        (_, Some(ClassifierTransform::Probit)) => {
            let mut builder = ProbitOnnx {
                graph,
                logits,
                nodes: &mut replacement_nodes,
            };
            let selection =
                ml_probit::interior(&mut builder, &logits).unwrap_or_else(|never| match never {});
            replacement_nodes.push(Node::new(
                NodeId(0),
                "Where",
                vec![
                    Some(selection.condition),
                    Some(selection.yes),
                    Some(selection.no),
                ],
                vec![*scores],
            ));
        }
    }
    let mut argmax = Node::new(NodeId(0), "ArgMax", vec![Some(logits)], vec![indices]);
    argmax.attributes.insert("axis".into(), Attribute::Int(1));
    argmax
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    replacement_nodes.push(argmax);
    match label_mapping {
        Labels::Integers(classes) => {
            let label_vector = initializer(
                graph,
                TensorData::from_raw(
                    DataType::Int64,
                    vec![count],
                    classes
                        .iter()
                        .flat_map(|label| label.to_le_bytes())
                        .collect(),
                ),
            );
            replacement_nodes.push(Node::new(
                NodeId(0),
                "Gather",
                vec![Some(label_vector), Some(indices)],
                vec![*labels],
            ));
        }
        Labels::Strings(classes) => {
            let mut labels = Node::new(
                NodeId(0),
                "LabelEncoder",
                vec![Some(indices)],
                vec![*labels],
            );
            labels.set_domain(OpsetDomain::Ml.name());
            labels.attributes.insert(
                "keys_int64s".into(),
                Attribute::Ints((0..class_count).collect()),
            );
            labels.attributes.insert(
                "values_strings".into(),
                Attribute::Strings(classes.to_vec()),
            );
            replacement_nodes.push(labels);
        }
    }
    Ok(AdaptResult::Decomposed { replacement_nodes })
}

struct ProbitOnnx<'a> {
    graph: &'a mut Graph,
    logits: ValueId,
    nodes: &'a mut Vec<Node>,
}

impl ProbitOnnx<'_> {
    fn emit(&mut self, kind: &str, inputs: Vec<Option<ValueId>>, dtype: DataType) -> ValueId {
        let output = typed_like(self.graph, self.logits, dtype);
        self.nodes
            .push(Node::new(NodeId(0), kind, inputs, vec![output]));
        output
    }

    fn append_legacy(&mut self, output: ValueId) {
        let score = self.logits;
        let result = legacy_probit::score(self, &score).unwrap_or_else(|never| match never {});
        self.nodes.push(Node::new(
            NodeId(0),
            "Where",
            vec![Some(result.condition), Some(result.yes), Some(result.no)],
            vec![output],
        ));
    }
}

impl ml_probit::Builder for ProbitOnnx<'_> {
    type Value = ValueId;
    type Error = Infallible;

    fn constant(&mut self, value: f32) -> Result<ValueId, Infallible> {
        Ok(initializer(self.graph, f32_tensor(vec![1], vec![value])))
    }

    fn unary(&mut self, op: Unary, input: &ValueId) -> Result<ValueId, Infallible> {
        let kind = match op {
            Unary::Log => "Log",
            Unary::Sqrt => "Sqrt",
        };
        Ok(self.emit(kind, vec![Some(*input)], DataType::Float32))
    }

    fn binary(
        &mut self,
        op: Binary,
        left: &ValueId,
        right: &ValueId,
    ) -> Result<ValueId, Infallible> {
        let (kind, dtype) = match op {
            Binary::Add => ("Add", DataType::Float32),
            Binary::Sub => ("Sub", DataType::Float32),
            Binary::Mul => ("Mul", DataType::Float32),
            Binary::Div => ("Div", DataType::Float32),
            Binary::Less => ("Less", DataType::Bool),
            Binary::Equal => ("Equal", DataType::Bool),
        };
        Ok(self.emit(kind, vec![Some(*left), Some(*right)], dtype))
    }

    fn select(
        &mut self,
        condition: &ValueId,
        yes: &ValueId,
        no: &ValueId,
    ) -> Result<ValueId, Infallible> {
        Ok(self.emit(
            "Where",
            vec![Some(*condition), Some(*yes), Some(*no)],
            DataType::Float32,
        ))
    }
}

struct LabelEncoder {
    from: u32,
    to: u32,
}

impl OpAdapter for LabelEncoder {
    fn source(&self) -> (&str, &str, u32) {
        (OpsetDomain::Ml.name(), "LabelEncoder", self.from)
    }

    fn target_version(&self) -> u32 {
        self.to
    }

    fn adapt(&self, node: &Node, graph: &mut Graph) -> Result<AdaptResult, ConvertError> {
        let result = if self.from == 1 {
            convert_legacy_labels(node, graph)
        } else {
            convert_float_keys(node, graph)
        };
        Ok(result.unwrap_or_else(|reason| AdaptResult::Incompatible { reason }))
    }
}

fn convert_legacy_labels(node: &Node, graph: &mut Graph) -> Result<AdaptResult, String> {
    let table = nxrt_ir::label_encoder::LegacyTable::parse(node)?;
    let (from, to) = (table.key_dtype, table.value_dtype);
    for (actual, expected) in [
        (node.input_values().next(), from),
        (node.output_values().next(), to),
    ] {
        if actual
            .and_then(|id| graph.value(id).tensor_dtype())
            .is_some_and(|dtype| dtype != DataType::Undefined && dtype != expected)
        {
            return Err(format!(
                "LabelEncoder-1 mapping direction disagrees with the declared types; expected {from:?} to {to:?}"
            ));
        }
    }
    table.install(graph.node_mut(node.id()).attributes_mut());
    Ok(AdaptResult::Rewritten)
}

fn convert_float_keys(node: &Node, graph: &mut Graph) -> Result<AdaptResult, String> {
    let keys = match node.attr("keys_floats") {
        Some(Attribute::Floats(keys)) if keys.iter().any(|key| key.is_nan() || *key == 0.0) => keys,
        Some(Attribute::Ref { .. }) => return Err(
            "LabelEncoder floating-point key references must be bound before proving ML opset 4 lookup equivalence".into()
        ),
        _ => return Ok(AdaptResult::Compatible),
    };
    if graph.opset_import("").is_none_or(|version| version < 26) {
        return Err("LabelEncoder-4 changes equality for NaN and signed zero keys; upgrade ai.onnx to at least 26 so BitCast can preserve the original keys, or retain ML opset 2".into());
    }
    let [Some(data)] = node.inputs() else {
        return Err("LabelEncoder requires a single Float32 input for floating-point keys".into());
    };
    let value = graph.value(*data);
    if value
        .tensor_dtype()
        .is_some_and(|dtype| !matches!(dtype, DataType::Float32 | DataType::Undefined))
    {
        return Err("LabelEncoder input must be Float32 when using keys_floats".into());
    }
    let shape = value.tensor_shape().cloned();
    let cast_out = graph.create_value(DataType::Int32, shape.clone().unwrap_or_default());
    if shape.is_none() {
        graph.mark_value_shape_unknown(cast_out);
    }
    let mut cast = Node::new(NodeId(0), "BitCast", vec![Some(*data)], vec![cast_out]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Int32.to_onnx())),
    );
    graph.insert_node(cast);
    graph.replace_input(node.id(), 0, Some(cast_out));
    let mut lookup = graph.node_mut(node.id());
    lookup.attributes_mut().remove("keys_floats");
    lookup.attributes_mut().insert(
        "keys_tensor".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Int32,
            vec![keys.len()],
            keys.iter().flat_map(|key| key.to_le_bytes()).collect(),
        )),
    );
    Ok(AdaptResult::Rewritten)
}
