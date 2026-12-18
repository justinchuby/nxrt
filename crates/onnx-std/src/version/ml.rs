//! Revision history for the ONNX ML domain, independent of the standard opset.

use std::collections::{BTreeMap, HashMap};

use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData};

use super::{AdaptResult, ConvertError, OpAdapter, OpsetDomain, VersionConverter};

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
        let attributes = match regressor_attributes(node, graph) {
            Ok(attributes) => attributes,
            Err(reason) => return Ok(AdaptResult::Incompatible { reason }),
        };
        let mut converted = graph.node_mut(node.id());
        converted.set_op_type("TreeEnsemble");
        *converted.attributes_mut() = attributes;
        Ok(AdaptResult::Rewritten)
    }
}

fn regressor_attributes(node: &Node, graph: &Graph) -> Result<HashMap<String, Attribute>, String> {
    let targets = node
        .attr("n_targets")
        .and_then(Attribute::as_int)
        .filter(|&n| n > 0)
        .ok_or("TreeEnsembleRegressor conversion requires a positive n_targets")?;
    let aggregate = match node.attr("aggregate_function") {
        None => 1,
        Some(value) => match value.as_str() {
            Some("SUM") => 1,
            Some("MIN") => 2,
            Some("MAX") => 3,
            _ => return Err("TreeEnsembleRegressor conversion supports SUM, MIN and MAX; retain ML opset 3 when averaging must preserve legacy rounding".into()),
        }
    };
    tree_attributes(node, graph, "target", targets, aggregate)
}

fn tree_attributes(
    node: &Node,
    graph: &Graph,
    prefix: &str,
    target_count: i64,
    aggregate: i64,
) -> Result<HashMap<String, Attribute>, String> {
    let op = node.op_type.as_str();
    let ints = |name| {
        node.attr(name)
            .and_then(Attribute::as_ints)
            .ok_or_else(|| format!("{op} requires literal {name}"))
    };
    let f32s = |name, tensor_name| match (node.attr(name), node.attr(tensor_name)) {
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
            "{op} requires exactly one Float32 {name} or {tensor_name} vector; retain ML opset 3 for other representations"
        )),
    };
    if node
        .attr("post_transform")
        .is_some_and(|a| a.as_str() != Some("NONE"))
        || node.attr("base_values").is_some()
        || node.attr("base_values_as_tensor").is_some()
    {
        return Err(format!(
            "{op} conversion currently requires no base_values or post transform; retain ML opset 3 for these score layouts"
        ));
    }
    let Some(input) = node.input_values().next() else {
        return Err(format!("{op} is missing its feature input"));
    };
    if graph.value(input).tensor_dtype() != Some(DataType::Float32) {
        return Err(format!(
            "{op} conversion requires a Float32 feature tensor to preserve output precision"
        ));
    }
    let tree_ids = ints("nodes_treeids")?;
    let node_ids = ints("nodes_nodeids")?;
    let features = ints("nodes_featureids")?;
    let true_ids = ints("nodes_truenodeids")?;
    let false_ids = ints("nodes_falsenodeids")?;
    let splits = f32s("nodes_values", "nodes_values_as_tensor")?;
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
    let tree_name = format!("{prefix}_treeids");
    let node_name = format!("{prefix}_nodeids");
    let ids_name = format!("{prefix}_ids");
    let weight_name = format!("{prefix}_weights");
    let weight_tensor_name = format!("{prefix}_weights_as_tensor");
    let target_trees = ints(tree_name.as_str())?;
    let target_nodes = ints(node_name.as_str())?;
    let targets = ints(ids_name.as_str())?;
    let weights = f32s(weight_name.as_str(), weight_tensor_name.as_str())?;
    if [target_trees.len(), target_nodes.len(), targets.len()]
        .iter()
        .any(|&len| len != weights.len())
        || targets
            .iter()
            .any(|&target| !(0..target_count).contains(&target))
    {
        return Err(format!(
            "{op} {prefix}_* vectors must have matching lengths and IDs in 0..{target_count}"
        ));
    }
    if prefix == "class"
        && (targets
            .first()
            .is_none_or(|first| targets.iter().all(|target| target == first))
            || weights.iter().any(|weight| !weight.is_finite()))
    {
        return Err(format!(
            "{op} conversion requires multiple observed class IDs and finite score weights; retain ML opset 3 for binary score expansion"
        ));
    }
    let mut nodes = HashMap::new();
    let mut roots = BTreeMap::new();
    for (i, (&tree, &id)) in tree_ids.iter().zip(node_ids).enumerate() {
        if tree < 0 || id < 0 || nodes.insert((tree, id), i).is_some() {
            return Err(format!("{op} needs unique nonnegative node IDs per tree"));
        }
        roots.entry(tree).or_insert(i);
    }
    let mut leaves = HashMap::new();
    for (i, (&tree, &id)) in target_trees.iter().zip(target_nodes).enumerate() {
        if nodes.get(&(tree, id)).is_none_or(|&i| modes[i] != b"LEAF")
            || leaves.insert((tree, id), i as i64).is_some()
        {
            return Err(format!(
                "{op} requires exactly one weight per leaf and no weights for interior nodes"
            ));
        }
    }
    let mut yes = Vec::with_capacity(n);
    let mut no = Vec::with_capacity(n);
    let mut yes_leaf = Vec::with_capacity(n);
    let mut no_leaf = Vec::with_capacity(n);
    let mut mode_codes = Vec::with_capacity(n);
    let mut v5_features = features.to_vec();
    let branch = |tree, id| -> Result<(i64, i64), String> {
        let row = nodes
            .get(&(tree, id))
            .copied()
            .ok_or_else(|| format!("{op} tree {tree} references missing child {id}"))?;
        if modes[row] == b"LEAF" {
            let leaf = leaves
                .get(&(tree, id))
                .copied()
                .ok_or_else(|| format!("{op} tree {tree} leaf {id} has no weight"))?;
            Ok((leaf, 1))
        } else {
            Ok((row as i64, 0))
        }
    };
    for i in 0..n {
        let (mode, true_child, false_child) = match modes[i].as_slice() {
            b"LEAF" => {
                let leaf = branch(tree_ids[i], node_ids[i])?;
                v5_features[i] = 0;
                (0, leaf, leaf)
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
                    branch(tree_ids[i], true_ids[i])?,
                    branch(tree_ids[i], false_ids[i])?,
                )
            }
        };
        mode_codes.push(mode);
        yes.push(true_child.0);
        yes_leaf.push(true_child.1);
        no.push(false_child.0);
        no_leaf.push(false_child.1);
    }
    let mut visit = vec![0; n];
    for &root in roots.values() {
        let mut pending = vec![(root, false)];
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
                for (child, leaf) in [(yes[id], yes_leaf[id]), (no[id], no_leaf[id])] {
                    if leaf == 0 {
                        pending.push((child as usize, false));
                    }
                }
            }
        }
    }
    let floats = |data: Vec<f32>| {
        Attribute::Tensor(TensorData::from_raw(
            DataType::Float32,
            vec![data.len()],
            data.into_iter().flat_map(f32::to_le_bytes).collect(),
        ))
    };
    Ok([
        ("n_targets", Attribute::Int(target_count)),
        ("aggregate_function", Attribute::Int(aggregate)),
        (
            "tree_roots",
            Attribute::Ints(roots.into_values().map(|i| i as i64).collect()),
        ),
        ("nodes_featureids", Attribute::Ints(v5_features)),
        (
            "nodes_modes",
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![n], mode_codes)),
        ),
        ("nodes_splits", floats(splits)),
        ("nodes_truenodeids", Attribute::Ints(yes)),
        ("nodes_falsenodeids", Attribute::Ints(no)),
        ("nodes_trueleafs", Attribute::Ints(yes_leaf)),
        ("nodes_falseleafs", Attribute::Ints(no_leaf)),
        ("nodes_missing_value_tracks_true", Attribute::Ints(missing)),
        ("leaf_targetids", Attribute::Ints(targets.to_vec())),
        ("leaf_weights", floats(weights)),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect())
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
        return Err("TreeEnsembleClassifier conversion requires a standard ONNX import of at least 13 for ArgMax and Gather; upgrade the standard domain first".into());
    }
    let classes = node.attr("classlabels_int64s").and_then(Attribute::as_ints)
        .filter(|classes| classes.len() >= 3 && node.attr("classlabels_strings").is_none())
        .ok_or("TreeEnsembleClassifier conversion currently requires at least three INT64 class labels; retain ML opset 3 for string labels or binary score expansion")?;
    let targets = i64::try_from(classes.len()).map_err(|_| "class label count exceeds INT64")?;
    let attributes = tree_attributes(node, graph, "class", targets, 1)?;
    let batch = graph
        .value(*input)
        .tensor_shape()
        .and_then(|shape| shape.first().copied());
    let indices = graph.create_value(DataType::Int64, batch.into_iter().collect());
    if batch.is_none() {
        graph.mark_value_shape_unknown(indices);
    }
    let label_vector = graph.create_value(DataType::Int64, nxrt_ir::static_shape([classes.len()]));
    let mut constants = Node::new(NodeId(0), "Constant", vec![], vec![label_vector]);
    constants.attributes.insert(
        "value".into(),
        Attribute::Tensor(TensorData::from_raw(
            DataType::Int64,
            vec![classes.len()],
            classes
                .iter()
                .flat_map(|label| label.to_le_bytes())
                .collect(),
        )),
    );
    let mut ensemble = Node::new(NodeId(0), "TreeEnsemble", vec![Some(*input)], vec![*scores]);
    ensemble.set_domain(OpsetDomain::Ml.name());
    ensemble.name.clone_from(&node.name);
    ensemble.attributes = attributes;
    let mut argmax = Node::new(NodeId(0), "ArgMax", vec![Some(*scores)], vec![indices]);
    argmax.attributes.insert("axis".into(), Attribute::Int(1));
    argmax
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    let labels = Node::new(
        NodeId(0),
        "Gather",
        vec![Some(label_vector), Some(indices)],
        vec![*labels],
    );
    Ok(AdaptResult::Decomposed {
        replacement_nodes: vec![ensemble, constants, argmax, labels],
    })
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
