//! Revision history for the ONNX ML domain, independent of the standard opset.

use std::collections::{BTreeMap, HashMap};

use nxrt_ir::{Attribute, DataType, Graph, Node, TensorData};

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
    let ints = |name| {
        node.attr(name)
            .and_then(Attribute::as_ints)
            .ok_or_else(|| format!("TreeEnsembleRegressor requires literal {name}"))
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
            "TreeEnsembleRegressor requires exactly one Float32 {name} or {tensor_name} vector; retain ML opset 3 for other representations"
        )),
    };
    let compatible_string =
        |name, expected| node.attr(name).is_none_or(|a| a.as_str() == Some(expected));
    if node.attr("n_targets").and_then(Attribute::as_int) != Some(1)
        || !compatible_string("aggregate_function", "SUM")
        || !compatible_string("post_transform", "NONE")
        || node.attr("base_values").is_some()
        || node.attr("base_values_as_tensor").is_some()
    {
        return Err("TreeEnsembleRegressor conversion currently requires one target, SUM, no base_values, and no post transform; retain ML opset 3 for other score layouts".into());
    }
    let Some(input) = node.input_values().next() else {
        return Err("TreeEnsembleRegressor is missing its feature input".into());
    };
    if graph.value(input).tensor_dtype() != Some(DataType::Float32) {
        return Err("TreeEnsembleRegressor conversion requires a Float32 feature tensor to preserve output precision".into());
    }
    let tree_ids = ints("nodes_treeids")?;
    let node_ids = ints("nodes_nodeids")?;
    let features = ints("nodes_featureids")?;
    let true_ids = ints("nodes_truenodeids")?;
    let false_ids = ints("nodes_falsenodeids")?;
    let splits = f32s("nodes_values", "nodes_values_as_tensor")?;
    let Some(Attribute::Strings(modes)) = node.attr("nodes_modes") else {
        return Err("TreeEnsembleRegressor requires literal nodes_modes".into());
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
        return Err("TreeEnsembleRegressor nodes_* vectors must have matching nonzero lengths and valid missing-value flags".into());
    }
    let target_trees = ints("target_treeids")?;
    let target_nodes = ints("target_nodeids")?;
    let targets = ints("target_ids")?;
    let weights = f32s("target_weights", "target_weights_as_tensor")?;
    if [target_trees.len(), target_nodes.len(), targets.len()]
        .iter()
        .any(|&len| len != weights.len())
        || targets.iter().any(|&target| target != 0)
    {
        return Err("TreeEnsembleRegressor target_* vectors must have matching lengths and target IDs of zero".into());
    }
    let mut nodes = HashMap::new();
    let mut roots = BTreeMap::new();
    for (i, (&tree, &id)) in tree_ids.iter().zip(node_ids).enumerate() {
        if tree < 0 || id < 0 || nodes.insert((tree, id), i).is_some() {
            return Err("TreeEnsembleRegressor needs unique nonnegative node IDs per tree".into());
        }
        roots.entry(tree).or_insert(i);
    }
    let mut leaves = HashMap::new();
    for (i, (&tree, &id)) in target_trees.iter().zip(target_nodes).enumerate() {
        if nodes.get(&(tree, id)).is_none_or(|&i| modes[i] != b"LEAF")
            || leaves.insert((tree, id), i as i64).is_some()
        {
            return Err("TreeEnsembleRegressor requires exactly one weight per leaf and no weights for interior nodes".into());
        }
    }
    let mut yes = Vec::with_capacity(n);
    let mut no = Vec::with_capacity(n);
    let mut yes_leaf = Vec::with_capacity(n);
    let mut no_leaf = Vec::with_capacity(n);
    let mut mode_codes = Vec::with_capacity(n);
    let mut v5_features = features.to_vec();
    let branch = |tree, id| -> Result<(i64, i64), String> {
        let row = nodes.get(&(tree, id)).copied().ok_or_else(|| {
            format!("TreeEnsembleRegressor tree {tree} references missing child {id}")
        })?;
        if modes[row] == b"LEAF" {
            let leaf = leaves.get(&(tree, id)).copied().ok_or_else(|| {
                format!("TreeEnsembleRegressor tree {tree} leaf {id} has no weight")
            })?;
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
                        return Err(format!(
                            "TreeEnsembleRegressor has an unsupported mode at node {i}"
                        ));
                    }
                };
                if features[i] < 0 {
                    return Err(format!(
                        "TreeEnsembleRegressor node {i} has a negative feature ID"
                    ));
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
                    "TreeEnsembleRegressor tree contains a cycle at node {} in tree {}",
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
        ("n_targets", Attribute::Int(1)),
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
        ("leaf_targetids", Attribute::Ints(vec![0; weights.len()])),
        ("leaf_weights", floats(weights)),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect())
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
            check_float_keys(node).map(|()| AdaptResult::Compatible)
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

fn check_float_keys(node: &Node) -> Result<(), String> {
    match node.attr("keys_floats") {
        Some(Attribute::Floats(keys)) if keys.iter().any(|key| key.is_nan() || *key == 0.0) => {
            Err("LabelEncoder-4 changes lookup equality for NaN and signed zero keys; retain ML opset 2 or explicitly re-encode those keys before upgrading".into())
        }
        Some(Attribute::Ref { .. }) => Err("LabelEncoder floating-point key references must be bound before proving ML opset 4 lookup equivalence".into()),
        _ => Ok(()),
    }
}
