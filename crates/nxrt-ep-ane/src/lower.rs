use super::{DataType, Graph, Node, Result, error};
use ane::{DataType::Float16, Graph as Builder, Tensor};
use nxrt_ir::{ValueId, WeightRef, as_static_shape};
use std::collections::HashMap;

mod tree;

pub(super) struct Plan {
    pub graph: Builder,
    pub inputs: HashMap<Tensor, usize>,
    pub output: Tensor,
}

fn shape(g: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let v = g.value(id);
    let dims = v.tensor_shape().and_then(|s| as_static_shape(s)).ok_or_else(|| error(format!(
        "value {id:?} requires a static nonempty shape, got {:?}; run shape inference before ANE admission", v.tensor_shape()
    )))?;
    let valid_shape = (1..=4).contains(&dims.len())
        && dims.iter().all(|&d| d > 0 && d <= i32::MAX as usize)
        && dims
            .iter()
            .try_fold(2usize, |n, d| n.checked_mul(*d))
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
    if v.tensor_dtype() != Some(DataType::Float16) || !valid_shape {
        return Err(error(format!(
            "value {id:?} requires static nonempty FP16 rank 1..4, got {:?} {:?}",
            v.tensor_dtype(),
            v.tensor_shape()
        )));
    }
    Ok(dims)
}

fn source(b: &Builder, dims: &[usize], bytes: Option<&[u8]>) -> Result<Tensor> {
    let build = |e| error(format!("creating FP16 tensor {dims:?}: {e}"));
    fn make<const N: usize>(
        b: &Builder,
        dims: [usize; N],
        bytes: Option<&[u8]>,
    ) -> std::result::Result<Tensor, ane::GraphError> {
        match bytes {
            Some(data) => b.constant_with_bytes(data, dims, Float16),
            None => b.placeholder(dims, Float16),
        }
    }
    match *dims {
        [a] => make(b, [a], bytes),
        [a, c] => make(b, [a, c], bytes),
        [a, c, d] => make(b, [a, c, d], bytes),
        [a, c, d, e] => make(b, [a, c, d, e], bytes),
        _ => return Err(error(format!("unsupported shape {dims:?}; use rank 1..4"))),
    }
    .map_err(build)
}

// Capability checks run the same shape and operator checks, without copying weights.
pub(super) fn plan(g: &Graph, materialize: bool) -> Result<Plan> {
    let &[target] = g.outputs() else {
        return Err(error("provide a single FP16 graph output"));
    };
    let b = Builder::new();
    let mut tensors = HashMap::new();
    let boundary: HashMap<_, _> = g
        .inputs()
        .iter()
        .copied()
        .enumerate()
        .map(|(slot, id)| (id, slot))
        .collect();
    let mut inputs = HashMap::new();
    for id in g
        .topological_order()
        .map_err(|e| error(format!("invalid graph order: {e}")))?
    {
        let node = g.node(id);
        let &[Some(out)] = node.outputs() else {
            return Err(error(format!("node {id:?} requires one output")));
        };
        let mut args = Vec::new();
        for slot in node.inputs() {
            let Some(value) = *slot else {
                return Err(error(format!("missing operand of {id:?}")));
            };
            let tensor = if let Some(&t) = tensors.get(&value) {
                t
            } else {
                let dims = shape(g, value)?;
                let t = if g.is_constant_initializer(value) {
                    let Some(WeightRef::Inline(w)) = g.initializer(value) else {
                        return Err(error(format!(
                            "resolve initializer {value:?} to inline FP16 bytes before ANE compilation"
                        )));
                    };
                    if w.dtype != DataType::Float16
                        || w.dims != dims
                        || w.checked_expected_bytes() != Some(w.data.len())
                    {
                        return Err(error(format!(
                            "invalid initializer {value:?}; expected FP16 {dims:?}"
                        )));
                    }
                    source(&b, &dims, materialize.then_some(&w.data[..]))?
                } else {
                    let &i = boundary
                        .get(&value)
                        .ok_or_else(|| error(format!("unbound input {value:?} at {id:?}")))?;
                    let t = source(&b, &dims, None)?;
                    inputs.insert(t, i);
                    t
                };
                tensors.insert(value, t);
                t
            };
            args.push(tensor);
        }
        let version = g.effective_opset(node).unwrap_or(0);
        let result = op(&b, node, version, &args).map_err(|e| {
            error(format!(
                "node {id:?} {}::{} opset {version}: {e}",
                node.domain(),
                node.op_type
            ))
        })?;
        let expected = shape(g, out)?;
        if result.shape() != expected {
            return Err(error(format!(
                "node {id:?} inferred {:?}, graph declares {expected:?}; check shape inference",
                result.shape()
            )));
        }
        tensors.insert(out, result);
    }
    if inputs.is_empty() || g.value(target).producer().is_none() {
        return Err(error(
            "provide a graph with a runtime input and a computed output",
        ));
    }
    let output = *tensors
        .get(&target)
        .ok_or_else(|| error("graph output has no ANE binding"))?;
    Ok(Plan {
        graph: b,
        inputs,
        output,
    })
}

fn op(b: &Builder, n: &Node, version: u64, args: &[Tensor]) -> Result<Tensor> {
    if n.domain() == "ai.onnx.ml" && n.op_type == "TreeEnsemble" && n.overload.is_empty() {
        return tree::lower(b, n, version, args);
    }
    let unsupported = || {
        error(format!(
            "unsupported FP16 signature or attributes {:?}; use standard ONNX static operators",
            n.attributes.keys()
        ))
    };
    // The FP16 schemas lowered below do not change between their most recent
    // revisions and opset 29. Do not equate the model import with a new schema.
    if !n.is_default_domain() || !(13..=29).contains(&version) {
        return Err(unsupported());
    }
    let only = |names: &[&str]| n.attributes.keys().all(|s| names.contains(&s.as_str()));
    let axis = || {
        n.attr("axis")
            .map_or(Ok(-1), |a| a.as_int().ok_or_else(unsupported))
    };
    match (n.op_type.as_str(), args) {
        ("MatMul", [x, y]) if only(&[]) => b.matrix_multiplication(x, y, false, false),
        ("Add", [x, y]) if only(&[]) => b.addition(x, y),
        ("Mul", [x, y]) if only(&[]) => b.multiplication(x, y),
        ("Relu", [x]) if only(&[]) => b.relu(x),
        ("Sigmoid", [x]) if only(&[]) => b.sigmoid(x),
        ("Swish", [x])
            if version >= 24
                && only(&["alpha"])
                && n.attr("alpha").is_none_or(|a| a.as_float() == Some(1.0)) =>
        {
            b.sigmoid(x).and_then(|gate| b.multiplication(x, &gate))
        }
        ("Softmax", [x]) if only(&["axis"]) => b.soft_max(x, axis()?),
        ("Transpose", [x]) if only(&["perm"]) => {
            let perm = match n.attr("perm") {
                None => (0..x.shape().len()).rev().collect::<Vec<_>>(),
                Some(a) => a
                    .as_ints()
                    .ok_or_else(unsupported)?
                    .iter()
                    .map(|&i| usize::try_from(i).map_err(|_| unsupported()))
                    .collect::<Result<_>>()?,
            };
            b.transpose(x, perm)
        }
        ("LayerNormalization", [x, scale, rest @ ..])
            if version >= 17 && rest.len() <= 1 && only(&["axis", "epsilon"]) =>
        {
            let a = axis()?;
            if !(a == -1 || a == x.shape().len() as i64 - 1)
                || scale.shape() != &x.shape()[x.shape().len() - 1..]
                || rest.first().is_some_and(|v| v.shape() != scale.shape())
            {
                return Err(unsupported());
            }
            let eps = n
                .attr("epsilon")
                .map_or(Ok(1e-5), |a| a.as_float().ok_or_else(unsupported))?;
            if !eps.is_finite() || eps <= 0. || eps > 65504. {
                return Err(unsupported());
            }
            b.layer_norm(x, &[-1], None, None, eps)
                .and_then(|v| b.multiplication(&v, scale))
                .and_then(|v| match rest.first() {
                    Some(bias) => b.addition(&v, bias),
                    None => Ok(v),
                })
        }
        _ => return Err(unsupported()),
    }
    .map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, TensorData, static_shape};
    fn graph() -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_value(DataType::Float16, static_shape([2, 32]));
        let w = g.create_value(DataType::Float16, static_shape([32, 64]));
        let y = g.create_value(DataType::Float16, static_shape([2, 64]));
        g.add_input(x);
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 4096]).into(),
            ),
        );
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        g.add_output(y);
        g
    }
    fn reject(g: &Graph, reason: &str) {
        for materialize in [false, true] {
            let err = plan(g, materialize)
                .err()
                .expect("must decline")
                .to_string();
            assert!(err.contains(reason), "{err}");
        }
    }
    #[test]
    fn weights_are_embedded_only_when_immutable() {
        let mut g = graph();
        let p = plan(&g, true).unwrap();
        assert_eq!(p.output.shape(), [2, 64]);
        let program = p.graph.program(&[p.output], &[Float16]).unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        let weight = *g.initializers().keys().next().unwrap();
        g.add_input(weight);
        let p = plan(&g, true).unwrap();
        assert_eq!(
            p.graph
                .program(&[p.output], &[Float16])
                .unwrap()
                .feed_tensors()
                .len(),
            2
        );
    }
    #[test]
    fn rejects_wrong_type_and_shape() {
        let mut g = graph();
        let x = g.inputs()[0];
        g.value_mut(x).set_dtype(DataType::Float32);
        reject(&g, "FP16");
        g.value_mut(x).set_dtype(DataType::Float16);
        g.value_mut(x).set_shape(static_shape([4, 32]));
        reject(&g, "inferred");
    }
    #[test]
    fn rejects_dynamic_or_empty_input() {
        let mut g = graph();
        let x = g.inputs()[0];
        let symbol = g.intern_symbol("batch");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Symbolic(symbol));
        reject(&g, "static nonempty");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Static(0));
        reject(&g, "static nonempty");
    }
    #[test]
    fn rejects_unknown_attributes_and_revisions() {
        let mut g = graph();
        g.set_opset_import("", 12);
        reject(&g, "opset 12");
        g.set_opset_import("", 18);
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("transpose".into(), Attribute::Int(1));
        reject(&g, "transpose");
    }

    #[test]
    fn static_fp16_partitions_admit_latest_audited_opset() {
        let mut g = graph();
        g.set_opset_import("", 29);
        assert!(plan(&g, false).is_ok());
        g.set_opset_import("", 30);
        reject(&g, "opset 30");
    }

    #[test]
    fn fp16_sigmoid_and_unit_swish_lower_at_opset_29() {
        let b = Builder::new();
        let x = b.placeholder([1, 16], Float16).unwrap();
        for kind in ["Sigmoid", "Swish"] {
            let mut n = Node::new(NodeId(0), kind, vec![None], vec![]);
            let result = op(&b, &n, 29, &[x]).unwrap();
            assert_eq!(result.shape(), x.shape());
            assert_eq!(
                b.program(&[result], &[Float16])
                    .unwrap()
                    .feed_tensors()
                    .len(),
                1
            );
            if kind == "Swish" {
                assert!(op(&b, &n, 23, &[x]).is_err());
                n.attributes.insert("alpha".into(), Attribute::Float(2.0));
                assert!(op(&b, &n, 29, &[x]).is_err());
            }
        }
    }

    #[test]
    fn ml_tree_lowers_to_an_input_bound_fp16_program() {
        let mut g = Graph::new();
        g.set_opset_import("ai.onnx.ml", 5);
        let x = g.create_named_value("x", DataType::Float16, static_shape([3, 2]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([3, 1]));
        g.add_input(x);
        g.add_output(y);
        let mut n = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        n.set_domain("ai.onnx.ml");
        n.attributes.insert("n_targets".into(), Attribute::Int(1));
        for (name, data) in [
            ("tree_roots", vec![0]),
            ("nodes_featureids", vec![1]),
            ("nodes_truenodeids", vec![0]),
            ("nodes_falsenodeids", vec![1]),
            ("nodes_trueleafs", vec![1]),
            ("nodes_falseleafs", vec![1]),
            ("nodes_missing_value_tracks_true", vec![1]),
            ("leaf_targetids", vec![0, 0]),
        ] {
            n.attributes.insert(name.into(), Attribute::Ints(data));
        }
        n.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![0])),
        );
        for (name, values) in [
            ("nodes_splits", &[0.5f32][..]),
            ("leaf_weights", &[3.0f32, -2.0][..]),
        ] {
            n.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float16,
                    vec![values.len()],
                    values
                        .iter()
                        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                        .collect(),
                )),
            );
        }
        let id = g.insert_node(n);
        for transform in [0, 1, 2, 3, 4] {
            g.node_mut(id)
                .attributes_mut()
                .insert("post_transform".into(), Attribute::Int(transform));
            let p = plan(&g, true).unwrap();
            assert_eq!(p.output.shape(), [3, 1]);
            assert_eq!(
                p.graph
                    .program(&[p.output], &[Float16])
                    .unwrap()
                    .feed_tensors()
                    .len(),
                1
            );
        }
        g.node_mut(id)
            .attributes_mut()
            .insert("nodes_featureids".into(), Attribute::Ints(vec![2]));
        reject(&g, "input width is 2");
    }
    #[test]
    fn rejects_truncated_weight() {
        let mut g = graph();
        let w = *g.initializers().keys().next().unwrap();
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 2]).into(),
            ),
        );
        reject(&g, "invalid initializer");
    }
}
