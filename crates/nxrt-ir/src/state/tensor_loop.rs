//! Only the outer graph owns state effects. A closed ONNX Loop exchanges
//! tensors positionally and has no authority to read an enclosing version.
use super::*;

fn fail(detail: impl std::fmt::Display) -> String {
    format!(
        "state graph Loop: {detail}. Use a flat graph or an explicit, closed opset-29 tensor Loop with invariant carries"
    )
}

fn tensor(g: &Graph, id: ValueId) -> Result<(DataType, &[Dim]), String> {
    let v = g.value(id);
    v.tensor_dtype()
        .zip(v.tensor_shape().map(Vec::as_slice))
        .ok_or_else(|| {
            fail(format!(
                "port {:?} ({id:?}) needs tensor dtype and rank",
                v.name
            ))
        })
}

fn control(g: &Graph, id: ValueId, dtype: DataType) -> Result<(), String> {
    if tensor(g, id)? != (dtype, &[]) {
        return Err(fail(format!("control {id:?} must be a scalar {dtype:?}")));
    }
    Ok(())
}

fn graph_attribute(a: &Attribute) -> bool {
    matches!(a, Attribute::Graph(_) | Attribute::Graphs(_))
}

/// Validate the positional interface shared by direct construction and
/// native admission. Body symbols are local, so never equate them with
/// outer symbols by number. This profile requires static per-step shapes.
pub fn validate_tensor_loop_body(body: &Graph) -> Result<(), String> {
    if !body.subgraphs().is_empty() {
        return Err(fail(
            "nested loops and branches need separate effect proofs",
        ));
    }
    body.validate()
        .map_err(|e| fail(format!("invalid body {e:?}")))?;
    let [iteration, running, carries @ ..] = body.inputs() else {
        return Err(fail("body needs iteration and condition inputs"));
    };
    let [keep, results @ ..] = body.outputs() else {
        return Err(fail("body needs a condition result"));
    };
    if carries.is_empty() || results.len() < carries.len() {
        return Err(fail(format!(
            "body needs one or more carries with matching results, got {} carries and {} results",
            carries.len(),
            results.len()
        )));
    }
    // A GraphProto inherits model imports. Before serialization a builder
    // may already record the default opset on the child.
    if !body.model_functions.is_empty()
        || body
            .opset_imports()
            .iter()
            .any(|(domain, &v)| !domain.is_empty() || v != 29)
        || body.nodes().values().any(|n| {
            !n.is_default_domain()
                || !n.overload.is_empty()
                || n.has_runtime_artifact()
                || n.version.is_some_and(|v| v != 29)
                || matches!(n.op_type.as_str(), "If" | "Loop" | "Scan")
                || n.attributes.values().any(graph_attribute)
        })
    {
        return Err(fail(
            "body requires only standard tensor operations without nested graphs",
        ));
    }
    for (id, v) in body.values().iter() {
        if v.is_source() && !v.is_graph_input() && !body.is_initializer(id) {
            return Err(fail(format!(
                "body capture {:?} at {id:?} must be passed explicitly",
                v.name
            )));
        }
        if v.declared_type
            .as_ref()
            .is_some_and(|t| !matches!(t.value, Some(type_proto::Value::TensorType(_))))
        {
            return Err(fail(format!("body value {id:?} must be a tensor")));
        }
    }
    if body.inputs().iter().any(|&id| body.is_initializer(id)) {
        return Err(fail("body formals cannot also be initializers"));
    }
    control(body, *iteration, DataType::Int64)?;
    control(body, *running, DataType::Bool)?;
    control(body, *keep, DataType::Bool)?;
    for (i, &id) in results.iter().enumerate() {
        let ty = tensor(body, id)?;
        if ty.1.iter().any(|d| !d.is_static()) {
            return Err(fail(format!(
                "body result {i} needs a fixed shape for zero trips"
            )));
        }
        if let Some(&input) = carries.get(i)
            && tensor(body, input)? != ty
        {
            return Err(fail(format!("body carry {i} changes dtype or shape")));
        }
    }
    Ok(())
}

fn check_loop(g: &Graph, node: &Node, body: &Graph) -> Result<(), String> {
    validate_tensor_loop_body(body)?;
    if node.inputs().len() != body.inputs().len()
        || node.outputs().len() != body.outputs().len() - 1
        || node
            .inputs()
            .iter()
            .chain(node.outputs())
            .any(Option::is_none)
        || node.has_runtime_artifact()
        || node.version.is_some_and(|v| v != 29)
        || !node.overload.is_empty()
        || node
            .attributes
            .iter()
            .any(|(k, v)| k != "body" || !matches!(v, Attribute::Graph(_)))
    {
        return Err(fail(
            "bind both controls, every carry and every scan exactly once by position",
        ));
    }
    for (i, (actual, &formal)) in node.input_values().zip(body.inputs()).enumerate() {
        if tensor(g, actual)? != tensor(body, formal)? {
            return Err(fail(format!("input {i} disagrees with its body formal")));
        }
    }
    let count = body.inputs().len() - 2;
    let mut length = None;
    for (i, (actual, &formal)) in node.output_values().zip(&body.outputs()[1..]).enumerate() {
        let (dtype, mut shape) = tensor(g, actual)?;
        if i >= count {
            let [n @ Dim::Symbolic(_), row @ ..] = shape else {
                return Err(fail(format!(
                    "scan output {i} needs a symbolic leading iteration axis"
                )));
            };
            if *length.get_or_insert(*n) != *n {
                return Err(fail(
                    "all scan outputs must share the executed iteration axis",
                ));
            }
            shape = row;
        }
        if (dtype, shape) != tensor(body, formal)? {
            return Err(fail(format!("output {i} disagrees with its body result")));
        }
    }
    Ok(())
}

// Reject nested scopes before the recursive graph validator runs.
pub(super) fn check_scopes(g: &Graph) -> Result<(), String> {
    for ((id, key), body) in g.subgraphs() {
        if !body.subgraphs().is_empty()
            || key.name != "body"
            || key.index.is_some()
            || !g
                .try_node(*id)
                .is_some_and(|n| n.is_default_domain() && n.op_type == "Loop")
        {
            return Err(fail(format!("unsupported subgraph {key} of {id:?}")));
        }
    }
    Ok(())
}

pub(super) fn check_node(g: &Graph, id: NodeId, node: &Node) -> Result<(), String> {
    if node.is_default_domain() && node.op_type == "Loop" {
        let body = g
            .subgraph(id, &"body".into())
            .ok_or_else(|| fail(format!("{id:?} needs an indexed body")))?;
        check_loop(g, node, body).map_err(|e| format!("{id:?} {e}"))?;
    } else if node.attributes.values().any(graph_attribute)
        || matches!(node.op_type.as_str(), "If" | "Scan")
    {
        return Err(fail(format!("unsupported control flow at {id:?}")));
    }
    Ok(())
}
