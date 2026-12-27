//! Only the outer graph owns state effects. Loop takes positional tensors.
//! If captures immutable tensors by name. Neither can capture a state handle.
use super::*;

fn fail(detail: impl std::fmt::Display) -> String {
    format!(
        "state graph control flow: {detail}. Keep state operations outside flat opset-29 tensor branches or closed loops"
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

fn flat_body(body: &Graph, allow_captures: bool) -> Result<(), String> {
    if !body.subgraphs().is_empty() {
        return Err(fail(
            "nested loops and branches need separate effect proofs",
        ));
    }
    body.validate()
        .map_err(|e| fail(format!("invalid body {e:?}")))?;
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
        if !allow_captures && v.is_source() && !v.is_graph_input() && !body.is_initializer(id) {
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
    Ok(())
}

/// Validate the positional interface shared by direct construction and
/// native admission. Body symbols are local, so never equate them with
/// outer symbols by number. This profile requires static per-step shapes.
pub fn validate_tensor_loop_body(body: &Graph) -> Result<(), String> {
    flat_body(body, false)?;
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

/// Check both arms before committing an If to the parent. The output contract
/// must be independent of the selection. Captures are resolved in the parent.
pub fn validate_tensor_if_branches(then_branch: &Graph, else_branch: &Graph) -> Result<(), String> {
    let count = then_branch.outputs().len();
    if count == 0 || else_branch.outputs().len() != count {
        return Err(fail(
            "If needs the same nonzero number of results in both branches",
        ));
    }
    for (key, body) in [("then_branch", then_branch), ("else_branch", else_branch)] {
        flat_body(body, true).map_err(|e| format!("If {key}: {e}"))?;
        if !body.inputs().is_empty() {
            return Err(fail(format!(
                "If {key} requires lexical tensor captures, remove formal inputs"
            )));
        }
        for (i, &id) in body.outputs().iter().enumerate() {
            let ty = tensor(body, id)?;
            if ty.1.iter().any(|d| !d.is_static())
                || ty != tensor(then_branch, then_branch.outputs()[i])?
            {
                return Err(fail(format!(
                    "If {key} result {i} must have the same fixed shape and dtype in both branches"
                )));
            }
        }
    }
    Ok(())
}

fn check_if(g: &Graph, id: NodeId, node: &Node) -> Result<(), String> {
    let [Some(condition)] = node.inputs() else {
        return Err(fail("If needs one BOOL scalar condition"));
    };
    control(g, *condition, DataType::Bool)?;
    if node.has_runtime_artifact()
        || node.version.is_some_and(|v| v != 29)
        || !node.overload.is_empty()
        || node.attributes.iter().any(|(key, v)| {
            !matches!(key.as_str(), "then_branch" | "else_branch")
                || !matches!(v, Attribute::Graph(_))
        })
    {
        return Err(fail(
            "If accepts only opset 29 and then_branch and else_branch graphs",
        ));
    }
    let branch = |key: &str| {
        g.subgraph(id, &key.into())
            .ok_or_else(|| fail(format!("If needs an indexed {key} graph")))
    };
    let yes = branch("then_branch")?;
    validate_tensor_if_branches(yes, branch("else_branch")?)?;
    if node.outputs().len() != yes.outputs().len() || node.outputs().iter().any(Option::is_none) {
        return Err(fail(
            "If must bind every branch result exactly once by position",
        ));
    }
    for (i, (actual, &formal)) in node.output_values().zip(yes.outputs()).enumerate() {
        if tensor(g, actual)? != tensor(yes, formal)? {
            return Err(fail(format!(
                "If output {i} disagrees with its branch results"
            )));
        }
    }
    Ok(())
}

// Reject nested scopes before the recursive graph validator runs. Resolve
// by name once, not by arena IDs (which are local to each arm). Topological
// sorting includes these same lexical edges and rejects cyclic captures.
pub(super) fn check_scopes(g: &Graph) -> Result<(), String> {
    let mut names = None;
    for ((id, key), body) in g.subgraphs() {
        let owner = g.try_node(*id).filter(|n| {
            n.is_default_domain() && key.index.is_none() && body.subgraphs().is_empty()
        });
        match (owner.map(|n| n.op_type.as_str()), key.name.as_str()) {
            (Some("Loop"), "body") => continue,
            (Some("If"), "then_branch" | "else_branch") => {}
            _ => return Err(fail(format!("unsupported subgraph {key} of {id:?}"))),
        }
        let outer = names.get_or_insert_with(|| {
            let mut names = HashMap::new();
            for (id, v) in g.values().iter() {
                if let Some(name) = v.name.as_deref().filter(|n| !n.is_empty()) {
                    names
                        .entry(name)
                        .and_modify(|v| *v = None)
                        .or_insert(Some(id));
                }
            }
            names
        });
        let mut local_names = HashSet::new();
        // Repeated symbols in one branch must denote the same outer
        // dimension. Numeric symbol IDs are never compared across graphs.
        let mut symbols = HashMap::new();
        for (local, v) in body.values().iter() {
            if let Some(name) = v.name.as_deref().filter(|n| !n.is_empty())
                && !local_names.insert(name)
            {
                return Err(fail(format!(
                    "If {id:?} {key} repeats {name:?}, give locals and captures distinct names"
                )));
            }
            if !v.is_source() || v.is_graph_input() || body.is_initializer(local) {
                continue;
            }
            let name = v.name.as_deref().unwrap_or_default();
            let invalid = || {
                fail(format!(
                    "If {id:?} {key} capture {name:?} needs a unique matching outer tensor, project opaque fields with KVRead or StateRead first"
                ))
            };
            let &Some(source) = outer.get(name).ok_or_else(invalid)? else {
                return Err(invalid());
            };
            let actual = g.value(source);
            let (dtype, shape) = tensor(g, source).map_err(|_| invalid())?;
            if (actual.is_source() && !actual.is_graph_input() && !g.is_initializer(source))
                || v.tensor_dtype().is_some_and(|d| d != dtype)
                || v.tensor_shape().is_some_and(|s| {
                    s.len() != shape.len()
                        || s.iter().zip(shape).any(|(formal, actual)| match formal {
                            Dim::Static(_) => formal != actual,
                            Dim::Symbolic(id) => symbols
                                .insert(*id, *actual)
                                .is_some_and(|prior| prior != *actual),
                        })
                })
            {
                return Err(invalid());
            }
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
    } else if node.is_default_domain() && node.op_type == "If" {
        check_if(g, id, node).map_err(|e| format!("{id:?} {e}"))?;
    } else if node.attributes.values().any(graph_attribute)
        || matches!(node.op_type.as_str(), "If" | "Scan")
    {
        return Err(fail(format!("unsupported control flow at {id:?}")));
    }
    Ok(())
}
