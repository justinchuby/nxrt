//! Inspect authored Mobius graphs before provider rewriting can hide regressions.
//! This is a test assertion, never a runtime transformation.
use nxrt_ir::{Attribute, Graph, Node, ValueId, WeightRef};
use std::collections::{HashMap, HashSet};

#[track_caller]
pub fn checked(graph: Graph) -> Graph {
    assert_clean(&graph);
    graph
}

/// Inspect an imported model in place before the runtime rewrites its graph.
#[track_caller]
pub fn assert_clean(graph: &Graph) {
    check(graph, false)
}

/// Some fixtures deliberately compare independent implementations or repeat a
/// module with the same operands. Check sharing within each output in those tests.
#[track_caller]
pub fn comparison(graph: Graph) -> Graph {
    check(&graph, true);
    graph
}

#[track_caller]
fn check(graph: &Graph, comparison: bool) {
    let mut issues = Vec::new();
    inspect(graph, &mut issues, comparison);
    assert!(
        issues.is_empty(),
        "Mobius graph quality violations:\n{}",
        issues.join("\n")
    );
}

// Only compare deterministic, single-result expressions with exact operands,
// optional slots and attributes. In particular, never merge RNG or state.
fn pure(n: &Node) -> bool {
    n.outputs().len() == 1
        && matches!(
            n.op_type.as_str(),
            "Shape"
                | "Size"
                | "Cast"
                | "Expand"
                | "Transpose"
                | "Reshape"
                | "Gather"
                | "Concat"
                | "Slice"
                | "Squeeze"
                | "Unsqueeze"
                | "Range"
                | "Add"
                | "Mul"
                | "Sub"
                | "Div"
                | "Min"
                | "Max"
                | "Where"
                | "Equal"
                | "Less"
                | "Greater"
                | "MatMul"
                | "Gemm"
                | "Sigmoid"
                | "Sin"
                | "Cos"
                | "Neg"
        )
}

fn plain(n: &Node) -> bool {
    n.is_default_domain() && n.overload.is_empty() && !n.has_runtime_artifact()
}

fn redundant(g: &Graph, n: &Node) -> Option<&'static str> {
    let x = (*n.inputs().first()?)?;
    let input = g.value(x);
    match n.op_type.as_str() {
        "Cast" if n.attr("to")?.as_int()? == i64::from(input.tensor_dtype()?.to_onnx()) => {
            Some("reuse the same dtype instead of Cast")
        }
        "Transpose" => {
            let rank = input.rank()?;
            let identity = match n.attr("perm") {
                Some(Attribute::Ints(p)) => p.iter().copied().eq(0..rank as i64),
                None => rank <= 1,
                _ => false,
            };
            identity.then_some("remove identity Transpose")
        }
        "Expand" | "Reshape" => {
            // Equal inferred output shapes alone do not prove a dynamic shape
            // operand is valid. Only accept a literal that preserves every axis.
            let id = (*n.inputs().get(1)?)?;
            if !g.is_constant_initializer(id) {
                return None;
            }
            let WeightRef::Inline(t) = g.initializers().get(&id)? else {
                return None;
            };
            let shape = input.tensor_shape()?;
            if t.dtype != nxrt_ir::DataType::Int64
                || t.dims != [shape.len()]
                || t.checked_expected_bytes() != Some(t.data.len())
            {
                return None;
            }
            let copy = n.op_type == "Reshape"
                && n.attr("allowzero").and_then(Attribute::as_int).unwrap_or(0) == 0;
            t.data
                .chunks_exact(8)
                .zip(shape)
                .all(|(bytes, d)| {
                    let size = i64::from_le_bytes(bytes.try_into().unwrap());
                    (size == 0 && copy)
                        || matches!(d, nxrt_ir::Dim::Static(v) if i64::try_from(*v)==Ok(size))
                })
                .then_some("reuse input instead of a no-op view")
        }
        "Shape" => {
            let dims = input.tensor_shape()?;
            let rank = dims.len() as i64;
            let bound = |name, fallback| {
                let axis = n.attr(name).and_then(Attribute::as_int).unwrap_or(fallback);
                (if axis < 0 { axis + rank } else { axis }).clamp(0, rank) as usize
            };
            let start = bound("start", 0);
            let end = bound("end", rank).max(start);
            dims[start..end]
                .iter()
                .all(|d| d.is_static())
                .then_some("use a literal for the static Shape span")
        }
        "Size" if input.tensor_shape()?.iter().all(|d| d.is_static()) => {
            Some("use a literal for the static Size")
        }
        "Mul" => {
            let [Some(a), Some(b)] = n.inputs() else {
                return None;
            };
            let version = g.effective_opset(n)?;
            for (source, activated) in [(*a, *b), (*b, *a)] {
                if version >= 24 && private_unary(g, activated, "Sigmoid") == Some(source) {
                    return Some("express x * Sigmoid(x) with Swish");
                }
                if version >= 18
                    && private_unary(g, activated, "Tanh")
                        .and_then(|v| private_unary(g, v, "Softplus"))
                        == Some(source)
                {
                    return Some("express x * Tanh(Softplus(x)) with Mish");
                }
            }
            None
        }
        _ => None,
    }
}

fn private_unary(g: &Graph, value: ValueId, op: &str) -> Option<ValueId> {
    let node = g.node(g.value(value).producer()?);
    let [Some(x)] = node.inputs() else {
        return None;
    };
    (plain(node)
        && node.op_type == op
        && node.attributes.is_empty()
        && g.num_uses(value) == 1
        && !g.outputs().contains(&value))
    .then_some(*x)
}

pub fn inspect(g: &Graph, issues: &mut Vec<String>, comparison: bool) {
    // A lexical capture is a use even without an ordinary input edge.
    let captures = g.captured_inputs_by_node();
    let mut live = HashMap::<_, HashSet<usize>>::new();
    for (port, &root) in g.outputs().iter().enumerate() {
        let scope = if comparison { port } else { 0 };
        let mut work = vec![root];
        while let Some(value) = work.pop() {
            if let Some(id) = g.value(value).producer()
                && live.entry(id).or_default().insert(scope)
            {
                work.extend(g.node(id).input_values());
                work.extend(captures.get(&id).into_iter().flatten().copied());
            }
        }
    }
    let mut seen = HashMap::new();
    for (id, n) in g.nodes().iter() {
        if !plain(n) {
            continue;
        }
        let mut report = |reason: &str| {
            issues.push(format!(
                "{} {id:?} {} {}: {reason}",
                g.name, n.name, n.op_type
            ))
        };
        if !live.contains_key(&id) {
            report("no path to an output");
            continue;
        }
        if let Some(reason) = redundant(g, n) {
            report(reason);
        }
        if pure(n) {
            let Some(mut attrs) = n
                .attributes
                .iter()
                .map(|(key, v)| match v {
                    Attribute::Int(i) => Some((key, vec![0, *i])),
                    Attribute::Ints(i) => {
                        Some((key, std::iter::once(1).chain(i.iter().copied()).collect()))
                    }
                    Attribute::Float(f) => Some((key, vec![2, i64::from(f.to_bits())])),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            attrs.sort_unstable();
            let key = (&n.op_type, g.effective_opset(n), n.inputs(), attrs);
            let earlier = seen.entry(key).or_insert_with(Vec::new);
            if let Some(prev) = earlier
                .iter()
                .find(|prev| !live[prev].is_disjoint(&live[&id]))
            {
                report(&format!("share common expression with {prev:?}"));
            }
            earlier.push(id);
        }
    }
    for body in g.subgraphs().values() {
        inspect(body, issues, false);
    }
}
