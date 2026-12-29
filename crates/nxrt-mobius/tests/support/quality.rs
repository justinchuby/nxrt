//! Inspect authored Mobius graphs before provider rewriting can hide regressions.
//! This is a test assertion, never a runtime transformation.
use nxrt_ir::{Attribute, DataType, Graph, Node, ValueId, WeightRef};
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
                | "Abs"
                | "Exp"
                | "Log"
                | "Log1p"
                | "Floor"
                | "Ceil"
                | "Round"
                | "Mod"
                | "Sinh"
                | "Cosh"
                | "RotaryEmbedding"
                | "Sqrt"
                | "Reciprocal"
                | "Relu"
                | "Gelu"
                | "Swish"
                | "Mish"
                | "Softplus"
                | "Tanh"
                | "HardSigmoid"
                | "HardSwish"
                | "Softmax"
                | "Erf"
                | "Pow"
                | "ReduceSum"
                | "ReduceMean"
                | "ReduceMax"
                | "ReduceMin"
                | "LessOrEqual"
                | "GreaterOrEqual"
                | "And"
                | "Or"
                | "Not"
                | "GatherElements"
                | "GatherND"
                | "CastLike"
                | "Flatten"
                | "Tile"
                | "LayerNormalization"
                | "RMSNormalization"
                | "Trilu"
                | "Clip"
        )
}

fn plain(n: &Node) -> bool {
    n.is_default_domain() && n.overload.is_empty() && !n.has_runtime_artifact()
}

// Overridable initializers are inputs, even if the default happens to
// describe an identity. Never read external weight payloads in this audit.
fn literal(g: &Graph, id: ValueId) -> Option<(Vec<i64>, usize)> {
    if !g.is_constant_initializer(id) {
        return None;
    }
    let WeightRef::Inline(t) = g.initializers().get(&id)? else {
        return None;
    };
    if t.dtype != DataType::Int64
        || t.dims.len() > 1
        || t.checked_expected_bytes() != Some(t.data.len())
    {
        return None;
    }
    Some((
        t.data
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        t.dims.len(),
    ))
}

fn identity_view(g: &Graph, n: &Node, x: ValueId) -> bool {
    let [Some(_), Some(target)] = n.inputs() else {
        return false;
    };
    let Some(shape) = g.value(x).tensor_shape() else {
        return false;
    };
    // A direct Shape of this exact value preserves every extent, including
    // symbolic zeroes. An equally ranked peer can have different extents.
    if let Some(id) = g.value(*target).producer() {
        let source = g.node(id);
        if plain(source)
            && source.op_type == "Shape"
            && source.inputs() == [Some(x)]
            && span(g, source).is_some_and(|dims| dims.len() == shape.len())
        {
            return true;
        }
    }
    let Some((sizes, 1)) = literal(g, *target) else {
        return false;
    };
    if n.op_type == "Expand" {
        // ONNX uses multidirectional broadcasting, including implicit
        // leading ones and explicit ones over dynamic or zero extents.
        return sizes.len() <= shape.len()
            && sizes.iter().rev().zip(shape.iter().rev()).all(|(&v, d)| {
                v == 1 || matches!(d,nxrt_ir::Dim::Static(k) if i64::try_from(*k)==Ok(v))
            });
    }
    if sizes.len() != shape.len() {
        return false;
    }
    let copy = match n.attr("allowzero") {
        None | Some(Attribute::Int(0)) => true,
        Some(Attribute::Int(1)) => false,
        _ => return false,
    };
    let mut infer = false;
    for (&size, d) in sizes.iter().zip(shape) {
        match size {
            -1 if !infer => infer = true,
            0 if copy => (),
            _ if matches!(d,nxrt_ir::Dim::Static(k) if i64::try_from(*k)==Ok(size)) => (),
            _ => return false,
        }
    }
    // Inference with a zero divisor is invalid. A symbolic copied extent
    // can be zero at runtime, so keep its validity check.
    !infer
        || sizes
            .iter()
            .zip(shape)
            .all(|(&size, d)| size == -1 || matches!(d,nxrt_ir::Dim::Static(k) if *k > 0))
}

fn span<'a>(g: &'a Graph, n: &Node) -> Option<&'a [nxrt_ir::Dim]> {
    let dims = g.value((*n.inputs().first()?)?).tensor_shape()?;
    let rank = dims.len() as i64;
    let bound = |name, fallback| {
        let axis = n.attr(name).and_then(Attribute::as_int).unwrap_or(fallback);
        (if axis < 0 { axis + rank } else { axis }).clamp(0, rank) as usize
    };
    let start = bound("start", 0);
    Some(&dims[start..bound("end", rank).max(start)])
}

fn permutation(n: &Node, rank: usize) -> Option<Vec<i64>> {
    match n.attr("perm") {
        None => Some((0..rank as i64).rev().collect()),
        Some(Attribute::Ints(p)) if p.len() == rank => {
            let mut sorted = p.clone();
            sorted.sort_unstable();
            sorted.into_iter().eq(0..rank as i64).then(|| p.clone())
        }
        _ => None,
    }
}

// Match source parameters, not arbitrary broadcast operands. Follow a
// single parameter read, never a scaled projection or a residual branch.
fn linear_parameter(g: &Graph, mut id: ValueId) -> Option<&str> {
    if let Some(producer) = g.value(id).producer() {
        let read = g.node(producer);
        if !plain(read) || !matches!(read.op_type.as_str(), "Cast" | "DequantizePacked") {
            return None;
        }
        id = (*read.inputs().first()?)?;
    }
    g.is_constant_initializer(id).then_some(())?;
    g.value(id).name.as_deref()
}

fn redundant(g: &Graph, n: &Node, exposed: &HashSet<ValueId>) -> Option<&'static str> {
    let x = (*n.inputs().first()?)?;
    let input = g.value(x);
    let private = |v| g.num_uses(v) == 1 && !exposed.contains(&v);
    match n.op_type.as_str() {
        "Add" => {
            let y = (*n.inputs().get(1)?)?;
            [(x, y), (y, x)].into_iter().find_map(|(product, bias)| {
                if !private(product) || g.value(bias).rank()? != 1 {
                    return None;
                }
                let gemm = g.node(g.value(product).producer()?);
                nxrt_ir::gemm::projection_trans_b(g, gemm)?;
                let layer = linear_parameter(g, gemm.inputs()[1]?)?.strip_suffix(".weight")?;
                (linear_parameter(g, bias)?.strip_suffix(".bias")? == layer)
                    .then_some("pass the Linear bias as Gemm input C")
            })
        }
        "Cast" if n.attr("to")?.as_int()? == i64::from(input.tensor_dtype()?.to_onnx()) => {
            Some("reuse the same dtype instead of Cast")
        }
        "CastLike"
            if input.tensor_dtype()? == g.value((*n.inputs().get(1)?)?).tensor_dtype()? =>
        {
            Some("reuse the same dtype instead of CastLike")
        }
        "Transpose" => {
            let rank = input.rank()?;
            let p = permutation(n, rank)?;
            if p.iter().copied().eq(0..rank as i64) {
                return Some("remove identity Transpose");
            }
            let prev = g.node(input.producer()?);
            if !private(x) || !plain(prev) || prev.op_type != "Transpose" {
                return None;
            }
            let q = permutation(prev, rank)?;
            p.iter()
                .map(|&i| q[i as usize])
                .eq(0..rank as i64)
                .then_some("remove inverse Transpose pair")
        }
        "Expand" | "Reshape" => {
            identity_view(g, n, x).then_some("reuse input instead of a no-op view")
        }
        "Gather" => {
            let producer = g.node(input.producer()?);
            if !plain(producer)
                || producer.op_type != "Shape"
                || !matches!(n.attr("axis"), None | Some(Attribute::Int(0 | -1)))
            {
                return None;
            }
            let dims = span(g, producer)?;
            if dims.iter().all(|d| d.is_static()) {
                return None;
            }
            let (indices, _) = literal(g, (*n.inputs().get(1)?)?)?;
            indices
                .into_iter()
                .all(|i| {
                    let axis = if i < 0 { i + dims.len() as i64 } else { i };
                    usize::try_from(axis)
                        .ok()
                        .and_then(|k| dims.get(k))
                        .is_some_and(|d| d.is_static())
                })
                .then_some("use a literal for static dimensions selected from Shape")
        }
        "Shape" => span(g, n)?
            .iter()
            .all(|d| d.is_static())
            .then_some("use a literal for the static Shape span"),
        "Size" if input.tensor_shape()?.iter().all(|d| d.is_static()) => {
            Some("use a literal for the static Size")
        }
        "Mul" => {
            let [Some(a), Some(b)] = n.inputs() else {
                return None;
            };
            let version = g.effective_opset(n)?;
            for (source, activated) in [(*a, *b), (*b, *a)] {
                if version >= 14
                    && private(activated)
                    && let Some(id) = g.value(activated).producer()
                    && let h = g.node(id)
                    && plain(h)
                    && h.op_type == "HardSigmoid"
                    && h.inputs() == [Some(source)]
                    && h.attr("alpha").and_then(Attribute::as_float) == Some(1.0 / 6.0)
                    && matches!(h.attr("beta"), None | Some(Attribute::Float(0.5)))
                    && h.attributes
                        .keys()
                        .all(|k| matches!(k.as_str(), "alpha" | "beta"))
                {
                    return Some("express x * HardSigmoid(x, 1/6, 1/2) with HardSwish");
                }
                if version >= 24 && private_unary(g, exposed, activated, "Sigmoid") == Some(source)
                {
                    return Some("express x * Sigmoid(x) with Swish");
                }
                if version >= 18
                    && private_unary(g, exposed, activated, "Tanh")
                        .and_then(|v| private_unary(g, exposed, v, "Softplus"))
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

fn private_unary(
    g: &Graph,
    exposed: &HashSet<ValueId>,
    value: ValueId,
    op: &str,
) -> Option<ValueId> {
    let node = g.node(g.value(value).producer()?);
    let [Some(x)] = node.inputs() else {
        return None;
    };
    (plain(node)
        && node.op_type == op
        && node.attributes.is_empty()
        && g.num_uses(value) == 1
        && !exposed.contains(&value))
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
    // Consumer counts include input slots only. A captured intermediate
    // cannot be removed even when it has just one ordinary consumer.
    let exposed = g
        .outputs()
        .iter()
        .chain(captures.values().flatten())
        .copied()
        .collect();
    let mut seen = HashMap::new();
    // Value numbering finds duplicate chains even if their inner nodes
    // have different names. Do not canonicalize across comparison arms.
    let mut canonical = HashMap::new();
    let order = match g.topological_order_with_captured_inputs(&captures) {
        Ok(order) => order,
        Err(error) => {
            issues.push(format!(
                "{}: cannot audit invalid graph order: {error}",
                g.name
            ));
            return;
        }
    };
    for id in order {
        let n = g.node(id);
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
        if let Some(reason) = redundant(g, n, &exposed) {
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
                    Attribute::String(bytes) => Some((
                        key,
                        std::iter::once(3)
                            .chain(bytes.iter().map(|&x| i64::from(x)))
                            .collect(),
                    )),
                    Attribute::Floats(fs) => Some((
                        key,
                        std::iter::once(4)
                            .chain(fs.iter().map(|x| i64::from(x.to_bits())))
                            .collect(),
                    )),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            attrs.sort_unstable();
            let inputs: Vec<_> = n
                .inputs()
                .iter()
                .map(|slot| slot.map(|v| *canonical.get(&v).unwrap_or(&v)))
                .collect();
            let key = (&n.op_type, g.effective_opset(n), inputs, attrs);
            let earlier = seen.entry(key).or_insert_with(Vec::new);
            if let Some(prev) = earlier
                .iter()
                .find(|prev| !live[prev].is_disjoint(&live[&id]))
            {
                report(&format!("share common expression with {prev:?}"));
                if !comparison
                    && let (Some(output), Some(first)) =
                        (n.outputs()[0], g.node(*prev).outputs()[0])
                {
                    canonical.insert(output, first);
                }
            }
            earlier.push(id);
        }
    }
    // Branches often reuse node names and local IDs. Include the owner
    // and attribute so a failure can be located even in an unnamed body.
    for ((owner, attr), body) in g.subgraphs() {
        let start = issues.len();
        inspect(body, issues, false);
        for issue in &mut issues[start..] {
            *issue = format!("{} {owner:?} {attr:?} -> {issue}", g.name);
        }
    }
}
