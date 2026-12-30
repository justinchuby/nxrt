//! Read-only structural facts shared by graph authors and portable rewrites.
//! A match does not authorize changing public outputs, captures or device placement.
use nxrt_ir::{Attribute, DataType, Graph, Node, ValueId, WeightRef};
use std::collections::HashSet;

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

/// Resolve a CastLike with known tensor types after the caller checks its
/// opset and supported cast attributes. The target contributes only a dtype.
pub fn resolve_cast_like(graph: &Graph, node: &Node) -> Option<Node> {
    if !plain(node) || node.op_type != "CastLike" || !matches!(node.outputs(), [Some(_)]) {
        return None;
    }
    let [Some(data), Some(target)] = node.inputs() else {
        return None;
    };
    let src = graph.value(*data).tensor_dtype()?;
    let dst = graph.value(*target).tensor_dtype()?;
    let mut result = node.clone().with_inputs(vec![Some(*data)]);
    if src == dst {
        result.op_type = "Identity".into();
        result.attributes.clear();
    } else {
        result.op_type = "Cast".into();
        result
            .attributes
            .insert("to".into(), Attribute::Int(i64::from(dst.to_onnx())));
    }
    Some(result)
}

/// Structural ONNX Swish proof shared by compound consumers. The caller
/// checks the effective opset, placement and supported numerical policy.
/// A malformed explicit alpha never inherits the omitted attribute default.
pub fn swish_alpha(node: &Node) -> Option<f32> {
    if !node.is_default_domain()
        || node.op_type != "Swish"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || node.requires_runtime_artifact()
        || node.verified_function_specialization().is_some()
        || !matches!(node.inputs(), [Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return None;
    }
    match node.attributes.len() {
        0 => Some(1.),
        1 => node.attr("alpha")?.as_float(),
        _ => None,
    }
}

pub fn plain(n: &Node) -> bool {
    n.is_default_domain()
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && !n.requires_runtime_artifact()
        && n.device.is_none()
        && n.verified_function_specialization().is_none()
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

pub fn span<'a>(g: &'a Graph, n: &Node) -> Option<&'a [nxrt_ir::Dim]> {
    if !plain(n)
        || n.op_type != "Shape"
        || n.inputs().len() != 1
        || n.attributes.iter().any(|(key, v)| {
            !matches!(key.as_str(), "start" | "end")
                || v.as_int().is_none()
                || g.effective_opset(n).unwrap_or(0) < 15
        })
    {
        return None;
    }
    let dims = g.value((*n.inputs().first()?)?).tensor_shape()?;
    let rank = dims.len() as i64;
    let bound = |name, fallback| {
        let axis = n.attr(name).and_then(Attribute::as_int).unwrap_or(fallback);
        (if axis < 0 { axis + rank } else { axis }).clamp(0, rank) as usize
    };
    let start = bound("start", 0);
    Some(&dims[start..bound("end", rank).max(start)])
}

pub fn permutation(n: &Node, rank: usize) -> Option<Vec<i64>> {
    if !plain(n)
        || n.op_type != "Transpose"
        || n.inputs().len() != 1
        || n.attributes.keys().any(|k| k != "perm")
    {
        return None;
    }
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

// Borrow byte strings and integer vectors directly. Floats compare by bit
// pattern so a sign bit or NaN payload cannot disappear during numbering.
#[derive(PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ExactAttribute<'a> {
    Int(i64),
    Ints(&'a [i64]),
    Float(u32),
    Bytes(&'a [u8]),
    Floats(Vec<u32>),
}

/// Exact deterministic expression key. The caller supplies scope-local
/// value numbers and decides which output contracts may be shared.
#[derive(PartialEq, Eq, Hash)]
pub struct ExpressionKey<'a> {
    op: &'a str,
    version: Option<u64>,
    inputs: Vec<Option<ValueId>>,
    attrs: Vec<(&'a str, ExactAttribute<'a>)>,
}

pub fn key<'a>(
    g: &Graph,
    n: &'a Node,
    canonical: impl Fn(ValueId) -> ValueId,
) -> Option<ExpressionKey<'a>> {
    if !plain(n) || !pure(n) {
        return None;
    }
    let mut attrs = n
        .attributes
        .iter()
        .map(|(key, v)| {
            Some((
                key.as_str(),
                match v {
                    Attribute::Int(i) => ExactAttribute::Int(*i),
                    Attribute::Ints(i) => ExactAttribute::Ints(i),
                    Attribute::Float(f) => ExactAttribute::Float(f.to_bits()),
                    Attribute::String(b) => ExactAttribute::Bytes(b),
                    Attribute::Floats(fs) => {
                        ExactAttribute::Floats(fs.iter().map(|f| f.to_bits()).collect())
                    }
                    _ => return None,
                },
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    attrs.sort_unstable();
    let inputs: Vec<_> = n.inputs().iter().map(|slot| slot.map(&canonical)).collect();
    Some(ExpressionKey {
        op: &n.op_type,
        version: g.effective_opset(n),
        inputs,
        attrs,
    })
}

// Do not trust annotated output shapes alone. Both views must succeed,
// including zero-copy dimensions and the divisibility check for -1.
fn reshape_round_trip(
    g: &Graph,
    last: &Node,
    mid: ValueId,
    exposed: &HashSet<ValueId>,
) -> Option<ValueId> {
    if g.num_uses(mid) != 1 || exposed.contains(&mid) {
        return None;
    }
    let first = g.node(g.value(mid).producer()?);
    let source = (*first.inputs().first()?)?;
    let original = nxrt_ir::as_static_shape(g.value(source).tensor_shape()?)?;
    let count = nxrt_ir::checked_numel(&original)?;
    let resolve = |n: &Node, input: &[usize]| {
        if !plain(n)
            || n.op_type != "Reshape"
            || g.effective_opset(n)? < 5
            || !n.attributes.is_empty()
            || n.outputs().len() != 1
        {
            return None;
        }
        let [Some(_), Some(target)] = n.inputs() else {
            return None;
        };
        let (sizes, 1) = literal(g, *target)? else {
            return None;
        };
        let result = crate::constant_folding::resolve_reshape_dims(input, &sizes)?;
        (nxrt_ir::checked_numel(&result)? == count).then_some(result)
    };
    let flat = resolve(first, &original)?;
    let v = g.value(mid);
    if v.device.is_some()
        || !v.metadata_props.is_empty()
        || v.layout != g.value(source).layout
        || v.tensor_dtype()? != g.value(source).tensor_dtype()?
        || nxrt_ir::as_static_shape(v.tensor_shape()?)? != flat
    {
        return None;
    }
    (resolve(last, &flat)? == original).then_some(source)
}

/// The final value is identical to the returned input. A private pair
/// of inverse transposes bypasses both operators.
pub fn identity(g: &Graph, n: &Node, exposed: &HashSet<ValueId>) -> Option<ValueId> {
    if !plain(n) || n.outputs().len() != 1 {
        return None;
    }
    let x = (*n.inputs().first()?)?;
    let input = g.value(x);
    match n.op_type.as_str() {
        "Cast"
            if n.inputs().len() == 1
                && n.attributes.len() == 1
                && n.attr("to")?.as_int()? == i64::from(input.tensor_dtype()?.to_onnx()) =>
        {
            Some(x)
        }
        "CastLike"
            if n.inputs().len() == 2
                && n.attributes.is_empty()
                && input.tensor_dtype()? == g.value(n.inputs()[1]?).tensor_dtype()? =>
        {
            Some(x)
        }
        "Transpose" => {
            let p = permutation(n, input.rank()?)?;
            if p.iter().copied().eq(0..p.len() as i64) {
                return Some(x);
            }
            let (source, combined) = compose(g, n, exposed)?;
            combined.into_iter().eq(0..p.len() as i64).then_some(source)
        }
        "Reshape"
            if n.attributes.keys().all(|k| k == "allowzero")
                && matches!(n.attr("allowzero"), None | Some(Attribute::Int(0 | 1)))
                && identity_view(g, n, x) =>
        {
            Some(x)
        }
        "Reshape" => reshape_round_trip(g, n, x, exposed),
        "Expand" if n.attributes.is_empty() && identity_view(g, n, x) => Some(x),
        _ => None,
    }
}

/// Compose only an unobserved, single-reader inner transpose.
pub fn compose(g: &Graph, n: &Node, exposed: &HashSet<ValueId>) -> Option<(ValueId, Vec<i64>)> {
    let x = (*n.inputs().first()?)?;
    if g.num_uses(x) != 1 || exposed.contains(&x) {
        return None;
    }
    let rank = g.value(x).rank()?;
    let p = permutation(n, rank)?;
    let prev = g.node(g.value(x).producer()?);
    let q = permutation(prev, rank)?;
    let source = prev.inputs()[0]?;
    if g.value(source).rank()? != rank {
        return None;
    }
    Some((source, p.into_iter().map(|i| q[i as usize]).collect()))
}

/// Evaluate only the selected extents of a Shape, even with other
/// symbolic axes. Retain the rank of scalar versus vector indices.
pub fn selected_dimensions(g: &Graph, n: &Node) -> Option<(Vec<i64>, usize)> {
    if !plain(n)
        || n.op_type != "Gather"
        || n.inputs().len() != 2
        || n.attributes.keys().any(|k| k != "axis")
        || !matches!(n.attr("axis"), None | Some(Attribute::Int(0 | -1)))
    {
        return None;
    }
    let producer = g.node(g.value(n.inputs()[0]?).producer()?);
    let dims = span(g, producer)?;
    let (indices, rank) = literal(g, n.inputs()[1]?)?;
    let values = indices
        .into_iter()
        .map(|i| {
            let axis = if i < 0 { i + dims.len() as i64 } else { i };
            i64::try_from(dims.get(usize::try_from(axis).ok()?)?.as_static()?).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    Some((values, rank))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    HardSwish,
    Swish,
    Mish,
}

impl Activation {
    pub fn schema(self) -> (&'static str, u64) {
        match self {
            Self::Swish => ("Swish", 24),
            Self::Mish => ("Mish", 18),
            Self::HardSwish => ("HardSwish", 14),
        }
    }
}

/// All intermediate results are private and have exactly one reader.
pub struct ActivationMatch {
    pub kind: Activation,
    pub input: ValueId,
    pub nodes: Vec<nxrt_ir::NodeId>,
}

/// Recognize the portable activation, deferring dtype, opset and
/// intermediate rounding policies to the caller.
pub fn activation(g: &Graph, n: &Node, exposed: &HashSet<ValueId>) -> Option<ActivationMatch> {
    if !plain(n) || n.op_type != "Mul" || !n.attributes.is_empty() {
        return None;
    }
    let private = |v| g.num_uses(v) == 1 && !exposed.contains(&v);
    let [Some(a), Some(b)] = n.inputs() else {
        return None;
    };

    for (source, activated) in [(*a, *b), (*b, *a)] {
        let Some(id) = g.value(activated).producer() else {
            continue;
        };
        if g.node(id).outputs() != [Some(activated)] {
            continue;
        }
        if private(activated)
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
            return Some(ActivationMatch {
                kind: Activation::HardSwish,
                input: source,
                nodes: vec![n.id(), id],
            });
        }
        if private_unary(g, exposed, activated, "Sigmoid") == Some(source) {
            return Some(ActivationMatch {
                kind: Activation::Swish,
                input: source,
                nodes: vec![n.id(), id],
            });
        }
        if private_unary(g, exposed, activated, "Tanh")
            .and_then(|v| private_unary(g, exposed, v, "Softplus"))
            == Some(source)
        {
            return Some(ActivationMatch {
                kind: Activation::Mish,
                input: source,
                nodes: vec![n.id(), id, g.value(g.node(id).inputs()[0]?).producer()?],
            });
        }
    }
    None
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
        && node.outputs() == [Some(value)]
        && node.op_type == op
        && node.attributes.is_empty()
        && g.num_uses(value) == 1
        && !exposed.contains(&value))
    .then_some(*x)
}

/// An explicit Expand is redundant when its only consumer already
/// broadcasts against the *same* target operand. This uses associativity
/// of multidirectional broadcasting, including dynamic and zero extents.
/// Do not use matching symbolic annotations as evidence of dataflow.
pub fn implicit_broadcast(g: &Graph, n: &Node) -> Option<ValueId> {
    if !plain(n) || n.op_type != "Expand" || !n.attributes.is_empty() || g.effective_opset(n)? < 8 {
        return None;
    }
    let [Some(data), Some(target)] = n.inputs() else {
        return None;
    };
    let [Some(out)] = n.outputs() else {
        return None;
    };
    let [user] = *g.consumers(*out).as_slice() else {
        return None;
    };
    let op = g.node(user);
    if !plain(op) || !op.attributes.is_empty() {
        return None;
    }
    let (arity, since) = match op.op_type.as_str() {
        "Where" => (3, 9),
        "Add" | "Sub" | "Mul" | "Div" | "And" | "Or" | "Equal" | "Less" | "Greater" => (2, 7),
        _ => return None,
    };
    if op.inputs().len() != arity
        || op.input_values().count() != arity
        || g.effective_opset(op)? < since
    {
        return None;
    }
    let has_peer = |x| x != *out && op.input_values().any(|v| v == x);
    if let Some(shape) = g.value(*target).producer() {
        let shape = g.node(shape);
        let span = span(g, shape)?;
        let peer = shape.inputs()[0]?;
        return (has_peer(peer) && g.value(peer).rank()? == span.len()).then_some(*data);
    }
    let (dims, 1) = literal(g, *target)? else {
        return None;
    };
    op.input_values()
        .any(|peer| {
            peer != *out
                && g.value(peer).tensor_shape().is_some_and(|shape| {
                    shape.len() == dims.len()
                        && shape.iter().zip(&dims).all(|(d, &expected)| {
                            d.as_static().and_then(|n| i64::try_from(n).ok()) == Some(expected)
                        })
                })
        })
        .then_some(*data)
}
