//! A coordinate is data, never a cache address. Prove that the query
//! coordinates are precisely the suffix of the key coordinates. Keep the
//! concat as a tensor stage so the caller can also retain it for feedback.
use super::*;

pub(in crate::state) type PositionRule = KvPositionRule<ValueId>;

#[derive(Debug, Clone)]
pub(in crate::state) struct Coordinates {
    pub feeds: [(CoordinateSource, [Dim; 2]); 2],
    pub output: Option<String>,
}

#[derive(Debug, Clone)]
pub(in crate::state) enum CoordinateSource {
    Input(String),
    Field(ValueId, usize),
}

fn feed(
    g: &Graph,
    id: ValueId,
    field: Option<&(ValueId, usize)>,
) -> Option<(CoordinateSource, [Dim; 2])> {
    let v = g.value(id);
    if g.is_initializer(id) || v.tensor_dtype()? != DataType::Int32 {
        return None;
    }
    let source = match field {
        Some(&(root, index)) if !v.is_graph_input() => CoordinateSource::Field(root, index),
        None if v.is_graph_input() && v.producer().is_none() => {
            CoordinateSource::Input(v.name.clone()?)
        }
        _ => return None,
    };
    Some((source, v.tensor_shape()?.as_slice().try_into().ok()?))
}

fn matrix(g: &Graph, id: ValueId, axes: &[i64]) -> Option<ValueId> {
    let cast = derived(
        g,
        unsqueezed(g, id, DataType::Int64, axes)?,
        "Cast",
        DataType::Int64,
    )?;
    let [Some(input)] = cast.inputs() else {
        return None;
    };
    (cast.attributes.len() == 1
        && cast.attr("to")?.as_int()? == i64::from(DataType::Int64.to_onnx()))
    .then_some(*input)
}

fn binary(g: &Graph, id: ValueId, name: &str, dtype: DataType) -> Option<[ValueId; 2]> {
    let n = derived(g, id, name, dtype)?;
    let [Some(a), Some(b)] = n.inputs() else {
        return None;
    };
    n.attributes.is_empty().then_some([*a, *b])
}

fn scalar(g: &Graph, id: ValueId) -> Option<i64> {
    let WeightRef::Inline(t) = immutable(g, id)? else {
        return None;
    };
    (t.dtype == DataType::Int64 && t.dims.is_empty())
        .then_some(i64::from_le_bytes(t.data.as_slice().try_into().ok()?))
}

fn prefix(g: &Graph, id: ValueId, k: ValueId, q: ValueId) -> Option<PositionRule> {
    let [first, local] = binary(g, id, "Or", DataType::Bool)?;
    let [a, p] = binary(g, first, "Less", DataType::Bool)?;
    let [b, lower] = binary(g, local, "Greater", DataType::Bool)?;
    let [c, w] = binary(g, lower, "Sub", DataType::Int64)?;
    let width = scalar(g, w)?;
    (a == k && b == k && c == q && width > 0 && i64::from(i32::MIN).checked_sub(width).is_some())
        .then_some(PositionRule::Prefix {
            prefix: scalar(g, p)?,
            width,
        })
}

fn distance(g: &Graph, id: ValueId, k: ValueId, q: ValueId) -> Option<(ValueId, Dim)> {
    let [negative, scale] = binary(g, id, "Mul", DataType::Float32)?;
    let [1, h, 1, 1] = *parameter_dims(g, scale)? else {
        return None;
    };
    let neg = derived(g, negative, "Neg", DataType::Float32)?;
    let [Some(value)] = neg.inputs() else {
        return None;
    };
    let cast = derived(g, *value, "Cast", DataType::Float32)?;
    let [Some(abs)] = cast.inputs() else {
        return None;
    };
    let abs = derived(g, *abs, "Abs", DataType::Int64)?;
    let [Some(diff)] = abs.inputs() else {
        return None;
    };
    (h > 0
        && neg.attributes.is_empty()
        && abs.attributes.is_empty()
        && cast.attributes.len() == 1
        && cast.attr("to")?.as_int()? == i64::from(DataType::Float32.to_onnx())
        && binary(g, *diff, "Sub", DataType::Int64)? == [k, q])
    .then_some((scale, Dim::Static(h)))
}

/// Peel only the outer intersection with a compact key mask. The inner
/// rule must still prove the complete coordinate expression. In particular
/// the local part of a prefix window cannot stand in for key padding.
pub(in crate::state) fn coordinates(
    g: &Graph,
    mask: ValueId,
    query: ValueId,
    fields: &HashMap<ValueId, (ValueId, usize)>,
) -> Option<(ValueId, PositionRule, Coordinates, Option<ValueId>)> {
    if let Some((keys, rule, proof)) = position_rule(g, mask, query, fields) {
        return Some((keys, rule, proof, None));
    }
    let [keep, inner] = binary(g, mask, "And", DataType::Bool)
        .or_else(|| restricted(g, mask).map(|(k, v)| [k, v]))?;
    let (keys, rule, proof) = position_rule(g, inner, query, fields)?;
    let [batch, Dim::Static(1), Dim::Static(1), _] =
        kv_mask_axes(g.value(keep).tensor_shape()?, Dim::Static(1))?
    else {
        return None;
    };
    let target = g.value(inner).tensor_shape()?;
    if (batch != target[0] && batch != Dim::Static(1))
        || g.value(keep).tensor_dtype()? != DataType::Bool
        || g.value(mask).tensor_dtype()? != g.value(inner).tensor_dtype()?
        || g.value(mask).tensor_shape()?.get(..3)? != target.get(..3)?
    {
        return None;
    }
    Some((keys, rule, proof, Some(keep)))
}

fn position_rule(
    g: &Graph,
    mask: ValueId,
    query: ValueId,
    fields: &HashMap<ValueId, (ValueId, usize)>,
) -> Option<(ValueId, PositionRule, Coordinates)> {
    let (local, causal, bias) =
        if let Some([local, causal]) = binary(g, mask, "And", DataType::Bool) {
            (Some(local), causal, None)
        } else if let Some((keep, bias)) = restricted(g, mask) {
            (None, keep, Some(bias))
        } else {
            (None, mask, None)
        };
    let [k, q] = binary(g, causal, "LessOrEqual", DataType::Bool)?;
    let keys = matrix(g, k, &[1, 2])?;
    let current = matrix(g, q, &[1, 3])?;
    let cat = derived(g, keys, "Concat", DataType::Int32)?;
    let [Some(past), Some(step)] = cat.inputs() else {
        return None;
    };
    if cat.attributes.len() != 1 || cat.attr("axis")?.as_int()? != 1 || current != *step {
        return None;
    }
    let feeds = [feed(g, *past, fields.get(past))?, feed(g, current, None)?];
    let [batch, rows] = feeds[1].1;
    let [qb, _, u, _] = g.value(query).tensor_shape()?[..] else {
        return None;
    };
    let [b, _] = g.value(keys).tensor_shape()?[..] else {
        return None;
    };
    if [qb, u] != [batch, rows] || b != batch || feeds[0].1[0] != batch {
        return None;
    }
    let (rule, heads) = if let Some(id) = bias {
        let (s, h) = distance(g, id, k, q)?;
        (PositionRule::Distance(s), h)
    } else if let Some(id) = local {
        (prefix(g, id, k, q)?, Dim::Static(1))
    } else {
        (PositionRule::Causal, Dim::Static(1))
    };
    if g.value(mask).tensor_shape()?.len() != 4 {
        return None;
    }
    // The computed sum P+U can have distinct anonymous symbols after
    // serialization. Both key axes are checked against the bound version.
    (g.value(mask).tensor_shape()?.get(..3)? == [batch, heads, rows]).then_some((
        keys,
        rule,
        Coordinates {
            feeds,
            output: g.value(keys).name.clone(),
        },
    ))
}
