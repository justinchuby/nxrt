//! A compact bias has one value per chronological key. Shape annotations
//! cannot prove that the length belongs to the version being read.
use super::*;

#[derive(Debug, Clone, Copy)]
pub(in crate::state) struct KeyBias {
    pub scale: ValueId,
    pub visible: Option<ValueId>,
}

/// Only negative infinity excludes a key. A finite sentinel contributes
/// to the softmax, including when every key takes the false branch.
pub(in crate::state) fn per_key(g: &Graph, mask: ValueId, state: KvSource) -> Option<KeyBias> {
    let Some(select) = node(g, mask, "Where") else {
        return Some(KeyBias {
            scale: linear(g, mask, state)?,
            visible: None,
        });
    };
    let [Some(keep), Some(bias), Some(hidden)] = select.inputs() else {
        return None;
    };
    let WeightRef::Inline(neg) = immutable(g, *hidden)? else {
        return None;
    };
    if !select.attributes.is_empty()
        || neg.dtype != DataType::Float32
        || !neg.dims.is_empty()
        || neg.data.as_slice() != f32::NEG_INFINITY.to_le_bytes()
        || g.value(*keep).tensor_dtype()? != DataType::Bool
    {
        return None;
    }
    let scale = linear(g, *bias, state)?;
    // The key axes are checked independently against the observed version.
    // Only the slope count can widen the visibility's other axes.
    let [batch, heads, rows, _] = g.value(*keep).tensor_shape()?[..] else {
        return None;
    };
    let slopes = g.value(*bias).tensor_shape()?[1];
    let h = if slopes.as_static() == Some(1) {
        heads
    } else {
        slopes
    };
    let [b, qh, u, _] = g.value(mask).tensor_shape()?[..] else {
        return None;
    };
    ([b, qh, u] == [batch, h, rows]).then_some(KeyBias {
        scale,
        visible: Some(*keep),
    })
}

/// Prove [1,H,1,L] from a broadcast parameter and Range(0,L,1).
/// Return the parameter ID so a row provider can opt into this exact rule.
/// The tensor fallback retains the arithmetic and original parameter.
fn linear(g: &Graph, mask: ValueId, state: KvSource) -> Option<ValueId> {
    let mul = node(g, mask, "Mul")?;
    let [Some(indices), Some(scale)] = mul.inputs() else {
        return None;
    };
    let [1, h, 1, 1] = *parameter_dims(g, *scale)? else {
        return None;
    };
    let [Dim::Static(1), Dim::Static(heads), Dim::Static(1), _] = g.value(mask).tensor_shape()?[..]
    else {
        return None;
    };
    if !mul.attributes.is_empty() || h == 0 || h != heads {
        return None;
    }
    let cast = node(g, *indices, "Cast")?;
    let [Some(raw)] = cast.inputs() else {
        return None;
    };
    if cast.attributes.len() != 1
        || cast.attr("to")?.as_int()? != i64::from(DataType::Float32.to_onnx())
    {
        return None;
    }
    let integer = |id, name| {
        let v = g.value(id);
        if v.is_graph_input() || g.is_initializer(id) || v.tensor_dtype() != Some(DataType::Int64) {
            return None;
        }
        Some(g.node(producer(g, id, name).ok()?))
    };
    let range = integer(*raw, "Range")?;
    let [Some(start), Some(limit), Some(step)] = range.inputs() else {
        return None;
    };
    if !range.attributes.is_empty()
        || !fixed_prefix::scalar(g, *start, 0)
        || !fixed_prefix::scalar(g, *step, 1)
    {
        return None;
    }
    let squeeze = integer(*limit, "Squeeze")?;
    let [Some(extent), Some(axis)] = squeeze.inputs() else {
        return None;
    };
    let WeightRef::Inline(axis) = immutable(g, *axis)? else {
        return None;
    };
    if !squeeze.attributes.is_empty()
        || axis.dtype != DataType::Int64
        || axis.dims != [1]
        || axis.data.as_slice() != 0i64.to_le_bytes()
    {
        return None;
    }
    let shape = integer(*extent, "Shape")?;
    let [Some(key)] = shape.inputs() else {
        return None;
    };
    if shape.attributes.len() != 2
        || shape.attr("start")?.as_int()? != 2
        || shape.attr("end")?.as_int()? != 3
    {
        return None;
    }
    match state {
        KvSource::Native(id) => {
            // Native admission independently validates every KVRead.
            let read = g.node(g.value(*key).producer()?);
            (read.domain() == DOMAIN
                && read.op_type == "KVRead"
                && read.inputs() == [Some(id)]
                && read.outputs().first() == Some(&Some(*key)))
            .then_some(())
        }
        KvSource::Tensors([k, _]) if k == *key => Some(()),
        KvSource::Tensors([k, _]) => {
            let alias = node(g, *key, "Identity")?;
            (alias.attributes.is_empty() && alias.inputs() == [Some(k)]).then_some(())
        }
    }?;
    Some(*scale)
}
