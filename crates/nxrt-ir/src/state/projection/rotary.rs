//! RotaryEmbedding preserves the axes of X. Keep all phase producers,
//! position lookups and rotations in the original tensor program.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Packed,
    HeadMajor,
}

/// Walk through an optional standard rotation. The head geometry comes
/// from the independently proven split, never from the cache or positions.
pub(super) fn input(
    g: &Graph,
    id: ValueId,
    [batch, heads, time, width]: [Dim; 4],
    layout: Layout,
) -> Option<ValueId> {
    let Some(op) = node(g, id, "RotaryEmbedding") else {
        return Some(id);
    };
    let [Some(x), Some(cos), Some(sin), tail @ ..] = op.inputs() else {
        return None;
    };
    let (h, d) = (heads.as_static()?, width.as_static()?);
    if h == 0 || d == 0 {
        return None;
    }
    let mut count = 0;
    let mut rotated = 0;
    for (name, attr) in &op.attributes {
        let n = usize::try_from(attr.as_int()?).ok()?;
        match name.as_str() {
            "num_heads" => count = n,
            "rotary_embedding_dim" => rotated = n,
            "interleaved" if n <= 1 => {}
            _ => return None,
        }
    }
    let packed = [batch, time, Dim::Static(h.checked_mul(d)?)];
    let split = [batch, heads, time, width];
    let expected = match layout {
        Layout::Packed if count == h => packed.as_slice(),
        Layout::HeadMajor if count == 0 || count == h => split.as_slice(),
        _ => return None,
    };
    if rotated == 0 {
        rotated = d;
    }
    if rotated > d || !rotated.is_multiple_of(2) || !fp32(g, *x, expected) || !fp32(g, id, expected)
    {
        return None;
    }
    let half = Dim::Static(rotated / 2);
    match tail {
        [] | [None] => {
            let cache = [batch, time, half];
            if !fp32(g, *cos, &cache) || !fp32(g, *sin, &cache) {
                return None;
            }
        }
        [Some(positions)] => {
            let positions = g.value(*positions);
            let [rows, _] = g.value(*cos).tensor_shape()?[..] else {
                return None;
            };
            let cache = [rows, half];
            if rows.as_static() == Some(0)
                || !fp32(g, *cos, &cache)
                || !fp32(g, *sin, &cache)
                || positions.tensor_dtype() != Some(DataType::Int64)
                || positions.tensor_shape()?.as_slice() != [batch, time]
            {
                return None;
            }
        }
        _ => return None,
    }
    Some(*x)
}

fn fp32(g: &Graph, id: ValueId, shape: &[Dim]) -> bool {
    let v = g.value(id);
    v.tensor_dtype() == Some(DataType::Float32)
        && v.tensor_shape().is_some_and(|s| s.as_slice() == shape)
}
