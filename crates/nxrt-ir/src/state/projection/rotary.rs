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
    prefix: &mut Prefix,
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
    // A failed dependency proof only rules out cutting this append.
    // Whole invocations can still run the original phase computation.
    if let Some(feeds) = prefix
        && phase_inputs(
            g,
            [*cos, *sin],
            tail,
            [batch, time],
            half,
            Arc::make_mut(feeds),
        )
        .is_none()
    {
        *prefix = None;
    }
    Some(*x)
}

fn phase_inputs(
    g: &Graph,
    phases: [ValueId; 2],
    tail: &[Option<ValueId>],
    axes: [Dim; 2],
    half: Dim,
    feeds: &mut Vec<String>,
) -> Option<()> {
    let mut require = |id| {
        let v = g.value(id);
        if !v.is_graph_input() || v.producer().is_some() || g.is_initializer(id) {
            return None;
        }
        let name = v.name.as_ref()?;
        if !feeds.contains(name) {
            feeds.push(name.clone());
        }
        Some(())
    };
    if let [Some(positions)] = tail {
        // Arbitrary position IDs may index any row of either table.
        // Even a row-wise producer could read a rejected table entry.
        for table in phases {
            parameter_dims(g, table)?;
        }
        return require(*positions);
    }
    for phase in phases {
        if g.value(phase).is_graph_input() {
            require(phase)?;
        } else {
            require(phase_positions(g, phase, axes, half.as_static()?)?)?;
        }
    }
    Some(())
}

/// A scalar scale on either side of the phase expression is independent
/// of all rows. Requiring a scalar excludes a time-dependent broadcast.
fn unscaled(g: &Graph, id: ValueId, op: &str) -> Option<ValueId> {
    let Some(n) = node(g, id, op) else {
        return Some(id);
    };
    let [Some(data), Some(scale)] = n.inputs() else {
        return None;
    };
    (n.attributes.is_empty() && parameter_dims(g, *scale)?.is_empty()).then_some(*data)
}

/// Trace a pointwise phase back through the feature-only expansion
/// [B,T] -> [B,T,1] * [F]. Internal shape annotations alone cannot prove it.
fn phase_positions(g: &Graph, phase: ValueId, axes: [Dim; 2], width: usize) -> Option<ValueId> {
    let trig = unscaled(g, phase, "Mul")?;
    let op = node(g, trig, "Cos").or_else(|| node(g, trig, "Sin"))?;
    let [Some(angle)] = op.inputs() else {
        return None;
    };
    let mul = node(g, *angle, "Mul")?;
    let [Some(column), Some(frequencies)] = mul.inputs() else {
        return None;
    };
    if !op.attributes.is_empty()
        || !mul.attributes.is_empty()
        || parameter_dims(g, *frequencies)? != [width]
    {
        return None;
    }
    let scaled = unsqueezed(g, *column, DataType::Float32, 3, &[2])?;
    let positions = unscaled(g, scaled, "Div")?;
    if !fp32(g, positions, &axes) {
        return None;
    }
    if g.value(positions).is_graph_input() {
        return Some(positions);
    }
    let cast = node(g, positions, "Cast")?;
    let [Some(input)] = cast.inputs() else {
        return None;
    };
    let ids = g.value(*input);
    (cast.attributes.len() == 1
        && cast.attr("to")?.as_int()? == i64::from(DataType::Float32.to_onnx())
        && matches!(ids.tensor_dtype()?, DataType::Int32 | DataType::Int64)
        && ids.tensor_shape()?.as_slice() == axes)
        .then_some(*input)
}

fn fp32(g: &Graph, id: ValueId, shape: &[Dim]) -> bool {
    let v = g.value(id);
    v.tensor_dtype() == Some(DataType::Float32)
        && v.tensor_shape().is_some_and(|s| s.as_slice() == shape)
}
