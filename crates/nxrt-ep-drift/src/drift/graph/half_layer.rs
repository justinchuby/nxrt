//! Reuse packed row normalization inside private projection regions.
use super::*;

pub(super) fn epsilon(g: &Graph, n: &Node) -> Option<f32> {
    if !crate::layer_normalization::matches(n)
        || !cfg!(target_endian = "little")
        || n.has_runtime_artifact()
        || !n.overload.is_empty()
    {
        return None;
    }
    let ([Some(x), Some(scale), rest @ ..], [Some(y)]) = (n.inputs(), n.outputs()) else {
        return None;
    };
    let x = g.value(*x);
    let shape = x.tensor_shape()?;
    let width = shape.last()?.as_static()?;
    if !matches!(x.dtype(), DataType::Float16 | DataType::BFloat16)
        || !(32..=8192).contains(&width)
        || !width.is_multiple_of(2)
        || shape.iter().any(|d| d.as_static() == Some(0))
        || g.value(*y).tensor_shape()? != shape
        || g.value(*y).dtype() != x.dtype()
        || rest.iter().any(Option::is_none)
        || std::iter::once(scale)
            .chain(rest.iter().flatten())
            .any(|&id| {
                let v = g.value(id);
                v.dtype() != x.dtype()
                    || v.tensor_shape()
                        .is_none_or(|s| s.as_slice() != [nxrt_ir::Dim::Static(width)])
            })
    {
        return None;
    }
    crate::layer_normalization::Spec::last_axis_layer_epsilon(n, g.effective_opset(n)?, shape.len())
}

pub(super) fn emit(
    g: &Graph,
    n: &Node,
    inputs: &[Value],
    builder: &mut Builder,
    subgroup: bool,
    epsilon: f32,
) -> Result<Value> {
    let fail = || {
        unsupported(
            n,
            "expected dense half rows with matching last-axis affine vectors",
        )
    };
    let x = n.inputs()[0].ok_or_else(fail)?;
    let y = n.outputs()[0].ok_or_else(fail)?;
    let shape = logical_shape(g, x)?;
    let width = *shape.last().ok_or_else(fail)?;
    let count = nxrt_ir::checked_numel(&shape)
        .filter(|&n| n > 0 && n <= (i32::MAX - 3) as usize)
        .ok_or_else(fail)?;
    if shape != logical_shape(g, y)?
        || inputs.len() != n.inputs().len()
        || !width.is_multiple_of(2)
        || width == 0
    {
        return Err(fail());
    }
    let mut ports = Vec::new();
    for ((name, v), elements) in [c"source", c"scale", c"bias"]
        .into_iter()
        .zip(inputs)
        .zip([count, width, width])
    {
        if v.shape() != [1, 1, 1, (elements / 2) as i32] {
            return Err(fail());
        }
        ports.push((name, v));
    }
    let threads = if subgroup && builder.supports_x_workgroup(32)? {
        32
    } else {
        1
    };
    let ty = if g.value(x).dtype() == DataType::Float16 {
        "half"
    } else {
        "bfloat"
    };
    let source = crate::layer_normalization::packed_source(
        ty,
        width as i32,
        epsilon,
        ports.len() == 3,
        threads,
        None,
        None,
    );
    // SAFETY: the flat word spans above cover complete even-width rows and
    // matching affine vectors. Each workgroup owns exactly one output row.
    let out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", tensor(g, y)?)],
            Some([threads, (count / width) as u32, 1]),
            Some([threads, 1, 1]),
        )
    }?;
    Ok(out[0].clone())
}
