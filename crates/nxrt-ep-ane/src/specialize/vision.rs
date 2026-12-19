//! Static inference signatures for convolutional graphs. Older opsets
//! are admitted only where the lowering preserves their semantics.
use super::*;

pub(super) fn supported_opset(g: &Graph, n: &Node) -> bool {
    match g.effective_opset(n) {
        // Opset 18 introduced the axes-input reduction signatures used by
        // the compiler. Each lowering checks its own operands and revisions,
        // including the DFT axis change at opset 20.
        Some(18..=29) => true,
        Some(7..=17) => {
            lower::stable_since_seven(n)
                || matches!(
                    n.op_type.as_str(),
                    "Reshape" | "BatchNormalization" | "Flatten" | "Gemm" | "Dropout"
                )
        }
        _ => false,
    }
}

pub(super) fn batch_norm(g: &Graph, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    let [_, channels, ..] = x.shape()[..] else {
        return Err("BatchNormalization requires a channel axis after batch".into());
    };
    let version = g
        .effective_opset(n)
        .ok_or("missing BatchNormalization opset")?;
    let mut epsilon = 1e-5;
    for (key, attr) in &n.attributes {
        match key.as_str() {
            "epsilon" => epsilon = attr.as_float().ok_or("invalid epsilon")?,
            "momentum" if attr.as_float().is_some() => {}
            "training_mode" if version >= 14 && attr.as_int() == Some(0) => {}
            "spatial" if version < 9 && attr.as_int() == Some(1) => {}
            _ => return Err("expected spatial inference BatchNormalization".into()),
        }
    }
    if n.inputs().len() != 5 || !epsilon.is_finite() || epsilon < 0. {
        return Err(
            "expected five BatchNormalization inputs and nonnegative finite epsilon".into(),
        );
    }
    let channel = |slot| -> Result<&[f32]> {
        let id = input(n, slot)?;
        if dims(g, id)? != [channels] {
            return Err("expected one normalization parameter per channel".into());
        }
        let source = if let Ok(alias) = producer(g, id, "Identity")
            && alias.inputs().len() == 1
            && alias.attributes.is_empty()
        {
            input(alias, 0)?
        } else {
            id
        };
        if dims(g, source)? != [channels] {
            return Err("inconsistent channel parameter shape".into());
        }
        floats(g, source)
    };
    let (scale, offset, mean, var) = (channel(1)?, channel(2)?, channel(3)?, channel(4)?);
    let mut shape = vec![1; x.shape().len()];
    shape[1] = channels;
    let gain = |i: usize| scale[i] / (var[i] + epsilon).sqrt();
    let mul = embed(b, &shape, (0..channels).map(gain))?;
    let add = embed(
        b,
        &shape,
        (0..channels).map(|i| offset[i] - mean[i] * gain(i)),
    )?;
    Ok(b.addition(&b.multiplication(x, &mul)?, &add)?)
}

pub(super) fn gemm(g: &Graph, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if x.shape().len() != 2
        || !(2..=3).contains(&n.inputs().len())
        || n.attr("transB").and_then(|a| a.as_int()) != Some(1)
        || !n.attributes.iter().all(|(k, a)| match k.as_str() {
            "transB" => true,
            "transA" => a.as_int() == Some(0),
            "alpha" | "beta" => a.as_float() == Some(1.),
            _ => false,
        })
    {
        return Err(
            "Gemm requires a matrix, transposed constant weights and unit coefficients".into(),
        );
    }
    let weight = input(n, 1)?;
    let [out, k] = dims(g, weight)?[..] else {
        return Err("expected Gemm weight matrix".into());
    };
    if x.shape()[1] != k {
        return Err("Gemm input width mismatch".into());
    }
    let w = embed(b, &[out, k], floats(g, weight)?.iter().copied())?;
    let bias = if n.inputs().len() == 3 {
        let id = input(n, 2)?;
        if dims(g, id)? != [out] {
            return Err("expected Gemm channel bias".into());
        }
        Some(embed(b, &[out], floats(g, id)?.iter().copied())?)
    } else {
        None
    };
    Ok(b.linear(x, &w, bias.as_ref())?)
}

/// Admit only mappings that MIL can represent exactly. A rounded output
/// extent alone does not recover the coordinate scale in the source graph.
pub(super) fn resize(
    g: &Graph,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    target: &[usize],
) -> Result<Tensor> {
    use ane::ResizeSamplingMode as Sampling;
    let unsupported = || "ANE Resize needs static NCHW sizes or exact integer scales and a supported coordinate mapping";
    let [batch, channels, h, w] = x.shape()[..] else {
        return Err(unsupported().into());
    };
    let [out_batch, out_channels, oh, ow] = *target else {
        return Err(unsupported().into());
    };
    if (batch, channels) != (out_batch, out_channels) || !(3..=4).contains(&n.inputs().len()) {
        return Err(unsupported().into());
    }
    let sampling = nxrt_ep_ops::resize::ResizeSampling::parse_resize(
        n,
        g.effective_opset(n).ok_or_else(unsupported)? as u32,
    )?;
    if sampling.antialias()
        || n.attributes.keys().any(|k| {
            !matches!(
                k.as_str(),
                "mode"
                    | "nearest_mode"
                    | "coordinate_transformation_mode"
                    | "cubic_coeff_a"
                    | "antialias"
            )
        })
    {
        return Err(unsupported().into());
    }
    let port = |i| n.inputs().get(i).copied().flatten();
    // Exporters may encode absent optional operands as empty constants.
    // They are metadata and never become empty MIL tensors.
    let empty = |v| {
        let Some(WeightRef::Inline(w)) = g.initializer(v) else {
            return false;
        };
        g.is_constant_initializer(v)
            && g.value(v).dtype() == DataType::Float32
            && g.value(v)
                .tensor_shape()
                .is_some_and(|s| s.as_slice() == [nxrt_ir::Dim::Static(0)])
            && w.dtype == DataType::Float32
            && w.dims == [0]
            && w.data.is_empty()
    };
    let supplied = |i| port(i).filter(|&v| !empty(v));
    if supplied(1).is_some() {
        return Err(unsupported().into());
    }
    let scales = supplied(2)
        .map(|v| floats(g, v))
        .transpose()?
        .unwrap_or_default();
    if let Some(sizes) = port(3) {
        if !scales.is_empty()
            || dims(g, sizes)? != [4]
            || ints(g, sizes)? != target.iter().map(|&i| i as i64).collect::<Vec<_>>()
        {
            return Err(unsupported().into());
        }
    } else if scales.len() != 4
        || dims(g, input(n, 2)?)? != [4]
        || scales
            .iter()
            .zip(x.shape())
            .zip(target)
            .any(|((&s, &a), &b)| {
                !s.is_finite() || s < 1. || s.fract() != 0. || a.checked_mul(s as usize) != Some(b)
            })
    {
        return Err(unsupported().into());
    }
    let attr = |k, default| n.attr(k).map_or(Some(default), |a| a.as_str());
    let coordinates = attr("coordinate_transformation_mode", "half_pixel");
    let size = [oh, ow];
    match attr("mode", "nearest") {
        Some("linear") => {
            let mode = match coordinates {
                Some("half_pixel") => Sampling::UnalignCorners,
                Some("pytorch_half_pixel") if oh > 1 && ow > 1 => Sampling::UnalignCorners,
                Some("align_corners") => Sampling::StrictAlignCorners,
                Some("asymmetric") => Sampling::Default,
                _ => return Err(unsupported().into()),
            };
            Ok(b.resize_bilinear(x, size, mode)?)
        }
        Some("nearest")
            if oh % h == 0
                && ow % w == 0
                && matches!(
                    (coordinates, attr("nearest_mode", "round_prefer_floor")),
                    (Some("asymmetric"), Some("floor"))
                        | (
                            Some("half_pixel"),
                            Some("round_prefer_floor" | "round_prefer_ceil")
                        )
                ) =>
        {
            Ok(b.resize_nearest(x, size)?)
        }
        _ => Err(unsupported().into()),
    }
}

pub(super) fn instance_norm(g: &Graph, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if n.inputs().len() != 3 || n.attributes.keys().any(|k| k != "epsilon") {
        return Err("InstanceNormalization expects data, scale, bias and optional epsilon".into());
    }
    let eps = n
        .attr("epsilon")
        .map_or(Some(1e-5), |a| a.as_float())
        .filter(|&v| f16::from_f32(v) > f16::ZERO && f16::from_f32(v).is_finite())
        .ok_or("expected a positive finite InstanceNormalization epsilon")?;
    let [_, channels, spatial @ ..] = x.shape() else {
        return Err("expected batch and channels".into());
    };
    if spatial.is_empty() {
        return Err("expected spatial axes".into());
    }
    let normalized = b.layer_norm(
        x,
        if spatial.len() == 1 { &[-1] } else { &[-2, -1] },
        None,
        None,
        eps,
    )?;
    let mut affine = vec![1; x.shape().len()];
    affine[1] = *channels;
    let parameter = |i| -> Result<Tensor> {
        let v = input(n, i)?;
        if dims(g, v)? != [*channels] {
            return Err("InstanceNormalization needs one affine value per channel".into());
        }
        embed(b, &affine, floats(g, v)?.iter().copied())
    };
    Ok(b.addition(
        &b.multiplication(&normalized, &parameter(1)?)?,
        &parameter(2)?,
    )?)
}
