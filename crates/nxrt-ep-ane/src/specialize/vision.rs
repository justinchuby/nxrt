//! Static inference signatures for convolutional graphs. Older opsets
//! are admitted only where the lowering preserves their semantics.
use super::*;

pub(super) fn supported_opset(g: &Source, n: &Node) -> bool {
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

pub(super) fn batch_norm(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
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

// For a target t = k*n - 1, asymmetric floor sampling picks
// floor(i*n/t) = floor(i/k + i/(k*t)) = floor(i/k) for every i<t.
// Expand by k then crop the trailing sample. Larger trims can move an
// interior boundary, and half-pixel rounding uses different coordinates.
fn nearest_extent(n: usize, t: usize) -> Option<usize> {
    if n == 0 || t < n {
        return None;
    }
    let extent = t.div_ceil(n).checked_mul(n)?;
    (extent - t <= 1 && extent <= i32::MAX as usize).then_some(extent)
}

/// Admit only mappings that MIL can represent exactly. A rounded output
/// extent alone does not recover the coordinate scale in the source graph.
pub(super) fn resize(
    g: &Source,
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
    if n.attr("axes")
        .is_some_and(|a| a.as_ints().is_none() || g.effective_opset(n).is_none_or(|v| v < 18))
    {
        return Err(unsupported().into());
    }
    let axes = sampling.normalized_axes(4)?;
    if (0..4).any(|i| !axes.contains(&i) && x.shape()[i] != target[i])
        || sampling.antialias()
        || n.attributes.keys().any(|k| {
            !matches!(
                k.as_str(),
                "mode"
                    | "nearest_mode"
                    | "coordinate_transformation_mode"
                    | "cubic_coeff_a"
                    | "antialias"
                    | "axes"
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
            || dims(g, sizes)? != [axes.len()]
            || !ints(g, sizes)?
                .into_iter()
                .eq(axes.iter().map(|&i| target[i] as i64))
        {
            return Err(unsupported().into());
        }
    } else if scales.len() != axes.len()
        || dims(g, input(n, 2)?)? != [axes.len()]
        || scales.iter().zip(&axes).any(|(&s, &axis)| {
            let (a, b) = (x.shape()[axis], target[axis]);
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
            if coordinates == Some("asymmetric")
                && attr("nearest_mode", "round_prefer_floor") == Some("floor") =>
        {
            let height = nearest_extent(h, oh).ok_or_else(unsupported)?;
            let width = nearest_extent(w, ow).ok_or_else(unsupported)?;
            let expanded = if [height, width] == size || height / h == width / w {
                b.resize_nearest(x, [height, width])?
            } else {
                // The ANE compiler rejects asymmetric nearest resize
                // factors before a crop. Interleave repeated references
                // along each expanded axis for small unequal factors.
                let mut y = *x;
                for (axis, factor) in [(2, height / h), (3, width / w)] {
                    if factor > 4 {
                        return Err(unsupported().into());
                    }
                    if factor > 1 {
                        y = b.concat(&vec![&y; factor], axis, true)?;
                    }
                }
                y
            };
            if [height, width] == size {
                return Ok(expanded);
            }
            Ok(b.slice(&expanded, [0; 4], [batch, channels, oh, ow])?)
        }
        Some("nearest")
            if oh % h == 0
                && ow % w == 0
                && coordinates == Some("half_pixel")
                && matches!(
                    attr("nearest_mode", "round_prefer_floor"),
                    Some("round_prefer_floor" | "round_prefer_ceil")
                ) =>
        {
            Ok(b.resize_nearest(x, size)?)
        }
        _ => Err(unsupported().into()),
    }
}

// A half-precision mean can round to one endpoint of a low-variance
// row. Translate by the point in [min, max] nearest zero. This preserves
// mixed-sign inputs and cannot overflow, even when max - min exceeds FP16.
// Extend the two reductions beyond short rows only to recover lossy epsilon.
pub(crate) fn stabilize_norm(
    b: &Builder,
    x: &Tensor,
    axes: &[i64],
    epsilon: f32,
    policy: RowNorm,
) -> Result<(Tensor, f32)> {
    let start = x
        .shape()
        .len()
        .checked_sub(axes.len())
        .ok_or("expected trailing normalization axes")?;
    if policy == RowNorm::Native {
        return Ok((*x, epsilon));
    }
    let lossy = lower::lossy_epsilon(epsilon);
    let limit = if policy == RowNorm::Extended && lossy {
        8192
    } else {
        32
    };
    if nxrt_ir::checked_numel(&x.shape()[start..]).is_none_or(|width| width > limit) {
        return Ok((*x, epsilon));
    }
    let low = b.reduction_minimum(x, axes)?;
    let high = b.reduction_maximum(x, axes)?;
    let zero = b.constant(&[0.], [1])?;
    let shift = b.minimum(&high, &b.maximum(&low, &zero)?)?;
    let centered = b.subtraction(x, &shift)?;

    if epsilon > 1. {
        return Ok((centered, epsilon));
    }
    // Scaling x by s and epsilon by s² preserves the normalized value.
    // Reuse the span to reserve room for internal centering. For wider
    // spans use 1/2 instead. Variance is at least span² / (2 * width)
    // from the two endpoints alone. Above 2047 at width <= 8192 it
    // exceeds 255, so even 1024 * epsilon changes the denominator by
    // less than 62 ppm (lossy epsilon < 2^-15).
    let scale = if lossy { 16. } else { 1. };
    let limit = b.constant(&[half::f16::MAX.to_f32() / (2. * scale)], [1])?;
    let wide = b.greater_than(&b.subtraction(&high, &low)?, &limit)?;
    let factor = b.select(
        &wide,
        &b.constant(&[0.5], [1])?,
        &b.constant(&[scale], [1])?,
    )?;
    Ok((
        b.multiplication(&centered, &factor)?,
        epsilon * scale * scale,
    ))
}

pub(super) fn instance_norm(
    g: &Source,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    policy: RowNorm,
) -> Result<Tensor> {
    if n.inputs().len() != 3 || n.attributes.keys().any(|k| k != "epsilon") {
        return Err("InstanceNormalization expects data, scale, bias and optional epsilon".into());
    }
    let eps = lower::norm_epsilon(n)?;
    let [_, channels, spatial @ ..] = x.shape() else {
        return Err("expected batch and channels".into());
    };
    if spatial.is_empty() {
        return Err("expected spatial axes".into());
    }
    let axes: &[i64] = if spatial.len() == 1 { &[-1] } else { &[-2, -1] };
    let (stable, eps) = stabilize_norm(b, x, axes, eps, policy)?;
    let normalized = b.layer_norm(&stable, axes, None, None, eps)?;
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

// A wide strided transposed convolution can exceed the ANE compiler's
// filter budget even when the output fits. Limit each output channel to
// 16 KiB of FP16 coefficients per partial sum. Keep ordinary layers intact.
pub(super) fn transpose_tile(g: &Source, n: &Node) -> Result<Option<usize>> {
    if !(2..=3).contains(&n.inputs().len())
        || !lower::static_convolution(g, n)
        || n.attr("group").is_some_and(|a| a.as_int() != Some(1))
        || !n
            .attr("strides")
            .and_then(|a| a.as_ints())
            .is_some_and(|s| s.iter().any(|&v| v > 1))
    {
        return Ok(None);
    }
    let [ic, _, h, w] = dims(g, input(n, 1)?)?[..] else {
        return Ok(None);
    };
    let tile = 8192 / (h * w);
    Ok((tile > 0 && tile < ic && ic.div_ceil(tile) <= 16).then_some(tile))
}

// Embed only the coefficients for this input slice, directly from IOHW
// or OHWI storage. Accumulate on device and include the bias exactly once.
pub(super) fn tiled_conv_transpose(
    g: &Source,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    tile: usize,
) -> Result<Tensor> {
    let view = input(n, 1)?;
    let [ic, oc, h, w] = dims(g, view)?[..] else {
        return Err("expected IOHW filter".into());
    };
    if x.shape().len() != 4 || x.shape()[1] != ic || x.shape() != dims(g, input(n, 0)?)? {
        return Err("expected matching NCHW input for tiled ConvTranspose".into());
    }
    let raw = lower::filter_source(g, view).map_or(view, |(id, _)| id);
    let data = floats(g, raw)?;
    let row = oc * h * w;
    if data.len() != ic * row {
        return Err("invalid ConvTranspose filter size".into());
    }
    let version = g.effective_opset(n).ok_or("missing ConvTranspose opset")?;
    let mut sum = None;
    for start in (0..ic).step_by(tile) {
        let count = (ic - start).min(tile);
        let shape = [count, oc, h, w];
        let filter = if raw == view {
            embed(
                b,
                &shape,
                data[start * row..(start + count) * row].iter().copied(),
            )?
        } else {
            embed(
                b,
                &shape,
                (start..start + count).flat_map(|i| (0..row).map(move |j| data[j * ic + i])),
            )?
        };
        let mut size = x.shape().to_vec();
        size[1] = count;
        let part = b.slice(x, [0, start, 0, 0], size)?;
        let mut args = vec![part, filter];
        if start == 0 && n.inputs().len() == 3 {
            let bias = input(n, 2)?;
            if dims(g, bias)? != [oc] {
                return Err("expected channel bias for ConvTranspose".into());
            }
            args.push(embed(b, &[oc], floats(g, bias)?.iter().copied())?);
        }
        let y = lower::op(b, n, version, &args, true)?;
        sum = Some(match sum {
            None => y,
            Some(prev) => b.addition(&prev, &y)?,
        });
    }
    sum.ok_or_else(|| "empty ConvTranspose input".into())
}

// Native asymmetric ConvTranspose can corrupt odd output columns. Compute
// each phase as one output channel, then interleave without zero-stuffing x.
pub(super) fn width_upsample(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    let view = input(n, 1)?;
    let (temporal, [ic, oc, h, w]) = match dims(g, view)?[..] {
        [i, o, w] => (true, [i, o, 1, w]),
        [i, o, h, w] => (false, [i, o, h, w]),
        _ => return Err("expected IOW or IOHW filter".into()),
    };
    let d = lower::convolution_descriptor(n, temporal, [ic, oc, h, w])?;
    let [top, bottom, left, right] = d.padding;
    let [1, s] = d.strides else {
        return Err("expected width-only ConvTranspose stride".into());
    };
    if !(2..=3).contains(&n.inputs().len())
        || d.groups != 1
        || d.dilations != [1, 1]
        || s <= 2
        || !w.is_multiple_of(s)
        || top >= h
        || bottom >= h
        || x.shape() != dims(g, input(n, 0)?)?
        || x.shape().len() != if temporal { 3 } else { 4 }
        || x.shape()[1] != ic
        || oc * s > i32::MAX as usize
    {
        return Err("width ConvTranspose requires matching NCW or NCHW input, unit groups and dilation, kernel width divisible by stride and vertical pads below kernel height".into());
    }
    let raw = lower::filter_source(g, view).map_or(view, |(id, _)| id);
    let k = w / s;
    // Output phase p uses columns p, p+s, ... . Reverse both kernel
    // axes for cross-correlation and pack phases next to each channel.
    let filter = projection::pack_filter(
        g,
        b,
        raw,
        &[oc * s, ic, h, k],
        (0..ic * oc * h * w).map(|j| {
            let p = j / (k * h * ic);
            let i = j / (k * h) % ic;
            let y = h - 1 - j / k % h;
            let col = (k - 1 - j % k) * s + p % s;
            let tap = (p / s * h + y) * w + col;
            if raw == view {
                i * oc * h * w + tap
            } else {
                tap * ic + i
            }
        }),
    )?;
    let bias = if n.inputs().len() == 3 {
        let id = input(n, 2)?;
        if dims(g, id)? != [oc] {
            return Err("expected ConvTranspose channel bias".into());
        }
        let data = projection::Weights::read(g, id)?;
        Some(embed(b, &[oc * s], (0..oc * s).map(|i| data.at(i / s)))?)
    } else {
        None
    };
    let desc = ane::Convolution2dDescriptor {
        padding: [h - 1 - top, h - 1 - bottom, k - 1, k - 1],
        ..Default::default()
    };
    let expanded_input;
    let x = if temporal {
        expanded_input = b.reshape(x, [x.shape()[0], ic, 1, x.shape()[2]])?;
        &expanded_input
    } else {
        x
    };
    let y = b.convolution_2d(x, &filter, bias.as_ref(), &desc)?;
    let [batch, _, rows, cols] = y.shape()[..] else {
        return Err("expected NCHW output".into());
    };
    let expanded = cols
        .checked_mul(s)
        .ok_or("width ConvTranspose output overflow")?;
    if batch * oc > i32::MAX as usize || expanded > i32::MAX as usize || left + right >= expanded {
        return Err("invalid width ConvTranspose output".into());
    }
    let y = b.reshape(&y, [batch * oc, s, rows, cols])?;
    let y = b.transpose(&y, [0, 2, 3, 1])?;
    let y = b.reshape(&y, [batch, oc, rows, expanded])?;
    let cropped = b.slice(
        &y,
        [0, 0, 0, left],
        [batch, oc, rows, expanded - left - right],
    )?;
    if temporal {
        reshape(b, &cropped, &[batch, oc, expanded - left - right])
    } else {
        Ok(cropped)
    }
}

// A band contributes a contiguous rectangle of the projected frames to
// the output. Padding aligns it with the crop, including partial hops.
#[derive(Debug)]
pub(super) struct Band {
    pub origin: [usize; 2],
    pub size: [usize; 2],
    pub padding: [usize; 4],
}

pub(super) fn bands(
    frames: usize,
    kernel: usize,
    hop: usize,
    start: usize,
    rows: usize,
) -> Result<Vec<Band>> {
    let first = start.div_ceil(hop);
    let left = first * hop - start;
    let bands = (left + kernel).div_ceil(hop);
    if bands > 32 {
        return Err("overlap-add exceeds 32 simultaneous frame contributions".into());
    }
    let mut result = Vec::with_capacity(bands);
    for band in 0..bands {
        let top = band.saturating_sub(first);
        let src = first.saturating_sub(band);
        if top >= rows || src >= frames {
            continue;
        }
        let count = (frames - src).min(rows - top);
        let col = (band * hop).saturating_sub(left);
        let pad = left.saturating_sub(band * hop);
        let width = (kernel - col).min(hop - pad);
        result.push(Band {
            origin: [src, col],
            size: [count, width],
            padding: [top, rows - top - count, pad, hop - pad - width],
        });
    }
    Ok(result)
}

// Project all frames once. Each band of the kernel contributes at a
// different frame offset. Crop the bands before reducing them so no
// zero-inserted signal or full uncropped waveform needs to be stored.
pub(super) fn overlap_add(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    let signal = input(n, 0)?;
    let conv = producer(g, signal, "ConvTranspose")?;
    let filter = input(conv, 1)?;
    let [ic, 1, kernel] = dims(g, filter)?[..] else {
        return Err("overlap-add expects a single output channel".into());
    };
    let [batch, c, frames] = x.shape()[..] else {
        return Err("overlap-add expects NCW input".into());
    };
    let d = lower::convolution_descriptor(conv, true, [ic, 1, 1, kernel])?;
    let hop = d.strides[1];
    let length = (frames - 1)
        .checked_mul(hop)
        .and_then(|v| v.checked_add(kernel))
        .ok_or("overlap-add length overflow")?;
    if c != ic
        || d.groups != 1
        || d.dilations != [1, 1]
        || d.padding != [0; 4]
        || dims(g, signal)? != [batch, 1, length]
        || n.inputs().len() != 4
        || !n.attributes.is_empty()
    {
        return Err(
            "expected unpadded NCW ConvTranspose with unit dilation and static Slice".into(),
        );
    }
    let param = |slot| -> Result<usize> {
        let v = input(n, slot)?;
        if dims(g, v)? != [1] {
            return Err("expected single Slice index".into());
        }
        Ok(usize::try_from(ints(g, v)?[0])?)
    };
    let start = param(1)?;
    let end = param(2)?;
    if param(3)? != 2 || end > length || end <= start || !(end - start).is_multiple_of(hop) {
        return Err("overlap-add needs a whole number of hops cropped along time".into());
    }
    let rows = (end - start) / hop;
    let bands = bands(frames, kernel, hop, start, rows)?;
    if frames
        .checked_mul(kernel)
        .and_then(|n| n.checked_mul(batch))
        .is_none_or(|n| n > isize::MAX as usize / 4)
    {
        return Err("projected overlap-add frames exceed tensor size limits".into());
    }
    let projected = project(
        b,
        &b.transpose(x, [0, 2, 1])?,
        floats(g, filter)?,
        kernel,
        0,
        kernel,
    )?;
    let projected = b.reshape(&projected, [batch, 1, frames, kernel])?;
    let mut sum = None;
    for Band {
        origin: [src, col],
        size: [count, width],
        padding,
    } in bands
    {
        let part = b.slice(&projected, [0, 0, src, col], [batch, 1, count, width])?;
        let part = if padding == [0; 4] {
            part
        } else {
            b.pad(&part, padding, ane::PadFillMode::Constant, 0.)?
        };
        sum = Some(match sum {
            None => part,
            Some(prev) => b.addition(&prev, &part)?,
        });
    }
    sum.ok_or_else(|| "empty overlap-add crop".into())
}

// For non-overlapping patches, fold the temporal kernel into channels.
// NCDHW filters already have contiguous (C, KT) rows. Stacking complete
// frames along height preserves the output order without inter-frame taps.
pub(super) fn video_patch(
    g: &Source,
    b: &Builder,
    conv: &Node,
    source: ValueId,
    x: &Tensor,
    result: ValueId,
) -> Result<Tensor> {
    let [Some(data), Some(filter), rest @ ..] = conv.inputs() else {
        return Err("video patch requires input and filter".into());
    };
    let [n, c, d, h, w] = dims(g, *data)?[..] else {
        return Err("expected NCDHW".into());
    };
    let [o, ic, kt, kh, kw] = dims(g, *filter)?[..] else {
        return Err("expected OIDHW".into());
    };
    let stride = [kt as i64, kh as i64, kw as i64];
    if c != ic
        || d % kt != 0
        || h % kh != 0
        || w % kw != 0
        || conv.attr("strides").and_then(|a| a.as_ints()) != Some(&stride[..])
        || !conv.attributes.iter().all(|(key, a)| match key.as_str() {
            "strides" => true,
            "kernel_shape" => a.as_ints() == Some(&stride[..]),
            "group" => a.as_int() == Some(1),
            "auto_pad" => a.as_str() == Some("NOTSET"),
            "dilations" => a.as_ints() == Some(&[1; 3][..]),
            "pads" => a.as_ints() == Some(&[0; 6][..]),
            _ => false,
        })
        || g.value(source).dtype() != DataType::Float32
        || dims(g, result)? != [n, o, d / kt, h / kh, w / kw]
        || g.value(*data).dtype() != DataType::Float32
        || g.value(*filter).dtype() != DataType::Float32
    {
        return Err("video Conv needs complete unpadded patches with matching strides".into());
    }
    let mut data = if let Ok(pad) = producer(g, *data, "Pad") {
        movement::video_pad(g, b, pad, x)?
    } else if source != *data {
        if dims(g, source)? != [n, d, c, h, w] || x.shape() != [n, d, c * h, w] {
            return Err("video patch input layout mismatch".into());
        }
        b.transpose(&b.reshape(x, [n, d, c, h * w])?, [0, 2, 1, 3])?
    } else {
        if x.shape() != [n, c, d * h, w] && !(n == 1 && x.shape() == [c, d, h, w]) {
            return Err("video patch input layout mismatch".into());
        }
        *x
    };
    if kt > 1 && d > kt {
        data = b.transpose(&b.reshape(&data, [n * c, d / kt, kt, h * w])?, [0, 2, 1, 3])?;
    }
    let data = b.reshape(&data, [n, c * kt, (d / kt) * h, w])?;
    let raw = projection::filter_source(g, *filter).ok_or("invalid patch filter view")?;
    if g.value(raw).dtype() != DataType::Float32 {
        return Err("patch filter view must preserve FP32".into());
    }
    let weight = projection::projection_constant(g, b, raw, &[o, c * kt, kh, kw], false)?;
    let bias = match rest {
        [] => None,
        [Some(id)] if g.value(*id).dtype() == DataType::Float32 && dims(g, *id)? == [o] => {
            Some(projection::projection_constant(g, b, *id, &[o], false)?)
        }
        _ => return Err("video patch requires optional constant channel bias".into()),
    };
    let desc = ane::Convolution2dDescriptor {
        strides: [kh, kw],
        ..Default::default()
    };
    Ok(b.convolution_2d(&data, &weight, bias.as_ref(), &desc)?)
}

// Convert an overlapping time window to channels in the filter's original
// [C, KT] order. Fold independent output frames into batch so spatial taps
// never cross frame boundaries.
pub(super) fn volume_conv(
    g: &Source,
    b: &Builder,
    node: &Node,
    x: &Tensor,
    out: ValueId,
) -> Result<Tensor> {
    let [Some(data), Some(filter), rest @ ..] = node.inputs() else {
        return Err("volume Conv requires data and filter".into());
    };
    let [n, c, t, h, w] = dims(g, *data)?[..] else {
        return Err("expected NCTHW input".into());
    };
    let [o, ic, k, kh, kw] = dims(g, *filter)?[..] else {
        return Err("expected OICTHW filter".into());
    };
    // Bound the number of overlapping slices and activation expansion.
    if !node.is_default_domain()
        || g.value(*data).dtype() != DataType::Float32
        || g.value(*filter).dtype() != DataType::Float32
        || g.value(out).dtype() != DataType::Float32
        || c != ic
        || k == 0
        || k > 3
        || x.shape() != [n, c, t * h, w]
    {
        return Err("volume Conv needs dense FP32 frames and matching channels with at most three temporal taps".into());
    }
    let mut spatial = node.clone();
    let mut front = 0;
    for (key, a) in &node.attributes {
        let values = match (key.as_str(), a.as_ints()) {
            ("kernel_shape", Some([kt, y, x])) if *kt == k as i64 => vec![*y, *x],
            ("strides" | "dilations", Some([1, y, x])) => vec![*y, *x],
            ("pads", Some([before, top, left, 0, bottom, right]))
                if *before == 0 || *before == k as i64 - 1 =>
            {
                front = *before as usize;
                vec![*top, *left, *bottom, *right]
            }
            ("group", _) if a.as_int() == Some(1) => continue,
            ("auto_pad", _) if a.as_str() == Some("NOTSET") => continue,
            _ => {
                return Err("volume Conv requires explicit spatial padding and unit temporal stride and dilation".into());
            }
        };
        spatial
            .attributes
            .insert(key.clone(), nxrt_ir::Attribute::Ints(values));
    }
    let t = t
        .checked_add(front)
        .filter(|&v| v >= k)
        .ok_or("invalid temporal Conv extent")?;
    let depth = t - k + 1;
    let channels = c.checked_mul(k).ok_or("volume channel overflow")?;
    let shape = [o, channels, kh, kw];
    let desc = lower::convolution_descriptor(&spatial, false, shape)?;
    let input_shape = [n * depth, channels, h, w];
    let [_, _, oh, ow] = desc.output_shape(input_shape, shape)?;
    if dims(g, out)? != [n, o, depth, oh, ow] {
        return Err("volume Conv output shape mismatch".into());
    }
    let weight = projection::projection_constant(g, b, *filter, &shape, false)?;
    let bias = match rest {
        [] | [None] => None,
        [Some(v)] if g.value(*v).dtype() == DataType::Float32 && dims(g, *v)? == [o] => {
            Some(projection::projection_constant(g, b, *v, &[o], false)?)
        }
        _ => return Err("volume Conv requires an optional constant channel bias".into()),
    };
    if k == 1 && kh == 1 && kw == 1 && desc.padding == [0; 4] && desc.strides == [1; 2] {
        return Ok(b.convolution_2d(x, &weight, bias.as_ref(), &desc)?);
    }
    // The physical height stacks complete frames. A zero prefix therefore
    // adds temporal history without altering any spatial boundary.
    let padded;
    let x = if front == 0 {
        x
    } else {
        let rows = front.checked_mul(h).ok_or("volume padding overflow")?;
        padded = b.pad(x, [rows, 0, 0, 0], ane::PadFillMode::Constant, 0.)?;
        &padded
    };
    let taps = if k == 1 || depth == 1 {
        *x
    } else {
        let planes = b.reshape(x, [n * c, t, h, w])?;
        let windows = (0..k)
            .map(|i| b.slice(&planes, [0, i, 0, 0], [n * c, depth, h, w]))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        b.concat(&windows.iter().collect::<Vec<_>>(), 1, false)?
    };
    let frames = b.reshape(&taps, [n, channels, depth, h * w])?;
    let frames = b.transpose(&frames, [0, 2, 1, 3])?;
    let frames = b.reshape(&frames, input_shape)?;
    let y = b.convolution_2d(&frames, &weight, bias.as_ref(), &desc)?;
    let y = b.reshape(&y, [n, depth, o, oh * ow])?;
    let y = b.transpose(&y, [0, 2, 1, 3])?;
    Ok(b.reshape(&y, [n, o, depth * oh, ow])?)
}
