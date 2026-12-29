//! Constant projections and depthwise causal filtering in explicit FP16 compute mode.
use super::*;

// Only exact widening preserves the source values. In particular, never
// bypass an explicit rounding step or a runtime-overridable initializer.
pub(super) fn widened_weight(g: &Source, out: ValueId) -> Option<ValueId> {
    widened_source(g, out).filter(|&raw| g.is_constant_initializer(raw))
}

fn widened_source(g: &Source, out: ValueId) -> Option<ValueId> {
    let n = g.node(g.value(out).producer()?);
    let raw = n.input_values().next()?;
    (n.is_default_domain()
        && n.op_type == "Cast"
        && casts_to_fp32(n)
        && g.value(out).dtype() == DataType::Float32
        && matches!(g.value(raw).dtype(), DataType::Float16 | DataType::BFloat16)
        && dims(g, raw).ok()? == dims(g, out).ok()?)
    .then_some(raw)
}

// Pack from the original typed byte range into MIL output rows. The only
// reordered buffer is the final FP16 constant, even for BF16 checkpoints.
pub(super) fn projection_constant(
    g: &Source,
    b: &Builder,
    id: ValueId,
    shape: &[usize],
    transpose: bool,
) -> Result<Tensor> {
    pack_projection(g, b, id, shape, transpose, 1.)
}
fn pack_projection(
    g: &Source,
    b: &Builder,
    id: ValueId,
    shape: &[usize],
    transpose: bool,
    scale: f32,
) -> Result<Tensor> {
    if transpose && !matches!(shape, [_, _] | [_, _, 1, 1]) {
        return Err("expected a matrix or pointwise projection".into());
    }
    let count = nxrt_ir::checked_numel(shape).ok_or("projection constant size overflow")?;
    let indices = transpose.then(|| (0..count).map(|i| (i % shape[1]) * shape[0] + i / shape[1]));
    pack(g, b, id, shape, indices, scale)
}

// build_source validates the target of every Reshape, including folded views.
pub(super) fn filter_source(g: &Graph, view: ValueId) -> Option<ValueId> {
    let Ok(n) = producer(g, view, "Reshape") else {
        return Some(view);
    };
    if n.inputs().len() != 2
        || !n
            .attributes
            .iter()
            .all(|(k, a)| k == "allowzero" && matches!(a.as_int(), Some(0 | 1)))
    {
        return None;
    }
    input(n, 0).ok()
}

// Bind a reduced filter in its final rank. Materializing the original
// five-axis temporal kernel first would exceed the MIL tensor rank.
pub(super) fn reduced_filter(g: &Graph, out: ValueId) -> Option<ValueId> {
    let raw = filter_source(g, out)?;
    (raw != out
        && g.value(raw).dtype() == g.value(out).dtype()
        && g.is_constant_initializer(raw)
        && g.value(out).tensor_shape()?.len() == 4)
        .then_some(raw)
}

// A filter-only view can be packed directly from its checkpoint rows.
// build_source validates every Reshape target even when the view is skipped.
pub(super) enum FilterView {
    View {
        raw: ValueId,
        channels_last: Option<bool>,
    },
    Scaled(ValueId, f32),
    Expanded(ValueId),
    Normalized,
}

impl FilterView {
    pub(super) fn detect(g: &Source, out: ValueId) -> Option<Self> {
        let uses = g.uses(out);
        let conv = g.node(uses.first()?.0);
        // Multiple image planes can use the same reshaped OIHW constant.
        // The channels-last matcher still requires a private transpose.
        if g.value(out).is_graph_output()
            || !uses.iter().all(|&(id, slot)| {
                slot == 1 && matches!(g.node(id).op_type.as_str(), "Conv" | "ConvTranspose")
            })
        {
            return None;
        }
        let dtype = g.value(out).dtype();
        if reduced(dtype) {
            let raw = reduced_filter(g, out)?;
            return Some(Self::View {
                raw,
                channels_last: None,
            });
        }
        if dtype != DataType::Float32 {
            return None;
        }
        if Normalization::detect(g, out).is_some() {
            return Some(Self::Normalized);
        }
        if g.value(out).tensor_shape()?.len() != 4 {
            return None;
        }
        let target = dims(g, out).ok()?;
        let n = g.node(g.value(out).producer()?);
        if let [Some(a), Some(b)] = *n.inputs()
            && n.attributes.is_empty()
        {
            if n.op_type == "Mul" {
                for (id, factor) in [(a, b), (b, a)] {
                    if g.value(id).dtype() == DataType::Float32
                        && dims(g, id).ok()? == target
                        && (g.is_constant_initializer(id) || widened_weight(g, id).is_some())
                        && let Ok(scale) = scalar_float(g, factor)
                        && scale.is_finite()
                    {
                        return Some(Self::Scaled(id, scale));
                    }
                }
            }
            if n.op_type == "Expand"
                && g.is_constant_initializer(a)
                && g.value(a).dtype() == DataType::Float32
                && dims(g, b).ok()? == [4]
                && ints(g, b)
                    .ok()?
                    .into_iter()
                    .eq(target.iter().map(|&d| d as i64))
                && dims(g, a).ok()? == [1, target[1], target[2], target[3]]
                // Bound replication of one kernel to 2 MiB of packed FP16.
                && target.iter().product::<usize>() <= 1 << 20
            {
                return Some(Self::Expanded(a));
            }
        }
        let (view, channels_last) = match nxrt_ir::conv::channels_last_filter(g, conv) {
            Some((_, v)) => (v, Some(conv.op_type == "ConvTranspose")),
            None => (out, None),
        };
        let raw = unsqueezed_source(g, view).or_else(|| filter_source(g, view))?;
        if raw == view && channels_last.is_none() {
            return None;
        }
        let gathered = channels_last.is_none()
            && producer(g, raw, "Gather")
                .is_ok_and(|n| n.input_values().all(|v| g.is_constant_initializer(v)));
        (g.value(raw).dtype() == DataType::Float32
            && (gathered || g.is_constant_initializer(raw) || widened_weight(g, raw).is_some()))
        .then_some(Self::View { raw, channels_last })
    }

    pub(super) fn bind(&self, g: &Source, b: &Builder, out: ValueId) -> Result<Tensor> {
        let shape: [usize; 4] = lower::constant_shape(g, out, dims(g, out)?)
            .try_into()
            .map_err(|_| "expected a spatial or temporal filter")?;
        match *self {
            Self::Normalized => {
                let n = nxrt_ir::checked_numel(&shape).ok_or("normalized filter size overflow")?;
                pack_filter(g, b, out, &shape, 0..n)
            }
            Self::Expanded(raw) => {
                let w = constant(g, raw, DataType::Float32)?;
                let row = w
                    .data
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()));
                embed(b, &shape, (0..shape[0]).flat_map(|_| row.clone()))
            }
            Self::Scaled(raw, scale) => {
                pack(g, b, raw, &shape, None::<std::ops::Range<usize>>, scale)
            }
            Self::View { raw, channels_last } => {
                if let Ok(n) = producer(g, raw, "Gather") {
                    return movement::gather(g, b, n, &shape);
                }
                pack(
                    g,
                    b,
                    raw,
                    &shape,
                    channels_last.map(|t| lower::filter_indices(shape, t)),
                    1.,
                )
            }
        }
    }
}

// Reduce full blocks without early exits so unaligned checkpoint ranges
// can be scanned with vector instructions.
fn all_lanes<const N: usize>(bytes: &[u8], fits: impl Fn(&[u8; N]) -> bool) -> bool {
    const { assert!(64usize.is_multiple_of(N)) };
    let (blocks, tail) = bytes.as_chunks::<64>();
    blocks.iter().all(|block| {
        block
            .as_chunks::<N>()
            .0
            .iter()
            .fold(true, |ok, word| ok & fits(word))
    }) && tail.len().is_multiple_of(N)
        && tail.as_chunks::<N>().0.iter().all(fits)
}

pub(super) fn finite_fp16(bytes: &[u8]) -> bool {
    all_lanes(bytes, |word| u16::from_le_bytes(*word) & 0x7fff < 0x7c00)
}

pub(super) fn scaled_constant(
    g: &Source,
    b: &Builder,
    id: ValueId,
    shape: &[usize],
) -> Result<Tensor> {
    pack(
        g,
        b,
        id,
        shape,
        None::<std::ops::Range<usize>>,
        range::SCALE,
    )
}

fn pack(
    g: &Source,
    b: &Builder,
    id: ValueId,
    shape: &[usize],
    indices: Option<impl Iterator<Item = usize>>,
    scale: f32,
) -> Result<Tensor> {
    let data = Weights::read(g, id)?;
    let shape = if shape.is_empty() { &[1][..] } else { shape };
    if nxrt_ir::checked_numel(shape) != Some(data.len()) {
        return Err(format!("projection constant {id:?} cannot be packed as {shape:?}").into());
    }
    if data.dtype == DataType::Float16 && indices.is_none() && scale == 1. {
        if !finite_fp16(data.data) {
            return Err(format!("projection constant {id:?} requires finite FP16 values").into());
        }
        return Ok(lower::source(b, shape, Some(data.data))?);
    }
    match indices {
        Some(order) => embed(b, shape, order.map(|i| data.at(i) * scale)),
        None => embed(b, shape, (0..data.len()).map(|i| data.at(i) * scale)),
    }
}

// Standard weight normalization reduces all axes after the first.
// The first axis is the input channel for ConvTranspose, not the output.
#[derive(Clone, Copy)]
pub(super) struct Normalization {
    direction: ValueId,
    magnitude: ValueId,
}

impl Normalization {
    pub(super) fn detect(g: &Source, out: ValueId) -> Option<Self> {
        let mul = producer(g, out, "Mul").ok()?;
        let [Some(a), Some(b)] = *mul.inputs() else {
            return None;
        };
        let shape = dims(g, out).ok()?;
        if !matches!(shape.len(), 3 | 4)
            || !mul.attributes.is_empty()
            || g.value(out).dtype() != DataType::Float32
        {
            return None;
        }
        let mut reduced = vec![1; shape.len()];
        reduced[0] = shape[0];
        let fixed = |id| {
            g.value(id).dtype() == DataType::Float32
                && (g.is_constant_initializer(id) || widened_weight(g, id).is_some())
        };
        for (direction, scale) in [(a, b), (b, a)] {
            if !fixed(direction) {
                continue;
            }
            let div = producer(g, scale, "Div").ok()?;
            let [Some(magnitude), Some(norm)] = *div.inputs() else {
                return None;
            };
            let reduce = producer(g, norm, "ReduceL2").ok()?;
            let [Some(source), Some(axes)] = *reduce.inputs() else {
                return None;
            };
            if source != direction
                || !fixed(magnitude)
                || !div.attributes.is_empty()
                || !reduce.attributes.iter().all(|(k, a)| match k.as_str() {
                    "keepdims" => a.as_int() == Some(1),
                    "noop_with_empty_axes" => matches!(a.as_int(), Some(0 | 1)),
                    _ => false,
                })
                || g.effective_opset(reduce)? < 18
                || dims(g, direction).ok()? != shape
                || [magnitude, norm, scale].into_iter().any(|id| {
                    g.value(id).dtype() != DataType::Float32
                        || dims(g, id).ok().as_ref() != Some(&reduced)
                })
            {
                return None;
            }
            let mut axes = ints(g, axes)
                .ok()?
                .into_iter()
                .map(|a| nxrt_ir::try_resolve_axis(a, shape.len()))
                .collect::<Option<Vec<_>>>()?;
            axes.sort_unstable();
            if axes.into_iter().eq(1..shape.len()) {
                return Some(Self {
                    direction,
                    magnitude,
                });
            }
        }
        None
    }

    // Keep only one FP32 factor per row. The second pass writes directly
    // into the final FP16 constant, even when taps are interleaved.
    fn factors(self, g: &Source, data: &Weights) -> Result<Vec<f32>> {
        let magnitude = Weights::read(g, self.magnitude)?;
        let width = data.len() / magnitude.len();
        (0..magnitude.len())
            .map(|r| {
                let norm = (r * width..(r + 1) * width)
                    .map(|i| {
                        let v = data.at(i);
                        v * v
                    })
                    .sum::<f32>()
                    .sqrt();
                let scale = magnitude.at(r) / norm;
                if norm == 0. || !norm.is_finite() || !scale.is_finite() {
                    return Err("invalid normalized filter row".into());
                }
                Ok(scale)
            })
            .collect()
    }
}

pub(super) struct Weights<'a> {
    data: &'a [u8],
    dtype: DataType,
}
impl<'a> Weights<'a> {
    pub(super) fn read(g: &'a Source, id: ValueId) -> Result<Self> {
        // Constant row selection commutes with exact widening. Borrow
        // the row before packing, leaving the rest of the table untouched.
        let id = widened_source(g, id).unwrap_or(id);
        let dtype = g.value(id).dtype();
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err("expected floating-point weights".into());
        }
        let data = if let Some(node) = g.value(id).producer()
            && let gather = g.node(node)
            && gather.is_default_domain()
            && gather.op_type == "Gather"
            && let [Some(table), Some(index)] = *gather.inputs()
            && gather.attributes.keys().all(|k| k == "axis")
            && let [rows, width] = dims(g, table)?[..]
            && movement::axis(gather, 2)? == 0
            && dims(g, id)? == [1, width]
            && g.value(table).dtype() == dtype
            && dims(g, index)? == [1]
            && let [index] = ints(g, index)?[..]
        {
            let r = nxrt_ir::try_resolve_axis(index, rows).ok_or("projection row outside table")?;
            let table = constant(g, table, dtype)?;
            let stride = width * dtype.byte_size();
            &table.data[r * stride..(r + 1) * stride]
        } else {
            constant(g, id, dtype)?.data
        };
        Ok(Self { dtype, data })
    }
    fn fits_fp16(&self, scale: f32) -> bool {
        // 65520 is the midpoint between 65504 and 65536. Ties round
        // to infinity. Compare signless encodings to reject NaNs too.
        // The only other projection scale is an exact power-of-two
        // reduction for closed residuals. It cannot overflow a finite half.
        // A power of two has no fraction bits. For other scales the
        // product can round across the threshold before FP16 conversion.
        if !(scale > 0. && scale <= 1. && scale.to_bits() & 0x7f_ffff == 0) {
            return (0..self.len()).all(|i| f16::from_f32(self.at(i) * scale).is_finite());
        }
        let limit = (65520f32 / scale).to_bits();
        match self.dtype {
            DataType::Float16 => finite_fp16(self.data),
            DataType::Float32 => {
                all_lanes(self.data, |w| u32::from_le_bytes(*w) & 0x7fff_ffff < limit)
            }
            DataType::BFloat16 => all_lanes(self.data, |w| {
                (u16::from_le_bytes(*w) & 0x7fff) <= ((limit - 1) >> 16) as u16
            }),
            _ => unreachable!(),
        }
    }
    fn len(&self) -> usize {
        self.data.len() / self.dtype.byte_size()
    }
    pub(super) fn at(&self, i: usize) -> f32 {
        // A borrowed tensor can start at any byte offset in a checkpoint.
        let bits = || u16::from_le_bytes([self.data[i * 2], self.data[i * 2 + 1]]);
        match self.dtype {
            DataType::Float32 => {
                f32::from_le_bytes(self.data[4 * i..4 * i + 4].try_into().unwrap())
            }
            DataType::Float16 => f16::from_bits(bits()).to_f32(),
            DataType::BFloat16 => half::bf16::from_bits(bits()).to_f32(),
            _ => unreachable!(),
        }
    }
}

pub(super) fn pack_filter(
    g: &Source,
    b: &Builder,
    id: ValueId,
    shape: &[usize],
    indices: impl Iterator<Item = usize>,
) -> Result<Tensor> {
    let norm = Normalization::detect(g, id);
    let raw = norm.map_or(id, |n| n.direction);
    let data = Weights::read(g, raw)?;
    if nxrt_ir::checked_numel(shape) != Some(data.len()) {
        return Err("invalid convolution filter size".into());
    }
    let factors = norm.map(|n| n.factors(g, &data)).transpose()?;
    let width = factors.as_ref().map_or(1, |f| data.len() / f.len());
    embed(
        b,
        shape,
        indices.map(|i| data.at(i) * factors.as_ref().map_or(1., |f| f[i / width])),
    )
}

pub(super) fn gemm(
    g: &Source,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    output: ValueId,
    scale: f32,
) -> Result<Tensor> {
    let nd = g
        .effective_opset(n)
        .is_some_and(|v| v >= nxrt_ir::gemm::ND_GEMM_OPSET);
    let (trans_a, trans_b) = if nd {
        nxrt_ir::gemm::unscaled_transposes(g, n)
            .ok_or("Gemm requires unit coefficients and valid transpose flags")?
    } else {
        if !(2..=3).contains(&n.inputs().len())
            || n.attr("transB").and_then(|a| a.as_int()) != Some(1)
            || !n.attributes.iter().all(|(key, a)| match key.as_str() {
                "transB" => true,
                "transA" => a.as_int() == Some(0),
                "alpha" | "beta" => a.as_float() == Some(1.),
                _ => false,
            })
        {
            return Err("legacy Gemm requires transposed weights and unit coefficients".into());
        }
        (false, true)
    };
    let weight = input(n, 1)?;
    let dtype = g.value(weight).dtype();
    if !n
        .input_values()
        .chain(n.outputs().iter().flatten().copied())
        .all(|v| g.value(v).dtype() == dtype)
        || x.shape() != dims(g, input(n, 0)?)?
    {
        return Err("Gemm requires matching operand and result types and an untiled input".into());
    }
    let shape = dims(g, weight)?;
    let geometry = nxrt_ir::gemm::GemmGeometry::new(x.shape(), &shape, trans_a, trans_b, nd)?;
    // Preserve the logical matrix for geometry and pack the original checkpoint.
    let weight = filter_source(g, weight)
        .filter(|&v| g.value(v).dtype() == dtype)
        .ok_or("invalid Gemm filter view")?;
    let result = n
        .outputs()
        .first()
        .copied()
        .flatten()
        .ok_or("Gemm requires one output")?;
    let target = dims(g, result)?;
    geometry.validate_output(x.shape(), &shape, &target)?;
    let (out, k) = (geometry.n, geometry.k);
    let bias = if n.inputs().len() == 3 {
        let id = input(n, 2)?;
        let bias_shape = dims(g, id)?;
        if bias_shape.len() > target.len()
            || !matches!(bias_shape.as_slice(), [leading @ .., last] if *last == out && leading.iter().all(|&v| v == 1))
        {
            return Err("expected Gemm channel bias".into());
        }
        Some(id)
    } else {
        None
    };
    // A transposed activation folds all leading dimensions into the
    // pointwise convolution batch, which must fit one MIL dimension.
    if geometry.axes.trans_a && geometry.batch > i32::MAX as usize {
        return Err("Gemm transposed batch exceeds a MIL dimension".into());
    }
    // Both linear and pointwise projections consume each weight once.
    // Validate the original ranges before committing to either layout.
    if !g.materialize {
        let check = |id, count| -> Result<()> {
            let data = Weights::read(g, id)?;
            if count != data.len() || !data.fits_fp16(scale) {
                return Err(format!(
                    "Gemm parameter {id:?} requires {count} values that round to finite FP16"
                )
                .into());
            }
            Ok(())
        };
        check(
            weight,
            out.checked_mul(k).ok_or("Gemm weight size overflow")?,
        )?;
        if let Some(id) = bias {
            check(id, out)?;
        }
        return Ok(lower::source(b, &target, None)?);
    }
    let bias = bias
        .map(|id| pack_projection(g, b, id, &[out], false, scale))
        .transpose()?;
    // A stored as [..., K, M] already has the channel order needed by
    // a pointwise convolution. For a single output channel the result
    // also has the desired element order and only needs a view.
    let head_view = x.shape().len() == 3
        && producer(g, input(n, 0)?, "Reshape").is_ok_and(|view| {
            input(view, 0)
                .and_then(|v| producer(g, v, "Transpose"))
                .is_ok_and(|tr| {
                    tr.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1, 3][..])
                })
        });
    // MIL linear uses [1,B,S,C]. When splitting heads for batched
    // attention, ANE can reject the move from that layout to [B,H,S,D]
    // at the first score matmul. Keep B explicit in the projection.
    let split_heads = matches!(target.as_slice(), [batch, _, _] if *batch > 1)
        && g.uses(output).into_iter().any(|(id, slot)| {
            let view = g.node(id);
            // Packed Attention splits Q, K and V inside its own lowering.
            if slot < 3 && view.is_default_domain() && view.op_type == "Attention" {
                return true;
            }
            if slot != 0 || view.op_type != "Reshape" {
                return false;
            }
            let Some(v) = view.output_values().next() else {
                return false;
            };
            dims(g, v).is_ok_and(|shape| shape.len() == 4 && shape[..2] == target[..2])
                && g.uses(v).into_iter().any(|(id, slot)| {
                    let tr = g.node(id);
                    slot == 0
                        && tr.op_type == "Transpose"
                        && tr.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1, 3][..])
                })
        });
    if geometry.axes.trans_a || head_view || split_heads {
        let (batch, tokens) = (geometry.batch, geometry.m);
        // MIL can fold the head permutation into linear with the wrong
        // channel order. Make those channels explicit before convolution.
        let t = if geometry.axes.trans_a {
            *x
        } else {
            b.transpose(x, [0, 2, 1])?
        };
        let t = b.reshape(&t, [batch, k, tokens, 1])?;
        let w = pack_projection(g, b, weight, &[out, k, 1, 1], !trans_b, scale)?;
        let y = b.convolution_2d(&t, &w, bias.as_ref(), &Default::default())?;
        let y = if out > 1 && tokens > 1 {
            b.transpose(&b.reshape(&y, [batch, out, tokens])?, [0, 2, 1])?
        } else {
            y
        };
        if y.shape() == target {
            return Ok(y);
        }
        return super::reshape(b, &y, &target);
    }
    let w = pack_projection(g, b, weight, &[out, k], !trans_b, scale)?;
    Ok(b.linear(x, &w, bias.as_ref())?)
}

// Keep the reciprocal RMS normal in FP16 by bounding both branches at
// 16384. Above 1024, mean((x/4)²) > 65536/width. When width*epsilon <=
// 1/256, adding 256*epsilon perturbs the denominator by less than 8 ppm.
// Otherwise keep large rows unscaled: mean(x²) > 2048²/8192, giving the
// same bound for lossy epsilon.
pub(super) fn rms_scale_bounds(width: usize, epsilon: f32) -> (f32, f32) {
    if width as f32 * epsilon <= 1. / 256. {
        (1024., 0.25)
    } else {
        (2048., 1.)
    }
}

pub(super) fn rms_norm(
    b: &Builder,
    n: &Node,
    x: &Tensor,
    scale: Option<&Tensor>,
    stabilize: bool,
) -> Result<Tensor> {
    let mut epsilon = lower::norm_epsilon(n)?;
    for (name, a) in &n.attributes {
        match name.as_str() {
            "epsilon" => {}
            "axis"
                if a.as_int()
                    .is_some_and(|v| v == -1 || v == x.shape().len() as i64 - 1) => {}
            "stash_type" if a.as_int() == Some(1) => {}
            _ => {
                return Err(format!(
                    "unsupported RMSNormalization {name}, expected last axis and stash_type 1"
                )
                .into());
            }
        }
    }
    let lifted;
    // RMS(s*x, s²*epsilon) = RMS(x, epsilon). Relative rounding error
    // above 2^-10 implies epsilon < 2^-15.
    let x = if stabilize
        && let Some(&width) = x.shape().last()
        && width <= 8192
        && lower::lossy_epsilon(epsilon)
    {
        let peak = b.reduction_maximum(&b.absolute(x)?, &[-1])?;
        let (limit, down) = rms_scale_bounds(width, epsilon);
        let small = b.greater_than_or_equal_to(&scalar(b, limit)?, &peak)?;
        let factor = b.select(&small, &scalar(b, 16.)?, &scalar(b, down)?)?;
        lifted = b.multiplication(x, &factor)?;
        epsilon *= 256.;
        &lifted
    } else {
        x
    };
    let square = b.multiplication(x, x)?;
    let mean = b.reduction_mean(&square, &[-1])?;
    let inv = b.reciprocal_square_root(&mean, epsilon)?;
    let normalized = b.multiplication(x, &inv)?;
    match scale {
        Some(scale) => Ok(b.multiplication(&normalized, scale)?),
        None => Ok(normalized),
    }
}

impl Compiler<'_> {
    pub(super) fn causal_conv(&mut self, n: &Node, live: &HashSet<ValueId>) -> Result<()> {
        use nxrt_ir::causal_conv_with_state::Dilation;
        let g = self.g;
        let version = g
            .effective_opset(n)
            .ok_or("missing CausalConvWithState opset")?;
        let id = input(n, 0)?;
        let filter = input(n, 1)?;
        let dtype = g.value(id).dtype();
        let [batch, c, len] = dims(g, id)?[..] else {
            return Err("expected NCW activations".into());
        };
        let [channels, 1, k] = dims(g, filter)?[..] else {
            return Err("expected [C,1,K] depthwise filters".into());
        };
        if version < 27
            || channels != c
            || !(2..=4).contains(&n.inputs().len())
            || !(1..=2).contains(&n.outputs().len())
            || n.attributes
                .keys()
                .any(|k| !matches!(k.as_str(), "activation" | "ndim" | "dilation"))
            || n.attr("ndim").is_some_and(|a| a.as_int() != Some(1))
            || !n
                .input_values()
                .chain(n.outputs().iter().flatten().copied())
                .all(|v| g.value(v).dtype() == dtype)
        {
            return Err(
                "expected opset 27+ depthwise convolution with matching channels and data types"
                    .into(),
            );
        }
        let activated = match n.attr("activation").map(|a| a.as_str()) {
            None | Some(Some("none")) => false,
            Some(Some("silu" | "swish")) => true,
            _ => return Err("expected activation none, silu or swish".into()),
        };
        let dilation = Dilation::parse(n, version)?;
        let history = dilation.history_usize(k)?;
        if history > i32::MAX as usize - len || dilation.value() > i32::MAX as i64 {
            return Err("causal history exceeds MIL shape limits".into());
        }
        let x = self.value(id)?;
        if x.shape() != [batch, c, len] {
            return Err("expected untiled NCW input".into());
        }
        let past = if let Some(Some(previous)) = n.inputs().get(3).copied() {
            let v = self.value(previous)?;
            if v.shape() != [batch, c, history] {
                return Err("expected [batch,channels,history] state".into());
            }
            Some(v)
        } else {
            None
        };
        let b = &self.b;
        let seq = if let Some(prev) = past {
            b.concat(&[&prev, &x], 2, false)?
        } else {
            x
        };
        let pad = if past.is_none() { history } else { 0 };
        if let Some(Some(state)) = n.outputs().get(1)
            && live.contains(state)
        {
            if dims(g, *state)? != [batch, c, history] {
                return Err("incorrect causal history output shape".into());
            }
            // State is the unactivated input suffix, including prior history
            // when this chunk is shorter than the receptive field.
            let count = history.min(seq.shape()[2]);
            let tail = b.slice(&seq, [0, 0, seq.shape()[2] - count], [batch, c, count])?;
            let tail = if count < history {
                let t = b.reshape(&tail, [batch, c, 1, count])?;
                b.reshape(
                    &b.pad(
                        &t,
                        [0, 0, history - count, 0],
                        ane::PadFillMode::Constant,
                        0.,
                    )?,
                    [batch, c, history],
                )?
            } else {
                tail
            };
            self.values.insert(*state, tail);
        }
        let out = n.outputs()[0].ok_or("missing causal convolution result")?;
        if dims(g, out)? != [batch, c, len] {
            return Err("expected causal output matching NCW input".into());
        }
        let w = projection_constant(g, b, filter, &[c, 1, 1, k], false)?;
        let bias = if let Some(Some(id)) = n.inputs().get(2).copied() {
            if dims(g, id)? != [c] {
                return Err("expected causal convolution channel bias".into());
            }
            Some(projection_constant(g, b, id, &[c], false)?)
        } else {
            None
        };
        let desc = ane::Convolution2dDescriptor {
            groups: c,
            dilations: [1, dilation.value() as usize],
            padding: [0, 0, pad, 0],
            ..Default::default()
        };
        let seq = b.reshape(&seq, [batch, c, 1, seq.shape()[2]])?;
        let y = b.convolution_2d(&seq, &w, bias.as_ref(), &desc)?;
        let y = if activated {
            b.multiplication(&y, &logistic(b, &y)?)?
        } else {
            y
        };
        self.values.insert(out, b.reshape(&y, [batch, c, len])?);
        Ok(())
    }
}

// Only computed activations already in FP16 compute may take this path.
// Never lower a checkpoint or external FP32 feed through a second narrowing.
pub(super) fn bf16_round_trip(g: &Graph, n: &Node, out: ValueId) -> bool {
    n.op_type == "Cast"
        && casts_to(n, DataType::BFloat16)
        && g.value(out).dtype() == DataType::BFloat16
        && n.input_values().next().is_some_and(|x| {
            g.value(x).dtype() == DataType::Float32 && g.value(x).producer().is_some()
        })
        && private_fp32_consumers(g, out)
}

// Round an FP16 activation to the BF16 significand without leaving ANE.
// Normalize by exact powers of two, keeping the inverse scale for each
// element. The final step maps [0.5, 2) to [1, 2).
pub(super) fn round_bf16(b: &Builder, x: &Tensor) -> Result<Tensor> {
    let one = scalar(b, 1.)?;
    let zero = scalar(b, 0.)?;
    let mut m = b.absolute(x)?;
    let mut scale = one;
    for (up, down) in [(8, 8), (4, 4), (2, 2), (1, 1), (1, 0)] {
        let below = b.less_than(&m, &one)?;
        let factor = |a, c| -> Result<Tensor> {
            Ok(b.select(&below, &scalar(b, 2f32.powi(a))?, &scalar(b, 2f32.powi(c))?)?)
        };
        m = b.multiplication(&m, &factor(up, -down)?)?;
        scale = b.multiplication(&scale, &factor(-up, down)?)?;
    }
    // Count pairs of adjacent BF16 steps. Quarter and three-quarter
    // positions are ties and must round to the even endpoint.
    let pairs = b.multiplication(&m, &scalar(b, 64.)?)?;
    let base = b.floor(&pairs)?;
    let rem = b.subtraction(&pairs, &base)?;
    let plus = b.select(
        &b.greater_than(&rem, &scalar(b, 0.25)?)?,
        &scalar(b, 0.5)?,
        &zero,
    )?;
    let offset = b.select(
        &b.greater_than_or_equal_to(&rem, &scalar(b, 0.75)?)?,
        &one,
        &plus,
    )?;
    let rounded = b.multiplication(&b.addition(&base, &offset)?, &scalar(b, 1. / 64.)?)?;
    let y = b.multiplication(&rounded, &scale)?;
    let signed = b.select(&b.less_than(x, &zero)?, &b.subtraction(&zero, &y)?, &y)?;
    // Below 2^-16 every FP16 subnormal already fits in eight bits.
    Ok(b.select(&b.less_than(&m, &one)?, x, &signed)?)
}

#[test]
fn projection_range_matches_half_rounding() {
    let check = |dtype, data: &[u8], value: f32| {
        let weights = Weights { dtype, data };
        for scale in [1., range::SCALE, 1.5] {
            assert_eq!(
                weights.fits_fp16(scale),
                f16::from_f32(value * scale).is_finite(),
                "{dtype:?} {value:?} scale {scale}"
            );
        }
    };
    for bits in 0..=u16::MAX {
        check(
            DataType::BFloat16,
            &bits.to_le_bytes(),
            half::bf16::from_bits(bits).to_f32(),
        );
    }
    for x in [
        0.,
        65504.,
        65520f32.next_down(),
        65520.,
        65520f32.next_up(),
        (65520f32 / range::SCALE).next_down(),
        65520f32 / range::SCALE,
        f32::INFINITY,
        f32::NAN,
    ] {
        for value in [x, -x] {
            check(DataType::Float32, &value.to_le_bytes(), value);
        }
    }
}
