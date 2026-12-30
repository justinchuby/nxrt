//! ANE-only matched regions. Inspect producers and immutable weights before
//! deciding which original graph dependencies the compiled operation needs.
use super::*;
// A region replaces only the requested result. Shared intermediate values
// stay live when another consumer (or a graph output) needs them.
pub(super) enum Region {
    Experts(experts::Experts),
    DenseView(ValueId),
    SortedMass(ValueId),
    MaskedSoftmax([ValueId; 2]),
    PrefixAttention([ValueId; 3], usize),
    BiasedProjection {
        source: ValueId,
        product: ValueId,
        bias: ValueId,
    },
    OverlapAdd(ValueId),
    WidthUpsample(ValueId),
    VideoPatch(ValueId),
    TiledConvTranspose {
        source: ValueId,
        tile: usize,
    },
    Framed {
        signal: ValueId,
        indices: ValueId,
        scale: f32,
        center: f32,
        window: ValueId,
        basis: ValueId,
        projection: ValueId,
    },
    Spectrum {
        signal: ValueId,
        window: ValueId,
        basis: Option<ValueId>,
        length: usize,
        hop: usize,
        pad: usize,
        projection: ValueId,
        floor: f32,
    },
    SpatialMax {
        source: ValueId,
        weight: ValueId,
    },
    QueryTiles {
        inputs: [ValueId; 3],
        tile: usize,
    },
    TransposeChannels(ValueId),
    GroupView {
        source: ValueId,
        groups: usize,
    },
    ChannelBias {
        source: ValueId,
        rows: usize,
        channels: usize,
        parts: Vec<Band>,
    },
    Stack(Vec<ValueId>),
    UnitVector(ValueId, i64),
    Normalize(ValueId, f32),
    MagnitudePower(ValueId, f32),
    Sigmoid(ValueId),
    ProjectionSlice {
        source: ValueId,
        index: usize,
        heads: usize,
        depth: usize,
        order: [usize; 4],
    },
    PermuteView {
        source: ValueId,
        extents: Vec<usize>,
        order: Vec<usize>,
    },
    Mean(ValueId, Vec<i64>),
}
pub(super) struct Band {
    bias: ValueId,
    extent: usize,
    start: usize,
    // Dense rows before, on and after the varying bias axis, then channels.
    view: [usize; 4],
}

// The physical input is already converted to FP16. A private graph Cast
// to the reduced compute type does not change the dense video layout.
fn video_feed(g: &Graph, id: ValueId) -> Option<ValueId> {
    let extents = g.value(id).tensor_shape()?;
    if extents.len() != 5 {
        return None;
    }
    if g.inputs().contains(&id) {
        return Some(id);
    }
    let cast = producer(g, id, "Cast").ok()?;
    let src = input(cast, 0).ok()?;
    let dtype = g.value(id).dtype();
    (reduced(dtype)
        && casts_to(cast, dtype)
        && g.inputs().contains(&src)
        && g.value(src).dtype() == DataType::Float32
        && g.value(src).tensor_shape()? == extents)
        .then_some(src)
}

impl Region {
    pub(super) fn sources(&self) -> &[ValueId] {
        std::slice::from_ref(match self {
            Self::QueryTiles { inputs, .. } | Self::PrefixAttention(inputs, _) => return inputs,
            Self::Experts(e) => return &e.inputs,
            Self::Stack(values) => return values,
            Self::MaskedSoftmax(values) => return values,
            Self::Framed { signal, .. } | Self::Spectrum { signal, .. } => signal,
            Self::BiasedProjection { source, .. }
            | Self::DenseView(source)
            | Self::SortedMass(source)
            | Self::OverlapAdd(source)
            | Self::WidthUpsample(source)
            | Self::ChannelBias { source, .. }
            | Self::VideoPatch(source)
            | Self::TiledConvTranspose { source, .. }
            | Self::SpatialMax { source, .. }
            | Self::TransposeChannels(source)
            | Self::GroupView { source, .. }
            | Self::ProjectionSlice { source, .. }
            | Self::PermuteView { source, .. }
            | Self::Sigmoid(source)
            | Self::Mean(source, _)
            | Self::UnitVector(source, _)
            | Self::Normalize(source, _)
            | Self::MagnitudePower(source, _) => source,
        })
    }
    fn permutation(
        g: &Source,
        tr: &Node,
        result: ValueId,
        source: ValueId,
        extents: Vec<usize>,
    ) -> Result<Option<Self>> {
        let raw = tr
            .attr("perm")
            .and_then(|a| a.as_ints())
            .ok_or("expected explicit permutation for high-rank layout")?;
        let order = raw
            .iter()
            .map(|&i| usize::try_from(i))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut sorted = order.clone();
        sorted.sort_unstable();
        if tr.inputs().len() != 1
            || tr.attributes.len() != 1
            || !sorted.into_iter().eq(0..extents.len())
            || !order.iter().map(|&i| extents[i]).eq(dims(g, result)?)
        {
            return Err("invalid high-rank reshape and transpose geometry".into());
        }
        Ok(Some(Self::PermuteView {
            source,
            extents,
            order,
        }))
    }

    fn valid_reshape_signature(n: &Node) -> bool {
        n.inputs().len() == 2
            && n.attributes
                .iter()
                .all(|(k, a)| k == "allowzero" && matches!(a.as_int(), Some(0 | 1)))
    }

    fn reshaped_permutation(g: &Source, n: &Node, id: ValueId, tr: &Node) -> Result<Option<Self>> {
        let raw_input = input(tr, 0)?;
        let extents = dims(g, raw_input)?;
        let view = producer(g, raw_input, "Reshape").ok();
        let source = match view {
            Some(view) => input(view, 0)?,
            None if let Some(src) = video_feed(g, raw_input) => src,
            None => return Ok(None),
        };
        if std::iter::once(n)
            .chain(view)
            .any(|r| !Self::valid_reshape_signature(r))
        {
            return Err("invalid high-rank reshape signature".into());
        }
        Self::permutation(g, tr, id, source, extents)
    }

    // Split the leading frame axis before unpacking patches. Moving channels
    // across time and both spatial axes together leaves a terminal shuffle,
    // with no intermediate frame-major image or downstream transpose.
    fn reassemble_frames(g: &Source, split: ValueId, shape: &[usize]) -> Result<Option<Self>> {
        let [n, t, c, y, x] = *shape else {
            return Ok(None);
        };
        let Ok(view) = producer(g, split, "Reshape") else {
            return Ok(None);
        };
        let frames = input(view, 0)?;
        let private = |v| !g.value(v).is_graph_output() && g.uses(v).len() == 1;
        if Self::valid_reshape_signature(view)
            && movement::large_shuffle(shape)
            && private(split)
            && private(frames)
            && let Ok(pack) = producer(g, frames, "Reshape")
            && let shuffled = input(pack, 0)?
            && private(shuffled)
            && let Ok(tr) = producer(g, shuffled, "Transpose")
            && private(input(tr, 0)?)
            && let Some(Self::PermuteView {
                source,
                extents,
                order,
            }) = Self::reshaped_permutation(g, pack, shuffled, tr)?
            && let [f, h, w, 2, 2, channels] = extents[..]
            && order == [0, 5, 1, 3, 2, 4]
            && n.checked_mul(t) == Some(f)
            && c == channels
            && h.checked_mul(2) == Some(y)
            && w.checked_mul(2) == Some(x)
            && [split, frames, shuffled, input(tr, 0)?]
                .iter()
                .all(|&v| g.value(v).dtype() == g.value(source).dtype())
        {
            return Ok(Some(Self::PermuteView {
                source,
                extents: vec![n, t, h, w, 1, 2, 2, c],
                order: vec![0, 7, 1, 4, 2, 5, 3, 6],
            }));
        }
        Ok(None)
    }

    // Pull the channel slices through a dense view, keeping each learned
    // bias compact even when different bands vary along different axes.
    fn channel_bias(g: &Source, cat: &Node, out: ValueId) -> Result<Self> {
        let shape: [usize; 5] = dims(g, out)?
            .try_into()
            .map_err(|_| "expected rank-five channel view")?;
        let channels = shape[4];
        let product = |dims: &[usize]| {
            nxrt_ir::checked_numel(dims)
                .filter(|&v| v > 0 && v <= i32::MAX as usize)
                .ok_or("channel bias extent outside MIL range")
        };
        let rows = product(&shape[..4])?;
        let mut parts = Vec::new();
        let mut shared = None;
        let mut offset = 0;
        for v in cat.input_values() {
            let add = producer(g, v, "Add")?;
            let [Some(a), Some(b)] = *add.inputs() else {
                return Err("expected two Add operands".into());
            };
            let (data, bias) = if g.is_constant_initializer(a) {
                (b, a)
            } else {
                (a, b)
            };
            let slice = producer(g, data, "Slice")?;
            let base = input(slice, 0)?;
            if dims(g, base)? != shape || *shared.get_or_insert(base) != base {
                return Err("channel slices require one shared input".into());
            }
            let range = movement::channel_range(g, slice, &shape)?;
            let width = range.len();
            let mut target = shape;
            target[4] = width;
            let weight = dims(g, bias)?;
            if !add.attributes.is_empty()
                || !g.is_constant_initializer(bias)
                || g.value(bias).dtype() != DataType::Float32
                || range.start != offset
                || dims(g, data)? != target
                || dims(g, v)? != target
                || weight.len() != 5
                || weight[4] != width
                || weight[..4]
                    .iter()
                    .zip(&target)
                    .any(|(&w, &d)| w != 1 && w != d)
                || weight[..4].iter().filter(|&&d| d != 1).count() > 1
            {
                return Err("expected consecutive channel slices with one-axis biases".into());
            }
            let axis = weight[..4].iter().position(|&d| d != 1).unwrap_or(0);
            let view = [
                product(&shape[..axis])?,
                shape[axis],
                product(&shape[axis + 1..4])?,
                width,
            ];
            parts.push(Band {
                bias,
                extent: weight[axis],
                start: offset,
                view,
            });
            offset = range.end;
        }
        if offset != channels {
            return Err("incomplete channel partition".into());
        }
        let base = shared.ok_or("empty channel partition")?;
        let reshape = producer(g, base, "Reshape")?;
        if !Self::valid_reshape_signature(reshape) {
            return Err("expected dense channel view".into());
        }
        Ok(Self::ChannelBias {
            source: input(reshape, 0)?,
            rows,
            channels,
            parts,
        })
    }

    pub(super) fn detect(g: &Source, n: &Node) -> Result<Option<Self>> {
        let id = input(n, 0)?;
        let prev = |v, op| producer(g, v, op);
        // Where(mask, 0, f32::MIN) must not be narrowed in isolation.
        if n.op_type == "Softmax"
            && n.inputs().len() == 1
            && n.attributes.keys().all(|k| k == "axis")
            && g.effective_opset(n).is_some_and(|v| v >= 13)
            && let Ok(add) = prev(id, "Add")
            && add.attributes.is_empty()
            && let [Some(a), Some(b)] = *add.inputs()
        {
            let shape = dims(g, id)?;
            let axis = n.attr("axis").map_or(Some(-1), |a| a.as_int());
            for (scores, bias) in [(a, b), (b, a)] {
                if !shape.is_empty()
                    && axis.and_then(|a| nxrt_ir::try_resolve_axis(a, shape.len()))
                        == Some(shape.len() - 1)
                    && let Ok(w) = prev(bias, "Where")
                    && w.attributes.is_empty()
                    && let [Some(mask), Some(yes), Some(no)] = *w.inputs()
                    && g.value(mask).dtype() == DataType::Bool
                    && [scores, bias, id]
                        .iter()
                        .all(|&v| g.value(v).dtype() == DataType::Float32)
                    && dims(g, scores)? == shape
                    && dims(g, mask)? == dims(g, bias)?
                    && !dims(g, mask)?.is_empty()
                    && scalar_float(g, yes).ok() == Some(0.)
                    && scalar_float(g, no).ok() == Some(f32::MIN)
                {
                    return Ok(Some(Self::MaskedSoftmax([scores, mask])));
                }
            }
        }
        // Keep a private channel bias on the MIL linear op. Leaving it
        // as a separate broadcast can corrupt projected values on ANE.
        if n.op_type == "Add"
            && n.attributes.is_empty()
            && let [Some(a), Some(b)] = *n.inputs()
            && let [Some(out)] = *n.outputs()
        {
            for (product, bias) in [(a, b), (b, a)] {
                if let Ok(gemm) = prev(product, "Gemm")
                    && gemm.inputs().len() == 2
                    && !g.value(product).is_graph_output()
                    && g.uses(product).len() == 1
                    && (g.is_constant_initializer(bias)
                        || projection::widened_weight(g, bias).is_some())
                    && (g.value(out).dtype() == DataType::Float32 || reduced(g.value(out).dtype()))
                    && [product, bias]
                        .iter()
                        .all(|&v| g.value(v).dtype() == g.value(out).dtype())
                    && let [width] = dims(g, bias)?[..]
                    && dims(g, product)?.last() == Some(&width)
                    && dims(g, product)? == dims(g, out)?
                {
                    return Ok(Some(Self::BiasedProjection {
                        source: input(gemm, 0)?,
                        product,
                        bias,
                    }));
                }
            }
        }
        match n.op_type.as_str() {
            "Slice"
                if let Ok(conv) = prev(id, "ConvTranspose")
                    && lower::static_convolution(g, conv)
                    && conv.inputs().len() == 2
                    && dims(g, input(conv, 1)?)?.len() == 3
                    && conv
                        .attr("strides")
                        .and_then(|a| a.as_ints())
                        .is_some_and(|s| matches!(s,[k] if *k>2)) =>
            {
                Ok(Some(Self::OverlapAdd(input(conv, 0)?)))
            }
            "ConvTranspose"
                if lower::static_convolution_with(g, n, |id| {
                    g.is_constant_initializer(id)
                        || projection::widened_weight(g, id).is_some()
                        || projection::Normalization::detect(g, id).is_some()
                }) && matches!(
                (n.attr("strides").and_then(|a| a.as_ints()), dims(g,input(n,1)?)?.len()),
                (Some([k]),3) | (Some([1,k]),4) if *k>2
                ) =>
            {
                Ok(Some(Self::WidthUpsample(id)))
            }
            "ConvTranspose" if let Some(tile) = vision::transpose_tile(g, n)? => {
                Ok(Some(Self::TiledConvTranspose { source: id, tile }))
            }
            "MatMul"
                if let Ok(sm) = prev(id, "Softmax")
                    && let scores = input(sm, 0)?
                    && let Ok(mm) = prev(scores, "MatMul")
                    && [n, mm]
                        .iter()
                        .all(|op| op.inputs().len() == 2 && op.attributes.is_empty())
                    && sm.inputs().len() == 1
                    && sm.attributes.keys().all(|k| k == "axis")
                    && g.effective_opset(sm).is_some_and(|v| v >= 13)
                    && matches!(
                        sm.attr("axis").map_or(Some(-1), |a| a.as_int()),
                        Some(-1 | 3)
                    )
                    && [scores, id]
                        .iter()
                        .all(|&v| !g.outputs().contains(&v) && g.consumers(v).len() == 1)
                    && let [q, k, v] = [input(mm, 0)?, input(mm, 1)?, input(n, 1)?]
                    && let [batch, heads, rows, width] = dims(g, q)?[..]
                    && let [kb, kh, kw, keys] = dims(g, k)?[..]
                    && (kb, kh, kw) == (batch, heads, width)
                    && let [vb, vh, vt, _] = dims(g, v)?[..]
                    && (vb, vh, vt) == (batch, heads, keys)
                    && dims(g, scores)? == [batch, heads, rows, keys]
                    && dims(g, id)? == dims(g, scores)?
                    && let Some(tile) = lower::query_tile(batch, heads, rows, keys) =>
            {
                Ok(Some(Self::QueryTiles {
                    inputs: [q, k, v],
                    tile,
                }))
            }
            // Transpose the intact channel block. Fusing a rank-four
            // permutation into the projection can scramble keys when
            // only the attention result is observable on ANE. For multiple
            // batches, folding the post-transpose reshape can lose the
            // batch layout on either side of MatMul. Split heads first.
            "Transpose"
                if n.inputs().len() == 1
                    && n.attributes.len() == 1
                    && n.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 3, 1])
                    && let Ok(view) = prev(id, "Reshape")
                    && view.inputs().len() == 2
                    && view.attributes.keys().all(|k| k == "allowzero")
                    && let source = input(view, 0)?
                    && let [batch, rows, outer, inner] = dims(g, id)?[..]
                    && batch == 1
                    && dims(g, source)? == [batch, rows, outer * inner] =>
            {
                Ok(Some(Self::TransposeChannels(source)))
            }
            "Reshape"
                if n.inputs().len() == 2
                    && n.attributes
                        .iter()
                        .all(|(k, a)| k == "allowzero" && matches!(a.as_int(), Some(0 | 1)))
                    && let Ok(conv) = prev(id, "Conv")
                    && dims(g, id)?.len() == 5 =>
            {
                let x = input(conv, 0)?;
                let source = if let Ok(tr) = prev(x, "Transpose")
                    && tr.attributes.len() == 1
                    && tr.inputs().len() == 1
                    && tr.attr("perm").and_then(|a| a.as_ints()) == Some(&[0, 2, 1, 3, 4][..])
                {
                    input(tr, 0)?
                } else if let Ok(pad) = prev(x, "Pad") {
                    input(pad, 0)?
                } else {
                    x
                };
                Ok(Some(Self::VideoPatch(source)))
            }
            "Reshape"
                if let Ok(norm) = prev(id, "InstanceNormalization")
                    && let Ok(view) = prev(input(norm, 0)?, "Reshape")
                    && let source = input(view, 0)?
                    && let [batch, c, h, w] = dims(g, source)?[..]
                    && let [n_batch, groups, span] = dims(g, input(norm, 0)?)?[..]
                    && batch == n_batch
                    && c % groups == 0
                    && span == c / groups * h * w
                    && dims(g, id)? == [batch, groups, span]
                    && dims(g, n.outputs()[0].unwrap())? == [batch, c, h, w]
                    && [view, n].iter().all(|op| {
                        op.inputs().len() == 2 && op.attributes.keys().all(|k| k == "allowzero")
                    }) =>
            {
                Ok(Some(Self::GroupView { source, groups }))
            }
            "Reshape"
                if let Ok(cat) = prev(id, "Concat")
                    && dims(g, id)?.len() == 5 =>
            {
                let shape = dims(g, id)?;
                let axis = cat
                    .attr("axis")
                    .and_then(|a| a.as_int())
                    .and_then(|v| nxrt_ir::try_resolve_axis(v, 5));
                // Leave non-stack concatenation to the ordinary axis-aware lowering.
                if axis != Some(4) && implicit_batch(g, id, &shape) {
                    return Ok(None);
                }
                if axis != Some(4)
                    || cat.attributes.len() != 1
                    || n.inputs().len() != 2
                    || n.attributes.keys().any(|k| k != "allowzero")
                {
                    return Err("expected rank-five stack along the last axis".into());
                }
                if cat
                    .input_values()
                    .next()
                    .is_some_and(|v| producer(g, v, "Add").is_ok())
                {
                    return Self::channel_bias(g, cat, id).map(Some);
                }
                if cat.inputs().len() != shape[4] {
                    return Err("expected one stack operand per column".into());
                }
                let mut values = Vec::new();
                for v in cat.input_values() {
                    let u = prev(v, "Unsqueeze")?;
                    let src = input(u, 0)?;
                    if u.inputs().len() != 2
                        || !u.attributes.is_empty()
                        || dims(g, input(u, 1)?)? != [1]
                        || !matches!(ints(g, input(u, 1)?)?[..], [4] | [-1])
                        || dims(g, src)? != shape[..4]
                        || dims(g, v)? != [shape[0], shape[1], shape[2], shape[3], 1]
                    {
                        return Err(
                            "stack inputs must append one singleton axis to equal shapes".into(),
                        );
                    }
                    values.push(src);
                }
                Ok(Some(Self::Stack(values)))
            }
            "Div"
                if let Ok(max) = prev(input(n, 1)?, "Max")
                    && let Ok(norm) = prev(input(max, 0)?, "ReduceL2")
                    && input(norm, 0)? == id =>
            {
                let shape = dims(g, id)?;
                if !matches!(shape.len(), 4 | 5)
                    || [n, max]
                        .iter()
                        .any(|p| p.inputs().len() != 2 || !p.attributes.is_empty())
                    || !volume::channel_norm(g, norm, shape.len())?
                    || !scalar_float(g, input(max, 1)?)
                        .is_ok_and(|f| f > 0. && f <= f16::from_bits(1).to_f32())
                    || dims(g, n.output_values().next().ok_or("missing Div output")?)? != shape
                {
                    return Ok(None);
                }
                let mut reduced = shape;
                reduced[1] = 1;
                if dims(g, input(max, 0)?)? != reduced || dims(g, input(n, 1)?)? != reduced {
                    return Ok(None);
                }
                Ok(Some(Self::UnitVector(id, 1)))
            }
            "Div"
                if let Ok(expand) = prev(input(n, 1)?, "Expand")
                    && let Ok(clip) = prev(input(expand, 0)?, "Clip")
                    && let Ok(root) = prev(input(clip, 0)?, "Pow") =>
            {
                let sum = prev(input(root, 0)?, "ReduceSum")?;
                let square = prev(input(sum, 0)?, "Pow")?;
                let abs = prev(input(square, 0)?, "Abs")?;
                let shape = dims(g, id)?;
                let rank = shape.len();
                let floor = scalar_float(g, input(clip, 1)?)?;
                if [n, expand, square, root]
                    .iter()
                    .any(|p| p.inputs().len() != 2 || !p.attributes.is_empty())
                    || abs.inputs().len() != 1
                    || !abs.attributes.is_empty()
                    || input(abs, 0)? != id
                    || !matches!(clip.inputs(), [Some(_), Some(_)] | [Some(_), Some(_), None])
                    || !clip.attributes.is_empty()
                    || !(1..=4).contains(&rank)
                    || !(floor > 0. && floor <= f16::from_bits(1).to_f32())
                    || scalar_float(g, input(square, 1)?)? != 2.
                    || scalar_float(g, input(root, 1)?)? != 0.5
                    || sum.inputs().len() != 2
                    || dims(g, input(sum, 1)?)? != [1]
                    || nxrt_ir::try_resolve_axis(ints(g, input(sum, 1)?)?[0], rank)
                        != rank.checked_sub(1)
                    || !sum.attributes.iter().all(|(key, v)| match key.as_str() {
                        "keepdims" => v.as_int() == Some(1),
                        "noop_with_empty_axes" => matches!(v.as_int(), Some(0 | 1)),
                        _ => false,
                    })
                    || dims(g, input(expand, 1)?)? != [rank]
                    || !ints(g, input(expand, 1)?)?
                        .into_iter()
                        .eq(shape.iter().map(|&v| v as i64))
                {
                    return Ok(None);
                }
                Ok(Some(Self::UnitVector(id, -1)))
            }
            "Reshape"
                if let Some(src) = video_feed(g, id)
                    && id != src
                    && n.inputs().len() == 2
                    && n.attributes.keys().all(|k| k == "allowzero")
                    && let [Some(out)] = n.outputs()
                    && g.value(*out).dtype() == g.value(id).dtype()
                    && dims(g, *out)?.len() <= 4 =>
            {
                Ok(Some(Self::DenseView(src)))
            }
            "Reshape"
                if let Ok(tr) = prev(id, "Transpose")
                    && dims(g, id)?.len() > 4 =>
            {
                Self::reshaped_permutation(g, n, id, tr)
            }
            "Transpose"
                if let [Some(out)] = n.outputs()
                    && terminal(g, *out)
                    && dims(g, id)?.len() == 5 =>
            {
                let layout = Self::permutation(g, n, *out, id, dims(g, id)?)?;
                if let Some(Self::PermuteView { extents, order, .. }) = &layout
                    && order == &[0, 2, 1, 3, 4]
                    && let Some(joined) = Self::reassemble_frames(g, id, extents)?
                {
                    return Ok(Some(joined));
                }
                Ok(layout)
            }
            // Eliminate a transient rank-five packed projection layout.
            // Each singleton section is a contiguous channel slice in the
            // original B,T,C tensor, independent of the number of banks.
            "Squeeze" if let Ok(split) = prev(id, "Split") => {
                let transposed = input(split, 0)?;
                let transpose = prev(transposed, "Transpose")?;
                let packed = input(transpose, 0)?;
                let view = prev(packed, "Reshape")?;
                let source = input(view, 0)?;
                let [batch, tokens, count, heads, depth] = dims(g, packed)?[..] else {
                    return Err(
                        "expected packed projection shape [batch,tokens,banks,heads,depth]".into(),
                    );
                };
                // Remove the leading bank axis from the permutation after
                // slicing its contiguous section in the original projection.
                let Some([2, rest @ ..]) = transpose.attr("perm").and_then(|a| a.as_ints()) else {
                    return Err("expected the packed bank axis first".into());
                };
                let mut order = [0; 4];
                let mut seen = [false; 4];
                if rest.len() != 4 {
                    return Err("expected four axes after the bank axis".into());
                }
                for (dst, &axis) in order.iter_mut().zip(rest) {
                    *dst = match axis {
                        0 | 1 => axis as usize,
                        3 | 4 => axis as usize - 1,
                        _ => return Err("invalid packed projection axis".into()),
                    };
                    if std::mem::replace(&mut seen[*dst], true) {
                        return Err("duplicate packed projection axis".into());
                    }
                }
                let [a, b, c, d] = order.map(|i| [batch, tokens, heads, depth][i]);
                let axis = split.attr("axis").map_or(Some(0), |a| a.as_int());
                if n.inputs().len() != 2
                    || !n.attributes.is_empty()
                    || dims(g, input(n, 1)?)? != [1]
                    || ints(g, input(n, 1)?)? != [0]
                    || split.inputs().len() != 2
                    || axis != Some(0)
                    || split.attributes.keys().any(|k| k != "axis")
                    || split.outputs().len() != count
                    || dims(g, input(split, 1)?)? != [count]
                    || ints(g, input(split, 1)?)?.iter().any(|&len| len != 1)
                    || transpose.inputs().len() != 1
                    || transpose.attributes.len() != 1
                    || view.inputs().len() != 2
                    || view.attributes.keys().any(|k| k != "allowzero")
                    || dims(g, source)? != [batch, tokens, count * heads * depth]
                    || dims(g, transposed)? != [count, a, b, c, d]
                    || dims(g, id)? != [1, a, b, c, d]
                {
                    return Err(
                        "expected singleton sections along the leading packed bank axis".into(),
                    );
                }
                let index = split
                    .outputs()
                    .iter()
                    .position(|v| *v == Some(id))
                    .ok_or("missing projection section")?;
                Ok(Some(Self::ProjectionSlice {
                    source,
                    index,
                    heads,
                    depth,
                    order,
                }))
            }
            "MatMul"
                if let Ok(first) = prev(id, "MatMul")
                    && let Ok(mul) = prev(input(first, 0)?, "Mul")
                    && let Ok(reshape) = prev(input(mul, 0)?, "Reshape")
                    && let Ok(gather) = prev(input(reshape, 0)?, "Gather")
                    && let Ok(split) = prev(input(gather, 0)?, "Reshape") =>
            {
                if gather.attr("axis").and_then(|a| a.as_int()) != Some(1) {
                    return Err("framed Gather must select axis one".into());
                }
                let signal = input(split, 0)?;
                let indices = input(gather, 1)?;
                let window = input(mul, 1)?;
                let [frames, groups] = dims(g, indices)?[..] else {
                    return Err("expected rank-two framing indices".into());
                };
                let [1, blocks, lanes] = dims(g, input(gather, 0)?)?[..] else {
                    return Err("expected grouped waveform".into());
                };
                if dims(g, input(mul, 0)?)? != [1, frames, groups * lanes]
                    || dims(g, window)? != [groups * lanes]
                    || dims(g, signal)? != [1, blocks * lanes]
                {
                    return Err("inconsistent waveform and frame extents".into());
                }
                // Folding the offset into the bias avoids cancellation of a DC
                // signal against a rounded FP16 frequency basis.
                let (signal, scale, center) = if let Ok(scale) = prev(signal, "Mul")
                    && let Ok(sub) = prev(input(scale, 0)?, "Sub")
                    && let Ok([factor]) = floats(g, input(scale, 1)?)
                    && let Ok([center]) = floats(g, input(sub, 1)?)
                    && dims(g, input(sub, 0)?)? == dims(g, signal)?
                {
                    (input(sub, 0)?, *factor, *center)
                } else {
                    (signal, 1., 0.)
                };
                Ok(Some(Self::Framed {
                    signal,
                    scale,
                    center,
                    indices,
                    window,
                    basis: input(first, 1)?,
                    projection: input(n, 1)?,
                }))
            }
            "Log"
                if let Ok(max) = prev(id, "Max")
                    && let Ok(mat) = prev(input(max, 0)?, "MatMul")
                    && let Ok(n) = prev(input(mat, 0)?, "ReduceL2") =>
            {
                let [floor] = *floats(g, input(max, 1)?)? else {
                    return Err("expected a scalar magnitude floor".into());
                };
                let projection = input(mat, 1)?;
                let id = input(n, 0)?;
                let (padded, length, basis) = if let Ok(dft) = prev(id, "DFT") {
                    let r = prev(input(dft, 0)?, "Reshape")?;
                    let attr = |name| dft.attr(name).and_then(|a| a.as_int());
                    let axis = if g.effective_opset(dft).is_some_and(|v| v >= 20) {
                        if dft.attr("axis").is_some() {
                            return Err(
                                "DFT opset 20+ requires an axis input, not an attribute".into()
                            );
                        }
                        match dft.inputs() {
                            [_, _] => -2,
                            [_, _, Some(axis)] if dims(g, *axis)?.is_empty() => ints(g, *axis)?[0],
                            _ => return Err("expected an immutable scalar DFT axis".into()),
                        }
                    } else {
                        attr("axis").ok_or("expected an explicit DFT axis")?
                    };
                    if dims(g, input(dft, 0)?)?.last() != Some(&1)
                        || axis != -2
                        || attr("onesided") != Some(1)
                        || attr("inverse").unwrap_or(0) != 0
                    {
                        return Err(
                            "expected forward one-sided DFT over the last real sequence".into()
                        );
                    }
                    let [len] = ints(g, input(dft, 1)?)?[..] else {
                        return Err("expected scalar DFT length".into());
                    };
                    (input(r, 0)?, usize::try_from(len)?, None)
                } else {
                    let r = prev(id, "Reshape")?;
                    let m = prev(input(r, 0)?, "MatMul")?;
                    let weight = input(m, 1)?;
                    let [len, _] = dims(g, weight)?[..] else {
                        return Err("expected a two-dimensional complex basis".into());
                    };
                    (input(m, 0)?, len, Some(weight))
                };
                let pad_node = prev(padded, "Pad")?;
                let mul = prev(input(pad_node, 0)?, "Mul")?;
                let window = input(mul, 0)?;
                let r = prev(input(mul, 1)?, "Reshape")?;
                let tr = prev(input(r, 0)?, "Transpose")?;
                let conv = prev(input(tr, 0)?, "Conv")?;
                let signal = input(prev(input(conv, 0)?, "Reshape")?, 0)?;
                let filter = input(conv, 1)?;
                let [width, 1, kernel, 1] = dims(g, filter)?[..] else {
                    return Err("expected one-dimensional frame extraction".into());
                };
                let [hop, 1] = conv
                    .attr("strides")
                    .and_then(|a| a.as_ints())
                    .ok_or("expected frame strides")?
                else {
                    return Err("invalid frame strides".into());
                };
                let hop = usize::try_from(*hop)?;
                let pad = hop / 2;
                let [1, frames, bins, 2] = dims(g, id)?[..] else {
                    return Err("expected real/imaginary pairs".into());
                };
                if width != kernel
                    || hop > i32::MAX as usize
                    || hop == 0
                    || hop % 2 != 0
                    || hop.checked_mul(2) != Some(width)
                    || pad_node.inputs().len() != 2
                    || pad_node
                        .attr("mode")
                        .is_some_and(|v| v.as_str() != Some("constant"))
                    || max.inputs().len() != 2
                    || n.attr("keepdims").and_then(|v| v.as_int()) != Some(0)
                    || !floor.is_finite()
                    || floor <= 0.
                    || dims(g, padded)? != [1, frames, length]
                    || dims(g, input(mul, 1)?)? != [1, frames, width]
                    || dims(g, input(conv, 0)?)? != [1, 1, frames * hop, 1]
                    || conv.attr("group").is_some_and(|v| v.as_int() != Some(1))
                    || conv
                        .attr("dilations")
                        .is_some_and(|v| v.as_ints() != Some(&[1, 1]))
                    || conv
                        .attr("auto_pad")
                        .is_some_and(|v| v.as_str() != Some("NOTSET"))
                    || length < width
                    // Bound generated real and imaginary bases by the source
                    // frame bank. Larger padding requires an FFT lowering.
                    || (basis.is_none() && length>2*width)
                    || bins != length / 2 + 1
                    || dims(g, signal)? != [1, frames * hop]
                    || dims(g, window)? != [1, 1, width]
                    || conv.inputs().len() != 2
                    || conv.attr("pads").and_then(|a| a.as_ints())
                        != Some(&[pad as i64, 0, pad as i64, 0])
                    || tr.attr("perm").and_then(|a| a.as_ints()) != Some(&[0, 2, 3, 1])
                    || ints(g, input(pad_node, 1)?)? != [0, 0, 0, 0, 0, (length - width) as i64]
                    || ints(g, input(n, 1)?)? != [-1]
                    || floats(g, filter)?
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| v != if i / width == i % width { 1. } else { 0. })
                {
                    return Err("expected contiguous half-overlap identity frames and a zero-padded real spectrum".into());
                }
                Ok(Some(Self::Spectrum {
                    signal,
                    window,
                    basis,
                    length,
                    hop,
                    pad,
                    projection,
                    floor,
                }))
            }
            "ReduceMax" if dims(g, id)?.len() == 5 => {
                let r = prev(id, "Reshape")?;
                let mat = prev(input(r, 0)?, "MatMul")?;
                if ints(g, input(n, 1)?)? != [1, 2]
                    || n.attr("keepdims").and_then(|a| a.as_int()) != Some(0)
                {
                    return Err("expected reduction over both spatial axes".into());
                }
                let [1, height, width, groups, channels] = dims(g, id)?[..] else {
                    return Err("expected batch-one grouped projection".into());
                };
                let spatial = dims(g, input(mat, 0)?)?;
                if spatial.len() != 4
                    || spatial[..3] != [1, height, width]
                    || dims(g, input(mat, 1)?)? != [spatial[3], groups * channels]
                {
                    return Err("spatial axes or projection groups changed across Reshape".into());
                }
                Ok(Some(Self::SpatialMax {
                    source: input(mat, 0)?,
                    weight: input(mat, 1)?,
                }))
            }
            "Pow"
                if let Ok(square) = prev(id, "Mul")
                    && input(square, 0)? == input(square, 1)?
                    && let Ok([exponent]) = floats(g, input(n, 1)?)
                    && *exponent > 0. =>
            {
                Ok(Some(Self::MagnitudePower(
                    input(square, 0)?,
                    2. * *exponent,
                )))
            }
            "Div"
                if let Ok(add) = prev(input(n, 1)?, "Add")
                    && let Ok(max) = prev(input(add, 0)?, "ReduceMax")
                    && input(max, 0)? == id
                    && dims(g, id)?.len() == 2
                    && dims(g, id)?[0] == 1
                    && ints(g, input(max, 1)?)? == [1]
                    && let Ok([eps]) = floats(g, input(add, 1)?)
                    && *eps > 0. =>
            {
                Ok(Some(Self::Normalize(id, *eps)))
            }
            "Div"
                if let Ok(sum) = prev(id, "ReduceSum")
                    && g.is_constant_initializer(input(n, 1)?) =>
            {
                let axes = ints(g, input(sum, 1)?)?;
                let src = input(sum, 0)?;
                let shape = dims(g, src)?;
                let count = axes
                    .iter()
                    .try_fold(1usize, |n, &a| {
                        n.checked_mul(shape[nxrt_ir::try_resolve_axis(a, shape.len())?])
                    })
                    .ok_or("invalid mean axes")?;
                Ok((floats(g, input(n, 1)?)? == [count as f32]).then_some(Self::Mean(src, axes)))
            }
            "Div"
                if g.is_constant_initializer(id)
                    && floats(g, id)? == [1.]
                    && let Ok(add) = prev(input(n, 1)?, "Add")
                    && g.is_constant_initializer(input(add, 0)?)
                    && floats(g, input(add, 0)?)? == [1.]
                    && let Ok(exp) = prev(input(add, 1)?, "Exp")
                    && let Ok(neg) = prev(input(exp, 0)?, "Neg") =>
            {
                Ok(Some(Self::Sigmoid(input(neg, 0)?)))
            }
            _ => Ok(None),
        }
    }
}
impl Compiler<'_> {
    pub(super) fn region(&mut self, r: Region, out: ValueId) -> Result<Tensor> {
        let (&first, rest) = r
            .sources()
            .split_first()
            .ok_or("ANE region requires a source")?;
        let x = self.value(first)?;
        let others = rest
            .iter()
            .map(|&id| self.value(id))
            .collect::<Result<Vec<_>>>()?;

        let b = &self.b;
        let g = self.g;
        let shape = dims(g, out)?;
        match r {
            Region::Experts(e) => e.lower(g, b, &x, &others[0]),
            Region::DenseView(_) => reshape(b, &x, &shape),
            Region::SortedMass(_) => routing::mass(b, &x, &shape),
            Region::PrefixAttention(inputs, offset) => {
                for (id, tensor) in inputs.into_iter().zip(std::iter::once(&x).chain(&others)) {
                    if tensor.shape() != dims(g, id)? {
                        return Err("expected untiled prefix attention inputs".into());
                    }
                }
                let window = nxrt_ep_api::attention_window::AttentionWindow {
                    left: None,
                    right: Some(0),
                };
                Ok(lower::attention(
                    b,
                    &x,
                    &others[0],
                    &others[1],
                    None,
                    lower::Mask::Window(window, offset),
                    self.policy.stabilize_attention,
                )?)
            }
            Region::MaskedSoftmax([scores, mask]) => {
                let m = &others[0];
                if x.shape() != dims(g, scores)? || m.shape() != dims(g, mask)? {
                    return Err("masked Softmax requires untiled inputs".into());
                }
                let zero = scalar(b, 0.)?;
                // Adding finite half scores to f32::MIN rounds to the same
                // finite value. A fully hidden row thus has uniform softmax.
                let any = b.reduction_maximum(m, &[-1])?;
                let hidden = b.select(
                    &b.greater_than(&any, &zero)?,
                    &b.constant(&[f32::NEG_INFINITY], [1])?,
                    &zero,
                )?;
                let logits = b.select(&b.greater_than(m, &zero)?, &x, &hidden)?;
                Ok(b.soft_max(&logits, -1)?)
            }
            Region::VideoPatch(source) => {
                let view = producer(g, out, "Reshape")?;
                let result = input(view, 0)?;
                let y =
                    vision::video_patch(g, b, producer(g, result, "Conv")?, source, &x, result)?;
                reshape(b, &y, &surface_shape(g, out, shape))
            }
            Region::BiasedProjection { product, bias, .. } => {
                let mut gemm = producer(g, product, "Gemm")?.clone();
                gemm.push_input(Some(bias));
                projection::gemm(g, b, &gemm, &x, out, self.range.projection_scale(out))
            }
            Region::OverlapAdd(_) => vision::overlap_add(g, b, producer(g, out, "Slice")?, &x),
            Region::WidthUpsample(_) => {
                vision::width_upsample(g, b, producer(g, out, "ConvTranspose")?, &x)
            }
            Region::TiledConvTranspose { tile, .. } => {
                vision::tiled_conv_transpose(g, b, producer(g, out, "ConvTranspose")?, &x, tile)
            }
            Region::QueryTiles { tile, .. } => Ok(lower::tiled_attention(
                b,
                &x,
                &others[0],
                &others[1],
                false,
                tile,
                self.policy.stabilize_attention,
            )?),
            Region::TransposeChannels(_) => {
                let [batch, rows, outer, inner] =
                    dims(g, input(producer(g, out, "Transpose")?, 0)?)?[..]
                else {
                    return Err("expected split channels".into());
                };
                Ok(b.reshape(&b.transpose(&x, [0, 2, 1])?, [batch, outer, inner, rows])?)
            }
            Region::GroupView { groups, .. } => {
                let norm = producer(
                    g,
                    input(producer(g, out, "Reshape")?, 0)?,
                    "InstanceNormalization",
                )?;
                let [batch, c, h, w] = shape[..] else {
                    return Err("expected NCHW grouped normalization".into());
                };
                let rows = c / groups * h;
                if rows > i32::MAX as usize {
                    return Err("grouped spatial height exceeds MIL shape range".into());
                }
                let grouped = b.reshape(&x, [batch, groups, rows, w])?;
                reshape(
                    b,
                    &vision::instance_norm(g, b, norm, &grouped, self.policy.row_norm)?,
                    &shape,
                )
            }
            Region::ChannelBias {
                rows,
                channels,
                parts,
                ..
            } => {
                let flat = b.reshape(&x, [rows, channels])?;
                let mut bands = Vec::new();
                for Band {
                    bias,
                    extent,
                    start,
                    view,
                } in parts
                {
                    let width = view[3];
                    let slice = b.slice(&flat, [0, start], [rows, width])?;
                    let table =
                        projection::projection_constant(g, b, bias, &[1, extent, 1, width], false)?;
                    let y = b.addition(&b.reshape(&slice, view)?, &table)?;
                    bands.push(b.reshape(&y, [rows, width])?);
                }
                let joined = match bands.as_slice() {
                    [only] => *only,
                    _ => b.concat(&bands.iter().collect::<Vec<_>>(), 1, false)?,
                };
                reshape(b, &joined, &shape)
            }
            Region::Stack(_) => {
                let size = x.shape().iter().product::<usize>();
                if size > i32::MAX as usize {
                    return Err("stack input exceeds MIL dimension range".into());
                }
                let columns = std::iter::once(&x)
                    .chain(&others)
                    .map(|t| b.reshape(t, [size, 1]))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let joined = b.concat(&columns.iter().collect::<Vec<_>>(), 1, false)?;
                reshape(b, &joined, &shape)
            }
            Region::UnitVector(_, axis) => {
                // The declared floor is below every nonzero FP16 magnitude.
                // Scale first to avoid squaring large or tiny activations. The
                // smallest nonzero scaled norm is 2^-24 / 2^-14 = 2^-10.
                if x.shape() != shape
                    && !(axis == 1
                        && shape.len() == 5
                        && dense_video_shape(&shape).is_some_and(|s| x.shape() == s))
                {
                    return Err("unit-vector reduction requires untiled input".into());
                }
                let peak = b.reduction_maximum(&b.absolute(&x)?, &[axis])?;
                let scale = b.maximum(&peak, &scalar(b, f16::MIN_POSITIVE.to_f32())?)?;
                let scaled = b.division(&x, &scale)?;
                let norm = b.reduction_l2_norm(&scaled, &[axis])?;
                Ok(b.division(&scaled, &b.maximum(&norm, &scalar(b, 1. / 1024.)?)?)?)
            }
            Region::PermuteView { extents, order, .. } => movement::permute_view(
                b,
                x,
                &extents,
                &order,
                &surface_shape(g, out, shape),
                terminal(g, out),
            ),
            Region::ProjectionSlice {
                index,
                heads,
                depth,
                order,
                ..
            } => {
                let [batch, tokens, _] = x.shape()[..] else {
                    return Err("expected rank-three packed projection".into());
                };
                let width = heads * depth;
                let part = b.slice(&x, [0, 0, index * width], [batch, tokens, width])?;
                Ok(b.transpose(&b.reshape(&part, [batch, tokens, heads, depth])?, order)?)
            }
            Region::Mean(_, axes) => reshape(b, &b.reduction_mean(&x, &axes)?, &shape),
            Region::MagnitudePower(_, power) => Ok(b.power(&b.absolute(&x)?, &scalar(b, power)?)?),
            Region::Normalize(_, eps) => {
                let axes = if x.shape().len() == 4 {
                    &[2, 3][..]
                } else {
                    &[1][..]
                };
                let scaled = b.multiplication(&x, &scalar(b, 128.)?)?;
                let denom = b.addition(
                    &b.reduction_maximum(&scaled, axes)?,
                    &scalar(b, eps * 128.)?,
                )?;
                Ok(b.division(&scaled, &denom)?)
            }
            Region::Sigmoid(_) => logistic(b, &x),
            Region::SpatialMax { weight, .. } => {
                let [1, h, w, k] = x.shape()[..] else {
                    return Err("expected batch-one spatial features".into());
                };
                let [1, classes, channels] = shape[..] else {
                    return Err("expected grouped spatial scores".into());
                };
                let width = classes * channels;
                if dims(g, weight)? != [k, width] {
                    return Err("score matrix and class dimensions disagree".into());
                }
                let src = b.reshape(&x, [h * w, k])?;
                let w = floats(g, weight)?;
                let mut scores = vec![];
                // Limit each temporary score matrix to about 128K elements.
                let tile = (131072 / src.shape()[0] / channels).max(1);
                for start in (0..classes).step_by(tile) {
                    let end = (start + tile).min(classes);
                    let y = project(b, &src, w, width, start * channels, end * channels)?;
                    scores.push(
                        b.reshape(&b.reduction_maximum(&y, &[0])?, [1, end - start, channels])?,
                    );
                }
                if let [score] = scores.as_slice() {
                    return Ok(*score);
                }
                Ok(b.concat(&scores.iter().collect::<Vec<_>>(), 1, false)?)
            }
            Region::Spectrum {
                window,
                basis,
                length,
                hop,
                pad,
                projection,
                floor,
                ..
            } => {
                let bins = length / 2 + 1;
                let [1, frames, channels] = shape[..] else {
                    return Err("expected batch-one magnitude matrix".into());
                };
                if dims(g, projection)? != [bins, channels] {
                    return Err("spectrum projection must match frequency bins and channels".into());
                }
                let samples = b.reshape(&x, [1, 1, frames * 2, pad])?;
                let padded = b.pad(&samples, [1, 1, 0, 0], ane::PadFillMode::Constant, 0.)?;
                let chunks = b.reshape(&padded, [1, frames + 1, hop])?;
                let a = b.slice(&chunks, [0, 0, 0], [1, frames, hop])?;
                let d = b.slice(&chunks, [0, 1, 0], [1, frames, hop])?;
                let frames = b.concat(&[&a, &d], 2, false)?;
                let win = floats(g, window)?;
                let matrix = if let Some(id) = basis {
                    if dims(g, id)? != [length, 2 * bins] {
                        return Err("unexpected complex projection width".into());
                    }
                    Some(floats(g, id)?)
                } else {
                    None
                };
                let component = |imag: bool| -> Result<Tensor> {
                    let weights = embed(
                        b,
                        &[bins, win.len()],
                        (0..bins).flat_map(|j| {
                            win.iter().enumerate().map(move |(i, w)| {
                                let coefficient = if let Some(m) = matrix {
                                    m[2 * (i * bins + j) + usize::from(imag)]
                                } else {
                                    let phase =
                                        -std::f64::consts::TAU * (i * j) as f64 / length as f64;
                                    (if imag { phase.sin() } else { phase.cos() }) as f32
                                };
                                w * coefficient * 256.
                            })
                        }),
                    )?;
                    let v = b.linear(&frames, &weights, None)?;
                    Ok(b.multiplication(&v, &v)?)
                };
                let norm = b.square_root(&b.addition(&component(false)?, &component(true)?)?)?;
                // Push the power-of-two scale through the linear projection and
                // max. Undo it after log to avoid flushing small floors to zero.
                let mel = project(b, &norm, floats(g, projection)?, channels, 0, channels)?;
                let clipped = b.maximum(&mel, &scalar(b, 256. * floor)?)?;
                Ok(b.subtraction(&b.logarithm(&clipped, 0.)?, &scalar(b, 256f32.ln())?)?)
            }
            Region::Framed {
                indices,
                scale,
                center,
                window,
                basis,
                projection,
                ..
            } => {
                let [1, count, channels] = shape[..] else {
                    return Err("expected framed projection output".into());
                };
                let [rows, groups] = dims(g, indices)?[..] else {
                    return Err("expected rank-two indices".into());
                };
                let win = floats(g, window)?;
                let raw = constant(g, indices, DataType::Int64)?;
                let ids: &[i64] =
                    bytemuck::try_cast_slice(raw.data).map_err(|_| "unaligned frame offsets")?;
                if rows != count || rows < 2 || win.len() % groups != 0 {
                    return Err("invalid framing geometry".into());
                }
                let stride = usize::try_from(ids[groups])?;
                let hop = stride
                    .checked_mul(win.len() / groups)
                    .ok_or("frame step overflow")?;
                let len = x.shape().iter().product::<usize>();
                if hop == 0
                    || (count - 1)
                        .checked_mul(hop)
                        .and_then(|v| v.checked_add(win.len()))
                        .is_none_or(|end| end > len)
                    || ids
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| v != (i / groups * stride + i % groups) as i64)
                {
                    return Err(
                        "Gather indices must be in-bounds consecutive overlapping windows".into(),
                    );
                }
                let [samples, freq] = dims(g, basis)?[..] else {
                    return Err("expected frequency matrix".into());
                };
                if samples != win.len() || dims(g, projection)? != [freq, channels] {
                    return Err("inconsistent spectral projection dimensions".into());
                }
                let a = floats(g, basis)?;
                let m = floats(g, projection)?;
                let taps = samples.div_ceil(hop);
                let chunks = count + taps - 1;
                let row = *x.shape().last().unwrap();
                let padded = (chunks * hop).max(len).div_ceil(row);
                // Round to the least common multiple of row width and hop.
                let (mut a_stride, mut b_stride) = (row, hop);
                while b_stride != 0 {
                    (a_stride, b_stride) = (b_stride, a_stride % b_stride);
                }
                let rows = padded.next_multiple_of(hop / a_stride);
                if rows * row > 2 * len {
                    return Err("hop alignment would more than double waveform storage".into());
                }
                let x = if scale != 1. {
                    b.multiplication(&x, &scalar(b, scale)?)?
                } else {
                    x
                };
                let tiled = b.reshape(&x, [1, 1, len / row, row])?;
                let extended = b.pad(
                    &tiled,
                    [0, rows - len / row, 0, 0],
                    ane::PadFillMode::Constant,
                    0.,
                )?;
                let blocks = b.reshape(&extended, [1, 1, rows * row / hop, hop])?;
                let src = b.transpose(
                    &b.slice(&blocks, [0; 4], [1, 1, chunks, hop])?,
                    [0, 3, 1, 2],
                )?;
                let size = nxrt_ir::checked_numel(&[channels, hop, taps])
                    .ok_or("framed projection size overflow")?;
                if size > a.len() + m.len() {
                    return Err(
                        "fused frame weights exceed the source projections; use a narrower output"
                            .into(),
                    );
                }
                let mut kernel = Vec::new();
                kernel.try_reserve_exact(size)?;
                kernel.resize(size, 0f32);
                for (j, band) in kernel.chunks_exact_mut(hop * taps).enumerate() {
                    for k in 0..freq {
                        let v = m[k * channels + j];
                        if v != 0. {
                            for i in 0..samples {
                                band[i % hop * taps + i / hop] += a[i * freq + k] * v;
                            }
                        }
                    }
                    for i in 0..samples {
                        band[i % hop * taps + i / hop] *= win[i];
                    }
                }
                let bias = embed(
                    b,
                    &[channels],
                    kernel
                        .chunks_exact(hop * taps)
                        .map(|band| -center * scale * band.iter().sum::<f32>()),
                )?;
                let w = embed(b, &[channels, hop, 1, taps], kernel.into_iter())?;
                let y = b.convolution_2d(&src, &w, Some(&bias), &Default::default())?;
                reshape(b, &b.transpose(&y, [0, 2, 3, 1])?, &shape)
            }
        }
    }
}
