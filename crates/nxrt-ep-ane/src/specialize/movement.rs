//! Lower static indexing metadata to MIL without host-side activation copies.
use super::*;

pub(super) fn axis(n: &Node, rank: usize) -> Result<usize> {
    n.attr("axis")
        .map_or(Some(0), |a| a.as_int())
        .and_then(|v| nxrt_ir::try_resolve_axis(v, rank))
        .ok_or_else(|| format!("invalid {} axis for rank {rank}", n.op_type).into())
}

// Resolve ONNX axes once for spatial padding, video patches and mask packing.
// MIL orders each before/after pair together, unlike ONNX.
pub(super) fn padding_plan(
    g: &Source,
    n: &Node,
    spec: &nxrt_ir::pad::Parameters,
    shape: &[usize],
) -> Result<Vec<nxrt_ir::pad::PackedAxis>> {
    let vector = |slot| -> Result<Vec<i64>> {
        let v = input(n, slot)?;
        if dims(g, v)?.len() != 1 {
            return Err("Pad widths and axes must be vectors".into());
        }
        if slot == 3 && g.value(v).dtype() == DataType::Int32 {
            let axes = constant(g, v, DataType::Int32)?;
            if axes.dims[0] > shape.len() {
                return Err("too many Pad axes".into());
            }
            return Ok(axes
                .data
                .chunks_exact(4)
                .map(|v| i64::from(i32::from_le_bytes(v.try_into().unwrap())))
                .collect());
        }
        ints(g, v)
    };
    let pads = vector(1)?;
    let axes = spec.axes_input.then(|| vector(3)).transpose()?;
    let plan = spec.plan(shape, Some(&pads), axes.as_deref())?;
    if pads.iter().any(|&v| !(0..=i32::MAX as i64).contains(&v)) {
        return Err("Pad requires nonnegative INT32 widths".into());
    }
    Ok(plan)
}

fn padding<const N: usize>(g: &Source, n: &Node) -> Result<([usize; N], ane::PadFillMode, f32)> {
    let spec =
        nxrt_ir::pad::Parameters::parse(n, g.effective_opset(n).ok_or("missing Pad opset")?)?;
    let shape = dims(g, input(n, 0)?)?;
    let mode = match spec.mode {
        nxrt_ir::pad::Mode::Constant => ane::PadFillMode::Constant,
        nxrt_ir::pad::Mode::Edge => ane::PadFillMode::Replicate,
        _ => return Err("Pad requires constant or edge mode".into()),
    };
    let plan = padding_plan(g, n, &spec, &shape)?;
    let fill = if spec.value_input {
        scalar_float(g, input(n, 2)?)?
    } else {
        0.
    };
    if !plan
        .iter()
        .map(|a| a.output)
        .eq(dims(g, n.outputs()[0].unwrap())?)
    {
        return Err("Pad widths disagree with output dimensions".into());
    }
    let mut padding = [0; N];
    for (i, (a, &dim)) in plan.iter().zip(&shape).rev().enumerate() {
        if a.output == dim {
            continue;
        }
        if i >= N / 2 {
            return Err("Pad cannot extend these leading axes".into());
        }
        let start = N - 2 * (i + 1);
        padding[start] = a.pad_begin as usize;
        padding[start + 1] = a.output - dim - padding[start];
    }
    Ok((padding, mode, fill))
}

pub(super) fn constant_padding(g: &Source, n: &Node) -> Result<([usize; 4], f32)> {
    let (pads, ane::PadFillMode::Constant, fill) = padding(g, n)? else {
        return Err("mask packing requires constant Pad".into());
    };
    Ok((pads, fill))
}

fn mil_padding<const N: usize>(
    g: &Source,
    n: &Node,
) -> Result<([usize; N], ane::PadFillMode, f32)> {
    let (pads, mode, fill) = padding(g, n)?;
    if !f16::from_f32(fill).is_finite() {
        return Err("Pad requires finite FP16 fill".into());
    }
    Ok((pads, mode, fill))
}

pub(super) fn pad(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if !(1..=4).contains(&x.shape().len()) || x.shape() != dims(g, input(n, 0)?)? {
        return Err("Pad requires untiled rank 1..4 input".into());
    }
    let ([front, back, top, bottom, left, right], mode, fill) = mil_padding(g, n)?;
    let spatial = b.pad(x, [top, bottom, left, right], mode, fill)?;
    if front == 0 && back == 0 {
        return Ok(spatial);
    }
    let [outer @ .., d, h, w] = spatial.shape() else {
        return Err("expected planes for leading Pad".into());
    };
    let padded = pad_planes(
        b,
        &spatial,
        [outer.iter().product(), 1, *d, h * w],
        [front, back],
        mode,
        fill,
    )?;
    reshape(b, &padded, &dims(g, n.outputs()[0].unwrap())?)
}

// Treat a complete inner plane as one row so edge padding repeats
// whole planes without moving or reordering individual channels.
fn pad_planes(
    b: &Builder,
    x: &Tensor,
    shape: [usize; 4],
    [front, back]: [usize; 2],
    mode: ane::PadFillMode,
    fill: f32,
) -> Result<Tensor> {
    let planes = b.reshape(x, shape)?;
    Ok(b.pad(&planes, [front, back, 0, 0], mode, fill)?)
}

// Pad H and W independently per frame before extending D. Padding the
// folded D*H axis would copy pixels across frame boundaries.
pub(super) fn video_pad(g: &Source, b: &Builder, pad: &Node, x: &Tensor) -> Result<Tensor> {
    let src = input(pad, 0)?;
    let [n, c, d, h, w] = dims(g, src)?[..] else {
        return Err("expected NCDHW before video Pad".into());
    };
    if g.value(src).dtype() != DataType::Float32 || x.shape() != [n, c, d * h, w] {
        return Err("video Pad input layout mismatch".into());
    }
    let ([front, back, top, bottom, left, right], mode, fill) = mil_padding(g, pad)?;
    let frames = b.reshape(x, [n * c, d, h, w])?;
    let spatial = b.pad(&frames, [top, bottom, left, right], mode, fill)?;
    let height = h + top + bottom;
    let width = w + left + right;
    if front == 0 && back == 0 {
        return Ok(b.reshape(&spatial, [n, c, d * height, width])?);
    }
    // MIL rejects a two-frame replica halo on a singleton time axis.
    // Repeat the entire spatial plane without changing the boundary ABI.
    if d == 1 && mode == ane::PadFillMode::Replicate && front + back <= 3 {
        let frame = b.reshape(&spatial, [n, c, height, width])?;
        return Ok(b.concat(&vec![&frame; 1 + front + back], 2, false)?);
    }
    let padded = pad_planes(
        b,
        &spatial,
        [n, c, d, height * width],
        [front, back],
        mode,
        fill,
    )?;
    Ok(b.reshape(&padded, [n, c, (d + front + back) * height, width])?)
}

// Contiguous row indices reduce to one slice or a padded addition.
// Keep signed indices exact without allocating a row-by-update selector.
pub(super) fn constant_rows(
    g: &Source,
    b: &Builder,
    n: &Node,
    x: &Tensor,
    updates: Option<&Tensor>,
) -> Result<Tensor> {
    let data = input(n, 0)?;
    let indices = input(n, 1)?;
    let [count, 1] = dims(g, indices)?[..] else {
        return Err("expected a column of constant row indices".into());
    };
    let [rows, tail @ ..] = x.shape() else {
        return Err("expected an outer row axis".into());
    };
    if g.value(data).dtype() != DataType::Float32 || x.shape() != dims(g, data)? {
        return Err("expected untiled FP32 rows".into());
    }
    let mut ids = fixed_indices(g, indices, *rows)?;
    let start = ids.next().ok_or("empty row indices")??;
    for (offset, id) in ids.enumerate() {
        if id? != start + offset + 1 {
            return Err("expected consecutive constant row indices".into());
        }
    }
    let mut shape = x.shape().to_vec();
    shape[0] = count;
    if let Some(updates) = updates {
        if n.inputs().len() != 3
            || n.attributes.len() != 1
            || n.attr("reduction").and_then(|a| a.as_str()) != Some("add")
            || g.value(input(n, 2)?).dtype() != DataType::Float32
            || updates.shape() != dims(g, input(n, 2)?)?
            || updates.shape() != shape
        {
            return Err("expected matching FP32 rows for additive ScatterND".into());
        }
        let width = nxrt_ir::checked_numel(tail).ok_or("ScatterND row size overflow")?;
        let padded = pad_planes(
            b,
            updates,
            [1, 1, count, width],
            [start, rows - start - count],
            ane::PadFillMode::Constant,
            0.,
        )?;
        return Ok(b.addition(x, &reshape(b, &padded, x.shape())?)?);
    }
    if n.inputs().len() != 2
        || !n
            .attributes
            .iter()
            .all(|(k, v)| k == "batch_dims" && v.as_int() == Some(0))
    {
        return Err("constant GatherND requires batch_dims=0".into());
    }
    let mut begin = vec![0; shape.len()];
    begin[0] = start;
    Ok(b.slice(x, begin, shape)?)
}

struct Bounds {
    start: Vec<usize>,
    end: Vec<usize>,
    stride: Vec<usize>,
    reverse: Vec<i64>,
}

fn bounds(g: &Source, n: &Node, shape: &[usize]) -> Result<Bounds> {
    if !(3..=5).contains(&n.inputs().len()) || !n.attributes.is_empty() {
        return Err("expected static Slice with three to five operands".into());
    }
    let vector = |i| -> Result<Vec<i64>> {
        let v = input(n, i)?;
        if dims(g, v)?.len() != 1 {
            return Err("Slice parameters must be vectors".into());
        }
        ints(g, v)
    };
    let starts = vector(1)?;
    let ends = vector(2)?;
    let len = starts.len();
    let axes = if n.inputs().get(3).is_some_and(Option::is_some) {
        vector(3)?
    } else {
        (0..len as i64).collect()
    };
    let steps = if n.inputs().get(4).is_some_and(Option::is_some) {
        vector(4)?
    } else {
        vec![1; len]
    };
    if ends.len() != len || axes.len() != len || steps.len() != len {
        return Err("Slice vector lengths differ".into());
    }
    let rank = shape.len();
    let mut start = vec![0; rank];
    let mut end = shape.to_vec();
    let mut stride = vec![1; rank];
    let mut seen = HashSet::new();
    let mut reverse = vec![];
    for i in 0..len {
        let a = nxrt_ir::try_resolve_axis(axes[i], rank).ok_or("Slice axis outside input rank")?;
        if !seen.insert(a) || steps[i] == 0 {
            return Err("Slice needs unique axes and nonzero steps".into());
        }
        let size = shape[a] as i64;
        let offset = |v: i64| if v < 0 { size + v } else { v };
        if steps[i] < 0 {
            reverse.push(a as i64);
            start[a] = (size - 1 - offset(starts[i]).clamp(0, size - 1)) as usize;
            end[a] = (size - 1 - offset(ends[i]).clamp(-1, size - 1)) as usize;
        } else {
            start[a] = offset(starts[i]).clamp(0, size) as usize;
            end[a] = offset(ends[i]).clamp(0, size) as usize;
        }
        if start[a] >= end[a] {
            return Err("empty Slice cannot be represented on ANE".into());
        }
        stride[a] = steps[i].unsigned_abs().min(size as u64) as usize;
    }
    Ok(Bounds {
        start,
        end,
        stride,
        reverse,
    })
}

// Prove that only a contiguous interval of the last dimension is read.
pub(super) fn channel_range(
    g: &Source,
    n: &Node,
    shape: &[usize],
) -> Result<std::ops::Range<usize>> {
    let Bounds {
        start,
        end,
        stride,
        reverse,
    } = bounds(g, n, shape)?;
    let axis = shape
        .len()
        .checked_sub(1)
        .ok_or("expected channel dimension")?;
    if !reverse.is_empty()
        || stride.iter().any(|&s| s != 1)
        || start[..axis].iter().any(|&x| x != 0)
        || end[..axis] != shape[..axis]
    {
        return Err("expected a contiguous channel slice".into());
    }
    Ok(start[axis]..end[axis])
}

pub(super) fn slice(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    let source = dims(g, input(n, 0)?)?;
    if let [batch, channels, frames, height, width] = source[..]
        && dense_video_shape(&source).is_some_and(|s| s == x.shape())
    {
        let spec = bounds(g, n, &source)?;
        if !spec.reverse.is_empty()
            || spec.stride != [1; 5]
            || spec.start[..2] != [0, 0]
            || spec.end[..2] != source[..2]
        {
            return Err(
                "video crop requires unit steps and complete batch and channel axes".into(),
            );
        }
        let [d, h, w] = [2, 3, 4].map(|i| spec.end[i] - spec.start[i]);
        if dims(g, n.outputs()[0].ok_or("expected video crop output")?)?
            != [batch, channels, d, h, w]
        {
            return Err("video crop shape disagrees with its bounds".into());
        }
        let planes = batch * channels;
        let t = b.reshape(x, [planes, frames, height, width])?;
        let y = b.slice(
            &t,
            [0, spec.start[2], spec.start[3], spec.start[4]],
            [planes, d, h, w],
        )?;
        return Ok(b.reshape(&y, [batch, channels, d * h, w])?);
    }
    if x.shape() != source {
        return Err("Slice requires an untiled input".into());
    }
    let Bounds {
        start,
        mut end,
        stride,
        reverse,
    } = bounds(g, n, x.shape())?;
    let x = if reverse.is_empty() {
        *x
    } else {
        b.reverse(x, &reverse)?
    };
    if stride.iter().all(|&v| v == 1) {
        if start.iter().all(|&v| v == 0) && end == x.shape() {
            return Ok(x);
        }
        for (v, offset) in end.iter_mut().zip(&start) {
            *v -= offset;
        }
        return Ok(b.slice(&x, start, end)?);
    }
    Ok(b.strided_slice(&x, &start, &end, &stride)?)
}

impl Compiler<'_> {
    pub(super) fn split(&mut self, n: &Node, packed: bool) -> Result<()> {
        let id = input(n, 0)?;
        let x = self.value(id)?;
        let logical = dims(self.g, id)?;
        let implicit = implicit_batch(self.g, id, &logical);
        let physical = &logical[usize::from(implicit)..];
        if !packed && x.shape() != physical {
            return Err("expected an untiled Split input".into());
        }
        let spec = nxrt_ir::split::Split::parse(
            n,
            self.g.effective_opset(n).ok_or("missing Split opset")?,
        )?;
        let sizes = if let Some(Some(sizes)) = n.inputs().get(1) {
            if dims(self.g, *sizes)? != [n.outputs().len()] {
                return Err("expected one size per Split result".into());
            }
            Some(ints(self.g, *sizes)?)
        } else {
            None
        };
        let (a, sizes) = spec.plan(&logical, sizes.as_deref())?;
        let a = if implicit {
            a.checked_sub(1).ok_or("cannot split implicit batch")?
        } else {
            a
        };
        if packed && a >= 2 {
            return Err("cannot split tiled time axis".into());
        }
        // Some ANE compilers reject a split on the leading batch axis.
        // Consecutive unit batches are consecutive channel ranges in NCHW.
        let parts = if a == 0
            && let &[batch, channels, h, w] = x.shape()
            && sizes.iter().all(|&s| s == 1)
        {
            let total = batch
                .checked_mul(channels)
                .filter(|&c| c <= i32::MAX as usize)
                .ok_or("Split batch and channel product exceeds the MIL dimension limit")?;
            let x = self.b.reshape(&x, [1, total, h, w])?;
            self.b.split(&x, &vec![channels; batch], 1)?
        } else {
            self.b.split(&x, &sizes, a)?
        };
        for (&id, t) in n.outputs().iter().flatten().zip(parts) {
            let shape = dims(self.g, id)?;
            if !(if packed {
                tiled_time(&shape, t.shape())
            } else if implicit {
                implicit_batch(self.g, id, &shape) && shape[1..] == *t.shape()
            } else {
                shape == t.shape()
            }) {
                return Err(format!("Split shape mismatch at {id:?}").into());
            }
            self.values.insert(id, t);
        }
        Ok(())
    }
}

pub(super) fn reverse_axis(g: &Source, n: &Node) -> Result<Option<usize>> {
    let indices = constant(g, input(n, 1)?, DataType::Int64)?;
    let [len] = indices.dims[..] else {
        return Ok(None);
    };
    let shape = dims(g, input(n, 0)?)?;
    let axis = axis(n, shape.len())?;
    let reversed = len == shape[axis]
        && indices.data.chunks_exact(8).enumerate().all(|(i, bytes)| {
            i64::from_le_bytes(bytes.try_into().unwrap()) == (len - 1 - i) as i64
        });
    Ok(reversed.then_some(axis))
}

// Native Gather can round index 2049 to 2050 even with UInt16 inputs.
// Bound the complete flattened row domain for both kinds of selection.
pub(super) const MAX_GATHER_ROWS: usize = 2048;

// Wide transposed tables can fail ANE L2 legalization when multiple rows
// are selected. Split features only, preserving the complete row domain.
pub(super) fn selected_rows(b: &Builder, flat: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let [rows, width] = flat.shape()[..] else {
        return Err("expected a matrix for row selection".into());
    };
    let select = |part: &Tensor| {
        let table = b.transpose(part, [1, 0])?;
        let y = b.gather(&table, indices, 1)?;
        b.transpose(&y, [1, 0])
    };
    const TILE: usize = 256;
    if indices.shape() == [1] || width <= TILE {
        return Ok(select(flat)?);
    }
    if width.div_ceil(TILE) > 64 {
        return Err("row selection exceeds 64 feature tiles".into());
    }
    let mut parts = Vec::new();
    for start in (0..width).step_by(TILE) {
        let part = b.slice(flat, [0, start], [rows, (width - start).min(TILE)])?;
        parts.push(select(&part)?);
    }
    Ok(b.concat(&parts.iter().collect::<Vec<_>>(), 1, false)?)
}

// Resolve a row selector on the original integer feed. The result is
// already rebased for a flat gather and must never escape to other users.
fn row_selection(g: &Graph, n: &Node) -> Option<(ValueId, usize, bool)> {
    let [Some(ids)] = *n.inputs() else {
        return None;
    };
    let [Some(out)] = *n.outputs() else {
        return None;
    };
    let [batch, seq] = dims(g, ids).ok()?[..] else {
        return None;
    };
    if n.op_type != "ArgMax"
        || !n
            .attributes
            .keys()
            .all(|k| matches!(k.as_str(), "axis" | "keepdims" | "select_last_index"))
        || axis(n, 2).ok()? != 1
        || n.attr("keepdims").is_some_and(|a| a.as_int() != Some(1))
        || g.value(ids).dtype() != DataType::Int64
        || g.value(out).dtype() != DataType::Int64
        || batch == 0
        || seq == 0
        || batch.checked_mul(seq)? > MAX_GATHER_ROWS
        || dims(g, out).ok()? != [batch, 1]
        || g.value(out).is_graph_output()
        || !g
            .uses(out)
            .into_iter()
            .all(|(node, slot)| slot == 1 && g.node(node).op_type == "GatherND")
    {
        return None;
    }
    let last = match n.attr("select_last_index").map(|a| a.as_int()) {
        None | Some(Some(0)) => false,
        Some(Some(1)) => true,
        _ => return None,
    };
    Some((ids, batch, last))
}

pub(super) fn row_selector(g: &Graph, n: &Node) -> Option<(usize, usize, bool)> {
    let (ids, batch, last) = row_selection(g, n)?;
    Some((g.inputs().iter().position(|&v| v == ids)?, batch, last))
}

// Equal(ids, scalar) -> Cast(INT64) -> ArgMax selects the first or last
// matching token. Keep both the comparison and tie breaking in integer space.
pub(super) fn matching_selector(
    g: &Source,
    n: &Node,
    private: &mut HashSet<ValueId>,
) -> Option<(usize, usize, bool, i64)> {
    let (candidates, batch, last) = row_selection(g, n)?;
    let cast = producer(g, candidates, "Cast").ok()?;
    let mask = input(cast, 0).ok()?;
    let eq = producer(g, mask, "Equal").ok()?;
    let [Some(ids), Some(token)] = *eq.inputs() else {
        return None;
    };
    let slot = g.inputs().iter().position(|&v| v == ids)?;
    let [target] = ints(g, token).ok()?[..] else {
        return None;
    };
    if !casts_to(cast, DataType::Int64)
        || !eq.attributes.is_empty()
        || g.value(ids).dtype() != DataType::Int64
        || g.value(mask).dtype() != DataType::Bool
        || dims(g, ids).ok()? != dims(g, candidates).ok()?
        || dims(g, mask).ok()? != dims(g, candidates).ok()?
        || [mask, candidates]
            .iter()
            .any(|&v| g.value(v).is_graph_output() || g.uses(v).len() != 1)
    {
        return None;
    }
    private.extend([mask, candidates]);
    Some((slot, batch, last, target))
}

// build_source validates every Reshape, including views folded into
// a constant embedding matrix.
fn embedding_source(g: &Graph, table: ValueId) -> Option<ValueId> {
    if g.is_constant_initializer(table) {
        return Some(table);
    }
    let n = producer(g, table, "Reshape").ok()?;
    let raw = input(n, 0).ok()?;
    (g.is_constant_initializer(raw) && g.value(raw).dtype() == DataType::Float32).then_some(raw)
}

// Gather exact signed indices directly from an immutable table into the feed.
pub(super) fn embedding_feed(
    g: &Source,
    id: ValueId,
    selector_values: &HashSet<ValueId>,
) -> Option<Transform> {
    if g.value(id).dtype() != DataType::Int64
        || g.value(id).is_graph_output()
        || !(1..=2).contains(&dims(g, id).ok()?.len())
    {
        return None;
    }
    let mut feed = None;
    for (node, slot) in g.uses(id) {
        let n = g.node(node);
        if slot == 0 && n.op_type == "ArgMax" && row_selector(g, n).is_some() {
            continue;
        }
        if slot == 0
            && n.op_type == "Equal"
            && n.output_values().any(|out| selector_values.contains(&out))
        {
            continue;
        }
        if feed.is_some()
            || slot != 1
            || n.op_type != "Gather"
            || n.inputs().len() != 2
            || n.attributes.keys().any(|k| k != "axis")
            || axis(n, 2).ok()? != 0
        {
            return None;
        }
        let data = input(n, 0).ok()?;
        g.weights?.get(&data)?;
        let dtype = g.value(data).dtype();
        if !matches!(
            dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        ) {
            return None;
        }
        let [rows, width] = constant(g, data, dtype).ok()?.dims[..] else {
            return None;
        };
        let mut expected = dims(g, id).ok()?;
        expected.push(width);
        let [Some(y)] = *n.outputs() else {
            return None;
        };
        if g.value(y).dtype() != dtype || dims(g, y).ok()? != expected {
            return None;
        }
        let table = g.ports.iter().position(|&v| v == data)?;
        feed = Some(Transform::Embedding {
            dtype,
            table,
            rows,
            width,
        });
    }
    feed
}

// A UInt16 surface can be shared only when all reads normalize negative
// indices against the same number of rows. No integer math is promoted.
pub(super) fn index_rows(g: &Graph, id: ValueId) -> Option<usize> {
    if g.value(id).dtype() != DataType::Int64
        || dims(g, id).ok()?.len() > 2
        || g.value(id).is_graph_output()
    {
        return None;
    }
    let mut rows = None;
    for (node, slot) in g.uses(id) {
        let n = g.node(node);
        if slot == 0 && n.op_type == "ArgMax" && row_selector(g, n).is_some() {
            continue;
        }
        if slot != 1
            || n.op_type != "Gather"
            || n.inputs().len() != 2
            || n.attributes.keys().any(|k| k != "axis")
            || axis(n, 2).ok()? != 0
        {
            return None;
        }
        let table = input(n, 0).ok()?;
        let [count, _] = dims(g, table).ok()?[..] else {
            return None;
        };
        if (embedding_source(g, table).is_none() && !dims(g, id).ok()?.is_empty())
            || g.value(table).dtype() != DataType::Float32
            || count > MAX_GATHER_ROWS
            || rows.is_some_and(|r| r != count)
        {
            return None;
        }
        rows = Some(count);
    }
    rows
}

pub(super) fn embedding(
    g: &Source,
    b: &Builder,
    table: ValueId,
    indices: Tensor,
) -> Result<Tensor> {
    let [rows, width] = dims(g, table)?[..] else {
        return Err("expected embedding matrix".into());
    };
    // MIL Gather operates on the innermost axis. Pack the table in
    // that order once and restore the feature axis after selection.
    let source = embedding_source(g, table).ok_or("expected a constant embedding matrix")?;
    let weights = projection::projection_constant(g, b, source, &[width, rows], true)?;
    let selected = b.gather(&weights, &indices, 1)?;
    Ok(match indices.shape() {
        [_] => b.transpose(&selected, [1, 0])?,
        [_, _] => b.transpose(&selected, [1, 2, 0])?,
        _ => return Err("expected vector or matrix indices".into()),
    })
}

pub(super) fn fixed_indices<'a>(
    g: &'a Source<'_>,
    id: ValueId,
    bound: usize,
) -> Result<impl Iterator<Item = Result<usize>> + 'a> {
    let table = constant(g, id, DataType::Int64)?;
    Ok(table.data.chunks_exact(8).map(move |bytes| {
        let v = i64::from_le_bytes(bytes.try_into().unwrap());
        nxrt_ir::try_resolve_axis(v, bound).ok_or_else(|| "Gather index outside source".into())
    }))
}

// Keep runtime activations on device. Coalesce contiguous selections and
// bound MIL graph growth even when the index vector is very long.
pub(super) fn gather_runs(g: &Source, b: &Builder, n: &Node, x: Tensor) -> Result<Tensor> {
    let id = input(n, 1)?;
    let [len] = dims(g, id)?[..] else {
        return Err("runtime Gather requires a fixed index vector".into());
    };
    let mut shape = dims(g, input(n, 0)?)?;
    let a = axis(n, shape.len())?;
    if shape != x.shape() || len == 0 {
        return Err("fixed Gather requires untiled data and nonempty indices".into());
    }
    shape[a] = len;
    if dims(g, n.outputs()[0].unwrap())? != shape {
        return Err("fixed Gather output shape mismatch".into());
    }
    runs(g, b, id, x, a)
}

pub(super) fn runs(g: &Source, b: &Builder, id: ValueId, x: Tensor, a: usize) -> Result<Tensor> {
    let mut shape = x.shape().to_vec();
    let bound = shape[a];
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for index in fixed_indices(g, id, bound)? {
        let i = index?;
        if let Some(last) = runs.last_mut()
            && last.end == i
        {
            last.end += 1;
        } else if runs.len() < 16 {
            runs.push(i..i + 1);
        } else {
            return Err("fixed Gather exceeds 16 contiguous runs".into());
        }
    }
    let mut parts = Vec::with_capacity(runs.len());
    let mut start = vec![0; shape.len()];
    for run in runs {
        start[a] = run.start;
        shape[a] = run.len();
        parts.push(if run.len() == bound {
            x
        } else {
            b.slice(&x, &start, &shape)?
        });
    }
    match parts.as_slice() {
        [only] => Ok(*only),
        _ => Ok(b.concat(&parts.iter().collect::<Vec<_>>(), a, false)?),
    }
}

/// Fold an immutable bias table at compilation. MIL only accepts dynamic
/// UInt16 gather indices, so embed the selected values in the program.
// Stream the selected slices into their final constant, including any
// filter view. No expanded checkpoint or runtime Gather is needed.
pub(super) fn gather(g: &Source, b: &Builder, n: &Node, target: &[usize]) -> Result<Tensor> {
    let data = input(n, 0)?;
    // Exact widening commutes with selection, including matrix indices.
    let data = projection::widened_weight(g, data).unwrap_or(data);
    let source = dims(g, data)?;
    let id = input(n, 1)?;
    let index_shape = dims(g, id)?;
    if n.inputs().len() != 2
        || !n.attributes.keys().all(|k| k == "axis")
        || !matches!(index_shape.len(), 1 | 2)
    {
        return Err("expected static Gather with vector or matrix indices".into());
    }
    let axis = axis(n, source.len())?;
    let suffix = &source[axis + 1..];
    let shape = [&source[..axis], index_shape.as_slice(), suffix].concat();
    if dims(
        g,
        n.outputs()
            .first()
            .copied()
            .flatten()
            .ok_or("missing Gather output")?,
    )? != shape
        || nxrt_ir::checked_numel(&shape).ok_or("Gather size overflow")?
            != nxrt_ir::checked_numel(target).ok_or("Gather target overflow")?
    {
        return Err(format!("expected Gather axis {axis} output {shape:?}").into());
    }
    let bound = source[axis];
    let stride = nxrt_ir::checked_numel(suffix).ok_or("Gather stride overflow")?;
    let group = bound
        .checked_mul(stride)
        .filter(|&n| n > 0)
        .ok_or("invalid Gather extent")?;
    let indices = fixed_indices(g, id, bound)?.collect::<Result<Vec<_>>>()?;
    if matches!(
        g.value(data).dtype(),
        DataType::Float16 | DataType::BFloat16
    ) {
        let values = projection::Weights::read(g, data)?;
        let groups = nxrt_ir::checked_numel(&source).ok_or("Gather source overflow")? / group;
        let indices = &indices;
        let values = &values;
        return embed(
            b,
            target,
            (0..groups).flat_map(|row| {
                indices.iter().flat_map(move |&i| {
                    let start = row * group + i * stride;
                    (start..start + stride).map(move |index| values.at(index))
                })
            }),
        );
    }
    let values = floats(g, data)?;
    embed(
        b,
        target,
        values.chunks_exact(group).flat_map(|row| {
            indices
                .iter()
                .flat_map(move |&i| row[i * stride..(i + 1) * stride].iter().copied())
        }),
    )
}

// Square two-by-two patches. Keep phase-major tokens separate from
// channel-major planes. The physical input and output surfaces may fold
// several logical axes (notably time and spatial rows) into one.
// Small shuffles can cost less as ordinary swaps. Bounding the total
// also bounds every product of the positive extents below.
pub(super) fn large_shuffle(shape: &[usize]) -> bool {
    nxrt_ir::checked_numel(shape).is_some_and(|n| (65_536..=i32::MAX as usize).contains(&n))
}

fn spatial_shuffle(
    b: &Builder,
    x: Tensor,
    shape: &[usize],
    order: &[usize],
    target: &[usize],
) -> Result<Option<Tensor>> {
    if !large_shuffle(shape) {
        return Ok(None);
    }
    let view = |t: Tensor, dims: &[usize]| {
        if t.shape() == dims {
            Ok(t)
        } else {
            reshape(b, &t, dims)
        }
    };
    // Tokens store four channel groups in pixel order. A unit temporal
    // patch lets adjacent frames share the row axis without crossing
    // a spatial block boundary.
    let pack = |n, c, h, w| -> Result<Tensor> {
        let packed = b.space_to_depth(&view(x, &[n, c, h * 2, w * 2])?, 2)?;
        Ok(b.transpose(&packed, [0, 2, 3, 1])?)
    };
    let unpack = |n, c, h, w| -> Result<Tensor> {
        let tokens = view(x, &[n, h, w, 4 * c])?;
        Ok(b.depth_to_space(&b.transpose(&tokens, [0, 3, 1, 2])?, 2)?)
    };
    let result = match (shape, order) {
        // Channel-major blocks, with phase inside each channel.
        (&[n, c, 2, 2, h, w], [0, 1, 4, 2, 5, 3]) => {
            b.pixel_shuffle(&view(x, &[n, c * 4, h, w])?, 2)?
        }
        (&[n, c, h, 2, w, 2], [0, 1, 3, 5, 2, 4]) => {
            // One channel per plane makes both channel orders identical.
            b.space_to_depth(&view(x, &[n * c, 1, h * 2, w * 2])?, 2)?
        }
        (&[n, c, h, 2, w, 2], [0, 2, 4, 3, 5, 1]) => pack(n, c, h, w)?,
        (&[n, h, w, 2, 2, c], [0, 5, 1, 3, 2, 4]) => unpack(n, c, h, w)?,
        (&[n, c, t, 1, h, 2, w, 2], [0, 2, 4, 6, 3, 5, 7, 1]) => pack(n, c, t * h, w)?,
        (&[n, t, h, w, 1, 2, 2, c], [0, 7, 1, 4, 2, 5, 3, 6])
        | (&[n, t, h, w, 2, 2, 1, c], [0, 7, 1, 6, 2, 4, 3, 5]) => unpack(n, c, t * h, w)?,
        _ => return Ok(None),
    };
    Ok(Some(view(result, target)?))
}

// Move each requested run in front of its intervening axes. A block swap
// needs only [prefix, intervening, run, suffix], regardless of logical rank.
pub(super) fn permute_view(
    b: &Builder,
    mut x: Tensor,
    shape: &[usize],
    order: &[usize],
    target: &[usize],
    terminal: bool,
) -> Result<Tensor> {
    // A later view and transpose can fold through the MIL shuffle and
    // reorder pixels. Only expose a shuffle at a verified output boundary.
    if terminal && let Some(y) = spatial_shuffle(b, x, shape, order, target)? {
        return Ok(y);
    }
    let mut axes = (0..shape.len()).collect::<Vec<_>>();
    for (i, &wanted) in order.iter().enumerate() {
        if axes[i] == wanted {
            continue;
        }
        let j = axes
            .iter()
            .position(|&a| a == wanted)
            .ok_or("invalid view permutation")?;
        let run = axes[j..]
            .iter()
            .zip(&order[i..])
            .take_while(|(a, b)| a == b)
            .count();
        let product = |indices: &[usize]| indices.iter().map(|&a| shape[a]).product::<usize>();
        let sizes = [
            product(&axes[..i]),
            product(&axes[i..j]),
            product(&axes[j..j + run]),
            product(&axes[j + run..]),
        ];
        if sizes[1] > 1 && sizes[2] > 1 {
            if sizes.iter().any(|&n| n > i32::MAX as usize) {
                return Err("packed view exceeds MIL dimension range".into());
            }
            x = b.transpose(&b.reshape(&x, sizes)?, [0, 2, 1, 3])?;
        }
        axes[i..j + run].rotate_right(run);
    }
    reshape(b, &x, target)
}
