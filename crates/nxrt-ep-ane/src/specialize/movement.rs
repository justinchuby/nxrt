//! Lower static indexing metadata to MIL without host-side activation copies.
use super::*;

fn axis(n: &Node, rank: usize) -> Result<usize> {
    n.attr("axis")
        .map_or(Some(0), |a| a.as_int())
        .and_then(|v| nxrt_ir::try_resolve_axis(v, rank))
        .ok_or_else(|| format!("invalid {} axis for rank {rank}", n.op_type).into())
}

pub(super) fn pad(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if !(2..=3).contains(&n.inputs().len())
        || !(1..=4).contains(&x.shape().len())
        || x.shape() != dims(g, input(n, 0)?)?
        || !n
            .attributes
            .iter()
            .all(|(key, a)| key == "mode" && a.as_str() == Some("constant"))
    {
        return Err("Pad requires untiled rank 1..4 input and constant mode".into());
    }
    let pads = ints(g, input(n, 1)?)?;
    // MIL pads the final two logical axes. Never reinterpret a batch
    // or channel pad by flattening it into the trailing dimensions.
    let rank = x.shape().len();
    if pads.len() != 2 * rank || dims(g, input(n, 1)?)? != [pads.len()] {
        return Err("Pad requires two widths per input axis".into());
    }
    let (begin, end) = pads.split_at(rank);
    let trailing = |side: &[i64]| match side {
        [w] => Some([0, *w]),
        [prefix @ .., h, w] if prefix.iter().all(|&p| p == 0) => Some([*h, *w]),
        _ => None,
    };
    let [top, left] = trailing(begin).ok_or("Pad supports the last two axes only")?;
    let [bottom, right] = trailing(end).ok_or("Pad supports the last two axes only")?;
    let fill = match n.inputs().get(2) {
        Some(Some(id)) => scalar_float(g, *id)?,
        _ => 0.,
    };
    let padding = [top, bottom, left, right];
    if !f16::from_f32(fill).is_finite()
        || padding.iter().any(|&v| !(0..=i32::MAX as i64).contains(&v))
    {
        return Err("Pad requires nonnegative INT32 widths and finite FP16 fill".into());
    }
    Ok(b.pad(
        x,
        padding.map(|v| v as usize),
        ane::PadFillMode::Constant,
        fill,
    )?)
}

pub(super) fn slice(g: &Source, b: &Builder, n: &Node, x: &Tensor) -> Result<Tensor> {
    if !(3..=5).contains(&n.inputs().len())
        || !n.attributes.is_empty()
        || x.shape() != dims(g, input(n, 0)?)?
    {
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
    let rank = x.shape().len();
    let mut start = vec![0; rank];
    let mut end = x.shape().to_vec();
    let mut stride = vec![1; rank];
    let mut seen = HashSet::new();
    let mut reverse = vec![];
    for i in 0..len {
        let a = nxrt_ir::try_resolve_axis(axes[i], rank).ok_or("Slice axis outside input rank")?;
        if !seen.insert(a) || steps[i] == 0 {
            return Err("Slice needs unique axes and nonzero steps".into());
        }
        let size = x.shape()[a] as i64;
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
        if !packed && x.shape() != logical {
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
        if packed && a >= 2 {
            return Err("cannot split tiled time axis".into());
        }
        let parts = self.b.split(&x, &sizes, a)?;
        for (&id, t) in n.outputs().iter().flatten().zip(parts) {
            let shape = dims(self.g, id)?;
            if !(if packed {
                tiled_time(&shape, t.shape())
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

/// Fold an immutable bias table at compilation. MIL only accepts dynamic
/// UInt16 gather indices, so embed the selected values in the program.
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

// A UInt16 surface can be shared only when all reads normalize negative
// indices against the same number of rows. No integer math is promoted.
pub(super) fn index_rows(g: &Graph, id: ValueId) -> Option<usize> {
    if g.value(id).dtype() != DataType::Int64
        || !matches!(dims(g, id).ok()?.len(), 1 | 2)
        || g.value(id).is_graph_output()
    {
        return None;
    }
    let mut rows = None;
    for (node, slot) in g.uses(id) {
        let n = g.node(node);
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
        if !g.is_constant_initializer(table)
            || g.value(table).dtype() != DataType::Float32
            // Native Gather can round 2049 to 2050 even with a UInt16
            // input. Only admit tables whose full row domain tested exact.
            || count > 2048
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
    let weights = projection::projection_constant(g, b, table, &[width, rows], true)?;
    let selected = b.gather(&weights, &indices, 1)?;
    Ok(match indices.shape() {
        [_] => b.transpose(&selected, [1, 0])?,
        [_, _] => b.transpose(&selected, [1, 2, 0])?,
        _ => return Err("expected vector or matrix indices".into()),
    })
}

pub(super) fn gather(g: &Source, b: &Builder, n: &Node) -> Result<Tensor> {
    let data = input(n, 0)?;
    let [rows, width] = dims(g, data)?[..] else {
        return Err("expected a matrix for static Gather".into());
    };
    let id = input(n, 1)?;
    let [h, w] = dims(g, id)?[..] else {
        return Err("expected rank-two Gather indices".into());
    };
    let axis = axis(n, 2)?;
    let (bound, shape) = if axis == 0 {
        (rows, [h, w, width])
    } else {
        (width, [rows, h, w])
    };
    if dims(g, n.outputs()[0].unwrap())? != shape {
        return Err(format!("expected Gather axis {axis} output {shape:?}").into());
    }
    let values = floats(g, data)?;
    let table = constant(g, id, DataType::Int64)?;
    let indices = table
        .data
        .chunks_exact(8)
        .map(|bytes| {
            let v = i64::from_le_bytes(bytes.try_into().unwrap());
            nxrt_ir::try_resolve_axis(v, bound).ok_or("Gather index outside source")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if axis == 0 {
        return embed(
            b,
            &shape,
            indices
                .into_iter()
                .flat_map(|i| values[i * width..(i + 1) * width].iter().copied()),
        );
    }
    embed(
        b,
        &shape,
        values
            .chunks_exact(width)
            .flat_map(|row| indices.iter().map(move |&i| row[i])),
    )
}

// Move each requested run in front of its intervening axes. A block swap
// needs only [prefix, intervening, run, suffix], regardless of logical rank.
pub(super) fn permute_view(
    b: &Builder,
    mut x: Tensor,
    shape: &[usize],
    order: &[usize],
    target: &[usize],
) -> Result<Tensor> {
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
