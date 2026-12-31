//! Pack predicates directly into mask surfaces before FP16 narrowing.
use super::*;

// A causal attention span with an explicit full valid length ends at
// the final key. An absent seventh input has different alignment semantics.
pub(super) fn full_prefix(g: &Source, n: &Node) -> Result<Region> {
    let [Some(q), Some(k), Some(v), None, None, None, Some(lengths)] = *n.inputs() else {
        return Err("expected Q/K/V and only nonpad_kv_seqlen".into());
    };
    let [batch, _, queries, _] = dims(g, q)?[..] else {
        return Err("expected head-major queries".into());
    };
    let [_, _, keys, _] = dims(g, k)?[..] else {
        return Err("expected head-major keys".into());
    };
    if g.effective_opset(n).is_none_or(|v| v < 24)
        || n.attributes.len() != 1
        || n.attr("is_causal").and_then(|a| a.as_int()) != Some(1)
        || ![q, k, v]
            .iter()
            .all(|&id| g.value(id).dtype() == DataType::Float32)
        || queries > keys
        || g.value(lengths).dtype() != DataType::Int64
        || dims(g, lengths)? != [batch]
        || g.value(lengths).is_graph_output()
        || g.uses(lengths)
            .iter()
            .any(|&(user, slot)| slot != 6 || g.node(user).op_type != "Attention")
    {
        return Err("expected causal FP32 attention with private INT64 lengths per batch".into());
    }
    let full = if let Ok(expand) = producer(g, lengths, "Expand") {
        let value = input(expand, 0)?;
        let shape = input(expand, 1)?;
        expand.inputs().len() == 2
            && expand.attributes.is_empty()
            && dims(g, value)?.is_empty()
            && ints(g, value)? == [keys as i64]
            && dims(g, shape)? == [1]
            && ints(g, shape)? == [batch as i64]
    } else {
        constant(g, lengths, DataType::Int64)?
            .data
            .chunks_exact(8)
            .all(|v| v == (keys as i64).to_le_bytes())
    };
    if !full {
        return Err("nonpad_kv_seqlen must equal the complete key length in every batch".into());
    }
    Ok(Region::PrefixAttention([q, k, v], keys - queries))
}

fn integer_positions(g: &Source, id: ValueId) -> Option<std::sync::Arc<[i64]>> {
    Some(
        constant(g, id, DataType::Int64)
            .ok()?
            .data
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
            .collect(),
    )
}

fn bool_source(g: &Source, id: ValueId) -> Option<ValueId> {
    let n = producer(g, id, "Cast").ok()?;
    let v = input(n, 0).ok()?;
    (casts_to_fp32(n)
        && g.value(v).dtype() == DataType::Bool
        && dims(g, id).ok()? == dims(g, v).ok()?)
    .then_some(v)
}

#[derive(Clone)]
pub(crate) enum Visibility {
    Lengths {
        batch: usize,
        positions: std::sync::Arc<[i64]>,
    },
    Prefix {
        rows: usize,
        width: usize,
        columns: usize,
        lengths: std::sync::Arc<[usize]>,
    },
    SameGroup {
        batch: usize,
        len: usize,
    },
    Below {
        index: usize,
        threshold: f32,
    },
    Nonzero {
        dtype: DataType,
        shape: [usize; 2],
        width: usize,
        left: usize,
        fill: bool,
    },
}

impl Visibility {
    pub(crate) fn dtype(&self) -> DataType {
        match self {
            Self::SameGroup { .. } | Self::Lengths { .. } => DataType::Int64,
            Self::Nonzero { dtype, .. } => *dtype,
            _ => DataType::Float32,
        }
    }

    // Equal(ids[:, :, None], ids[:, None, :]). Compare original labels
    // before conversion, including values outside the exact range of FP32.
    fn same_group(g: &Source, n: &Node) -> Option<(ValueId, (usize, Self))> {
        let ([Some(a), Some(b)], [Some(out)]) = (n.inputs(), n.outputs()) else {
            return None;
        };
        let view = |v: ValueId| {
            let u = g.node(g.value(v).producer()?);
            let [Some(src), Some(axis)] = *u.inputs() else {
                return None;
            };
            if u.op_type != "Unsqueeze"
                || !u.attributes.is_empty()
                || g.value(v).dtype() != DataType::Int64
                || dims(g, axis).ok()? != [1]
            {
                return None;
            }
            let axis = nxrt_ir::try_resolve_axis(*ints(g, axis).ok()?.first()?, 3)?;
            Some((src, axis))
        };
        let (x, i) = view(*a)?;
        let (y, j) = view(*b)?;
        let [batch, len] = dims(g, x).ok()?[..] else {
            return None;
        };
        if !n.attributes.is_empty()
            || x != y
            || !matches!((i, j), (1, 2) | (2, 1))
            || g.value(x).dtype() != DataType::Int64
            || g.value(*out).dtype() != DataType::Bool
            || batch == 0
            || len == 0
            || len > 4096
            || dims(g, *out).ok()? != [batch, len, len]
        {
            return None;
        }
        for (v, axis) in [(*a, i), (*b, j)] {
            let shape = if axis == 1 {
                [batch, 1, len]
            } else {
                [batch, len, 1]
            };
            if dims(g, v).ok()? != shape {
                return None;
            }
        }
        let slot = g.inputs().iter().position(|&v| v == x)?;
        Some((*out, (slot, Self::SameGroup { batch, len })))
    }

    // Compare the original FP32 value when filling the surface. Adjacent
    // timesteps may narrow to the same half and select different branches.
    fn below(g: &Source, n: &Node) -> Option<(ValueId, (usize, Self))> {
        let ([Some(x), Some(limit)], [Some(out)]) = (n.inputs(), n.outputs()) else {
            return None;
        };
        if !n.attributes.is_empty()
            || g.value(*out).dtype() != DataType::Bool
            || g.value(*x).dtype() != DataType::Float32
            || !dims(g, *x).ok()?.is_empty()
            || !dims(g, *out).ok()?.is_empty()
        {
            return None;
        }
        let threshold = scalar_float(g, *limit).ok()?;
        let (src, index) = if let Some(id) = g.value(*x).producer() {
            let gather = g.node(id);
            let [Some(src), Some(idx)] = gather.inputs() else {
                return None;
            };
            let [width] = dims(g, *src).ok()?[..] else {
                return None;
            };
            if gather.op_type != "Gather"
                || g.value(*src).dtype() != DataType::Float32
                || !gather.attributes.keys().all(|k| k == "axis")
                || movement::axis(gather, 1).ok()? != 0
                || !dims(g, *idx).ok()?.is_empty()
            {
                return None;
            }
            (
                *src,
                nxrt_ir::try_resolve_axis(*ints(g, *idx).ok()?.first()?, width)?,
            )
        } else {
            (*x, 0)
        };
        let slot = g.inputs().iter().position(|&v| v == src)?;
        Some((*out, (slot, Self::Below { index, threshold })))
    }

    // Compare fixed position IDs with each original INT64 length. Only
    // materialize the predicate, since FP16 can alias adjacent positions.
    fn lengths(g: &Source, n: &Node) -> Option<(ValueId, (usize, Self))> {
        let ([Some(ids), Some(limit)], [Some(out)]) = (n.inputs(), n.outputs()) else {
            return None;
        };
        let view = producer(g, *limit, "Unsqueeze").ok()?;
        let [Some(src), Some(axis)] = *view.inputs() else {
            return None;
        };
        let [batch] = dims(g, src).ok()?[..] else {
            return None;
        };
        let [columns] = dims(g, *ids).ok()?[..] else {
            return None;
        };
        if !n.attributes.is_empty()
            || !view.attributes.is_empty()
            || dims(g, axis).ok()? != [1]
            || !matches!(ints(g, axis).ok()?.as_slice(), [1] | [-1])
            || g.value(src).dtype() != DataType::Int64
            || g.value(*limit).dtype() != DataType::Int64
            || dims(g, *limit).ok()? != [batch, 1]
            || g.value(*out).dtype() != DataType::Bool
            || columns == 0
            || batch.checked_mul(columns).is_none()
            || dims(g, *out).ok()? != [batch, columns]
        {
            return None;
        }
        let slot = g.inputs().iter().position(|&v| v == src)?;
        let positions = integer_positions(g, *ids)?;
        Some((*out, (slot, Self::Lengths { batch, positions })))
    }

    // Less([0..columns], Gather(limits, Cast(ReduceSum(feed)))).
    // The two integer results must be private to this comparison. Preserve
    // the original FP32 feed for the sum and compare integer limits exactly.
    fn prefix(
        g: &Source,
        n: &Node,
        captured: &mut HashSet<ValueId>,
    ) -> Option<(ValueId, (usize, Self))> {
        let ([Some(ids), Some(limit)], [Some(out)]) = (n.inputs(), n.outputs()) else {
            return None;
        };
        let gather = producer(g, *limit, "Gather").ok()?;
        let [Some(table), Some(index)] = gather.inputs() else {
            return None;
        };
        let (slot, rows, width) = row_sum(g, *index)?;
        let [columns] = dims(g, *ids).ok()?[..] else {
            return None;
        };
        if !n.attributes.is_empty()
            || !gather.attributes.keys().all(|k| k == "axis")
            || movement::axis(gather, 1).ok()? != 0
            || g.value(*out).dtype() != DataType::Bool
            || dims(g, *out).ok()? != [rows, columns]
            || !private_index(g, *limit, [rows, 1])
        {
            return None;
        }
        let ids = constant(g, *ids, DataType::Int64).ok()?;
        if !ids
            .data
            .chunks_exact(8)
            .enumerate()
            .all(|(i, b)| b == (i as i64).to_le_bytes())
        {
            return None;
        }
        let limits = constant(g, *table, DataType::Int64).ok()?;
        if limits.dims != [width + 1] {
            return None;
        }
        let lengths = limits
            .data
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().unwrap()).clamp(0, columns as i64) as usize)
            .collect();
        captured.extend([*limit, *index]);
        Some((
            *out,
            (
                slot,
                Self::Prefix {
                    rows,
                    width,
                    columns,
                    lengths,
                },
            ),
        ))
    }

    pub(super) fn detect(
        g: &Source,
        n: &Node,
        captured: &mut HashSet<ValueId>,
    ) -> Option<(ValueId, (usize, Self))> {
        if n.op_type == "Equal" {
            return Self::same_group(g, n);
        }
        if n.op_type == "Less" {
            enum LessMask {
                Below,
                Lengths,
                Prefix,
            }
            use LessMask::*;
            return nxrt_ep_api::registry::probe_kernel(
                &[Below, Lengths, Prefix],
                |kind| match kind {
                    Below => Self::below(g, n),
                    Lengths => Self::lengths(g, n),
                    Prefix => Self::prefix(g, n, captured),
                },
            );
        }
        if n.op_type != "Cast" || !casts_to(n, DataType::Bool) {
            return None;
        }
        let [Some(out)] = n.outputs() else {
            return None;
        };
        let x = n.inputs()[0]?;
        if g.value(*out).dtype() != DataType::Bool || g.value(x).dtype() != DataType::Float32 {
            return None;
        }
        if dims(g, x).ok()? != dims(g, *out).ok()? {
            return None;
        }
        let x = unsqueezed_source(g, x).unwrap_or(x);
        let [rows, total] = dims(g, x).ok()?[..] else {
            return None;
        };
        let (src, left, right, fill) = if let Some(id) = g.value(x).producer() {
            let pad = g.node(id);
            let ([0, 0, left, right], fill) = movement::constant_padding(g, pad).ok()? else {
                return None;
            };
            (pad.inputs()[0]?, left, right, fill != 0.)
        } else {
            (x, 0, 0, false)
        };
        let feed = bool_source(g, src).unwrap_or(src);
        let slot = g.inputs().iter().position(|&v| v == feed)?;
        let width = total.checked_sub(left)?.checked_sub(right)?;
        if width == 0
            || g.value(src).dtype() != DataType::Float32
            || dims(g, src).ok()? != [rows, width]
        {
            return None;
        }
        Some((
            *out,
            (
                slot,
                Self::Nonzero {
                    dtype: g.value(feed).dtype(),
                    shape: [rows, total],
                    width,
                    left,
                    fill,
                },
            ),
        ))
    }

    pub(super) fn bind(&self, b: &Builder) -> Result<(Tensor, Tensor)> {
        let port = match *self {
            Self::SameGroup { batch, len } => {
                // Only upload one label per token. Distinct codes differ by
                // at least one, even after rounding the difference to FP16.
                let port = b.placeholder([batch, len], Float32)?;
                let row = b.reshape(&port, [batch, 1, len])?;
                let column = b.reshape(&port, [batch, len, 1])?;
                let distance = b.absolute(&b.subtraction(&row, &column)?)?;
                return Ok((port, b.relu(&b.subtraction(&scalar(b, 1.)?, &distance)?)?));
            }
            Self::Lengths {
                batch,
                ref positions,
            } => {
                let port = b.placeholder([batch * positions.len()], Float32)?;
                return Ok((port, b.reshape(&port, [batch, positions.len()])?));
            }
            Self::Prefix { rows, columns, .. } => b.placeholder([rows, columns], Float32)?,
            Self::Below { .. } => b.placeholder([1], Float32)?,
            Self::Nonzero { shape, .. } => b.placeholder(shape, Float32)?,
        };
        Ok((port, port))
    }

    pub(crate) fn write(&self, bytes: &[u8], dst: &mut [f32]) -> nxrt_ep_api::Result<()> {
        let ([rows, total], width, left, fill) = match *self {
            Self::Lengths {
                batch,
                ref positions,
            } => {
                let (limits, tail) = bytes.as_chunks::<8>();
                if !tail.is_empty() || limits.len() != batch || dst.len() != batch * positions.len()
                {
                    return Err(error("length mask surface size mismatch"));
                }
                for (&limit, row) in limits.iter().zip(dst.chunks_exact_mut(positions.len())) {
                    let length = i64::from_ne_bytes(limit);
                    for (lane, &position) in row.iter_mut().zip(positions.iter()) {
                        *lane = f32::from(position < length);
                    }
                }
                return Ok(());
            }
            Self::SameGroup { batch, len } => {
                let (ids, tail) = bytes.as_chunks::<8>();
                if !tail.is_empty() || ids.len() != batch * len || dst.len() != ids.len() {
                    return Err(error("invalid pairwise label mask binding"));
                }
                // Assign each distinct INT64 label an exactly representable
                // code in [-2048,2047]. Equality is local to a batch row.
                let mut codes = HashMap::with_capacity(len.min(16));
                for (labels, row) in ids.chunks_exact(len).zip(dst.chunks_exact_mut(len)) {
                    codes.clear();
                    for (label, out) in labels.iter().zip(row) {
                        let next = codes.len() as f32 - 2048.;
                        *out = *codes.entry(*label).or_insert(next);
                    }
                }
                return Ok(());
            }
            Self::Prefix {
                rows,
                width,
                columns,
                ref lengths,
            } => {
                let (data, tail) = bytes.as_chunks::<4>();
                if !tail.is_empty() || data.len() != rows * width || dst.len() != rows * columns {
                    return Err(error("prefix mask surface size mismatch"));
                }
                for (src, row) in data.chunks_exact(width).zip(dst.chunks_exact_mut(columns)) {
                    let index = mask_length(src)
                        .and_then(|length| nxrt_ir::try_resolve_axis(length, lengths.len()))
                        .ok_or_else(|| error("mask sum outside Gather table"))?;
                    let (visible, hidden) = row.split_at_mut(lengths[index]);
                    visible.fill(1.);
                    hidden.fill(0.);
                }
                return Ok(());
            }
            Self::Below { index, threshold } => {
                let (data, tail) = bytes.as_chunks::<4>();
                let (Some(&v), [out]) = (data.get(index), dst) else {
                    return Err(error("invalid scalar mask binding"));
                };
                if !tail.is_empty() {
                    return Err(error("invalid FP32 input"));
                }
                *out = f32::from(f32::from_ne_bytes(v) < threshold);
                return Ok(());
            }
            Self::Nonzero {
                shape,
                width,
                left,
                fill,
                ..
            } => (shape, width, left, fill),
        };
        let size = self.dtype().byte_size();
        if dst.len() != rows * total || bytes.len() != rows * width * size {
            return Err(error("mask surface size mismatch"));
        }
        for (out, row) in dst
            .chunks_exact_mut(total)
            .zip(bytes.chunks_exact(width * size))
        {
            let (prefix, rest) = out.split_at_mut(left);
            let (data, suffix) = rest.split_at_mut(width);
            prefix.fill(f32::from(fill));
            suffix.fill(f32::from(fill));
            for (lane, b) in data.iter_mut().zip(row.chunks_exact(size)) {
                *lane = f32::from(if size == 1 {
                    b[0] != 0
                } else {
                    f32::from_ne_bytes(b.try_into().unwrap()) != 0.
                });
            }
        }
        Ok(())
    }
}

fn mask_length(row: &[[u8; 4]]) -> Option<i64> {
    let sum = row.iter().map(|&v| f32::from_ne_bytes(v)).sum::<f32>();
    // The upper bound of the signed integer range is exclusive.
    let min = i64::MIN as f32;
    (min..-min).contains(&sum).then_some(sum as i64)
}

fn private_index(g: &Graph, v: ValueId, shape: [usize; 2]) -> bool {
    g.value(v).dtype() == DataType::Int64
        && !g.value(v).is_graph_output()
        && g.uses(v).len() == 1
        && dims(g, v).ok().as_deref() == Some(&shape)
}

// Exact Cast(ReduceSum(feed, last axis)) feeding one integer consumer.
fn row_sum(g: &Source, index: ValueId) -> Option<(usize, usize, usize)> {
    let cast = producer(g, index, "Cast").ok()?;
    let total = input(cast, 0).ok()?;
    let sum = producer(g, total, "ReduceSum").ok()?;
    let [Some(src), Some(axis)] = *sum.inputs() else {
        return None;
    };
    let [rows, width] = dims(g, src).ok()?[..] else {
        return None;
    };
    let slot = g.inputs().iter().position(|&v| v == src)?;
    if !casts_to(cast, DataType::Int64)
        || !sum.attributes.is_empty()
        || dims(g, axis).ok()? != [1]
        || !matches!(ints(g, axis).ok()?.as_slice(), [1] | [-1])
        || g.value(src).dtype() != DataType::Float32
        || g.value(total).dtype() != DataType::Float32
        || dims(g, total).ok()? != [rows, 1]
        || !private_index(g, index, [rows, 1])
    {
        return None;
    }
    Some((slot, rows, width))
}

#[derive(Clone)]
pub(crate) struct Offsets {
    pub(super) batch: usize,
    pub(super) columns: std::sync::Arc<[i64]>,
    rows: usize,
    hidden: i64,
}

impl Offsets {
    // Where(mask, positions - row_sum(mask), hidden) shared by Gather tables.
    pub(super) fn detect(
        g: &Source,
        n: &Node,
        captured: &mut HashSet<ValueId>,
    ) -> Option<(ValueId, (usize, Self))> {
        if n.op_type != "Where" || !n.attributes.is_empty() {
            return None;
        }
        let ([Some(pred), Some(indices), Some(fill)], [Some(out)]) = (n.inputs(), n.outputs())
        else {
            return None;
        };
        let rows = movement::index_rows(g, *out)?;
        let sub = producer(g, *indices, "Sub").ok()?;
        let [Some(base), Some(index)] = *sub.inputs() else {
            return None;
        };
        let (slot, batch, width) = row_sum(g, index)?;
        let cast = producer(g, *pred, "Cast").ok()?;
        if !sub.attributes.is_empty()
            || !private_index(g, *indices, [batch, width])
            || !casts_to(cast, DataType::Bool)
            || input(cast, 0).ok()? != g.inputs()[slot]
            || g.value(*pred).dtype() != DataType::Bool
            || dims(g, *pred).ok()? != [batch, width]
            || dims(g, *out).ok()? != [batch, width]
            || dims(g, base).ok()? != [width]
            || !dims(g, *fill).ok()?.is_empty()
        {
            return None;
        }
        let hidden = *ints(g, *fill).ok()?.first()?;
        let columns = integer_positions(g, base)?;
        captured.extend([index, *indices, *out]);
        Some((
            *out,
            (
                slot,
                Self {
                    batch,
                    columns,
                    rows,
                    hidden,
                },
            ),
        ))
    }

    // The converter visits logical lanes in order, skipping surface padding.
    // A failed conversion returns before the surface can be submitted.
    pub(crate) fn write(&self, bytes: &[u8], buf: &ane::TensorData) -> nxrt_ep_api::Result<()> {
        let (src, rest) = bytes.as_chunks::<4>();
        let width = self.columns.len();
        if !rest.is_empty() || src.len() != self.batch * width {
            return Err(error("offset mask size mismatch"));
        }
        let mut i = 0;
        let mut length = None;
        let mut invalid = false;
        buf.write_u16_from(src, |&lane| {
            let column = i % width;
            if column == 0 {
                length = mask_length(&src[i..i + width]);
                invalid |= length.is_none();
            }
            i += 1;
            let index = if f32::from_ne_bytes(lane) == 0. {
                Some(self.hidden)
            } else {
                length.and_then(|n| self.columns[column].checked_sub(n))
            };
            match index.and_then(|v| nxrt_ir::try_resolve_axis(v, self.rows)) {
                Some(row) => row as u16,
                None => {
                    invalid = true;
                    0
                }
            }
        })
        .map_err(error)?;
        if invalid {
            return Err(error("invalid mask sum or offset outside Gather table"));
        }
        Ok(())
    }
}

// Cast -> exclusive CumSum -> insert singleton -> add batch offsets.
// Keep integer arithmetic on the original feed. Only normalized destinations
// cross the surface, so no update tensor has to leave the device.
#[derive(Clone)]
pub(crate) struct PrefixRows {
    width: usize,
    batch: usize,
}

impl PrefixRows {
    pub(super) fn detect(
        g: &Source,
        n: &Node,
        captured: &mut HashSet<ValueId>,
    ) -> Option<(ValueId, (usize, Self))> {
        if n.op_type != "ScatterND"
            || n.attributes.len() != 1
            || n.attr("reduction")?.as_str() != Some("add")
        {
            return None;
        }
        let ([Some(base), Some(ids), Some(updates)], [Some(out)]) = (n.inputs(), n.outputs())
        else {
            return None;
        };
        let [rows, channels] = dims(g, *out).ok()?[..] else {
            return None;
        };

        // Include the extra zero row in the native Gather domain.
        if rows == 0
            || rows >= movement::MAX_GATHER_ROWS
            || dims(g, *updates).ok()? != [rows, channels]
            || !(1..=16384).contains(&channels)
            || !private_index(g, *ids, [rows, 1])
            || dims(g, *base).ok()? != [rows, channels]
            || [*out, *base, *updates]
                .iter()
                .any(|&id| g.value(id).dtype() != DataType::Float32)
        {
            return None;
        }
        let zero = producer(g, *base, "ConstantOfShape").ok()?;
        if !zero.attributes.is_empty()
            || zero.inputs().len() != 1
            || ints(g, input(zero, 0).ok()?).ok()? != [rows as i64, channels as i64]
        {
            return None;
        }
        let view = producer(g, *ids, "Reshape").ok()?;
        let index = input(view, 0).ok()?;
        let add = producer(g, index, "Add").ok()?;
        let [Some(mut sums), Some(mut offsets)] = *add.inputs() else {
            return None;
        };
        if producer(g, sums, "Unsqueeze").is_err() {
            std::mem::swap(&mut sums, &mut offsets);
        }
        let prefix = unsqueezed_source(g, sums)?;
        let sum = producer(g, prefix, "CumSum").ok()?;
        let [Some(cast), Some(axis)] = *sum.inputs() else {
            return None;
        };
        let conv = producer(g, cast, "Cast").ok()?;
        let src = input(conv, 0).ok()?;
        let feed = bool_source(g, src)?;
        let slot = g.inputs().iter().position(|&x| x == feed)?;
        let [batch, width] = dims(g, src).ok()?[..] else {
            return None;
        };
        if batch.checked_mul(width)? != rows
            || !casts_to(conv, DataType::Int64)
            || g.value(src).dtype() != DataType::Float32
            || !private_index(g, cast, [batch, width])
            || !private_index(g, prefix, [batch, width])
            || sum.attributes.len() != 1
            || sum.attr("exclusive")?.as_int() != Some(1)
            || !dims(g, axis).ok()?.is_empty()
            || !matches!(ints(g, axis).ok()?.as_slice(), [1] | [-1])
            || !add.attributes.is_empty()
            || dims(g, index).ok()? != [batch, 1, width]
            || dims(g, sums).ok()? != [batch, 1, width]
            || dims(g, offsets).ok()? != [batch, 1, 1]
            || !view.attributes.is_empty()
            || view.inputs().len() != 2
        {
            return None;
        }
        let base_view = producer(g, offsets, "Reshape").ok()?;
        let starts = input(base_view, 0).ok()?;
        let private = [index, sums, offsets, starts];
        if !base_view.attributes.is_empty()
            || base_view.inputs().len() != 2
            || dims(g, starts).ok()? != [batch]
            || !private.iter().all(|&id| {
                g.value(id).dtype() == DataType::Int64
                    && !g.value(id).is_graph_output()
                    && g.uses(id).len() == 1
            })
        {
            return None;
        }
        if let Ok(range) = producer(g, starts, "Range") {
            if range.inputs().len() != 3 || !range.attributes.is_empty() {
                return None;
            }
            let scalar = |i| {
                let v = input(range, i).ok()?;
                if !dims(g, v).ok()?.is_empty() {
                    return None;
                }
                ints(g, v).ok()?.first().copied()
            };
            let (start, end, step) = (scalar(0)?, scalar(1)?, scalar(2)?);
            if (start, end, step) != (0, rows as i64, width as i64) {
                return None;
            }
        } else if !integer_positions(g, starts)?
            .iter()
            .copied()
            .eq((0..batch).map(|i| (i * width) as i64))
        {
            return None;
        }
        captured.extend(private);
        captured.extend([cast, prefix, *ids]);
        Some((*out, (slot, Self { width, batch })))
    }

    pub(super) fn levels(&self) -> usize {
        self.width.next_power_of_two().ilog2() as usize
    }

    // Equal destinations form contiguous segments. Each level doubles the
    // suffix summed at each position. The final gather takes segment ends.
    pub(crate) fn write(
        &self,
        level: usize,
        bytes: &[u8],
        buf: &ane::TensorData,
    ) -> nxrt_ep_api::Result<()> {
        let rows = self.batch * self.width;
        if bytes.len() != rows {
            return Err(error("invalid prefix row surface"));
        }
        buf.write_u16_from(bytes, self.selector(level, bytes))
            .map_err(error)
    }

    // write_u16_from visits the logical lanes in order, skipping surface padding.
    pub(super) fn selector<'a>(
        &'a self,
        level: usize,
        bytes: &'a [u8],
    ) -> impl FnMut(&u8) -> u16 + 'a {
        let rows = bytes.len();
        let mut cursor = 0;
        let mut row = 0;
        let stride = 1 << level;
        let final_level = level == self.levels();
        move |&mark| {
            let i = row;
            row += 1;
            if i % self.width == 0 {
                cursor = i;
            }
            if final_level {
                let end = i - i % self.width + self.width;
                if cursor == end {
                    return rows as u16;
                }
                while cursor + 1 < end && bytes[cursor] == 0 {
                    cursor += 1;
                }
                cursor += 1;
                (cursor - 1) as u16
            } else {
                let index = if i - cursor >= stride {
                    i - stride
                } else {
                    rows
                };
                if mark != 0 {
                    cursor = row;
                }
                index as u16
            }
        }
    }

    pub(super) fn bind(&self, b: &Builder, updates: &Tensor) -> Result<(Vec<Tensor>, Tensor)> {
        let [rows, channels] = updates.shape()[..] else {
            return Err("expected matrix updates".into());
        };
        if rows != self.batch * self.width {
            return Err("inconsistent ScatterND row count".into());
        }
        // Slicing a single UInt16 surface before Gather can silently return
        // zero on device. Give each level its own compact index surface.
        let mut ports = Vec::with_capacity(self.levels() + 1);
        let zero = b.constant(&vec![0f32; channels], [channels, 1])?;
        let mut x = b.transpose(updates, [1, 0])?;
        for level in 0..=self.levels() {
            let ids = b.placeholder([rows], ane::DataType::UInt16)?;
            ports.push(ids);
            let padded = b.concat(&[&x, &zero], 1, false)?;
            let add = b.gather(&padded, &ids, 1)?;
            x = if level == self.levels() {
                add
            } else {
                b.addition(&x, &add)?
            };
        }
        Ok((ports, b.transpose(&x, [1, 0])?))
    }
}
