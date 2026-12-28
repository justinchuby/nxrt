//! Pack predicates directly into mask surfaces before FP16 narrowing.
use super::*;

#[derive(Clone)]
pub(crate) enum Visibility {
    Below {
        index: usize,
        threshold: f32,
    },
    Nonzero {
        shape: [usize; 2],
        width: usize,
        left: usize,
        fill: bool,
    },
}

impl Visibility {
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

    pub(super) fn detect(g: &Source, n: &Node) -> Option<(ValueId, (usize, Self))> {
        if n.op_type == "Less" {
            return Self::below(g, n);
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
        let [rows, total]: [usize; 2] = dims(g, *out).ok()?.try_into().ok()?;
        if dims(g, x).ok()? != [rows, total] {
            return None;
        }
        let (src, left, right, fill) = if let Some(id) = g.value(x).producer() {
            let pad = g.node(id);
            let ([0, 0, left, right], fill) = movement::constant_padding(g, pad).ok()? else {
                return None;
            };
            (pad.inputs()[0]?, left, right, fill != 0.)
        } else {
            (x, 0, 0, false)
        };
        let slot = g.inputs().iter().position(|&v| v == src)?;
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
                    shape: [rows, total],
                    width,
                    left,
                    fill,
                },
            ),
        ))
    }

    pub(crate) fn write(&self, bytes: &[u8], dst: &mut [f32]) -> nxrt_ep_api::Result<()> {
        let ([rows, total], width, left, fill) = match *self {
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
            } => (shape, width, left, fill),
        };
        if dst.len() != rows * total || bytes.len() != rows * width * 4 {
            return Err(error("mask surface size mismatch"));
        }
        for (out, row) in dst
            .chunks_exact_mut(total)
            .zip(bytes.chunks_exact(width * 4))
        {
            let (prefix, rest) = out.split_at_mut(left);
            let (data, suffix) = rest.split_at_mut(width);
            prefix.fill(f32::from(fill));
            suffix.fill(f32::from(fill));
            for (lane, b) in data.iter_mut().zip(row.chunks_exact(4)) {
                *lane = f32::from(f32::from_ne_bytes(b.try_into().unwrap()) != 0.);
            }
        }
        Ok(())
    }
}
