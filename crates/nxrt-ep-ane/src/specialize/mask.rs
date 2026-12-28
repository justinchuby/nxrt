//! Evaluate an explicit nonzero test while writing a rank-two mask feed.
//! Casting after FP16 narrowing would hide small nonzero FP32 values.
use super::*;

#[derive(Clone)]
pub(crate) struct Visibility {
    pub(super) shape: [usize; 2],
    width: usize,
    left: usize,
    fill: bool,
}

impl Visibility {
    pub(super) fn detect(g: &Source, n: &Node) -> Option<(ValueId, (usize, Self))> {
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
            if pad.op_type != "Pad"
                || !(2..=3).contains(&pad.inputs().len())
                || !pad
                    .attributes
                    .iter()
                    .all(|(k, v)| k == "mode" && v.as_str() == Some("constant"))
            {
                return None;
            }
            let [0, l, 0, r]: [i64; 4] = ints(g, pad.inputs()[1]?).ok()?.try_into().ok()? else {
                return None;
            };
            let fill = if pad.inputs().len() == 3 {
                scalar_float(g, pad.inputs()[2]?).ok()? != 0.
            } else {
                false
            };
            (
                pad.inputs()[0]?,
                usize::try_from(l).ok()?,
                usize::try_from(r).ok()?,
                fill,
            )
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
                Self {
                    shape: [rows, total],
                    width,
                    left,
                    fill,
                },
            ),
        ))
    }

    pub(crate) fn write(&self, bytes: &[u8], dst: &mut [f32]) -> nxrt_ep_api::Result<()> {
        let [rows, total] = self.shape;
        if dst.len() != rows * total || bytes.len() != rows * self.width * 4 {
            return Err(error("mask surface size mismatch"));
        }
        for (out, row) in dst
            .chunks_exact_mut(total)
            .zip(bytes.chunks_exact(self.width * 4))
        {
            let (prefix, rest) = out.split_at_mut(self.left);
            let (data, suffix) = rest.split_at_mut(self.width);
            prefix.fill(f32::from(self.fill));
            suffix.fill(f32::from(self.fill));
            for (lane, b) in data.iter_mut().zip(row.chunks_exact(4)) {
                *lane = f32::from(f32::from_ne_bytes(b.try_into().unwrap()) != 0.);
            }
        }
        Ok(())
    }
}
