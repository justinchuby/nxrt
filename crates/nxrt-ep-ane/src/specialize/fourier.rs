//! Preserve phase precision for singleton Fourier features. Rounding the
//! coordinate or frequency before multiplication changes the angle itself.
use super::*;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Fourier {
    frequencies: Arc<[f32]>,
    sin_first: bool,
}

impl Fourier {
    pub(super) fn detect(g: &Source, n: &Node, out: ValueId) -> Option<(usize, Self)> {
        if n.op_type != "Concat" || g.outputs().contains(&out) {
            return None;
        }
        let [Some(a), Some(b)] = n.inputs() else {
            return None;
        };
        let [1, width] = dims(g, out).ok()?[..] else {
            return None;
        };
        // Bound work on the host to one untiled input row.
        if width > 16384 || nxrt_ir::try_resolve_axis(n.attr("axis")?.as_int()?, 2) != Some(1) {
            return None;
        }
        let producer = |v| g.value(v).producer().map(|id| g.node(id));
        let left = producer(*a)?;
        let right = producer(*b)?;
        let sin_first = match (left.op_type.as_str(), right.op_type.as_str()) {
            ("Sin", "Cos") => true,
            ("Cos", "Sin") => false,
            _ => return None,
        };
        let phase = input(left, 0).ok()?;
        let mul = producer(phase)?;
        if input(right, 0).ok()? != phase || mul.op_type != "Mul" || mul.inputs().len() != 2 {
            return None;
        }
        let mut x = input(mul, 0).ok()?;
        let mut w = input(mul, 1).ok()?;
        if g.is_constant_initializer(x) {
            std::mem::swap(&mut x, &mut w);
        }
        let frequencies = floats(g, w).ok()?;
        if frequencies.len() * 2 != width {
            return None;
        }
        // The normal lowering has already checked shape metadata and casts.
        // Only walk views that preserve exactly one scalar.
        while dims(g, x).ok()?.iter().all(|&d| d == 1) {
            if let Some(slot) = g.inputs().iter().position(|&v| v == x) {
                return Some((
                    slot,
                    Self {
                        frequencies: frequencies.into(),
                        sin_first,
                    },
                ));
            }
            let node = producer(x)?;
            if !matches!(
                node.op_type.as_str(),
                "Cast" | "Reshape" | "Unsqueeze" | "Expand" | "Identity"
            ) {
                return None;
            }
            x = input(node, 0).ok()?;
        }
        None
    }

    pub(crate) fn write(&self, coordinate: f32, dst: &mut [f32]) {
        let (a, b) = dst.split_at_mut(self.frequencies.len());
        let (sin, cos) = if self.sin_first { (a, b) } else { (b, a) };
        for ((s, c), &frequency) in sin.iter_mut().zip(cos).zip(self.frequencies.iter()) {
            (*s, *c) = (coordinate * frequency).sin_cos();
        }
    }
}
