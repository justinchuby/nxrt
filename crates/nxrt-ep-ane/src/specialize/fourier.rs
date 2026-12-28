//! Preserve phase precision for batched Fourier features. Rounding the
//! coordinate or frequency before multiplication changes the angle itself.
use super::*;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Fourier {
    frequencies: Arc<[f32]>,
    sin_first: bool,
    coordinate_scale: Option<f32>,
    pub(crate) subtract: Option<usize>,
}

impl Fourier {
    pub(super) fn detect(g: &Source, n: &Node, out: ValueId) -> Option<(usize, Self)> {
        if n.op_type != "Concat" || g.outputs().contains(&out) {
            return None;
        }
        let [Some(a), Some(b)] = n.inputs() else {
            return None;
        };
        let [rows, width] = dims(g, out).ok()?[..] else {
            return None;
        };
        // Bound work on the host to a small untiled coordinate bank.
        if rows == 0
            || width == 0
            || rows.checked_mul(width)? > 16384
            || nxrt_ir::try_resolve_axis(n.attr("axis")?.as_int()?, 2) != Some(1)
        {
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
        if frequencies.len() * 2 != width || dims(g, x).ok()? != [rows, 1] && rows != 1 {
            return None;
        }
        // The normal lowering has already checked shape metadata and casts.
        // A timestep may be scaled before the frequency bank. Preserve
        // both FP32 multiplications in their original order.
        let mut coordinate_scale = None;
        let mut subtract = None;
        while dims(g, x)
            .ok()?
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))?
            == rows
        {
            if let Some(slot) = g.inputs().iter().position(|&v| v == x) {
                return Some((
                    slot,
                    Self {
                        frequencies: frequencies.into(),
                        sin_first,
                        coordinate_scale,
                        subtract,
                    },
                ));
            }
            let node = producer(x)?;
            // An intervening nonzero test changes the coordinate, even
            // when a later Cast restores its original floating type.
            if node.op_type == "Cast" && casts_to(node, DataType::Bool) {
                return None;
            }
            if node.op_type == "Mul"
                && coordinate_scale.is_none()
                && let [Some(a), Some(b)] = *node.inputs()
                && [a, b, x]
                    .iter()
                    .all(|&v| g.value(v).dtype() == DataType::Float32)
            {
                let (value, scale) = if g.is_constant_initializer(a) {
                    (b, a)
                } else {
                    (a, b)
                };
                coordinate_scale = Some(scalar_float(g, scale).ok()?);
                x = value;
                continue;
            }
            // Preserve a difference of two input coordinates before scaling.
            if node.op_type == "Sub"
                && let [Some(a), Some(b)] = *node.inputs()
                && g.inputs().contains(&a)
                && g.value(a).dtype() == DataType::Float32
                && g.value(b).dtype() == DataType::Float32
                && dims(g, a).ok()? == dims(g, b).ok()?
            {
                subtract = Some(g.inputs().iter().position(|&v| v == b)?);
                x = a;
                continue;
            }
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
        let coordinate = self
            .coordinate_scale
            .map_or(coordinate, |scale| coordinate * scale);
        let (a, b) = dst.split_at_mut(self.frequencies.len());
        let (sin, cos) = if self.sin_first { (a, b) } else { (b, a) };
        for ((s, c), &frequency) in sin.iter_mut().zip(cos).zip(self.frequencies.iter()) {
            (*s, *c) = (coordinate * frequency).sin_cos();
        }
    }
}

// A large position or a rounded frequency can shift an angle by multiple
// radians. Evaluate small immutable outer products before packing the table.
// Ordinary lowering has already validated the reshapes and broadcast.
pub(super) fn fixed(g: &Source, b: &Builder, n: &Node, out: ValueId) -> Option<Result<Tensor>> {
    if !matches!(n.op_type.as_str(), "Sin" | "Cos") {
        return None;
    }
    let shape = dims(g, out).ok()?;
    let [rows, columns] = shape[..] else {
        return None;
    };
    if rows.checked_mul(columns)? > 65536 {
        return None;
    }
    let phase = input(n, 0).ok()?;
    let mul = g.node(g.value(phase).producer()?);
    if mul.op_type != "Mul" || mul.inputs().len() != 2 || dims(g, phase).ok()? != shape {
        return None;
    }
    let mut x = input(mul, 0).ok()?;
    let mut w = input(mul, 1).ok()?;
    if g.is_constant_initializer(x) {
        std::mem::swap(&mut x, &mut w);
    }
    let view = g.node(g.value(x).producer()?);
    if !matches!(view.op_type.as_str(), "Unsqueeze" | "Reshape") || dims(g, x).ok()? != [rows, 1] {
        return None;
    }
    let coords = floats(g, input(view, 0).ok()?).ok()?;
    let freq = floats(g, w).ok()?;
    if coords.len() != rows
        || freq.len() != columns
        || !matches!(dims(g, w).ok()?.as_slice(), [_] | [1, _])
    {
        return None;
    }
    let trig = if n.op_type == "Sin" {
        f32::sin
    } else {
        f32::cos
    };
    Some(embed(
        b,
        &shape,
        coords
            .iter()
            .flat_map(|&p| freq.iter().map(move |&f| trig(p * f))),
    ))
}
