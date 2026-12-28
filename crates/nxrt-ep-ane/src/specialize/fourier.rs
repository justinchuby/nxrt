//! Preserve phase precision for batched Fourier features. Rounding the
//! coordinate or frequency before multiplication changes the angle itself.
use super::*;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Fourier {
    frequencies: Arc<[f32]>,
    sin_first: bool,
    coordinate_scale: Option<f32>,
    phase_scale: Option<f32>,
    pub(crate) fixed_features: Vec<f32>,
    pub(crate) subtract: Option<usize>,
}

// Read a product with an immutable factor on either side.
fn product(g: &Source, id: ValueId) -> Option<(ValueId, ValueId)> {
    let n = g.node(g.value(id).producer()?);
    let [Some(x), Some(w)] = *n.inputs() else {
        return None;
    };
    if n.op_type != "Mul" {
        return None;
    }
    if g.is_constant_initializer(w) {
        Some((x, w))
    } else if g.is_constant_initializer(x) {
        Some((w, x))
    } else {
        None
    }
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
        if input(right, 0).ok()? != phase {
            return None;
        }
        let (mut x, mut w) = product(g, phase)?;
        // A final scalar scales the phase after the frequency product.
        // Moving it to the coordinate changes the FP32 rounding point.
        let phase_scale = if width > 2
            && let Ok(scale) = scalar_float(g, w)
        {
            if g.value(x).dtype() != DataType::Float32
                || g.value(phase).dtype() != DataType::Float32
            {
                return None;
            }
            (x, w) = product(g, x)?;
            Some(scale)
        } else {
            None
        };
        let frequencies = floats(g, w).ok()?;
        if frequencies.len() * 2 != width || dims(g, x).ok()? != [rows, 1] && rows != 1 {
            return None;
        }
        // The normal lowering has already checked shape metadata and casts.
        // A timestep may be scaled before the frequency bank. Preserve
        // both FP32 multiplications in their original order.
        let mut suffix: &[f32] = &[];
        let mut coordinate_scale = None;
        let mut subtract = None;
        while dims(g, x)
            .ok()?
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))?
            == rows - suffix.len()
        {
            if let Some(slot) = g.inputs().iter().position(|&v| v == x) {
                let mut result = Self {
                    frequencies: frequencies.into(),
                    sin_first,
                    coordinate_scale,
                    phase_scale,
                    subtract,
                    fixed_features: Vec::new(),
                };
                let mut features = vec![0.; width * suffix.len()];
                for (&coordinate, row) in suffix.iter().zip(features.chunks_exact_mut(width)) {
                    result.write_scaled(coordinate, row);
                }
                result.fixed_features = features;
                return Some((slot, result));
            }
            let node = producer(x)?;
            // An intervening nonzero test changes the coordinate, even
            // when a later Cast restores its original floating type.
            if node.op_type == "Cast" && casts_to(node, DataType::Bool) {
                return None;
            }
            // Appended reference coordinates bypass the scale on the live
            // branch. Precompute their rows once to avoid an ANE concat.
            if node.op_type == "Concat"
                && suffix.is_empty()
                && coordinate_scale.is_none()
                && let [Some(live), Some(fixed)] = *node.inputs()
                && movement::axis(node, 1).ok()? == 0
                && dims(g, x).ok()? == [rows]
                && dims(g, live).ok()?.len() == 1
                && dims(g, fixed).ok()?.len() == 1
                && g.value(live).dtype() == DataType::Float32
            {
                suffix = floats(g, fixed).ok()?;
                if suffix.len() >= rows {
                    return None;
                }
                x = live;
                continue;
            }
            if coordinate_scale.is_none()
                && let Some((value, scale)) = product(g, x)
                && [value, scale, x]
                    .iter()
                    .all(|&v| g.value(v).dtype() == DataType::Float32)
            {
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
        self.write_scaled(coordinate, dst);
    }

    fn write_scaled(&self, coordinate: f32, dst: &mut [f32]) {
        let (a, b) = dst.split_at_mut(self.frequencies.len());
        let (sin, cos) = if self.sin_first { (a, b) } else { (b, a) };
        for ((s, c), &frequency) in sin.iter_mut().zip(cos).zip(self.frequencies.iter()) {
            let phase = coordinate * frequency;
            (*s, *c) = self
                .phase_scale
                .map_or(phase, |scale| phase * scale)
                .sin_cos();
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
    if dims(g, phase).ok()? != shape {
        return None;
    }
    let (x, w) = product(g, phase)?;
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
