//! Preserve phase precision for batched Fourier features. Rounding the
//! coordinate or frequency before multiplication changes the angle itself.
use super::*;
use std::borrow::Cow;
use std::sync::Arc;

// Bound FP32 feature synthesis and surface size per coordinate feed.
const MAX_FEATURES: usize = 16_384;
// Keep each slice on a whole row and cap a tiled FP32 surface at 4 MiB.
const TILE: usize = 128;
const MAX_TILED_FEATURES: usize = 1 << 20;

#[derive(Clone)]
pub(crate) struct Fourier {
    frequencies: Arc<[f32]>,
    sin_first: bool,
    truncate_input: bool,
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
            || rows.checked_mul(width)? > MAX_FEATURES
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
        let mut suffix: Cow<[f32]> = Cow::Borrowed(&[]);
        let mut coordinate_scale = None;
        let mut subtract = None;
        let mut truncate_input = false;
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
                    truncate_input,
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
            // An intervening nonzero test or narrowing changes the coordinate, even
            // when a later Cast restores its original floating type.
            if node.op_type == "Cast" && !casts_to_fp32(node) {
                truncating_feed(g, node)?;
                truncate_input = true;
            }
            // Appended reference coordinates bypass the scale on the live
            // branch. Precompute their rows once to avoid an ANE concat.
            if matches!(node.op_type.as_str(), "Concat" | "Pad")
                && suffix.is_empty()
                && coordinate_scale.is_none()
                && dims(g, x).ok()? == [rows]
            {
                let live = input(node, 0).ok()?;
                if dims(g, live).ok()?.len() != 1 || g.value(live).dtype() != DataType::Float32 {
                    return None;
                }
                suffix = if node.op_type == "Pad" {
                    let ([0, 0, 0, count], fill) = movement::constant_padding(g, node).ok()? else {
                        return None;
                    };
                    Cow::Owned(vec![fill; count])
                } else {
                    let [Some(_), Some(fixed)] = *node.inputs() else {
                        return None;
                    };
                    if movement::axis(node, 1).ok()? != 0 || dims(g, fixed).ok()?.len() != 1 {
                        return None;
                    }
                    Cow::Borrowed(floats(g, fixed).ok()?)
                };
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
        let coordinate = if self.truncate_input {
            truncate(coordinate)
        } else {
            coordinate
        };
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

// Coordinate banks interleave axes inside each frequency. Narrowing a
// normalized coordinate or its frequency can shift the phase by radians.
#[derive(Clone)]
struct CoordinateBank {
    source_axes: usize,
    shape: [usize; 3],
    divisors: Arc<[f32]>,
    frequencies: Arc<[f32]>,
    multiplier: f32,
    offset: f32,
}

impl CoordinateBank {
    // Build candidate views only. Ordinary lowering must validate the
    // complete path before substituting a feature output.
    fn detect(g: &Source, n: &Node, out: ValueId) -> Option<(usize, Self)> {
        let shape: [usize; 3] = dims(g, out).ok()?.try_into().ok()?;
        let [batch, tokens, width] = shape;
        if g.value(out).is_graph_output()
            || nxrt_ir::checked_numel(&shape)? > MAX_TILED_FEATURES / 2
        {
            return None;
        }
        let mut phase = input(n, 0).ok()?;
        let mut padding = 0;
        if let Ok(pad) = producer(g, phase, "Pad") {
            let [Some(x), Some(pads)] = *pad.inputs() else {
                return None;
            };
            let [0, 0, left, 0, 0, 0] = ints(g, pads).ok()?[..] else {
                return None;
            };
            if !pad.attributes.is_empty() {
                return None;
            }
            padding = usize::try_from(left).ok()?;
            phase = x;
        }
        let expanded = input(producer(g, phase, "Reshape").ok()?, 0).ok()?;
        let (axis_values, bank) = product(g, expanded)?;
        let frequencies = floats(g, bank).ok()?;
        let unsqueeze = producer(g, axis_values, "Unsqueeze").ok()?;
        let sub = producer(g, input(unsqueeze, 0).ok()?, "Sub").ok()?;
        let offset = scalar_float(g, input(sub, 1).ok()?).ok()?;
        let (transposed, factor) = product(g, input(sub, 0).ok()?)?;
        let multiplier = scalar_float(g, factor).ok()?;
        let transpose = producer(g, transposed, "Transpose").ok()?;
        if transpose.attr("perm")?.as_ints()? != [0, 2, 1] {
            return None;
        }
        let div = producer(g, input(transpose, 0).ok()?, "Div").ok()?;
        let mut coords = input(div, 0).ok()?;
        let base = input(div, 1).ok()?;
        let divisors = floats(g, base).ok()?;
        let axes = divisors.len();
        let count = frequencies.len();
        if axes.checked_mul(count)?.checked_add(padding)? != width
            || dims(g, coords).ok()? != [batch, axes, tokens]
            || dims(g, base).ok()? != [1, axes, 1]
            || dims(g, axis_values).ok()? != [batch, tokens, 1, axes]
            || dims(g, bank).ok()? != [count, 1]
            || dims(g, expanded).ok()? != [batch, tokens, count, axes]
            || divisors.iter().any(|&x| x == 0. || !x.is_finite())
            || !multiplier.is_finite()
            || !offset.is_finite()
            || !frequencies.iter().all(|x| x.is_finite())
        {
            return None;
        }
        // A shared coordinate feed may also supply only its leading axes.
        if let Ok(slice) = producer(g, coords, "Slice") {
            let [Some(src), Some(start), Some(end), Some(axis)] = *slice.inputs() else {
                return None;
            };
            if ints(g, start).ok()? != [0]
                || ints(g, end).ok()? != [axes as i64]
                || ints(g, axis).ok()? != [1]
            {
                return None;
            }
            coords = src;
        }
        let [b, source_axes, t] = dims(g, coords).ok()?[..] else {
            return None;
        };
        if (b, t) != (batch, tokens)
            || source_axes < axes
            || g.value(coords).dtype() != DataType::Float32
        {
            return None;
        }
        let slot = g.inputs().iter().position(|&v| v == coords)?;
        Some((
            slot,
            Self {
                source_axes,
                shape,
                divisors: divisors.into(),
                frequencies: frequencies.into(),
                multiplier,
                offset,
            },
        ))
    }

    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn write(&self, bytes: &[u8], dst: &mut [f32]) -> nxrt_ep_api::Result<()> {
        let [batch, tokens, width] = self.shape;
        let (values, rest) = bytes.as_chunks::<4>();
        if !rest.is_empty()
            || values.len() != batch * self.source_axes * tokens
            || dst.len() != 2 * self.len()
        {
            return Err(error("coordinate bank surface size mismatch"));
        }
        let axes = self.divisors.len();
        let padding = width - axes * self.frequencies.len();
        let (sin, cos) = dst.split_at_mut(self.len());
        let mut previous: Option<(&[f32], &[f32])> = None;
        for (i, (s, c)) in sin
            .chunks_exact_mut(width)
            .zip(cos.chunks_exact_mut(width))
            .enumerate()
        {
            s[..padding].fill(0.);
            c[..padding].fill(1.);
            let start = i / tokens * self.source_axes * tokens + i % tokens;
            for (axis, divisor) in self.divisors.iter().enumerate() {
                // Spatial and temporal axes often stay fixed across a scanline.
                // Compare bits so opposite signed zeros still take separate paths.
                let pos = start + axis * tokens;
                if let Some((last_s, last_c)) = previous
                    && i % tokens != 0
                    && values[pos] == values[pos - 1]
                {
                    for j in 0..self.frequencies.len() {
                        let lane = padding + j * axes + axis;
                        s[lane] = last_s[lane];
                        c[lane] = last_c[lane];
                    }
                    continue;
                }
                let x = f32::from_ne_bytes(values[pos]);
                let value = x / divisor * self.multiplier - self.offset;
                for (j, f) in self.frequencies.iter().enumerate() {
                    let lane = padding + j * axes + axis;
                    (s[lane], c[lane]) = (value * f).sin_cos();
                }
            }
            previous = Some((s, c));
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct Coordinates(Vec<CoordinateBank>);

impl Coordinates {
    // Share one dense surface across all paired rotations on a feed.
    pub(super) fn bind(
        g: &Source,
        order: &[nxrt_ir::NodeId],
        live: &HashSet<ValueId>,
        b: &Builder,
        inputs: &mut HashMap<Tensor, (usize, Option<Transform>)>,
    ) -> Result<HashMap<ValueId, Tensor>> {
        let mut groups = std::collections::BTreeMap::new();
        for &id in order {
            let n = g.node(id);
            if n.op_type != "Cos" {
                continue;
            }
            let [Some(cos)] = *n.outputs() else {
                continue;
            };
            if !live.contains(&cos) {
                continue;
            }
            let phase = input(n, 0)?;
            let uses = g.uses(phase);
            if uses.len() != 2 {
                continue;
            }
            let Some(sin) = uses.iter().find_map(|&(user, _)| {
                let other = g.node(user);
                let [Some(out)] = *other.outputs() else {
                    return None;
                };
                (other.op_type == "Sin").then_some(out)
            }) else {
                continue;
            };
            if !live.contains(&sin) || g.value(sin).is_graph_output() {
                continue;
            }
            if let Some((slot, bank)) = CoordinateBank::detect(g, n, cos) {
                groups
                    .entry(slot)
                    .or_insert_with(Vec::new)
                    .push(([sin, cos], bank));
            }
        }
        let mut views = HashMap::new();
        for (slot, mut group) in groups {
            let mut len: usize = group.iter().map(|(_, bank)| 2 * bank.len()).sum();
            if len > MAX_TILED_FEATURES
                || (len > MAX_FEATURES
                    && group
                        .iter()
                        .any(|(_, bank)| !bank.len().is_multiple_of(TILE)))
            {
                // A new large bank must not displace previously eligible small banks.
                group.retain(|(_, bank)| bank.len() <= MAX_FEATURES / 2);
                len = group.iter().map(|(_, bank)| 2 * bank.len()).sum();
                if len == 0 || len > MAX_FEATURES {
                    continue;
                }
            }
            let tiled = len > MAX_FEATURES;
            let port = if tiled {
                b.placeholder([len / TILE, TILE], Float32)?
            } else {
                b.placeholder([len], Float32)?
            };
            let mut offset = 0;
            let mut banks = Vec::with_capacity(group.len());
            for (pair, bank) in group {
                for out in pair {
                    let slice = if tiled {
                        b.slice(&port, [offset / TILE, 0], [bank.len() / TILE, TILE])?
                    } else {
                        b.slice(&port, [offset], [bank.len()])?
                    };
                    views.insert(out, b.reshape(&slice, bank.shape)?);
                    offset += bank.len();
                }
                banks.push(bank);
            }
            inputs.insert(port, (slot, Some(Transform::Coordinates(Self(banks)))));
        }
        Ok(views)
    }

    pub(crate) fn write(&self, bytes: &[u8], mut dst: &mut [f32]) -> nxrt_ep_api::Result<()> {
        for bank in &self.0 {
            let (row, rest) = dst
                .split_at_mut_checked(2 * bank.len())
                .ok_or_else(|| error("short coordinate surface"))?;
            bank.write(bytes, row)?;
            dst = rest;
        }
        if !dst.is_empty() {
            return Err(error("long coordinate surface"));
        }
        Ok(())
    }
}
