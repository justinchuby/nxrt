//! Axis-local rotary phases for a raster video sequence.
use super::*;
use crate::models::dense::{Rotary, RotaryLayout};

pub(super) enum Coordinates {
    Interpolated([f32; 3]),
    StridedTime(usize),
    CompressedPrefix(usize),
}

pub(super) struct VolumeRotation {
    cos: Value,
    sin: Value,
    heads: usize,
    width: i64,
    layout: RotaryLayout,
}

impl VolumeRotation {
    pub(super) fn new(
        op: &mut OpBuilder<'_>,
        batch: usize,
        extent: [usize; 3],
        coordinates: Coordinates,
        heads: usize,
        width: usize,
    ) -> Result<Self> {
        let (layout, scales) = match coordinates {
            Coordinates::Interpolated(s) => (RotaryLayout::SplitHalves, s),
            Coordinates::StridedTime(_) | Coordinates::CompressedPrefix(_) => {
                (RotaryLayout::AdjacentPairs, [1.; 3])
            }
        };
        if width < 6
            || !width.is_multiple_of(2)
            || (layout == RotaryLayout::SplitHalves && !width.is_multiple_of(6))
            || extent.contains(&0)
            || scales
                .iter()
                .zip(extent)
                .any(|(&x, n)| !x.is_finite() || x <= 0. || !((n - 1) as f32 / x).is_finite())
        {
            return Err(invalid(
                "volume rotation requires three even axis widths and finite positive scales",
            ));
        }
        // The patch builder has bounded the complete batch of projected rows.
        let [frames, height, columns] = extent;
        let compressed = match coordinates {
            Coordinates::CompressedPrefix(n) => n,
            _ => 0,
        };
        if compressed > frames
            || compressed > 0 && (!height.is_multiple_of(2) || !columns.is_multiple_of(2))
        {
            return Err(invalid("invalid compressed rotation grid"));
        }
        let tokens = frames * height * columns - compressed * height * columns / 4 * 3;
        let bytes = [tokens, width, 4]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("rotary table size overflow"))?;
        op.check_inline_budget(bytes)?;
        let spatial = width / 6;
        let halves = [width / 2 - 2 * spatial, spatial, spatial];
        let mut cos = Vec::with_capacity(tokens * width * 2);
        let mut sin = Vec::with_capacity(tokens * width * 2);
        let banks = std::array::from_fn::<_, 3, _>(|i| match (&coordinates, i) {
            (Coordinates::StridedTime(step), 0) => {
                position_bank_at(extent[i], halves[i] * 2, |x| x as f32 * *step as f32)
            }
            _ => position_bank(extent[i], halves[i] * 2, scales[i]),
        });
        // Normalized complex mean of two adjacent frequencies is the
        // phase at their midpoint for all frequencies in this bank.
        let pooled = if compressed > 0 {
            Some([
                Vec::new(),
                position_bank_at(height / 2, halves[1] * 2, |i| 2. * i as f32 + 0.5),
                position_bank_at(columns / 2, halves[2] * 2, |i| 2. * i as f32 + 0.5),
            ])
        } else {
            None
        };
        for frame in 0..frames {
            let small = frame < compressed;
            let cols = if small { columns / 2 } else { columns };
            let rows = if small { height / 2 } else { height };
            for token in 0..rows * cols {
                for (axis, coord) in [frame, token / cols, token % cols].into_iter().enumerate() {
                    let bank = match &pooled {
                        Some(p) if small && axis > 0 => &p[axis],
                        _ => &banks[axis],
                    };
                    let half = halves[axis];
                    let start = coord * half * 8;
                    sin.extend_from_slice(&bank[start..start + half * 4]);
                    cos.extend_from_slice(&bank[start + half * 4..start + half * 8]);
                }
            }
        }
        let [cos, sin] = super::super::phase_tables(op, F, batch, tokens, width, [cos, sin])?;
        Ok(Self {
            cos,
            sin,
            heads,
            width: width as i64,
            layout,
        })
    }

    pub(super) fn apply(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = if self.layout == RotaryLayout::AdjacentPairs {
            x
        } else {
            // Group the first halves of all axes, then the second halves. The dot
            // product is invariant under this common permutation of queries and keys.
            let x = op.reshape_to(&x, &[0, 0, self.heads as i64, 3, 2, self.width / 6])?;
            let x = op.transpose(&x, &[0, 1, 2, 4, 3, 5])?;
            op.reshape_to(&x, &[0, 0, -1])?
        };
        Rotary::apply_phases(
            op,
            &x,
            &self.cos,
            &self.sin,
            self.heads,
            self.width,
            self.layout,
        )
    }
}
