//! Axis-local split-half rotary phases for a raster video sequence.
use super::*;
use crate::models::dense::{Rotary, RotaryLayout};

pub(super) struct VolumeRotation {
    cos: Value,
    sin: Value,
    heads: usize,
    width: i64,
}

impl VolumeRotation {
    pub(super) fn new(
        op: &mut OpBuilder<'_>,
        batch: usize,
        extent: [usize; 3],
        scales: [f32; 3],
        heads: usize,
        width: usize,
    ) -> Result<Self> {
        if !width.is_multiple_of(6)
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
        let tokens = frames * height * columns;
        op.check_inline_budget(tokens * width * 4)?;
        let half = width / 6;
        let mut cos = Vec::with_capacity(tokens * width * 2);
        let mut sin = Vec::with_capacity(tokens * width * 2);
        let banks =
            std::array::from_fn::<_, 3, _>(|i| position_bank(extent[i], half * 2, scales[i]));
        for token in 0..tokens {
            for (coord, bank) in [
                token / (height * columns),
                token / columns % height,
                token % columns,
            ]
            .into_iter()
            .zip(&banks)
            {
                let start = coord * half * 8;
                sin.extend_from_slice(&bank[start..start + half * 4]);
                cos.extend_from_slice(&bank[start + half * 4..start + half * 8]);
            }
        }
        let [cos, sin] = super::super::phase_tables(op, F, batch, tokens, width, [cos, sin])?;
        Ok(Self {
            cos,
            sin,
            heads,
            width: width as i64,
        })
    }

    pub(super) fn apply(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        // Group the first halves of all axes, then the second halves. The dot
        // product is invariant under this common permutation of queries and keys.
        let x = op.reshape_to(&x, &[0, 0, self.heads as i64, 3, 2, self.width / 6])?;
        let x = op.transpose(&x, &[0, 1, 2, 4, 3, 5])?;
        let x = op.reshape_to(&x, &[0, 0, -1])?;
        Rotary::apply_phases(
            op,
            &x,
            &self.cos,
            &self.sin,
            self.heads,
            self.width,
            RotaryLayout::SplitHalves,
        )
    }
}
