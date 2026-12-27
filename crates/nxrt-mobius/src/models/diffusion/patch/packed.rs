//! Packed video tokens with per-token noise levels and continuous coordinates.
use super::super::StreamAttention;
use super::*;
use crate::{
    functional::unit_rms_norm,
    models::dense::{Rotary, RotaryLayout},
};

pub struct PackedLayer {
    pub table: Parameter,
    pub attention: StreamAttention,
    pub cross: StreamAttention,
    pub ff: Mlp,
}

pub struct PackedVideo {
    pub batch: usize,
    pub tokens: usize,
    pub captions: usize,
    pub caption_channels: usize,
    pub heads: usize,
    pub epsilon: f32,
    pub normalize_cross: bool,
    pub base: [usize; 3],
    pub theta: f64,
    pub double_precision: bool,
    pub input: Linear,
    pub caption: Mlp,
    pub time: Mlp,
    pub modulation: Linear,
    pub layers: Vec<PackedLayer>,
    pub output_table: Parameter,
    pub output: Linear,
}

impl PackedVideo {
    // Each frequency spans all three axes before the next frequency.
    // The rotation operates on the entire packed width before attention splits heads.
    fn phases(&self, op: &mut OpBuilder<'_>, coords: &Value, d: usize) -> Result<[Value; 2]> {
        let count = d / 6;
        op.check_inline_budget(count * 4)?;
        let freq = (0..count)
            .flat_map(|i| {
                let denominator = (count - 1).max(1);
                let f = if self.double_precision {
                    (self.theta.powf(i as f64 / denominator as f64) * std::f64::consts::FRAC_PI_2)
                        as f32
                } else {
                    (self.theta as f32).powf(i as f32 / denominator as f32)
                        * std::f32::consts::FRAC_PI_2
                };
                f.to_le_bytes()
            })
            .collect();
        let freq = op.constant(&TensorData::from_raw(F, vec![count, 1], freq))?;
        let base = self
            .base
            .into_iter()
            .flat_map(|n| (n as f32).to_le_bytes())
            .collect();
        let base = op.constant(&TensorData::from_raw(F, vec![1, 3, 1], base))?;
        let x = op.div(coords, &base)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.onnx("Mul", &[(&x).into(), Input::F32(2.)], &[])?;
        let x = op.onnx("Sub", &[(&x).into(), Input::F32(1.)], &[])?;
        let x = unsqueeze(op, &x, &[2])?;
        let x = op.mul(&x, &freq)?;
        let x = op.reshape_to(&x, &[0, 0, -1])?;
        let padding = ((d % 6) / 2) as i64;
        let x = if padding == 0 {
            x
        } else {
            op.onnx(
                "Pad",
                &[(&x).into(), Input::Ints(&[0, 0, padding, 0, 0, 0])],
                &[],
            )?
        };
        Ok([
            op.onnx("Cos", &[(&x).into()], &[])?,
            op.onnx("Sin", &[(&x).into()], &[])?,
        ])
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (b, n, t, d) = (
            self.batch,
            self.tokens,
            self.captions,
            self.input.output_width(),
        );
        if [
            b,
            n,
            t,
            self.heads,
            self.caption_channels,
            self.layers.len(),
        ]
        .contains(&0)
            || self.base.contains(&0)
            || !(6..=65536).contains(&d)
            || !d.is_multiple_of(2)
            || !d.is_multiple_of(self.heads)
            || !self.theta.is_finite()
            || self.theta <= 0.
            || self.theta > f32::MAX as f64
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "invalid packed video shape, normalization or rotary scale",
            ));
        }
        for dims in [
            [
                b,
                n,
                (6 * d)
                    .max(256)
                    .max(self.input.input_width())
                    .max(self.output.output_width()),
            ],
            [b, t, d.max(self.caption_channels)],
        ] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or_else(|| invalid("packed video size overflow"))?;
        }
        let mut g = GraphBuilder::new(limits);
        let sample = g.input(
            "sample",
            F,
            vec![b.into(), n.into(), self.input.input_width().into()],
        )?;
        let time = g.input("timestep", F, vec![b.into(), n.into()])?;
        let coords = g.input("video_coords", F, vec![b.into(), 3.into(), n.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.caption_channels.into()],
        )?;
        let mask = g.input("encoder_attention_mask", F, vec![b.into(), t.into()])?;
        let op = &mut g.ops();
        let mask = caption_bias(op, &mask)?;
        let [cos, sin] = self.phases(op, &coords, d)?;
        let rotate = |op: &mut OpBuilder<'_>, x: &Value| {
            Rotary::apply_phases(op, x, &cos, &sin, 1, d as i64, RotaryLayout::AdjacentPairs)
        };
        let mut x = self.input.forward(op, sample)?;
        let text = self.caption.forward(op, text)?;
        let ([shift, scale], params) = patch_time(
            op,
            time,
            None,
            Some(b),
            &self.time,
            &self.modulation,
            &self.output_table,
        )?;
        let heads = self.heads as i64;
        for layer in &self.layers {
            let [s, a, g, fs, fa, fg] = table(op, &layer.table, &params, d, false)?;
            let y = unit_rms_norm(op, &x, self.epsilon)?;
            let y = shifted_scale(op, &y, &s, &a)?;
            let [q, k, v] = layer.attention.project(op, y.clone(), y)?;
            let q = rotate(op, &q)?;
            let k = rotate(op, &k)?;
            let y = layer
                .attention
                .projection
                .attend_projected(op, [q, k, v], heads, None)?;
            x = residual(op, &x, &g, y)?;
            let query = if self.normalize_cross {
                unit_rms_norm(op, &x, self.epsilon)?
            } else {
                x.clone()
            };
            let qkv = layer.cross.project(op, query, text.clone())?;
            let y = layer
                .cross
                .projection
                .attend_projected(op, qkv, heads, Some(&mask))?;
            x = op.add(&x, &y)?;
            let y = unit_rms_norm(op, &x, self.epsilon)?;
            let y = shifted_scale(op, &y, &fs, &fa)?;
            let y = layer.ff.forward(op, y)?;
            x = residual(op, &x, &fg, y)?;
        }
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, x)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
