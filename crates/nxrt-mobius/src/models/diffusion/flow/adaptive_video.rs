//! Split-half rotary video attention with per-clip or per-frame modulation.
use super::super::{TimeFeatures, unsqueeze};
use super::*;
use crate::{
    builder::Parameter,
    nn::{Mlp, read_parameter},
};
use fused::product;
use refined::Projection;

#[derive(Clone, Copy)]
pub struct ClipGrid {
    pub batch: usize,
    pub extent: [usize; 3],
    pub patch: [usize; 3],
}
impl ClipGrid {
    pub(super) fn grid(self) -> Result<[usize; 3]> {
        product(&self.patch)?;
        product(&self.extent)?;
        if (0..3).any(|i| !self.extent[i].is_multiple_of(self.patch[i])) {
            return Err(invalid("expected a whole video patch grid"));
        }
        Ok(std::array::from_fn(|i| self.extent[i] / self.patch[i]))
    }
    pub(super) fn pack(
        self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels_last: bool,
    ) -> Result<Value> {
        let [t, h, w] = self.grid()?.map(|v| v as i64);
        let [a, b, c] = self.patch.map(|v| v as i64);
        let x = op.reshape_to(x, &[0, 0, t, a, h, b, w, c])?;
        let order = if channels_last {
            [0, 2, 4, 6, 3, 5, 7, 1]
        } else {
            [0, 2, 4, 6, 1, 3, 5, 7]
        };
        let x = op.transpose(&x, &order)?;
        op.reshape_to(&x, &[0, t * h * w, -1])
    }
    // Prediction features are ordered by patch height, width, time, channel.
    pub(super) fn restore(self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let [t, h, w] = self.grid()?.map(|v| v as i64);
        let [a, b, c] = self.patch.map(|v| v as i64);
        let x = op.reshape_to(x, &[0, t, h, w, b, c, a, -1])?;
        let x = op.transpose(&x, &[0, 7, 1, 6, 2, 4, 3, 5])?;
        op.reshape_to(&x, &[0, -1, t * a, h * b, w * c])
    }
}

pub struct Modulation(pub Linear, pub Linear);
struct Condition {
    features: Value,
    shared: Value,
    frames: Option<i64>,
}
impl Modulation {
    fn apply<const N: usize>(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        cond: &Condition,
    ) -> Result<(Value, [Value; N])> {
        let d = self.0.input_width();
        let y = self.0.forward(op, cond.features.clone())?;
        let y = self.1.forward(op, y)?;
        let shared = if N == 2 {
            slice_axis(op, &cond.shared, 0, (2 * d) as i64, 1)?
        } else {
            cond.shared.clone()
        };
        let y = op.add(&y, &shared)?;
        let y = if let Some(frames) = cond.frames {
            op.reshape_to(&y, &[-1, frames, 1, (N * d) as i64])?
        } else {
            unsqueeze(op, &y, &[1])?
        };
        let parts: [Value; N] = split_last(op, &y, &[d; N])?
            .try_into()
            .map_err(|_| invalid("invalid video modulation"))?;
        Ok((affine(op, x, &parts[0], &parts[1], 1e-6)?, parts))
    }
}
pub struct AdaptiveLayer {
    pub modulation: [Modulation; 3],
    pub attention: Projection,
    pub cross: Projection,
    pub ff: Mlp,
}
pub struct AdaptiveVideo {
    pub grid: ClipGrid,
    pub padding: bool,
    pub per_frame: bool,
    pub text_tokens: usize,
    pub text: Option<Linear>,
    pub input: Linear,
    pub time: Mlp,
    pub norm: RmsNorm,
    pub heads: usize,
    pub scales: [f64; 3],
    pub frame_scale: f64,
    pub positions: Option<[Parameter; 3]>,
    pub layers: Vec<AdaptiveLayer>,
    pub final_norm: Modulation,
    pub output: Linear,
}
impl AdaptiveVideo {
    fn offsets(
        &self,
        op: &mut OpBuilder<'_>,
        tables: &[Parameter; 3],
        grid: [usize; 3],
    ) -> Result<Value> {
        let d = self.input.output_width() as i64;
        let mut table = |axis: usize| -> Result<Value> {
            let x = read_parameter(op, &tables[axis], F)?;
            let x = slice_axis(op, &x, 0, grid[axis] as i64, 0)?;
            let mut shape = [1, 1, 1, d];
            shape[axis] = grid[axis] as i64;
            op.reshape_to(&x, &shape)
        };
        let (t, h, w) = (table(0)?, table(1)?, table(2)?);
        let y = op.add(&t, &h)?;
        let y = op.add(&y, &w)?;
        let y = op.reshape_to(&y, &[1, -1, d])?;
        // Epsilon is added after the square root in the positional embedding.
        let sq = op.mul(&y, &y)?;
        let mean = op.onnx("ReduceMean", &[(&sq).into(), Input::Ints(&[-1])], &[])?;
        let rms = op.unary("Sqrt", &mean)?;
        let denom = op.onnx("Add", &[(&rms).into(), Input::F32(1e-6)], &[])?;
        op.onnx("Div", &[(&y).into(), (&denom).into()], &[])
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid.grid()?;
        let [frames, h, w] = self.grid.extent;
        let [_, r, c] = grid;
        let b = self.grid.batch;
        let n = product(&grid)?;
        let d = self.input.output_width();
        let volume = product(&self.grid.patch)?;
        let first = self
            .layers
            .first()
            .ok_or_else(|| invalid("empty video layers"))?;
        let dim = self
            .text
            .as_ref()
            .map_or(first.cross.stream.key.input_width(), Linear::input_width);
        if self.heads == 0
            || !d.is_multiple_of(self.heads)
            || d / self.heads < 12
            || !(d / self.heads).is_multiple_of(2)
            || !self.input.input_width().is_multiple_of(volume)
            || self.per_frame && self.grid.patch[0] != 1
            || !self.frame_scale.is_finite()
            || self.frame_scale <= 0.
        {
            return Err(invalid("invalid adaptive video profile"));
        }
        product(&[b, n, d])?;
        let channels = (self.input.input_width() / volume)
            .checked_sub(usize::from(self.padding))
            .filter(|v| *v > 0)
            .ok_or_else(|| invalid("empty latent channels"))?;
        let sample = g.input(
            "hidden_states",
            F,
            vec![b.into(), channels.into(), frames.into(), h.into(), w.into()],
        )?;
        let padding = self
            .padding
            .then(|| {
                g.input(
                    "padding_mask",
                    F,
                    vec![b.into(), 1usize.into(), h.into(), w.into()],
                )
            })
            .transpose()?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), self.text_tokens.into(), dim.into()],
        )?;
        let mask = g.input(
            "attention_mask",
            DataType::Bool,
            vec![b.into(), self.text_tokens.into()],
        )?;
        let time = g.input(
            "timestep",
            F,
            if self.per_frame {
                vec![
                    b.into(),
                    1usize.into(),
                    frames.into(),
                    1usize.into(),
                    1usize.into(),
                ]
            } else {
                vec![b.into()]
            },
        )?;
        let op = &mut g.ops();
        let sample = if let Some(pad) = padding {
            let pad = unsqueeze(op, &pad, &[2])?;
            let pad = op.onnx(
                "Expand",
                &[
                    (&pad).into(),
                    Input::Ints(&[b as i64, 1, frames as i64, h as i64, w as i64]),
                ],
                &[],
            )?;
            join(op, &sample, &pad)?
        } else {
            sample
        };
        let x = self.grid.pack(op, &sample, false)?;
        let mut x = self.input.forward(op, x)?;
        let text = if let Some(layer) = &self.text {
            let y = layer.forward(op, text)?;
            Activation::GeluErf.forward(op, y)?
        } else {
            text
        };
        let time = op.reshape_to(&time, &[-1])?;
        let time = TimeFeatures {
            width: d,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        }
        .forward(op, time)?;
        let shared = self.time.forward(op, time.clone())?;
        let features = self.norm.forward(op, time)?;

        let cond = Condition {
            features: Activation::Silu.forward(op, features)?,
            shared,
            frames: self.per_frame.then_some(frames as i64),
        };
        let extra = self
            .positions
            .as_ref()
            .map(|tables| self.offsets(op, tables, grid))
            .transpose()?;
        let head = d / self.heads;
        let spatial = head / 6 * 2;
        let axes = [head - 2 * spatial, spatial, spatial];
        let bases = std::array::from_fn(|i| {
            10000. * self.scales[i].powf(axes[i] as f64 / (axes[i] - 2) as f64)
        });
        let pos = JointGrid {
            batch: b,
            text: 0,
            rows: r,
            columns: c,
            heads: self.heads,
            axes,
        }
        .phase_attention(
            op,
            F,
            bases,
            n,
            |i| {
                [
                    (i / (r * c)) as f64 * self.frame_scale,
                    ((i / c) % r) as f64,
                    (i % c) as f64,
                ]
            },
            |point, i, freq| (point[i] * freq).sin_cos(),
        )?;
        let plain = JointAttention::without_positions(self.heads, head).with_mask(Some(unsqueeze(
            op,
            &mask,
            &[1, 2],
        )?));
        let full = [b as i64, n as i64, d as i64];
        // Broadcast [B,T,1,D] modulation across spatial patches and keep
        // this layout for residuals and the feed-forward sublayer.
        let grouped = [0, frames as i64, (r * c) as i64, d as i64];
        let extra = if self.per_frame {
            x = op.reshape_to(&x, &grouped)?;
            extra.map(|y| op.reshape_to(&y, &grouped)).transpose()?
        } else {
            extra
        };
        for layer in &self.layers {
            if let Some(y) = &extra {
                x = op.add(&x, y)?;
            }
            for (i, m) in layer.modulation.iter().enumerate() {
                let (y, [_, _, gate]) = m.apply(op, &x, &cond)?;
                let flatten = self.per_frame && i < 2;
                let y = if flatten {
                    op.reshape_to(&y, &full)?
                } else {
                    y
                };
                let y = match i {
                    0 => {
                        let y = pos.split_half_attention(op, &layer.attention.stream, &y)?;
                        layer.attention.output.forward(op, y)?
                    }
                    1 => {
                        let parts = plain.project_from(op, &layer.cross.stream, &y, &text)?;
                        let y = plain.attend_projected(op, parts)?;
                        layer.cross.output.forward(op, y)?
                    }
                    _ => layer.ff.forward(op, y)?,
                };
                let y = if flatten {
                    op.reshape_to(&y, &grouped)?
                } else {
                    y
                };
                x = residual(op, &x, &gate, y)?;
            }
        }
        let (x, _) = self.final_norm.apply::<2>(op, &x, &cond)?;
        let x = self.output.forward(op, x)?;
        let y = self.grid.restore(op, &x)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
