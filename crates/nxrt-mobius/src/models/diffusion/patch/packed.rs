//! Packed audio and video tokens with per-token noise levels and continuous coordinates.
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

pub struct PackedStream {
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

pub struct ExchangeLayer {
    pub table: Parameter,
    pub attention: StreamAttention,
}
pub struct Exchange {
    pub scale_shift: (Mlp, Linear),
    pub gate: (Mlp, Linear),
    pub layers: Vec<ExchangeLayer>,
}
pub struct JointPrediction {
    pub video: PackedStream,
    pub audio: PackedStream,
    pub to_video: Exchange,
    pub to_audio: Exchange,
    pub gate_scale: f32,
}

struct Inputs {
    sample: Value,
    time: Value,
    coords: Value,
    text: Value,
    mask: Value,
}
struct Context {
    time_features: Value,
    phases: [Value; 2],
    text: Value,
    mask: Value,
    params: Value,
    output: [Value; 2],
}
struct Bridge {
    params: Value,
    phases: [Value; 2],
}

fn rotate(op: &mut OpBuilder<'_>, x: &Value, [cos, sin]: &[Value; 2], d: usize) -> Result<Value> {
    Rotary::apply_phases(op, x, cos, sin, 1, d as i64, RotaryLayout::AdjacentPairs)
}

impl PackedStream {
    // Each frequency spans all three axes before the next frequency.
    // The rotation operates on the entire packed width before attention splits heads.
    fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        coords: &Value,
        d: usize,
        axes: &[usize],
    ) -> Result<[Value; 2]> {
        let count = d / (2 * axes.len());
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
        let base = axes
            .iter()
            .copied()
            .flat_map(|n| (n as f32).to_le_bytes())
            .collect();
        let base = op.constant(&TensorData::from_raw(F, vec![1, axes.len(), 1], base))?;
        let x = op.div(coords, &base)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.onnx("Mul", &[(&x).into(), Input::F32(2.)], &[])?;
        let x = op.onnx("Sub", &[(&x).into(), Input::F32(1.)], &[])?;
        let x = unsqueeze(op, &x, &[2])?;
        let x = op.mul(&x, &freq)?;
        let x = op.reshape_to(&x, &[0, 0, -1])?;
        let padding = (d / 2 - count * axes.len()) as i64;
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
    fn inputs(&self, g: &mut GraphBuilder, audio: bool) -> Result<Inputs> {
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
        let prefix = if audio { "audio_" } else { "" };
        let sample = g.input(
            &format!("{prefix}sample"),
            F,
            vec![b.into(), n.into(), self.input.input_width().into()],
        )?;
        let time = g.input(&format!("{prefix}timestep"), F, vec![b.into(), n.into()])?;
        let coords = g.input(
            if audio {
                "audio_coords"
            } else {
                "video_coords"
            },
            F,
            vec![b.into(), (if audio { 1usize } else { 3 }).into(), n.into()],
        )?;
        let text = g.input(
            &format!("{prefix}encoder_hidden_states"),
            F,
            vec![b.into(), t.into(), self.caption_channels.into()],
        )?;
        let mask = g.input(
            &format!("{prefix}encoder_attention_mask"),
            F,
            vec![b.into(), t.into()],
        )?;
        Ok(Inputs {
            sample,
            time,
            coords,
            text,
            mask,
        })
    }
    fn prepare(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Inputs,
        axes: &[usize],
    ) -> Result<(Value, Context)> {
        let Inputs {
            sample,
            time,
            coords,
            text,
            mask,
        } = input;
        let b = self.batch;
        let mask = caption_bias(op, mask)?;
        let phases = self.phases(op, coords, self.input.output_width(), axes)?;
        let x = self.input.forward(op, sample.clone())?;
        let text = self.caption.forward(op, text.clone())?;
        let ([shift, scale], params, time_features) = patch_time(
            op,
            time.clone(),
            None,
            Some(b),
            &self.time,
            &self.modulation,
            &self.output_table,
        )?;
        Ok((
            x,
            Context {
                time_features,
                phases,
                text,
                mask,
                params,
                output: [shift, scale],
            },
        ))
    }
    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &PackedLayer,
        context: &Context,
        mut x: Value,
    ) -> Result<(Value, [Value; 3])> {
        let d = self.input.output_width();
        let heads = self.heads as i64;
        let [s, a, g, fs, fa, fg] = table(op, &layer.table, &context.params, d, false)?;
        let y = unit_rms_norm(op, &x, self.epsilon)?;
        let y = shifted_scale(op, &y, &s, &a)?;
        let [q, k, v] = layer.attention.project(op, y.clone(), y)?;
        let q = rotate(op, &q, &context.phases, d)?;
        let k = rotate(op, &k, &context.phases, d)?;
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
        let qkv = layer.cross.project(op, query, context.text.clone())?;
        let y = layer
            .cross
            .projection
            .attend_projected(op, qkv, heads, Some(&context.mask))?;
        Ok((op.add(&x, &y)?, [fs, fa, fg]))
    }
    fn feed(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &PackedLayer,
        x: Value,
        [fs, fa, fg]: [Value; 3],
    ) -> Result<Value> {
        let y = unit_rms_norm(op, &x, self.epsilon)?;
        let y = shifted_scale(op, &y, &fs, &fa)?;
        let y = layer.ff.forward(op, y)?;
        residual(op, &x, &fg, y)
    }
    fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        [shift, scale]: [Value; 2],
    ) -> Result<Value> {
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        self.output.forward(op, x)
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let inputs = self.inputs(&mut g, false)?;
        let op = &mut g.ops();
        let (mut x, ctx) = self.prepare(op, &inputs, &self.base)?;
        for layer in &self.layers {
            let (state, ff) = self.attend(op, layer, &ctx, x)?;
            x = self.feed(op, layer, state, ff)?;
        }
        let y = self.finish(op, x, ctx.output)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

impl Exchange {
    fn params(
        &self,
        op: &mut OpBuilder<'_>,
        time: &Value,
        t: &Value,
        b: usize,
        scale: f32,
    ) -> Result<Value> {
        let d = self.gate.1.output_width();

        let features = TimeFeatures {
            width: 256,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        };

        let gate = if scale == 1. {
            t.clone()
        } else {
            let time = super::flat_time(op, time)?;
            let scaled = op.onnx("Mul", &[(&time).into(), Input::F32(scale)], &[])?;
            features.forward(op, scaled)?
        };
        let apply =
            |op: &mut OpBuilder<'_>, (embed, project): &(Mlp, Linear), t: Value| -> Result<Value> {
                let t = embed.forward(op, t)?;
                let t = Activation::Silu.forward(op, t)?;
                project.forward(op, t)
            };
        let shifts = apply(op, &self.scale_shift, t.clone())?;
        let gate = apply(op, &self.gate, gate)?;
        let rows = op.onnx(
            "Concat",
            &[(&shifts).into(), (&gate).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        op.reshape_to(&rows, &[b as i64, -1, 5, d as i64])
    }
}
impl ExchangeLayer {
    fn modulate(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &PackedStream,
        x: &Value,
        bridge: &Bridge,
    ) -> Result<[Value; 3]> {
        let [a, s, b, t, gate] = table(
            op,
            &self.table,
            &bridge.params,
            stream.input.output_width(),
            false,
        )?;
        let x = unit_rms_norm(op, x, stream.epsilon)?;
        Ok([
            shifted_scale(op, &x, &s, &a)?,
            shifted_scale(op, &x, &t, &b)?,
            gate,
        ])
    }
    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        query: Value,
        source: Value,
        from: &Bridge,
        to: &Bridge,
        heads: usize,
    ) -> Result<Value> {
        let [q, k, v] = self.attention.project(op, query, source)?;
        let d = self.attention.projection.query.output_width();
        let q = rotate(op, &q, &to.phases, d)?;
        let k = rotate(op, &k, &from.phases, d)?;
        self.attention
            .projection
            .attend_projected(op, [q, k, v], heads as i64, None)
    }
}

impl JointPrediction {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (v, a) = (&self.video, &self.audio);
        let b = v.batch;
        let depth = v.layers.len();
        if b != a.batch
            || [
                a.layers.len(),
                self.to_audio.layers.len(),
                self.to_video.layers.len(),
            ] != [depth; 3]
            || !self.gate_scale.is_finite()
            || self.gate_scale <= 0.
        {
            return Err(invalid(
                "inconsistent audio/video batch, depth or time scaling",
            ));
        }
        let mut g = GraphBuilder::new(limits);
        let vi = v.inputs(&mut g, false)?;
        let ai = a.inputs(&mut g, true)?;
        let op = &mut g.ops();
        let (mut video, vc) = v.prepare(op, &vi, &v.base)?;
        let (mut audio, ac) = a.prepare(op, &ai, &a.base[..1])?;
        let limit = v.base[0].max(a.base[0]);
        let width = a.input.output_width();
        let seconds = op.onnx(
            "Slice",
            &[
                (&vi.coords).into(),
                Input::Ints(&[0]),
                Input::Ints(&[1]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let vb = Bridge {
            params: self
                .to_video
                .params(op, &vi.time, &vc.time_features, b, self.gate_scale)?,
            phases: v.phases(op, &seconds, width, &[limit])?,
        };
        let ab = Bridge {
            params: self
                .to_audio
                .params(op, &ai.time, &ac.time_features, b, self.gate_scale)?,
            phases: if limit == a.base[0] {
                ac.phases.clone()
            } else {
                a.phases(op, &ai.coords, width, &[limit])?
            },
        };
        for i in 0..depth {
            let (x, vff) = v.attend(op, &v.layers[i], &vc, video)?;
            let (y, aff) = a.attend(op, &a.layers[i], &ac, audio)?;
            let (to_v, to_a) = (&self.to_video.layers[i], &self.to_audio.layers[i]);
            // Both directions consume the same pre-exchange states.
            let [vq, vkv, vg] = to_v.modulate(op, v, &x, &vb)?;
            let [akv, aq, ag] = to_a.modulate(op, a, &y, &ab)?;
            let dv = to_v.attend(op, vq, akv, &ab, &vb, a.heads)?;
            let da = to_a.attend(op, aq, vkv, &vb, &ab, a.heads)?;
            let x = residual(op, &x, &vg, dv)?;
            let y = residual(op, &y, &ag, da)?;
            video = v.feed(op, &v.layers[i], x, vff)?;
            audio = a.feed(op, &a.layers[i], y, aff)?;
        }
        let video = v.finish(op, video, vc.output)?;
        let audio = a.finish(op, audio, ac.output)?;
        g.output("noise_pred", &video)?;
        g.output("audio_noise_pred", &audio)?;
        g.finish()
    }
}
