//! Audio and video decoder streams with independent text encoders.
use super::super::{TimeFeatures, unsqueeze};
use super::*;
use crate::{
    builder::Parameter,
    nn::{LayerNorm, Mlp, read_parameter_rows},
};

const EPS: f32 = 1e-5;
fn bad() -> crate::MobiusError {
    invalid("invalid audio/video patch or attention geometry")
}
pub(super) fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&v| v > 0 && v <= isize::MAX as usize / 4)
        .ok_or_else(bad)
}
pub struct Raster {
    pub batch: usize,
    pub extent: [usize; 3],
    pub patch: [usize; 3],
    pub axes: [usize; 3],
    pub scales: [f64; 3],
    pub input: Linear,
    pub output: Head,
}
impl Raster {
    pub(super) fn grid(&self) -> Result<[usize; 3]> {
        let p = product(&self.patch)?;
        let d = self.input.output_width();
        let head = self
            .axes
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(bad)?;
        if head == 0
            || !d.is_multiple_of(head)
            || !self.input.input_width().is_multiple_of(p)
            || !self.output.projection.output_width().is_multiple_of(p)
            || self.scales.iter().any(|&s| !s.is_finite() || s <= 0.)
            || (0..3).any(|i| !self.extent[i].is_multiple_of(self.patch[i]))
        {
            return Err(bad());
        }
        let grid = std::array::from_fn(|i| self.extent[i] / self.patch[i]);
        product(&[
            self.batch,
            product(&grid)?,
            d.max(self.input.input_width())
                .max(self.output.projection.output_width()),
        ])?;
        Ok(grid)
    }
    pub(super) fn sample(&self, g: &mut GraphBuilder) -> Result<Value> {
        let [t, h, w] = self.extent;
        let c = self.input.input_width() / product(&self.patch)?;
        g.input(
            "sample",
            F,
            vec![self.batch.into(), t.into(), h.into(), w.into(), c.into()],
        )
    }
    pub(super) fn project(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        grid: [usize; 3],
    ) -> Result<Value> {
        let [t, h, w] = grid.map(|v| v as i64);
        let [a, b, c] = self.patch.map(|v| v as i64);
        let x = op.reshape_to(&x, &[0, t, a, h, b, w, c, -1])?;
        let x = op.transpose(&x, &[0, 1, 3, 5, 2, 4, 6, 7])?;
        let x = op.reshape_to(&x, &[0, t * h * w, -1])?;
        self.input.forward(op, x)
    }
    pub(super) fn restore(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        time: &Value,
        grid: [usize; 3],
    ) -> Result<Value> {
        let y = self.output.forward(op, x, time, false)?;
        let [t, h, w] = grid.map(|v| v as i64);
        let [a, b, c] = self.patch.map(|v| v as i64);
        let y = op.reshape_to(&y, &[0, t, h, w, -1, a, b, c])?;
        let y = op.transpose(&y, &[0, 1, 5, 2, 6, 3, 7, 4])?;
        op.reshape_to(&y, &[0, t * a, h * b, w * c, -1])
    }
    pub(super) fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        grid: [usize; 3],
        coord: impl Fn(usize) -> [usize; 3],
    ) -> Result<JointAttention> {
        let heads = self.input.output_width() / self.axes.iter().sum::<usize>();
        JointGrid {
            batch: self.batch,
            text: 0,
            rows: grid[1],
            columns: grid[2],
            heads,
            axes: self.axes,
        }
        .continuous_attention(op, F, 10000., product(&grid)?, |i| {
            let [t, h, w] = coord(i);
            [
                t as f64 / self.scales[0],
                h as f64 / self.scales[1],
                w as f64 / self.scales[2],
                0.,
            ]
        })
    }
}

pub struct Head {
    pub modulation: Linear,
    pub projection: Linear,
}
impl Head {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        time: &Value,
        audio: bool,
    ) -> Result<Value> {
        let [shift, scale] = modulate(op, &self.modulation, time, self.projection.input_width())?;
        let mut x = affine(op, &x, &shift, &scale, EPS)?;
        // Released audio heads normalize a second time after modulation.
        if audio {
            x = LayerNorm::without_affine(EPS, F)?.forward(op, x)?;
        }
        self.projection.forward(op, x)
    }
}

pub struct Embedding {
    pub projection: Linear,
    pub norm: LayerNorm,
}
impl Embedding {
    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = self.projection.forward(op, x)?;
        self.norm.forward(op, x)
    }
}
pub struct Attention {
    /// Precision of the rotated Q and K before returning to FP32 attention.
    pub rotary_dtype: DataType,
    pub stream: AttentionStream,
    pub output: Linear,
}
impl Attention {
    fn run(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        context: &Value,
        attn: &JointAttention,
        key_positions: Option<&JointAttention>,
    ) -> Result<Value> {
        let [q, k, v] = attn.project_from(op, &self.stream, x, context)?;
        let q = attn.rotate(op, &q)?;
        let k = key_positions.unwrap_or(attn).rotate(op, &k)?;
        let mut round = |x: Value| -> Result<Value> {
            if self.rotary_dtype == F {
                return Ok(x);
            }
            if !matches!(self.rotary_dtype, DataType::BFloat16 | DataType::Float16) {
                return Err(bad());
            }
            let y = op.cast(&x, self.rotary_dtype)?;
            op.cast(&y, F)
        };
        let q = round(q)?;
        let k = round(k)?;
        let y = attn.attend(op, &q, &k, &v, None)?;
        self.output.forward(op, y)
    }
}
pub struct Block {
    pub modulation: Linear,
    pub attention: Attention,
    pub ff: Mlp,
}
impl Block {
    fn start<const N: usize>(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        time: &Value,
        attn: &JointAttention,
    ) -> Result<(Value, [Value; N])> {
        let params = modulate(
            op,
            &self.modulation,
            time,
            self.attention.output.output_width(),
        )?;
        let y = affine(op, x, &params[0], &params[1], EPS)?;
        let y = self.attention.run(op, &y, &y, attn, None)?;
        Ok((residual(op, x, &params[2], y)?, params))
    }
    pub(super) fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        params: &[Value],
    ) -> Result<Value> {
        let y = affine(op, &x, &params[0], &params[1], EPS)?;
        let y = self.ff.forward(op, y)?;
        residual(op, &x, &params[2], y)
    }
}
pub struct Branch {
    pub time: Mlp,
    pub pooled: Embedding,
    pub text: Embedding,
    pub layers: Vec<Block>,
    pub head: usize,
}
struct Context {
    time: Value,
    text: Value,
    plain: JointAttention,
}
fn positions(
    op: &mut OpBuilder<'_>,
    batch: usize,
    length: usize,
    d: usize,
    head: usize,
    scale: f64,
) -> Result<JointAttention> {
    if head == 0 || !d.is_multiple_of(head) || !scale.is_finite() || scale <= 0. {
        return Err(bad());
    }
    JointGrid {
        batch,
        text: 0,
        rows: 1,
        columns: length,
        heads: d / head,
        axes: [head],
    }
    .continuous_attention(op, F, 10000., length, |i| [i as f64 * scale, 0., 0., 0.])
}
pub(super) fn timestep(op: &mut OpBuilder<'_>, m: &Mlp, t: Value) -> Result<Value> {
    let x = TimeFeatures {
        width: m.input_width(),
        frequency_shift: 0.,
        max_period: 10000.,
        cosine_first: true,
    }
    .forward(op, t)?;
    m.forward(op, x)
}
impl Branch {
    fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        [time, pooled, text]: [Value; 3],
        batch: usize,
        tokens: usize,
        mask: Option<Value>,
    ) -> Result<Context> {
        let time = timestep(op, &self.time, time)?;
        let pooled = self.pooled.forward(op, pooled)?;
        let time = op.add(&time, &pooled)?;
        let time = Activation::Silu.forward(op, time)?;
        let mut text = self.text.forward(op, text)?;
        let d = self.text.projection.output_width();
        let attn = positions(op, batch, tokens, d, self.head, 1.)?.with_mask(mask.clone());
        for l in &self.layers {
            let (x, p) = l.start::<6>(op, &text, &time, &attn)?;
            text = l.finish(op, x, &p[3..])?;
        }
        Ok(Context {
            time,
            text,
            plain: JointAttention::without_positions(d / self.head, self.head).with_mask(mask),
        })
    }
}
pub struct Decoder {
    pub block: Block,
    pub text: Attention,
}
struct Pending {
    x: Value,
    memory: Value,
    params: [Value; 9],
}
impl Decoder {
    fn start(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        ctx: &Context,
        positions: &JointAttention,
    ) -> Result<Pending> {
        let (x, p) = self.block.start::<9>(op, x, &ctx.time, positions)?;
        let memory = affine(op, &x, &p[3], &p[4], EPS)?;
        let y = self.text.run(op, &memory, &ctx.text, &ctx.plain, None)?;
        Ok(Pending {
            x: residual(op, &x, &p[5], y)?,
            memory,
            params: p,
        })
    }
}
pub struct Exchange {
    pub modulation: Linear,
    pub attention: Attention,
}
impl Exchange {
    fn prepare(&self, op: &mut OpBuilder<'_>, time: &Value, x: &Value) -> Result<(Value, Value)> {
        let d = self.attention.output.output_width();
        let p = self.modulation.forward(op, time.clone())?;
        let p = unsqueeze(op, &p, &[1])?;
        let gate = self
            .modulation
            .output_width()
            .checked_sub(2 * d)
            .ok_or_else(bad)?;
        let [shift, scale, gate] = split_last(op, &p, &[d, d, gate])?
            .try_into()
            .map_err(|_| bad())?;
        Ok((affine(op, x, &shift, &scale, EPS)?, gate))
    }
}
pub struct AudioLayer {
    pub decoder: Decoder,
    pub va: Exchange,
    pub av: Exchange,
}
pub struct Audio {
    pub tokens: usize,
    pub scaling: f64,
    pub input: Embedding,
    pub branch: Branch,
    pub output: Head,
    pub layers: Vec<AudioLayer>,
    pub rotate: bool,
    pub cross_gates: bool,
    pub fixed_time: bool,
}
struct Sound<'a> {
    model: &'a Audio,
    ctx: Context,
    positions: JointAttention,
    x: Value,
}
impl Sound<'_> {
    fn update(
        &mut self,
        op: &mut OpBuilder<'_>,
        index: usize,
        video: &mut Pending,
        ctx: &Context,
        positions: &JointAttention,
    ) -> Result<()> {
        let m = self.model;
        let layer = &m.layers[index];
        let mut a = layer
            .decoder
            .start(op, &self.x, &self.ctx, &self.positions)?;
        let (tv, ta) = if m.fixed_time {
            (&ctx.time, &self.ctx.time)
        } else {
            (&self.ctx.time, &ctx.time)
        };
        let (v, vg) = layer.va.prepare(op, tv, &video.x)?;
        let (u, ag) = layer.av.prepare(op, ta, &a.x)?;
        let (vg, ag) = if m.cross_gates { (ag, vg) } else { (vg, ag) };
        let plain =
            |p: &JointAttention| JointAttention::without_positions(p.heads, p.width as usize);
        let (vp, ap) = (plain(positions), plain(&self.positions));
        let (vp, ap) = if m.rotate {
            (positions, &self.positions)
        } else {
            (&vp, &ap)
        };
        // Queries see the text update. Both memories precede that update.
        let y = layer.va.attention.run(op, &v, &a.memory, vp, Some(ap))?;
        let z = layer
            .av
            .attention
            .run(op, &u, &video.memory, ap, Some(vp))?;
        video.x = residual(op, &video.x, &vg, y)?;
        a.x = residual(op, &a.x, &ag, z)?;
        self.x = layer.decoder.block.finish(op, a.x, &a.params[6..])?;
        Ok(())
    }
}

pub struct Fused {
    pub raster: Raster,
    pub video: Branch,
    pub layers: Vec<Decoder>,
    pub audio: Option<Box<Audio>>,
    pub text_tokens: usize,
    pub masked: bool,
    pub token_types: Option<Parameter>,
    pub tail: bool,
}
impl Fused {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let r = &self.raster;
        let grid = r.grid()?;
        let [frames, h, w] = grid;
        let (b, t) = (r.batch, self.text_tokens);
        if self.layers.is_empty()
            || grid.iter().any(|&v| v > 128)
            || t > 2048
            || self
                .audio
                .as_ref()
                .is_some_and(|a| a.layers.len() != self.layers.len() || a.tokens > 2048)
        {
            return Err(bad());
        }
        product(&[b, t, self.video.text.projection.input_width()])?;
        if let Some(a) = &self.audio {
            product(&[
                b,
                a.tokens,
                a.input
                    .projection
                    .input_width()
                    .max(a.output.projection.output_width()),
            ])?;
        }
        let mut g = GraphBuilder::new(limits);
        let sample = r.sample(&mut g)?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                t.into(),
                self.video.text.projection.input_width().into(),
            ],
        )?;
        let pooled = g.input(
            "pooled_projections",
            F,
            vec![b.into(), self.video.pooled.projection.input_width().into()],
        )?;
        let mask = self
            .masked
            .then(|| {
                g.input(
                    "encoder_attention_mask",
                    DataType::Bool,
                    vec![b.into(), t.into()],
                )
            })
            .transpose()?;
        let types = self
            .token_types
            .as_ref()
            .map(|table| -> Result<_> {
                Ok((
                    table,
                    g.input(
                        "visual_token_type_ids",
                        DataType::Int64,
                        vec![b.into(), frames.into()],
                    )?,
                ))
            })
            .transpose()?;
        let sound = self
            .audio
            .as_ref()
            .map(|m| -> Result<_> {
                Ok((
                    m,
                    g.input(
                        "audio_hidden_states",
                        F,
                        vec![
                            b.into(),
                            m.tokens.into(),
                            m.input.projection.input_width().into(),
                        ],
                    )?,
                ))
            })
            .transpose()?;
        let op = &mut g.ops();
        let mask = mask.map(|x| unsqueeze(op, &x, &[1, 2])).transpose()?;
        let inputs = [time, pooled, text];
        let ctx = self.video.encode(op, inputs.clone(), b, t, mask.clone())?;
        let mut sound = sound
            .map(|(m, x)| -> Result<_> {
                let ctx = m.branch.encode(op, inputs, b, t, mask)?;
                let positions = positions(
                    op,
                    b,
                    m.tokens,
                    m.input.projection.output_width(),
                    m.branch.head,
                    m.scaling,
                )?;
                Ok(Sound {
                    model: m,
                    ctx,
                    positions,
                    x: m.input.forward(op, x)?,
                })
            })
            .transpose()?;
        let mut x = r.project(op, sample, grid)?;
        if let Some((table, ids)) = types {
            let y = read_parameter_rows(op, table, &ids, F)?;
            let y = unsqueeze(op, &y, &[2])?;
            x = op.reshape_to(&x, &[0, frames as i64, (h * w) as i64, -1])?;
            x = op.add(&x, &y)?;
            x = op.reshape_to(&x, &[0, (frames * h * w) as i64, -1])?;
        }
        let positions = r.attention(op, grid, |i| {
            let f = i / (h * w);
            [
                if self.tail && f + 1 == frames { 0 } else { f },
                (i / w) % h,
                i % w,
            ]
        })?;
        for (i, l) in self.layers.iter().enumerate() {
            let mut p = l.start(op, &x, &ctx, &positions)?;
            if let Some(a) = &mut sound {
                a.update(op, i, &mut p, &ctx, &positions)?;
            }
            x = l.block.finish(op, p.x, &p.params[6..])?;
        }
        let y = r.restore(op, x, &ctx.time, grid)?;
        let a = sound
            .map(|s| s.model.output.forward(op, s.x, &s.ctx.time, true))
            .transpose()?;
        g.output("noise_pred", &y)?;
        if let Some(a) = a {
            g.output("audio_noise_pred", &a)?;
        }
        g.finish()
    }
}
pub mod tiles;
