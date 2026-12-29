//! Joint text and video blocks with independent residual gates.
use super::super::flow::{AttentionStream, JointAttention, JointGrid};
use super::*;
pub mod identity;
pub mod view;

pub struct ModulatedPair {
    pub norm: LayerNorm,
    pub projection: Linear,
}

impl ModulatedPair {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        time: &Value,
        x: &Value,
        text: &Value,
        d: usize,
    ) -> Result<[Value; 4]> {
        let [s, a, g, ts, ta, tg] = modulate(op, &self.projection, time, d)?;
        let x = self.norm.forward(op, x.clone())?;
        let text = self.norm.forward(op, text.clone())?;
        Ok([
            shifted_scale(op, &x, &s, &a)?,
            shifted_scale(op, &text, &ts, &ta)?,
            g,
            tg,
        ])
    }
}
pub struct TextBranch {
    pub stream: AttentionStream,
    pub projection: Linear,
    pub ff: Mlp,
}
pub enum TextProjection {
    Shared,
    /// Reuse QKV and feed-forward weights, but return raw text attention.
    BypassOutput,
    Separate(Box<TextBranch>),
}
pub struct JointLayer {
    pub attention_norm: ModulatedPair,
    pub stream: AttentionStream,
    pub projection: Linear,
    pub text: TextProjection,
    pub ff_norm: ModulatedPair,
    pub ff: Mlp,
    pub after: Option<LayerNorm>,
}

pub enum Positions {
    Additive { spatial: f32, temporal: f32 },
    Rotary { base: [usize; 2] },
}
pub struct JointVideo {
    pub identity: Option<Box<identity::Identity>>,
    pub batch: usize,
    pub frames: usize,
    pub extent: [usize; 2],
    pub channels: usize,
    pub output_channels: usize,
    pub patch: usize,
    pub temporal: usize,
    pub channels_first: bool,
    pub text_tokens: usize,
    pub heads: usize,
    pub positions: Positions,
    pub input: [Parameter; 2],
    pub caption: Linear,
    pub features: TimeFeatures,
    pub time: Mlp,
    pub offset: Option<Mlp>,
    pub layers: Vec<JointLayer>,
    pub final_norm: LayerNorm,
    pub output_norm: LayerNorm,
    pub modulation: Linear,
    pub output: Linear,
}

fn join(op: &mut OpBuilder<'_>, text: &Value, video: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[text.into(), video.into()],
        &[("axis", Attribute::Int(1))],
    )
}

// Fit the projected frame to the training grid, rounding crop boundaries
// to nearest even as in the upstream resize helper.
fn crop([h, w]: [usize; 2], [bh, bw]: [usize; 2]) -> [[f64; 2]; 2] {
    let scale = (bh as f64 / h as f64).min(bw as f64 / w as f64);
    std::array::from_fn(|axis| {
        let n = [h, w][axis] as f64;
        let size = (n * scale).round_ties_even();
        let start = (([bh, bw][axis] as f64 - size) / 2.).round_ties_even();
        let step = if n == 1. {
            0.
        } else {
            ((start + size) * (n - 1.) / n - start) / (n - 1.)
        };
        [start, step]
    })
}

impl JointVideo {
    fn position(
        &self,
        op: &mut OpBuilder<'_>,
        [f, h, w]: [usize; 3],
        x: Value,
    ) -> Result<(Value, JointAttention)> {
        let d = self.caption.output_width();
        let width = d / self.heads;
        let t = self.text_tokens;
        match self.positions {
            Positions::Rotary { base } => {
                if !width.is_multiple_of(16) || base.contains(&0) {
                    return Err(invalid("expected three even rotary axes"));
                }
                let [[top, dy], [left, dx]] = crop([h, w], base);
                let grid = JointGrid {
                    batch: self.batch,
                    text: t,
                    rows: h,
                    columns: w,
                    heads: self.heads,
                    axes: [width / 4, 3 * width / 8, 3 * width / 8],
                };
                let attn = grid.continuous_attention(op, F, 10000., t + f * h * w, |i| {
                    if i < t {
                        return [0.; 4];
                    }
                    let j = i - t;
                    [
                        (j / (h * w)) as f64,
                        top + dy * ((j / w) % h) as f64,
                        left + dx * (j % w) as f64,
                        0.,
                    ]
                })?;
                Ok((x, attn))
            }
            Positions::Additive { spatial, temporal } => {
                if !d.is_multiple_of(16)
                    || [spatial, temporal]
                        .into_iter()
                        .any(|v| !v.is_finite() || v <= 0.)
                {
                    return Err(invalid("invalid video position scale or dimension"));
                }
                // Broadcast three small axis banks over disjoint channel slices.
                let widths = [d / 4, 3 * d / 8, 3 * d / 8];
                let x = op.reshape_to(&x, &[0, f as i64, h as i64, w as i64, d as i64])?;
                let x = axis_banks(
                    op,
                    x,
                    widths,
                    [(1, f, temporal), (3, w, spatial), (2, h, spatial)],
                )?;
                Ok((
                    op.reshape_to(&x, &[0, -1, d as i64])?,
                    JointAttention::without_positions(self.heads, width),
                ))
            }
        }
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (b, t, d, p, pt, c, out) = (
            self.batch,
            self.text_tokens,
            self.caption.output_width(),
            self.patch,
            self.temporal,
            self.channels,
            self.output_channels,
        );
        let [h, w] = self.extent;
        let bad = || invalid("invalid joint video dimensions");
        if [
            b,
            t,
            d,
            p,
            pt,
            c,
            out,
            h,
            w,
            self.frames,
            self.heads,
            self.layers.len(),
        ]
        .contains(&0)
            || !d.is_multiple_of(self.heads)
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || !self.frames.is_multiple_of(pt)
        {
            return Err(bad());
        }
        let extent = [self.frames / pt, h / p, w / p];
        let n = extent
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(bad)?;
        for dims in [
            [b, self.frames, h, w, c.max(out)],
            [
                b,
                t.checked_add(n).ok_or_else(bad)?,
                1,
                1,
                d.max(self.caption.input_width()),
            ],
        ] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let mut g = GraphBuilder::new(limits);
        let mut shape = vec![b.into(), self.frames.into(), c.into(), h.into(), w.into()];
        if self.channels_first {
            shape.swap(1, 2);
        }
        let x = g.input("sample", F, shape)?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.caption.input_width().into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let offset = self
            .offset
            .as_ref()
            .map(|m| -> Result<_> { Ok((m, g.input("ofs", F, vec![b.into()])?)) })
            .transpose()?;
        let face = self
            .identity
            .as_ref()
            .map(|m| m.extract(&mut g, b, self.layers.len()))
            .transpose()?;
        let op = &mut g.ops();
        let time = self.features.forward(op, time)?;
        let mut time = self.time.forward(op, time)?;
        if let Some((m, v)) = offset {
            let f = TimeFeatures {
                width: self.modulation.input_width(),
                frequency_shift: self.features.frequency_shift,
                max_period: self.features.max_period,
                cosine_first: self.features.cosine_first,
            }
            .forward(op, v)?;
            let y = m.forward(op, f)?;
            time = op.add(&time, &y)?;
        }
        let time = Activation::Silu.forward(op, time)?;
        let mut text = self.caption.forward(op, text)?;
        let x = if self.channels_first {
            x
        } else {
            op.transpose(&x, &[0, 2, 1, 3, 4])?
        };
        let x = video::project(op, x, [&self.input[0], &self.input[1]], [pt, p, p])?;
        let (p, pt) = (p as i64, pt as i64);
        let (mut x, attention) = self.position(op, extent, x)?;
        let split = |op: &mut OpBuilder<'_>, x: &Value| -> Result<[Value; 2]> {
            op.onnx_multi(
                "Split",
                2,
                &[x.into(), Input::Ints(&[t as i64, n as i64])],
                &[("axis", Attribute::Int(1))],
            )?
            .try_into()
            .map_err(|_| bad())
        };
        for (i, l) in self.layers.iter().enumerate() {
            // Every caption row still participates in the final attention.
            // Projection, residuals and feed-forward are row-local, so the
            // output head only needs the video suffix after that attention.
            let last = i + 1 == self.layers.len();
            let (video, caption, gate, tgate) = if last {
                let norm = &l.attention_norm;
                let [s, a, g, ts, ta] =
                    selected_modulation(op, &norm.projection, &time, d, 6, [0, 1, 2, 3, 4])?;
                let image = norm.norm.forward(op, x.clone())?;
                let caption = norm.norm.forward(op, text.clone())?;
                (
                    shifted_scale(op, &image, &s, &a)?,
                    shifted_scale(op, &caption, &ts, &ta)?,
                    g,
                    None,
                )
            } else {
                let [v, c, g, tg] = l.attention_norm.apply(op, &time, &x, &text, d)?;
                (v, c, g, Some(tg))
            };
            let y = if let TextProjection::Separate(other) = &l.text {
                attention.forward(op, &l.stream, &video, Some((&other.stream, &caption)))?
            } else {
                let joint = join(op, &caption, &video)?;
                attention.forward(op, &l.stream, &joint, None)?
            };
            if let Some(tgate) = tgate {
                let [ty, y] = if matches!(l.text, TextProjection::Shared) {
                    let y = l.projection.forward(op, y)?;
                    split(op, &y)?
                } else {
                    let [ty, y] = split(op, &y)?;
                    let ty = if let TextProjection::Separate(other) = &l.text {
                        other.projection.forward(op, ty)?
                    } else {
                        ty
                    };
                    [ty, l.projection.forward(op, y)?]
                };
                x = residual(op, &x, &gate, y)?;
                text = residual(op, &text, &tgate, ty)?;
                let [video, caption, gate, tgate] = l.ff_norm.apply(op, &time, &x, &text, d)?;
                let [ty, y] = if let TextProjection::Separate(other) = &l.text {
                    [other.ff.forward(op, caption)?, l.ff.forward(op, video)?]
                } else {
                    let joint = join(op, &caption, &video)?;
                    let y = l.ff.forward(op, joint)?;
                    split(op, &y)?
                };
                let after = |op: &mut OpBuilder<'_>, v: Value| match &l.after {
                    Some(norm) => norm.forward(op, v),
                    None => Ok(v),
                };
                let y = after(op, y)?;
                let ty = after(op, ty)?;
                x = residual(op, &x, &gate, y)?;
                text = residual(op, &text, &tgate, ty)?;
            } else {
                let rows = super::super::flow::slice_axis(op, &y, t as i64, i64::MAX, 1)?;
                let y = l.projection.forward(op, rows)?;
                x = residual(op, &x, &gate, y)?;
                let [s, a, g] =
                    selected_modulation(op, &l.ff_norm.projection, &time, d, 6, [0, 1, 2])?;
                let image = l.ff_norm.norm.forward(op, x.clone())?;
                let image = shifted_scale(op, &image, &s, &a)?;
                let mut y = l.ff.forward(op, image)?;
                if let Some(norm) = &l.after {
                    y = norm.forward(op, y)?;
                }
                x = residual(op, &x, &g, y)?;
            }
            if let (Some(m), Some(features)) = (&self.identity, &face) {
                x = m.inject(op, i, features, x)?;
            }
        }
        let x = self.final_norm.forward(op, x)?;
        let x = self.output_norm.forward(op, x)?;
        let [shift, scale] = modulate(op, &self.modulation, &time, d)?;
        let x = shifted_scale(op, &x, &shift, &scale)?;
        let y = self.output.forward(op, x)?;
        let [f, rows, cols] = extent.map(|v| v as i64);
        let y = op.reshape_to(&y, &[0, f, rows, cols, out as i64, pt, p, p])?;
        let mut perm = [0, 1, 5, 4, 2, 6, 3, 7];
        let mut shape = [0, self.frames as i64, out as i64, h as i64, w as i64];
        if self.channels_first {
            perm[1..4].rotate_right(1);
            shape.swap(1, 2);
        }
        let y = op.transpose(&y, &perm)?;
        let y = op.reshape_to(&y, &shape)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

fn axis_banks<const N: usize>(
    op: &mut OpBuilder<'_>,
    x: Value,
    widths: [usize; N],
    axes: [(usize, usize, f32); N],
) -> Result<Value> {
    let mut parts = split_last(op, &x, &widths)?;
    for (i, (axis, n, scale)) in axes.into_iter().enumerate() {
        let mut shape = vec![1; N + 2];
        shape[N + 1] = widths[i];
        shape[axis] = n;
        op.check_inline_budget(n * widths[i] * 4)?;
        let bank = op.constant(&TensorData::from_raw(
            F,
            shape,
            position_bank(n, widths[i], scale),
        ))?;
        parts[i] = op.add(&parts[i], &bank)?;
    }
    let inputs = parts.iter().map(Input::from).collect::<Vec<_>>();
    op.onnx(
        "Concat",
        &inputs,
        &[("axis", Attribute::Int((N + 1) as i64))],
    )
}
