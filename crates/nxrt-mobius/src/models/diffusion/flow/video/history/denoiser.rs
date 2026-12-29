//! Cross-conditioned denoising over three resolutions of latent history.
use super::*;
use crate::models::diffusion::patch::{
    table,
    video::{VideoTransformer, restore},
};

pub struct HistoryAttention {
    pub frames: FrameHistory,
    pub axes: [usize; 3],
    pub theta: f64,
    pub current_only_cross: bool,
    pub zero_history_time: bool,
    pub key_scales: Option<Vec<Parameter>>,
}
fn join(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(1))],
    )
}
// Keep modulation at one row per time, broadcasting each over its own
// interval instead of expanding six full-width vectors per video token.
struct Segments {
    prefix: i64,
    separate: bool,
    eps: f32,
}
impl Segments {
    fn affine(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        shift: &Value,
        scale: &Value,
    ) -> Result<Value> {
        if !self.separate {
            return affine(op, x, shift, scale, self.eps);
        }
        let mut apply = |i, lo, hi| {
            let x = segment(op, x, lo, hi)?;
            let shift = slice(op, shift, i, i + 1)?;
            let scale = slice(op, scale, i, i + 1)?;
            affine(op, &x, &shift, &scale, self.eps)
        };
        let history = apply(0, 0, self.prefix)?;
        let current = apply(1, self.prefix, i64::MAX)?;
        join(op, &history, &current)
    }
    fn add(&self, op: &mut OpBuilder<'_>, x: &Value, gate: &Value, y: Value) -> Result<Value> {
        if !self.separate {
            return residual(op, x, gate, y);
        }
        let mut apply = |i, lo, hi| {
            let y = slice(op, &y, lo, hi)?;
            let gate = slice(op, gate, i, i + 1)?;
            op.mul(&gate, &y)
        };
        let history = apply(0, 0, self.prefix)?;
        let current = apply(1, self.prefix, i64::MAX)?;
        let delta = join(op, &history, &current)?;
        op.add(x, &delta)
    }
}

fn amplify(
    op: &mut OpBuilder<'_>,
    keys: Value,
    param: &Parameter,
    prefix: i64,
    heads: usize,
) -> Result<Value> {
    let weights = read_parameter(op, param, F)?;
    let weights = op.onnx("Sigmoid", &[(&weights).into()], &[])?;
    let weights = op.onnx("Mul", &[(&weights).into(), Input::F32(9.)], &[])?;
    let weights = op.onnx("Add", &[(&weights).into(), Input::F32(1.)], &[])?;
    let weights = op.reshape_to(&weights, &[1, 1, -1, 1])?;
    let history = slice(op, &keys, 0, prefix)?;
    let history = op.reshape_to(&history, &[0, 0, heads as i64, -1])?;
    let history = op.mul(&history, &weights)?;
    let history = op.reshape_to(&history, &[0, 0, -1])?;
    let current = slice(op, &keys, prefix, i64::MAX)?;
    join(op, &history, &current)
}

impl HistoryAttention {
    pub fn build(&self, m: &VideoTransformer, limits: Limits) -> Result<Graph> {
        let [f, height, width] = m.extent;
        let (b, d) = (m.batch, m.output.input_width());
        let bad = || invalid("invalid history attention geometry");
        if m.patch != [1, 2, 2]
            || !height.is_multiple_of(2)
            || !width.is_multiple_of(2)
            || [
                b,
                d,
                f,
                height,
                width,
                m.heads,
                m.channels,
                m.output_channels,
                m.blocks.len(),
            ]
            .contains(&0)
            || m.heads.checked_mul(
                self.axes
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(bad)?,
            ) != Some(d)
            || m.control.is_some()
            || m.image.is_some()
            || m.frame_group.is_some()
            || self.key_scales.as_ref().is_some_and(|v| {
                v.len() != m.blocks.len()
                || v.iter().any(
                    |p| !matches!(p.binding().logical_shape.as_slice(),[n] if *n==1||*n==m.heads),
                )
            })
        {
            return Err(bad());
        }
        let (h, w) = (height / 2, width / 2);
        let history = self.frames.count(f, h, w)?;
        let seq = f
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .and_then(|n| n.checked_add(history))
            .ok_or_else(bad)?;
        // Bound both the projected sequence and padded inputs. A long
        // history token consumes the largest kernel, 4 x 8 x 8 samples.
        for width in [
            Some(d),
            m.channels.max(m.output_channels).checked_mul(4 * 8 * 8),
        ] {
            [b, seq, width.ok_or_else(bad)?, size_of::<f32>()]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let layout = Segments {
            prefix: history as i64,
            separate: self.zero_history_time,
            eps: m.epsilon,
        };
        let mut g = GraphBuilder::new(limits);
        let x = g.input(
            "sample",
            F,
            vec![
                b.into(),
                m.channels.into(),
                f.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let n = g.symbol("tokens")?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), n, m.text_width.into()],
        )?;
        let mut parts = self.frames.project(
            &mut g,
            b,
            m.channels,
            [h, w],
            [
                "latents_history_short",
                "latents_history_mid",
                "latents_history_long",
            ],
        )?;
        let op = &mut g.ops();
        let grid = JointGrid {
            batch: b,
            heads: m.heads,
            axes: self.axes,
            rows: h,
            columns: w,
            text: 0,
        };
        let attention = self.frames.attention(op, grid, self.theta, seq, 0)?;
        parts.push(project(
            op,
            x,
            [&m.projection[0], &m.projection[1]],
            m.patch,
        )?);
        let mut x = op.onnx(
            "Concat",
            &parts.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(1))],
        )?;
        let text = m.text.forward(op, text)?;
        let t = if layout.separate {
            let t = op.reshape_to(&t, &[0, 1])?;
            let t = op.onnx("Pad", &[(&t).into(), Input::Ints(&[0, 1, 0, 0])], &[])?;
            op.reshape_to(&t, &[-1])?
        } else {
            t
        };
        let time = m.time.forward(op, t)?;
        let active = Activation::Silu.forward(op, time.clone())?;
        let params = m.modulation.forward(op, active)?;
        let params = op.reshape_to(&params, &[b as i64, -1, 6, d as i64])?;
        let time = op.reshape_to(&time, &[b as i64, -1, d as i64])?;
        let time = if layout.separate {
            slice(op, &time, 1, 2)?
        } else {
            time
        };
        for (index, block) in m.blocks.iter().enumerate() {
            let [shift, scale, gate, ff_shift, ff_scale, ff_gate] =
                table(op, &block.table, &params, d, false)?;
            let y = layout.affine(op, &x, &shift, &scale)?;
            // After the last self-attention no operation mixes video rows.
            // Retain all history K/V but project only current queries.
            let last = index + 1 == m.blocks.len();
            let query = if last {
                slice(op, &y, layout.prefix, i64::MAX)?
            } else {
                y.clone()
            };
            let [q, mut k, v] = block.attention.project(op, query, y)?;
            if let Some(scales) = &self.key_scales {
                k = amplify(op, k, &scales[index], layout.prefix, m.heads)?;
            }
            let mut prepare = |x| attention.prepare(op, x, None, None);
            let [q, k, v] = [prepare(q)?, prepare(k)?, prepare(v)?];
            let y = if last {
                let suffix = attention.suffix(op, layout.prefix)?;
                let q = suffix.rotate(op, &q)?;
                let k = attention.rotate(op, &k)?;
                attention.attend(op, &q, &k, &v, None)?
            } else {
                attention.attend_projected(op, [q, k, v])?
            };
            let mut gates = [gate, ff_shift, ff_scale, ff_gate];
            if last {
                x = segment(op, &x, layout.prefix, i64::MAX)?;
                if layout.separate {
                    for gate in &mut gates {
                        *gate = slice(op, gate, 1, 2)?;
                    }
                }
            }
            let [gate, ff_shift, ff_scale, ff_gate] = gates;
            let layout = if last {
                &Segments {
                    separate: false,
                    prefix: 0,
                    eps: m.epsilon,
                }
            } else {
                &layout
            };
            let y = block.attention.projection.output.forward(op, y)?;
            x = layout.add(op, &x, &gate, y)?;
            x = if self.current_only_cross && !last {
                let past = slice(op, &x, 0, layout.prefix)?;
                let current = slice(op, &x, layout.prefix, i64::MAX)?;
                let y = block.condition(op, current, &text, None, m.heads)?;
                join(op, &past, &y)?
            } else {
                block.condition(op, x, &text, None, m.heads)?
            };
            let y = layout.affine(op, &x, &ff_shift, &ff_scale)?;
            let y = block.ff.forward(op, y)?;
            x = layout.add(op, &x, &ff_gate, y)?;
        }
        let [shift, scale] = table(op, &m.table, &time, d, false)?;
        let x = affine(op, &x, &shift, &scale, m.epsilon)?;
        let y = m.output.forward(op, x)?;
        let y = restore(op, y, m.extent, m.patch, m.output_channels)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

// The terminal residual reuses the current interval from the pre-norm split.
fn segment(op: &mut OpBuilder<'_>, x: &Value, lo: i64, hi: i64) -> Result<Value> {
    let mut key = b"history.segment".to_vec();
    key.extend_from_slice(&lo.to_le_bytes());
    key.extend_from_slice(&hi.to_le_bytes());
    op.memo_value(x, key, |op| slice(op, x, lo, hi))
}
