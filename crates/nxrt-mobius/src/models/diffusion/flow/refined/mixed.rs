//! Parallel self- and cross-attention with a learned gate for each query head.
use super::*;
use crate::{functional::SdpaScale, models::diffusion::phase_tables};

pub struct MixedAttention {
    pub image: AttentionStream,
    pub text: AttentionStream,
    pub text_norm: RmsNorm,
    pub gate: Parameter,
    pub output: Linear,
}
struct AttentionInputs {
    spatial: JointAttention,
    text: Value,
    mask: Value,
    scale: Option<SdpaScale>,
}
impl MixedAttention {
    fn forward(&self, op: &mut OpBuilder<'_>, x: Value, inputs: &AttentionInputs) -> Result<Value> {
        let attn = &inputs.spatial;
        let [q, k, v] = attn.project(op, &self.image, &x)?;
        let q = attn.rotate(op, &q)?;
        let k = attn.rotate(op, &k)?;
        let local = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::ExplicitHeads,
                mask: None,
                scale: inputs.scale,
                right_aligned_causal: None,
            },
        )?;
        let text = self.text_norm.forward(op, inputs.text.clone())?;
        let [q, k, v] = attn.project_from(op, &self.text, &x, &text)?;
        let q = attn.rotate(op, &q)?;
        let cross = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::ExplicitHeads,
                mask: Some(&inputs.mask),
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        let gate = read_parameter(op, &self.gate, F)?;
        let gate = op.unary("Tanh", &gate)?;
        let gate = op.reshape_to(&gate, &[1, attn.heads as i64, 1, 1])?;
        let y = residual(op, &local, &gate, cross)?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &[0, 0, attn.heads as i64 * attn.width])?;
        self.output.forward(op, y)
    }
}

pub struct MixedFlow {
    pub patches: PatchGrid,
    pub heads: usize,
    pub text_tokens: usize,
    pub time: TimeEmbedding,
    pub caption_norm: LayerNorm,
    pub caption: Linear,
    pub layers: Vec<Refiner<MixedAttention>>,
    pub final_scale: Linear,
    pub output: Linear,
    pub resolution_scale: f64,
    pub watershed: f32,
    pub base_sequence: Option<usize>,
}

impl MixedFlow {
    // Row and column frequency pairs alternate. Share both schedules across
    // all blocks, selecting once per request using the first timestep.
    fn phases(
        &self,
        op: &mut OpBuilder<'_>,
        time: &Value,
        rows: usize,
        cols: usize,
        head: usize,
    ) -> Result<[Value; 2]> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("invalid image extent"))?;
        let bytes = n
            .checked_mul(head)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| invalid("rotary table overflow"))?;
        let ratio = self.resolution_scale;
        if !ratio.is_finite() || ratio <= 0. || !head.is_multiple_of(4) || head == 0 || n == 0 {
            return Err(invalid("invalid two-axis rotary geometry"));
        }
        op.check_inline_budget(
            bytes
                .checked_mul(if ratio == 1. { 1 } else { 2 })
                .ok_or_else(|| invalid("rotary schedule overflow"))?,
        )?;
        let bank = |linear: f64, ntk: f64| {
            let mut cos = Vec::with_capacity(bytes / 2);
            let mut sin = Vec::with_capacity(bytes / 2);
            let frequencies = (0..head / 4)
                .map(|j| (10000. * ntk).powf(-((4 * j) as f64) / head as f64) / linear)
                .collect::<Vec<_>>();
            for i in 0..n {
                for &f in &frequencies {
                    for axis in [i / cols, i % cols] {
                        let (s, c) = (axis as f64 * f).sin_cos();
                        cos.extend((c as f32).to_le_bytes());
                        sin.extend((s as f32).to_le_bytes());
                    }
                }
            }
            [cos, sin]
        };
        let [a, b] = phase_tables(op, F, 1, n, head, bank(ratio, 1.))?;
        let pair = if ratio == 1. {
            [a, b]
        } else {
            let [c, d] = phase_tables(op, F, 1, n, head, bank(1., ratio))?;
            let t = op.onnx("Gather", &[time.into(), Input::I64(0)], &[])?;
            let early = op.onnx("Less", &[(&t).into(), Input::F32(self.watershed)], &[])?;
            let mut pick = |x: &Value, y: &Value| {
                op.onnx("Where", &[(&early).into(), x.into(), y.into()], &[])
            };
            [pick(&a, &c)?, pick(&b, &d)?]
        };
        if self.patches.batch == 1 {
            return Ok(pair);
        }
        let mut expand = |x: &Value| {
            op.onnx(
                "Expand",
                &[
                    x.into(),
                    Input::Ints(&[self.patches.batch as i64, n as i64, head as i64 / 2]),
                ],
                &[],
            )
        };
        Ok([expand(&pair[0])?, expand(&pair[1])?])
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let grid = &self.patches;
        let [h, w] = grid.extent;
        let b = grid.batch;
        let p = grid.patch;
        if self.heads == 0
            || !grid.width.is_multiple_of(self.heads)
            || p == 0
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
        {
            return Err(invalid("invalid mixed attention dimensions"));
        }
        let head = grid.width / self.heads;
        let mut g = GraphBuilder::new(limits);
        let image = g.input(
            "sample",
            F,
            vec![b.into(), grid.channels.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                self.text_tokens.into(),
                self.caption.input_width().into(),
            ],
        )?;
        let mask = g.input(
            "encoder_attention_mask",
            F,
            vec![b.into(), self.text_tokens.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let phases = self.phases(op, &time, h / p, w / p, head)?;
        let spatial = JointAttention {
            phases: Some(phases),
            mask: None,
            heads: self.heads,
            width: head as i64,
        };
        let n = (h / p) * (w / p);
        // A single key always has probability one, including at log(1) = 0.
        let scale = self
            .base_sequence
            .filter(|&base| n > 1 && n != base)
            .map(|base| SdpaScale::new(((n as f64).log(base as f64) / head as f64).sqrt() as f32))
            .transpose()?;
        let visible = op.cast(&mask, DataType::Bool)?;
        let visible = unsqueeze(op, &visible, &[1, 2])?;
        let weights = unsqueeze(op, &mask, &[2])?;
        let masked = op.mul(&text, &weights)?;
        let mut sum = |x: &Value| {
            op.onnx(
                "ReduceSum",
                &[x.into(), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )
        };
        let pool = sum(&masked)?;
        let lengths = sum(&weights)?;
        let pool = op.div(&pool, &lengths)?;
        let pool = self.caption_norm.forward(op, pool)?;
        let pool = self.caption.forward(op, pool)?;
        let time = self.time.forward(op, time)?;
        let cond = op.add(&time, &pool)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let cond = unsqueeze(op, &cond, &[1])?;
        let inputs = AttentionInputs {
            spatial,
            text,
            mask: visible,
            scale,
        };
        let mut x = grid.embed(op, image)?;
        for block in &self.layers {
            x = block.forward_with(op, x, &cond, None, None, |op, y| {
                block.attention.forward(op, y, &inputs)
            })?;
        }
        let y = final_projection(op, x, cond, &self.final_scale, &self.output)?;
        let y = grid.restore(op, y, self.output.output_width() / p / p)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
