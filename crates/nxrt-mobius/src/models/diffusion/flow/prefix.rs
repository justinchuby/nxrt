//! Shared-weight blocks over a causal text prefix and a bidirectional target.
use super::super::unsqueeze;
use super::*;
use crate::nn::{GatedMlp, LayerNorm, Mlp};

pub struct PrefixBlock {
    pub attention: AttentionStream,
    pub output: Linear,
    pub mlp: GatedMlp,
}
pub struct PrefixFlow {
    pub grid: JointGrid,
    pub text_width: usize,
    pub image: Linear,
    pub text_norm: RmsNorm,
    pub text: Mlp,
    pub time: TimeEmbedding,
    pub modulation: Linear,
    pub blocks: Vec<PrefixBlock>,
    pub final_scale: Linear,
    pub output: Linear,
    pub epsilon: f32,
    pub zero_prefix_time: bool,
}

impl JointAttention {
    fn prefix(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &AttentionStream,
        x: &Value,
        split: i64,
    ) -> Result<Value> {
        let [q, k, v] = self.project(op, stream, x)?;
        let q = self.rotate(op, &q)?;
        let k = self.rotate(op, &k)?;
        self.attend_spans(op, [q, k, v], &[(split, true)])
    }

    // Each span sees the keys through its own end. Right-aligned causal
    // attention accounts for all earlier spans. The target sees all keys.
    pub(super) fn attend_spans(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        spans: &[(i64, bool)],
    ) -> Result<Value> {
        let mut start = 0;
        let mut outputs = Vec::with_capacity(spans.len() + 1);
        for &(end, causal) in spans {
            let query = slice_axis(op, &q, start, end, 2)?;
            let key = slice_axis(op, &k, 0, end, 2)?;
            let value = slice_axis(op, &v, 0, end, 2)?;
            let rows = if causal && start > 0 {
                // A sliced causal query starts after earlier image/text spans.
                // Attention input 7 moves the diagonal by valid_keys - query_len.
                let batch = op
                    .type_info(&query)?
                    .and_then(|t| t.shape.first()?.as_const())
                    .ok_or_else(|| invalid("prefix attention requires a fixed batch"))?;
                let stop = op.literal_value(Input::I64(end))?;
                let mut length_key = b"attention.prefix_lengths".to_vec();
                length_key.extend_from_slice(&batch.to_le_bytes());
                let lengths = op.memo_value(&stop, length_key, |op| {
                    op.onnx("Expand", &[(&stop).into(), Input::Ints(&[batch])], &[])
                })?;
                let y = op.onnx(
                    "Attention",
                    &[
                        (&query).into(),
                        (&key).into(),
                        (&value).into(),
                        Input::Missing,
                        Input::Missing,
                        Input::Missing,
                        (&lengths).into(),
                    ],
                    &[("is_causal", Attribute::Int(1))],
                )?;
                self.merge_heads(op, &y)?
            } else {
                self.attend(op, &query, &key, &value, causal.then_some(true))?
            };
            outputs.push(rows);
            start = end;
        }
        let target = slice_axis(op, &q, start, i64::MAX, 2)?;
        outputs.push(self.attend(op, &target, &k, &v, None)?);
        let inputs: Vec<_> = outputs.iter().map(Input::Value).collect();
        op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])
    }
}

impl PrefixFlow {
    pub fn build(self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let attention =
            grid.positioned_attention(&mut g.ops(), F, 10000., JointPositions::CenteredAfterText)?;
        let b = grid.batch;
        let d = attention.heads * attention.width as usize;
        if self.blocks.is_empty() || self.image.output_width() != d {
            return Err(invalid("invalid prefix transformer geometry"));
        }
        let n = grid.rows * grid.columns;
        let x = g.input(
            "sample",
            F,
            vec![b.into(), n.into(), self.image.input_width().into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), grid.text.into(), self.text_width.into()],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let x = self.image.forward(op, x)?;
        let text = self.text_norm.with_scale_offset(1.)?.forward(op, text)?;
        let text = self.text.forward(op, text)?;
        let mut x = op.onnx(
            "Concat",
            &[(&text).into(), (&x).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let t = op.onnx("Mul", &[(&t).into(), Input::F32(1000.)], &[])?;
        // One shared zero-time embedding is sufficient for every prefix row.
        let (t, mask) = if self.zero_prefix_time {
            let time = op.onnx("Pad", &[(&t).into(), Input::Ints(&[0, 1])], &[])?;
            let indices = op.onnx(
                "Range",
                &[
                    Input::I64(0),
                    Input::I64((grid.text + n) as i64),
                    Input::I64(1),
                ],
                &[],
            )?;
            let target = op.onnx(
                "GreaterOrEqual",
                &[(&indices).into(), Input::I64(grid.text as i64)],
                &[],
            )?;
            (time, Some(unsqueeze(op, &target, &[0, 2])?))
        } else {
            (t, None)
        };
        let time = self.time.forward(op, t)?;
        let active = Activation::Silu.forward(op, time)?;
        let select = |op: &mut OpBuilder<'_>, linear: &Linear| -> Result<Value> {
            let y = linear.forward(op, active.clone())?;
            let y = unsqueeze(op, &y, &[1])?;
            if let Some(mask) = &mask {
                let real = slice_axis(op, &y, 0, b as i64, 0)?;
                let zero = slice_axis(op, &y, b as i64, b as i64 + 1, 0)?;
                op.onnx("Where", &[mask.into(), (&real).into(), (&zero).into()], &[])
            } else {
                Ok(y)
            }
        };
        let params = select(op, &self.modulation)?;
        let [a, ga, m, gm]: [Value; 4] = split_last(op, &params, &[d; 4])?
            .try_into()
            .map_err(|_| invalid("expected four modulation vectors"))?;
        let factor =
            |op: &mut OpBuilder<'_>, x: &Value| op.onnx("Add", &[x.into(), Input::F32(1.)], &[]);
        let a = factor(op, &a)?;
        let m = factor(op, &m)?;
        let ga = op.unary("Tanh", &ga)?;
        let gm = op.unary("Tanh", &gm)?;
        let norm = LayerNorm::without_affine(self.epsilon, F)?;
        for block in self.blocks {
            let y = norm.forward(op, x.clone())?;
            let y = op.mul(&y, &a)?;
            let y = attention.prefix(op, &block.attention, &y, grid.text as i64)?;
            let y = block.output.forward(op, y)?;
            x = residual(op, &x, &ga, y)?;
            let y = norm.forward(op, x.clone())?;
            let y = op.mul(&y, &m)?;
            let y = block.mlp.forward(op, y)?;
            x = residual(op, &x, &gm, y)?;
        }
        let scale = select(op, &self.final_scale)?;
        let scale = factor(op, &scale)?;
        let y = norm.forward(op, x)?;
        let y = op.mul(&y, &scale)?;
        let y = self.output.forward(op, y)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
