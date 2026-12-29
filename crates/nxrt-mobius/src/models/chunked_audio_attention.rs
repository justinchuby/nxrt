//! Offline local attention with chunk-relative projected sinusoidal scores.
use super::causal_glu_conv::{ClippedProjection, clip_audio};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, RmsNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::num::NonZeroUsize;

pub struct ChunkedAudioAttention {
    pub heads: NonZeroUsize,
    pub chunk: NonZeroUsize,
    pub left: NonZeroUsize,
    pub right: usize,
    pub cap: f32,
    pub invalid_logit: f32,
    pub clip: f32,
    pub dtype: DataType,
    pub pre_norm: RmsNorm,
    pub post_norm: RmsNorm,
    pub query: ClippedProjection,
    pub key: ClippedProjection,
    pub value: ClippedProjection,
    pub output: ClippedProjection,
    pub relative_key: Linear,
    pub dim_scale: Parameter,
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("chunked audio attention: {message}"))
}

fn axis(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, indices: Input<'_>, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), indices],
        &[("axis", Attribute::Int(axis))],
    )
}

fn range(op: &mut OpBuilder<'_>, end: Input<'_>) -> Result<Value> {
    op.onnx("Range", &[Input::I64(0), end, Input::I64(1)], &[])
}

impl ChunkedAudioAttention {
    pub fn forward(&self, op: &mut OpBuilder<'_>, input: Value, mask: &Value) -> Result<Value> {
        let hidden = self.query.linear.input_width();
        let heads = self.heads.get();
        let dim = hidden / heads;
        if hidden == 0
            || !hidden.is_multiple_of(heads)
            || !hidden.is_multiple_of(2)
            || [hidden, heads, self.chunk.get(), self.left.get(), self.right]
                .into_iter()
                .any(|n| i64::try_from(n).is_err())
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
            || !self.cap.is_finite()
            || self.cap <= 0.
            || !self.invalid_logit.is_finite()
            || !self.clip.is_finite()
            || self.clip <= 0.
        {
            return Err(invalid(
                "expected valid grouped dimensions, floating dtype, and finite source logit and clip settings",
            ));
        }
        let chunk = self.chunk.get() as i64;
        let past = self.left.get() as i64 - 1;
        let right = self.right as i64;
        let context = chunk
            .checked_add(past)
            .and_then(|n| n.checked_add(right))
            .filter(|&n| n < i64::MAX)
            .ok_or_else(|| invalid("context size exceeds Int64"))?;
        let positions = context / 2 + 1;
        if positions > context - chunk + 2 {
            return Err(invalid(
                "relative shift would read a nonzero score from the previous query; use the released chunk and context geometry",
            ));
        }
        let d = dim as i64;
        let h = heads as i64;
        let shape = op.shape(&input)?;
        let t = gather(op, &shape, Input::I64(1), 0)?;
        let time = range(op, (&t).into())?;
        let within = op.onnx("Mod", &[(&time).into(), Input::I64(chunk)], &[])?;
        let start = op.sub(&time, &within)?;
        let start = op.onnx("Sub", &[(&start).into(), Input::I64(past)], &[])?;
        let start = axis(op, &start, &[-1])?;
        let mut key = b"audio/context_offsets".to_vec();
        key.extend_from_slice(&context.to_le_bytes());
        let offsets = op.memo_value(mask, key, |op| range(op, Input::I64(context)))?;
        let key_index = op.add(&start, &offsets)?;
        let nonnegative = op.onnx("GreaterOrEqual", &[(&key_index).into(), Input::I64(0)], &[])?;
        let before_end = op.onnx("Less", &[(&key_index).into(), (&t).into()], &[])?;
        let in_bounds = op.onnx("And", &[(&nonnegative).into(), (&before_end).into()], &[])?;
        let index = op.onnx(
            "Where",
            &[(&in_bounds).into(), (&key_index).into(), (&t).into()],
            &[],
        )?;

        let time = axis(op, &time, &[-1])?;
        let distance = op.sub(&time, &key_index)?;
        let left = op.onnx("Less", &[(&distance).into(), Input::I64(past)], &[])?;
        let signed_right = if right == 0 { 0 } else { 1 - right };
        let right = op.onnx(
            "GreaterOrEqual",
            &[(&distance).into(), Input::I64(signed_right)],
            &[],
        )?;
        let visible = op.onnx("And", &[(&left).into(), (&right).into()], &[])?;
        let mask = op.onnx("Pad", &[mask.into(), Input::Ints(&[0, 0, 0, 1])], &[])?;
        let mask = gather(op, &mask, (&index).into(), 1)?;
        let mask = op.onnx("And", &[(&mask).into(), (&visible).into()], &[])?;
        let mask = axis(op, &mask, &[2, 3])?;

        let x = clip_audio(op, &input, self.clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.pre_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        let q = self.query.forward(op, x.clone(), self.dtype)?;
        let k = self.key.forward(op, x.clone(), self.dtype)?;
        let v = self.value.forward(op, x, self.dtype)?;
        let heads_view = |op: &mut OpBuilder<'_>, x: Value| {
            let x = op.cast(&x, DataType::Float32)?;
            op.reshape_to(&x, &[0, 0, h, d])
        };
        let q = heads_view(op, q)?;
        let k = heads_view(op, k)?;
        let v = heads_view(op, v)?;
        let q = op.onnx(
            "Mul",
            &[
                (&q).into(),
                Input::F32(((dim as f64).sqrt().recip() / 2f64.ln()) as f32),
            ],
            &[],
        )?;
        let scale = read_parameter(op, &self.dim_scale, self.dtype)?;
        let scale = op.cast(&scale, DataType::Float32)?;
        let scale = op.unary("Softplus", &scale)?;
        let scale = op.cast(&scale, self.dtype)?;
        let scale = op.cast(&scale, DataType::Float32)?;
        let q = op.mul(&q, &scale)?;
        let k = op.onnx(
            "Mul",
            &[
                (&k).into(),
                Input::F32((std::f64::consts::E.ln_1p() / 2f64.ln()) as f32),
            ],
            &[],
        )?;
        let q = axis(op, &q, &[3])?;
        let context_rows = |op: &mut OpBuilder<'_>, x: &Value| {
            let x = op.onnx(
                "Pad",
                &[x.into(), Input::Ints(&[0, 0, 0, 0, 0, 1, 0, 0])],
                &[],
            )?;
            gather(op, &x, (&index).into(), 1)
        };
        let k = context_rows(op, &k)?;
        let v = context_rows(op, &v)?;
        let k = op.transpose(&k, &[0, 1, 3, 4, 2])?;
        let scores = op.matmul(&q, &k)?;

        let bytes = (positions as usize)
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("relative position table size overflows"))?;
        op.check_inline_budget(bytes)?;
        let half = hidden / 2;
        let step = -(10000f64.ln() / (half - 1).max(1) as f64) as f32;
        let table = (0..positions)
            .rev()
            .flat_map(|row| {
                (0..hidden).flat_map(move |i| {
                    let angle = row as f32 * (step * (i % half) as f32).exp();
                    (if i < half { angle.sin() } else { angle.cos() }).to_le_bytes()
                })
            })
            .collect();
        let table = op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![positions as usize, hidden],
            table,
        ))?;
        let table = op.cast(&table, self.dtype)?;
        let table = self.relative_key.forward(op, table)?;
        let table = op.cast(&table, DataType::Float32)?;
        let table = op.reshape_to(&table, &[positions, h, d])?;
        let table = op.onnx(
            "Pad",
            &[(&table).into(), Input::Ints(&[0, 0, 0, 1, 0, 0])],
            &[],
        )?;
        // The source flattens with stride context+1, then reshapes with stride context.
        // Cells from the preceding query land in its zero-padded suffix.
        let within = axis(op, &within, &[-1])?;
        let rel_index = op.sub(&offsets, &within)?;
        let rel_index = op.onnx("Mod", &[(&rel_index).into(), Input::I64(context + 1)], &[])?;
        let present = op.onnx("Less", &[(&rel_index).into(), Input::I64(positions)], &[])?;
        let rel_index = op.onnx(
            "Where",
            &[
                (&present).into(),
                (&rel_index).into(),
                Input::I64(positions),
            ],
            &[],
        )?;
        let relative = gather(op, &table, (&rel_index).into(), 0)?;
        let relative = op.transpose(&relative, &[0, 2, 3, 1])?;
        let relative = op.matmul(&q, &relative)?;
        let scores = op.add(&scores, &relative)?;
        let scores = op.onnx("Div", &[(&scores).into(), Input::F32(self.cap)], &[])?;
        let scores = op.unary("Tanh", &scores)?;
        let scores = op.onnx("Mul", &[(&scores).into(), Input::F32(self.cap)], &[])?;
        let scores = op.onnx(
            "Where",
            &[
                (&mask).into(),
                (&scores).into(),
                Input::F32(self.invalid_logit),
            ],
            &[],
        )?;
        let p = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let v = op.transpose(&v, &[0, 1, 3, 2, 4])?;
        let x = op.matmul(&p, &v)?;
        let x = op.reshape_to(&x, &[0, 0, hidden as i64])?;
        let x = op.cast(&x, self.dtype)?;
        let x = self.output.forward(op, x, self.dtype)?;
        let x = clip_audio(op, &x, self.clip, self.dtype)?;
        let x = op.cast(&x, DataType::Float32)?;
        let x = self.post_norm.forward(op, x)?;
        let x = op.cast(&x, self.dtype)?;
        op.add(&input, &x)
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let x = graph.input(
            "audio_hidden_states",
            self.dtype,
            vec![batch, frames, self.query.linear.input_width().into()],
        )?;
        let mask = graph.input("audio_attention_mask", DataType::Bool, vec![batch, frames])?;
        let y = self.forward(&mut graph.ops(), x, &mask)?;
        graph.output("attended_audio_states", &y)?;
        graph.finish()
    }
}
