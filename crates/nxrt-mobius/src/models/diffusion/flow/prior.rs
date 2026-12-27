//! Prediction-token prior over text, global conditioning and a noisy embedding.
use super::*;
use crate::{
    builder::Parameter,
    models::diffusion::unsqueeze,
    nn::{LayerNorm, Mlp, read_parameter},
};

pub struct PriorBlock {
    pub norm: LayerNorm,
    pub attention: CaptionAttention,
    pub ff_norm: LayerNorm,
    pub ff: Mlp,
}

pub struct EmbeddingPrior {
    pub batch: usize,
    pub tokens: usize,
    pub heads: usize,
    pub masked: bool,
    pub text: Linear,
    pub projected_norm: Option<LayerNorm>,
    pub projected: Linear,
    pub time: TimeEmbedding,
    pub sample: Linear,
    pub prediction: Parameter,
    pub positions: Parameter,
    pub input_norm: Option<LayerNorm>,
    pub blocks: Vec<PriorBlock>,
    pub norm: LayerNorm,
    pub output: Linear,
    pub mean: Parameter,
    pub std: Parameter,
}

// Diffusers adds two finite penalties. Keep them additive even for fully
// masked prefixes and broadcast across heads instead of repeating the mask.
fn attention_bias(op: &mut OpBuilder<'_>, mask: &Value, length: i64) -> Result<Value> {
    let mask = op.cast(mask, F)?;
    let blocked = op.onnx("Sub", &[Input::F32(1.), (&mask).into()], &[])?;
    let blocked = op.onnx("Pad", &[(&blocked).into(), Input::Ints(&[0, 0, 0, 4])], &[])?;
    let blocked = unsqueeze(op, &blocked, &[1, 2])?;
    let indices: Vec<_> = (0..length).collect();
    let query = op.onnx(
        "Unsqueeze",
        &[Input::Ints(&indices), Input::Ints(&[1])],
        &[],
    )?;
    let future = op.onnx("Greater", &[Input::Ints(&indices), (&query).into()], &[])?;
    let future = op.cast(&future, F)?;
    let penalty = op.add(&blocked, &future)?;
    op.onnx("Mul", &[(&penalty).into(), Input::F32(-10000.)], &[])
}

impl EmbeddingPrior {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let b = self.batch;
        let t = self.tokens;
        let d = self.sample.output_width();
        if b == 0
            || b > i64::MAX as usize
            || !(1..=4096).contains(&t)
            || self.heads == 0
            || !d.is_multiple_of(self.heads)
            || self.blocks.is_empty()
        {
            return Err(invalid("invalid embedding prior geometry"));
        }
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.text.input_width().into()],
        )?;
        let projected = g.input(
            "proj_embedding",
            F,
            vec![b.into(), self.projected.input_width().into()],
        )?;
        let sample = g.input(
            "hidden_states",
            F,
            vec![b.into(), self.sample.input_width().into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let bias = if self.masked {
            let mask = g.input("attention_mask", DataType::Int64, vec![b.into(), t.into()])?;
            Some(attention_bias(&mut g.ops(), &mask, (t + 4) as i64)?)
        } else {
            None
        };
        let attention =
            JointAttention::without_positions(self.heads, d / self.heads).with_mask(bias);
        let op = &mut g.ops();
        let text = self.text.forward(op, text)?;
        let projected = match &self.projected_norm {
            Some(norm) => norm.forward(op, projected)?,
            None => projected,
        };
        let projected = self.projected.forward(op, projected)?;
        let projected = unsqueeze(op, &projected, &[1])?;
        let time = self.time.forward(op, time)?;
        let time = unsqueeze(op, &time, &[1])?;
        let sample = self.sample.forward(op, sample)?;
        let sample = unsqueeze(op, &sample, &[1])?;
        let token = read_parameter(op, &self.prediction, F)?;
        let token = op.onnx(
            "Expand",
            &[(&token).into(), Input::Ints(&[b as i64, 1, d as i64])],
            &[],
        )?;
        let rows = op.onnx(
            "Concat",
            &[
                (&text).into(),
                (&projected).into(),
                (&time).into(),
                (&sample).into(),
                (&token).into(),
            ],
            &[("axis", Attribute::Int(1))],
        )?;
        let pos = read_parameter(op, &self.positions, F)?;
        let mut x = op.add(&rows, &pos)?;
        if let Some(norm) = &self.input_norm {
            x = norm.forward(op, x)?;
        }
        for block in &self.blocks {
            let norm = block.norm.forward(op, x.clone())?;
            let y = attention.forward(op, &block.attention.stream, &norm, None)?;
            let y = block.attention.output.forward(op, y)?;
            x = op.add(&x, &y)?;
            let norm = block.ff_norm.forward(op, x.clone())?;
            let y = block.ff.forward(op, norm)?;
            x = op.add(&x, &y)?;
        }
        let last = slice(op, &x, -1, i64::MAX)?;
        let last = op.reshape_to(&last, &[0, d as i64])?;
        let last = self.norm.forward(op, last)?;
        let y = self.output.forward(op, last)?;
        let mean = read_parameter(op, &self.mean, F)?;
        let std = read_parameter(op, &self.std, F)?;
        let scaled = op.mul(&y, &std)?;
        let embedding = op.add(&scaled, &mean)?;
        g.output("predicted_image_embedding", &y)?;
        g.output("post_processed_prediction", &embedding)?;
        g.finish()
    }
}
