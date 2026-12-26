//! Masked prompt readout and scaled dot-product scores for decoder queries.

use super::absolute_seq2seq::unsqueeze;
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module},
    nn::{LayerNorm, Linear, Mlp},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct PromptQueryScoring {
    pub width: NonZeroUsize,
    pub prompt_mlp: Mlp,
    pub prompt_norm: LayerNorm,
    pub prompt_projection: Linear,
    pub query_projection: Linear,
}

impl PromptQueryScoring {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let mut graph = GraphBuilder::new(limits);
        let layers = graph.symbol("layers")?;
        let batch = graph.symbol("batch")?;
        let queries = graph.symbol("queries")?;
        let tokens = graph.symbol("prompt_rows")?;
        let queries = graph.input(
            "decoder_hidden_states",
            DataType::Float32,
            vec![layers, batch, queries, width.into()],
        )?;
        let prompt = graph.input(
            "prompt_features",
            DataType::Float32,
            vec![batch, tokens, width.into()],
        )?;
        let mask = graph.input("prompt_mask", DataType::Bool, vec![batch, tokens])?;
        let mut op = graph.ops();
        let update = self.prompt_mlp.forward(&mut op, prompt.clone())?;
        let features = op.add(&prompt, &update)?;
        let features = self.prompt_norm.forward(&mut op, features)?;
        let keep = op.cast(&mask, DataType::Float32)?;
        let keep = unsqueeze(&mut op, &keep, &[2])?;
        let reduce = |op: &mut crate::builder::OpBuilder<'_>, x: &crate::builder::Value| {
            op.onnx(
                "ReduceSum",
                &[x.into(), Input::Ints(&[1])],
                &[("keepdims", nxrt_ir::Attribute::Int(0))],
            )
        };
        let sum = op.mul(&features, &keep)?;
        let sum = reduce(&mut op, &sum)?;
        let count = reduce(&mut op, &keep)?;
        let count = op.onnx("Max", &[(&count).into(), Input::F32(1.)], &[])?;
        let pooled = op.onnx("Div", &[(&sum).into(), (&count).into()], &[])?;
        let text = self.prompt_projection.forward(&mut op, pooled)?;
        let text = unsqueeze(&mut op, &text, &[0, 3])?;
        let queries = self.query_projection.forward(&mut op, queries)?;
        let scores = op.matmul(&queries, &text)?;
        let scores = op.onnx(
            "Mul",
            &[
                (&scores).into(),
                Input::F32((width as f64).sqrt().recip() as f32),
            ],
            &[],
        )?;
        let scores = op.onnx(
            "Clip",
            &[(&scores).into(), Input::F32(-12.), Input::F32(12.)],
            &[],
        )?;
        graph.output("pred_logits", &scores)?;
        graph.finish()
    }
}
