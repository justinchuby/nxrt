//! Bidirectional text/layout encoder with shared attention and separate residual streams.

use super::{
    absolute_seq2seq::{additive_mask, key_visibility},
    document_embeddings::DocumentEmbeddings,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    nn::{LayerNorm, Linear, Mlp},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct ScoreStream {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub projection: Linear,
    pub attention_norm: LayerNorm,
    pub mlp: Mlp,
    pub output_norm: LayerNorm,
}

impl ScoreStream {
    fn heads(&self, op: &mut OpBuilder<'_>, x: &Value, heads: i64) -> Result<([Value; 3], i64)> {
        let width = i64::try_from(self.query.output_width()).map_err(|_| {
            MobiusError::InvalidArgument(
                "query width exceeds the ONNX Int64 dimension limit".into(),
            )
        })?;
        if width < heads
            || width % heads != 0
            || self.key.output_width() != self.query.output_width()
            || self.value.output_width() != self.query.output_width()
        {
            return Err(MobiusError::InvalidArgument(
                "shared-score Q, K, and V need equal widths divisible by the head count".into(),
            ));
        }
        let head_width = width / heads;
        let mut project = |linear: &Linear| {
            let y = linear.forward(op, x.clone())?;
            let split = op.reshape_to(&y, &[0, 0, heads, head_width])?;
            op.transpose(&split, &[0, 2, 1, 3])
        };
        Ok((
            [
                project(&self.query)?,
                project(&self.key)?,
                project(&self.value)?,
            ],
            head_width,
        ))
    }

    fn advance(
        &self,
        op: &mut OpBuilder<'_>,
        probs: &Value,
        value: &Value,
        residual: &Value,
        width: i64,
    ) -> Result<Value> {
        let context = op.onnx("MatMul", &[probs.into(), value.into()], &[])?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[0, 0, width])?;
        let projected = self.projection.forward(op, context)?;
        let attended = op.add(residual, &projected)?;
        let attended = self.attention_norm.forward(op, attended)?;
        let activated = self.mlp.forward(op, attended.clone())?;
        let updated = op.add(&attended, &activated)?;
        self.output_norm.forward(op, updated)
    }
}

pub struct SharedScoreLayer {
    pub text: ScoreStream,
    pub layout: ScoreStream,
}

impl SharedScoreLayer {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        text: &Value,
        layout: &Value,
        mask: &Value,
        heads: i64,
    ) -> Result<(Value, Value)> {
        let ([tq, tk, tv], tw) = self.text.heads(op, text, heads)?;
        let ([lq, lk, lv], lw) = self.layout.heads(op, layout, heads)?;
        let scaled_scores = |op: &mut OpBuilder<'_>, q: &Value, k: &Value, width: i64| {
            let transposed = op.transpose(k, &[0, 1, 3, 2])?;
            let dot = op.onnx("MatMul", &[q.into(), (&transposed).into()], &[])?;
            op.onnx(
                "Div",
                &[(&dot).into(), Input::F32((width as f32).sqrt())],
                &[],
            )
        };
        let text_score = scaled_scores(op, &tq, &tk, tw)?;
        let layout_score = scaled_scores(op, &lq, &lk, lw)?;
        let shared = op.add(&text_score, &layout_score)?;
        let masked = op.add(&shared, mask)?;
        let probs = op.onnx(
            "Softmax",
            &[(&masked).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        Ok((
            self.text.advance(op, &probs, &tv, text, heads * tw)?,
            self.layout.advance(op, &probs, &lv, layout, heads * lw)?,
        ))
    }
}

pub enum DocumentReadout {
    Features { pooler: Linear },
    SequenceClassification { dense: Linear, output: Linear },
    TokenClassification(Linear),
    ExtractiveQa(Linear),
}

pub struct SharedScoreEncoder {
    pub embeddings: DocumentEmbeddings,
    pub heads: NonZeroUsize,
    pub layers: Vec<SharedScoreLayer>,
    pub readout: DocumentReadout,
}

impl SharedScoreEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let heads = i64::try_from(self.heads.get()).map_err(|_| {
            MobiusError::InvalidArgument("head count exceeds the ONNX Int64 dimension limit".into())
        })?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let seq = graph.symbol("sequence")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
        let types = graph.input("token_type_ids", DataType::Int64, vec![batch, seq])?;
        let mask = graph.input("attention_mask", DataType::Int64, vec![batch, seq])?;
        let boxes = graph.input("bbox", DataType::Int64, vec![batch, seq, 4.into()])?;
        let mut op = graph.ops();
        let (mut text, mut layout) = self.embeddings.forward(&mut op, &ids, &types, &boxes)?;
        let keep = key_visibility(&mut op, &mask)?;
        let mask = additive_mask(&mut op, &keep)?;
        for (index, layer) in self.layers.iter().enumerate() {
            (text, layout) = op.with_scope(format!("coupled/{index}"), |op| {
                layer.forward(op, &text, &layout, &mask, heads)
            })?;
        }
        let pool = |op: &mut OpBuilder<'_>, weights: &Linear| {
            let first = op.onnx(
                "Gather",
                &[(&text).into(), Input::I64(0)],
                &[("axis", Attribute::Int(1))],
            )?;
            let projected = weights.forward(op, first)?;
            op.unary("Tanh", &projected)
        };
        let outputs = match &self.readout {
            DocumentReadout::Features { pooler } => {
                let pooled = pool(&mut op, pooler)?;
                vec![("last_hidden_state", text), ("pooler_output", pooled)]
            }
            DocumentReadout::SequenceClassification { dense, output } => {
                let pooled = pool(&mut op, dense)?;
                vec![("logits", output.forward(&mut op, pooled)?)]
            }
            DocumentReadout::TokenClassification(readout) => {
                vec![("logits", readout.forward(&mut op, text)?)]
            }
            DocumentReadout::ExtractiveQa(readout) => {
                if readout.output_width() != 2 {
                    return Err(MobiusError::InvalidArgument(
                        "extractive QA requires two projection rows for start and end logits"
                            .into(),
                    ));
                }
                let logits = readout.forward(&mut op, text)?;
                let mut column = |index| {
                    op.onnx(
                        "Gather",
                        &[(&logits).into(), Input::I64(index)],
                        &[("axis", Attribute::Int(-1))],
                    )
                };
                vec![("start_logits", column(0)?), ("end_logits", column(1)?)]
            }
        };
        for (name, value) in outputs {
            graph.output(name, &value)?;
        }
        graph.finish()
    }
}
