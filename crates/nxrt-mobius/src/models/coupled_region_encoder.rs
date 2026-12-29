//! Post-normalized language and region towers with shared bidirectional cross-attention.

use super::{
    absolute_seq2seq::{additive_mask, dimension, key_visibility},
    region_embeddings::RegionEmbeddings,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter_rows},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct PostNormAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    pub norm: LayerNorm,
}

impl PostNormAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        memory: &Value,
        mask: &Value,
        heads: i64,
    ) -> Result<Value> {
        let hidden = self.query.output_width();
        let width = i64::try_from(hidden).map_err(|_| invalid("attention width exceeds Int64"))?;
        if width % heads != 0
            || [
                self.key.output_width(),
                self.value.output_width(),
                self.output.input_width(),
                self.output.output_width(),
            ]
            .iter()
            .any(|&n| n != hidden)
        {
            return Err(invalid(
                "attention projections must share a width divisible by the head count",
            ));
        }
        let head = width / heads;
        let mut project = |linear: &Linear, input: &Value| {
            let projected = linear.forward(op, input.clone())?;
            let split = op.reshape_to(&projected, &[0, 0, heads, head])?;
            op.transpose(&split, &[0, 2, 1, 3])
        };
        let q = project(&self.query, x)?;
        let k = project(&self.key, memory)?;
        let v = project(&self.value, memory)?;
        // The finite additive mask preserves eager softmax on fully masked rows.
        let y = op.onnx(
            "Attention",
            &[(&q).into(), (&k).into(), (&v).into(), mask.into()],
            &[],
        )?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape_to(&y, &[0, 0, width])?;
        let y = self.output.forward(op, y)?;
        let y = op.add(x, &y)?;
        self.norm.forward(op, y)
    }
}

pub struct PostNormBlock {
    pub attention: PostNormAttention,
    pub mlp: Mlp,
    pub norm: LayerNorm,
}

impl PostNormBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        mask: &Value,
        heads: i64,
    ) -> Result<Value> {
        let attended = self.attention.forward(op, x, x, mask, heads)?;
        let update = self.mlp.forward(op, attended.clone())?;
        let updated = op.add(&attended, &update)?;
        self.norm.forward(op, updated)
    }
}

pub struct CoupledRegionBlock {
    pub cross: PostNormAttention,
    pub text: PostNormBlock,
    pub vision: PostNormBlock,
}

pub struct CoupledRegionEncoder {
    pub words: Parameter,
    pub positions: Parameter,
    pub segments: Parameter,
    pub text_norm: LayerNorm,
    pub regions: RegionEmbeddings,
    pub heads: NonZeroUsize,
    pub text: Vec<PostNormBlock>,
    pub vision: Vec<PostNormBlock>,
    pub cross: Vec<CoupledRegionBlock>,
    pub pooler: Linear,
}

pub struct NormalizedReadout {
    pub hidden: Linear,
    pub activation: Activation,
    pub norm: LayerNorm,
    pub output: Linear,
}

impl Module for NormalizedReadout {
    type Inputs = Value;
    type Outputs = Value;

    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = self.hidden.forward(op, x)?;
        let x = self.activation.forward(op, x)?;
        let x = self.norm.forward(op, x)?;
        self.output.forward(op, x)
    }
}

fn invalid(message: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("coupled region encoder: {message}"))
}

impl CoupledRegionEncoder {
    pub fn build_pretraining_scores(
        &self,
        prediction: &NormalizedReadout,
        relationship: &Linear,
        answer: Option<&NormalizedReadout>,
        limits: Limits,
    ) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (text, _, pooled) = self.forward(&mut graph, false)?;
        let mut op = graph.ops();
        let prediction = prediction.forward(&mut op, text)?;
        let relationship = relationship.forward(&mut op, pooled.clone())?;
        let answer = if let Some(head) = answer {
            head.forward(&mut op, pooled)?
        } else {
            // Preserve the source's scalar placeholder when the answer head is disabled.
            let first = op.onnx("Gather", &[(&pooled).into(), Input::I64(0)], &[])?;
            op.onnx("Gather", &[(&first).into(), Input::I64(0)], &[])?
        };
        graph.output("prediction_logits", &prediction)?;
        graph.output("cross_relationship_score", &relationship)?;
        graph.output("question_answering_score", &answer)?;
        graph.finish()
    }

    pub fn build_answer_scores(&self, head: &NormalizedReadout, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (_, _, pooled) = self.forward(&mut graph, false)?;
        let answers = head.forward(&mut graph.ops(), pooled)?;
        graph.output("question_answering_score", &answers)?;
        graph.finish()
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let (text, vision, pooled) = self.forward(&mut graph, true)?;
        let vision = vision.ok_or_else(|| invalid("missing requested vision output"))?;
        graph.output("language_output", &text)?;
        graph.output("vision_output", &vision)?;
        graph.output("pooled_output", &pooled)?;
        graph.finish()
    }

    fn forward(
        &self,
        graph: &mut GraphBuilder,
        emit_vision: bool,
    ) -> Result<(Value, Option<Value>, Value)> {
        let heads =
            i64::try_from(self.heads.get()).map_err(|_| invalid("head count exceeds Int64"))?;
        let batch = graph.symbol("batch")?;
        let seq = graph.symbol("sequence")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![batch, seq])?;
        let types = graph.input("token_type_ids", DataType::Int64, vec![batch, seq])?;
        let mask = graph.input("attention_mask", DataType::Int64, vec![batch, seq])?;
        let (appearance, boxes) = self.regions.inputs(graph, batch)?;
        let count = graph.symbol("regions")?;
        let vmask = graph.input("visual_attention_mask", DataType::Int64, vec![batch, count])?;
        let mut op = graph.ops();
        let tk = key_visibility(&mut op, &mask)?;
        let vk = key_visibility(&mut op, &vmask)?;
        let tm = additive_mask(&mut op, &tk)?;
        let vm = additive_mask(&mut op, &vk)?;
        let seq = dimension(&mut op, &ids, 1)?;
        let positions = op.onnx("Range", &[Input::I64(0), (&seq).into(), Input::I64(1)], &[])?;
        let words = read_parameter_rows(&mut op, &self.words, &ids, DataType::Float32)?;
        let positions =
            read_parameter_rows(&mut op, &self.positions, &positions, DataType::Float32)?;
        let types = read_parameter_rows(&mut op, &self.segments, &types, DataType::Float32)?;
        let x = op.add(&words, &positions)?;
        let x = op.add(&x, &types)?;
        let mut text = self.text_norm.forward(&mut op, x)?;
        let mut vision = self.regions.forward(&mut op, appearance, boxes)?;
        for (i, block) in self.text.iter().enumerate() {
            text = op.with_scope(format!("text/{i}"), |op| {
                block.forward(op, &text, &tm, heads)
            })?;
        }
        for (i, block) in self.vision.iter().enumerate() {
            vision = op.with_scope(format!("vision/{i}"), |op| {
                block.forward(op, &vision, &vm, heads)
            })?;
        }
        for (i, block) in self.cross.iter().enumerate() {
            // Cross attention reads both original streams. The final reverse
            // direction cannot affect a text-only prediction or pooled head.
            let (next, next_vision) = op.with_scope(format!("cross/{i}"), |op| {
                let x = block.cross.forward(op, &text, &vision, &vm, heads)?;
                let next_vision = if emit_vision || i + 1 < self.cross.len() {
                    let y = block.cross.forward(op, &vision, &text, &tm, heads)?;
                    Some(block.vision.forward(op, &y, &vm, heads)?)
                } else {
                    None
                };
                Ok((block.text.forward(op, &x, &tm, heads)?, next_vision))
            })?;
            text = next;
            if let Some(next_vision) = next_vision {
                vision = next_vision;
            }
        }
        let first = op.onnx(
            "Gather",
            &[(&text).into(), Input::I64(0)],
            &[("axis", Attribute::Int(1))],
        )?;
        let pooled = self.pooler.forward(&mut op, first)?;
        let pooled = op.unary("Tanh", &pooled)?;
        Ok((text, emit_vision.then_some(vision), pooled))
    }
}
