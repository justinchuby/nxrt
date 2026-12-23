//! Fixed-image patch encoder with separate attention-pooled token classifiers.
use super::{
    clip::NormWeights,
    patch_token_encoder::{Block, Weights, dim, invalid},
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
    component::{LinearWeights, TensorBinding},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::collections::BTreeMap;

pub struct TokenClassifier {
    pub logits_port: &'static str,
    pub attention_port: &'static str,
    pub input_norm: NormWeights,
    pub selector_grouped: String,
    pub selector: String,
    pub feature_grouped: String,
    pub output_norm: NormWeights,
    pub classifier: LinearWeights,
}

pub struct PatchSceneText {
    pub image: [usize; 2],
    pub patch: [usize; 2],
    pub channels: usize,
    pub width: usize,
    pub heads: usize,
    pub selector_groups: usize,
    pub epsilon: f32,
    pub patch_weight: String,
    pub patch_bias: String,
    pub class_token: String,
    pub positions: String,
    pub blocks: Vec<Block>,
    pub classifiers: Vec<TokenClassifier>,
    pub expose_selector_attention: bool,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl TokenClassifier {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        weights: &Weights<'_>,
        x: Value,
        width: i64,
        groups: i64,
    ) -> Result<(Value, Value)> {
        let x = weights.norm(op, &self.input_norm, x)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[-1])], &[])?;
        let selected = weights.conv2d(op, &x, &self.selector_grouped, None, [1, 1], groups)?;
        let selected = weights.conv2d(op, &selected, &self.selector, None, [1, 1], 1)?;
        let selected = op.onnx("Squeeze", &[(&selected).into(), Input::Ints(&[-1])], &[])?;
        let attention = op.onnx(
            "Softmax",
            &[(&selected).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let features = weights.conv2d(op, &x, &self.feature_grouped, None, [1, 1], groups)?;
        let features = op.reshape_to(&features, &[1, width, -1])?;
        let features = op.transpose(&features, &[0, 2, 1])?;
        let pooled = op.matmul(&attention, &features)?;
        let pooled = weights.norm(op, &self.output_norm, pooled)?;
        Ok((weights.linear(op, &self.classifier, pooled)?, attention))
    }
}

impl PatchSceneText {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (heads, width, groups) = (
            dim(self.heads)?,
            dim(self.width)?,
            dim(self.selector_groups)?,
        );
        let stride = [dim(self.patch[0])?, dim(self.patch[1])?];
        if width % heads != 0
            || width % groups != 0
            || self.blocks.is_empty()
            || self.classifiers.is_empty()
        {
            return Err(invalid(
                "expected nonempty encoder and classifiers, with head and selector group counts dividing hidden width",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                1usize.into(),
                self.channels.into(),
                self.image[0].into(),
                self.image[1].into(),
            ],
        )?;
        let weights = Weights {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let op = &mut graph.ops();
        let x = weights.conv2d(
            op,
            &pixels,
            &self.patch_weight,
            Some(&self.patch_bias),
            stride,
            1,
        )?;
        let x = op.reshape_to(&x, &[1, width, -1])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let cls = weights.read(op, &self.class_token)?;
        let x = op.onnx(
            "Concat",
            &[(&cls).into(), (&x).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let positions = weights.read(op, &self.positions)?;
        let mut x = op.add(&x, &positions)?;
        for (index, block) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("encoder/{index}"), |op| {
                weights.block(op, block, x, heads, width, None)
            })?;
        }
        let mut attention_outputs = Vec::new();
        for head in &self.classifiers {
            let (logits, attention) = graph.ops().with_scope(head.logits_port, |op| {
                head.forward(op, &weights, x.clone(), width, groups)
            })?;
            graph.output(head.logits_port, &logits)?;
            if self.expose_selector_attention {
                attention_outputs.push((head.attention_port, attention));
            }
        }
        for (port, attention) in attention_outputs {
            graph.output(port, &attention)?;
        }
        graph.finish()
    }
}
