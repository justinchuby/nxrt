//! Refine right-padded box embeddings against a spatial feature map.

use super::absolute_seq2seq::{additive_mask, dimension, key_visibility, unsqueeze};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, sdpa},
    nn::{LayerNorm, Linear, Mlp, read_parameter},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct PromptAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
}

impl PromptAttention {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [&Value; 3],
        heads: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        self.with_positions(op, [q, k, v], heads, mask, |_, x| Ok(x))
    }

    /// Transform query and key projections in the same coordinate system.
    pub(super) fn with_positions(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [&Value; 3],
        heads: i64,
        mask: Option<&Value>,
        position: impl Fn(&mut OpBuilder<'_>, Value) -> Result<Value>,
    ) -> Result<Value> {
        let q = self.query.forward(op, q.clone())?;
        let k = self.key.forward(op, k.clone())?;
        let v = self.value.forward(op, v.clone())?;
        let q = position(op, q)?;
        let k = position(op, k)?;
        self.attend_projected(op, [q, k, v], heads, mask)
    }

    pub(super) fn attend_projected(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        heads: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let y = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::Packed {
                    query_heads: heads,
                    kv_heads: heads,
                },
                mask,
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        self.output.forward(op, y)
    }
}

pub struct SpatialPromptLayer {
    pub self_attention: PromptAttention,
    pub cross_attention: PromptAttention,
    pub norms: [LayerNorm; 3],
    pub mlp: Mlp,
}

struct AttentionInputs<'a> {
    self_position: Option<&'a Value>,
    self_mask: Option<&'a Value>,
    cross_key: &'a Value,
    cross_value: &'a Value,
    cross_mask: Option<&'a Value>,
    heads: i64,
}

impl SpatialPromptLayer {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        attention: &AttentionInputs<'_>,
    ) -> Result<Value> {
        let z = self.norms[0].forward(op, x.clone())?;
        let position;
        let qk = if let Some(p) = attention.self_position {
            position = op.add(&z, p)?;
            &position
        } else {
            &z
        };
        let z =
            self.self_attention
                .forward(op, [qk, qk, &z], attention.heads, attention.self_mask)?;
        let x = op.add(&x, &z)?;
        let z = self.norms[1].forward(op, x.clone())?;
        let z = self.cross_attention.forward(
            op,
            [&z, attention.cross_key, attention.cross_value],
            attention.heads,
            attention.cross_mask,
        )?;
        let x = op.add(&x, &z)?;
        let z = self.norms[2].forward(op, x.clone())?;
        let z = self.mlp.forward(op, z)?;
        op.add(&x, &z)
    }
}

/// Vision rows attend to one another, then to the prepared prompt sequence.
pub struct PromptConditionedVisionEncoder {
    pub width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub layers: Vec<SpatialPromptLayer>,
}

impl PromptConditionedVisionEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let heads = self.heads.get();
        if !width.is_multiple_of(heads) || i64::try_from(width).is_err() || self.layers.is_empty() {
            return Err(MobiusError::InvalidArgument(
                "prompt-conditioned vision requires at least one layer and an Int64 width divisible by its head count".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let vision_rows = graph.symbol("vision_rows")?;
        let prompts = graph.symbol("prompt_rows")?;
        let image_shape = vec![batch, vision_rows, width.into()];
        let image = graph.input("vision_features", DataType::Float32, image_shape.clone())?;
        let positions = graph.input("vision_positions", DataType::Float32, image_shape)?;
        let prompt = graph.input(
            "prompt_features",
            DataType::Float32,
            vec![batch, prompts, width.into()],
        )?;
        let mask = graph.input("prompt_mask", DataType::Bool, vec![batch, prompts])?;
        let image = self.forward(&mut graph.ops(), image, &positions, &prompt, &mask)?;
        graph.output("last_hidden_state", &image)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        mut image: Value,
        positions: &Value,
        prompt: &Value,
        mask: &Value,
    ) -> Result<Value> {
        let heads = self.heads.get();
        let keep = key_visibility(op, mask)?;
        let bias = additive_mask(op, &keep)?;
        let attention = AttentionInputs {
            self_position: Some(positions),
            self_mask: None,
            cross_key: prompt,
            cross_value: prompt,
            cross_mask: Some(&bias),
            heads: heads as i64,
        };
        for (i, layer) in self.layers.iter().enumerate() {
            image = op.with_scope(format!("layers/{i}"), |op| {
                layer.forward(op, image, &attention)
            })?;
        }
        Ok(image)
    }
}

pub struct SpatialPromptEncoder {
    pub width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub cls: Parameter,
    pub projection: Linear,
    pub prompt_norm: LayerNorm,
    pub layers: Vec<SpatialPromptLayer>,
    pub output_norm: LayerNorm,
}

impl SpatialPromptEncoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let count = graph.symbol("boxes")?;
        let height = graph.symbol("height")?;
        let spatial_width = graph.symbol("width")?;
        let features = vec![batch, width.into(), height, spatial_width];
        let boxes = graph.input(
            "box_embeddings",
            DataType::Float32,
            vec![batch, count, width.into()],
        )?;
        let mask = graph.input("box_mask", DataType::Bool, vec![batch, count])?;
        let image = graph.input("vision_features", DataType::Float32, features.clone())?;
        let positions = graph.input("vision_positions", DataType::Float32, features)?;
        let [x, output_mask] = self.forward(&mut graph.ops(), &boxes, &mask, &image, &positions)?;
        graph.output("last_hidden_state", &x)?;
        graph.output("attention_mask", &output_mask)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        boxes: &Value,
        mask: &Value,
        image: &Value,
        positions: &Value,
    ) -> Result<[Value; 2]> {
        let width = self.width.get();
        let heads = self.heads.get();
        let width_i64 = i64::try_from(width)
            .ok()
            .filter(|_| width.is_multiple_of(heads))
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "spatial prompt width must fit Int64 and divide evenly into attention heads"
                        .into(),
                )
            })?;
        let count = dimension(op, boxes, 1)?;
        let total = op.onnx("Add", &[(&count).into(), Input::I64(1)], &[])?;
        let indices = op.onnx(
            "Range",
            &[Input::I64(0), (&total).into(), Input::I64(1)],
            &[],
        )?;
        let valid = op.cast(mask, DataType::Int64)?;
        let valid = op.onnx("ReduceSum", &[(&valid).into(), Input::Ints(&[1])], &[])?;
        let output_mask = op.onnx("LessOrEqual", &[(&indices).into(), (&valid).into()], &[])?;
        let at_cls = op.onnx("Equal", &[(&indices).into(), (&valid).into()], &[])?;
        let at_cls = unsqueeze(op, &at_cls, &[2])?;
        let padded = op.onnx(
            "Pad",
            &[boxes.into(), Input::Ints(&[0, 0, 0, 0, 1, 0])],
            &[],
        )?;
        let cls = read_parameter(op, &self.cls, DataType::Float32)?;
        let prompts = op.onnx(
            "Where",
            &[(&at_cls).into(), (&cls).into(), (&padded).into()],
            &[],
        )?;
        let x = self.projection.forward(op, prompts)?;
        let mut x = self.prompt_norm.forward(op, x)?;
        let keep = key_visibility(op, &output_mask)?;
        let keys = op.add(image, positions)?;
        let memory = |op: &mut OpBuilder<'_>, map: &Value| {
            let map = op.reshape_to(map, &[0, width_i64, -1])?;
            op.transpose(&map, &[0, 2, 1])
        };
        let keys = memory(op, &keys)?;
        let values = memory(op, image)?;
        let attention = AttentionInputs {
            self_position: None,
            self_mask: Some(&keep),
            cross_key: &keys,
            cross_value: &values,
            cross_mask: None,
            heads: heads as i64,
        };
        for (i, layer) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| layer.forward(op, x, &attention))?;
        }
        let x = self.output_norm.forward(op, x)?;
        Ok([x, output_mask])
    }
}
