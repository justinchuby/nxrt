//! Refine right-padded box embeddings against a spatial feature map.

use super::absolute_seq2seq::{dimension, key_visibility, unsqueeze};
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
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [&Value; 3],
        heads: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        let q = self.query.forward(op, q.clone())?;
        let k = self.key.forward(op, k.clone())?;
        let v = self.value.forward(op, v.clone())?;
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
        let mut op = graph.ops();
        let count = dimension(&mut op, &boxes, 1)?;
        let total = op.onnx("Add", &[(&count).into(), Input::I64(1)], &[])?;
        let indices = op.onnx(
            "Range",
            &[Input::I64(0), (&total).into(), Input::I64(1)],
            &[],
        )?;
        let valid = op.cast(&mask, DataType::Int64)?;
        let valid = op.onnx("ReduceSum", &[(&valid).into(), Input::Ints(&[1])], &[])?;
        let output_mask = op.onnx("LessOrEqual", &[(&indices).into(), (&valid).into()], &[])?;
        let at_cls = op.onnx("Equal", &[(&indices).into(), (&valid).into()], &[])?;
        let at_cls = unsqueeze(&mut op, &at_cls, &[2])?;
        let padded = op.onnx(
            "Pad",
            &[(&boxes).into(), Input::Ints(&[0, 0, 0, 0, 1, 0])],
            &[],
        )?;
        let cls = read_parameter(&mut op, &self.cls, DataType::Float32)?;
        let prompts = op.onnx(
            "Where",
            &[(&at_cls).into(), (&cls).into(), (&padded).into()],
            &[],
        )?;
        let x = self.projection.forward(&mut op, prompts)?;
        let mut x = self.prompt_norm.forward(&mut op, x)?;
        let keep = key_visibility(&mut op, &output_mask)?;
        let keys = op.add(&image, &positions)?;
        let memory = |op: &mut OpBuilder<'_>, map: &Value| {
            let map = op.reshape_to(map, &[0, width_i64, -1])?;
            op.transpose(&map, &[0, 2, 1])
        };
        let keys = memory(&mut op, &keys)?;
        let values = memory(&mut op, &image)?;
        for (i, layer) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("layers/{i}"), |op| {
                let z = layer.norms[0].forward(op, x.clone())?;
                let z =
                    layer
                        .self_attention
                        .forward(op, [&z, &z, &z], heads as i64, Some(&keep))?;
                let x = op.add(&x, &z)?;
                let z = layer.norms[1].forward(op, x.clone())?;
                let z =
                    layer
                        .cross_attention
                        .forward(op, [&z, &keys, &values], heads as i64, None)?;
                let x = op.add(&x, &z)?;
                let z = layer.norms[2].forward(op, x.clone())?;
                let z = layer.mlp.forward(op, z)?;
                op.add(&x, &z)
            })?;
        }
        let x = self.output_norm.forward(&mut op, x)?;
        graph.output("last_hidden_state", &x)?;
        graph.output("attention_mask", &output_mask)?;
        graph.finish()
    }
}
