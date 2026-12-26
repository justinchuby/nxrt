//! Update sparse tokens and dense image rows with bidirectional cross-attention.

use super::spatial_prompt_encoder::PromptAttention;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};
use std::num::NonZeroUsize;

pub struct SpatialFeedForward {
    pub input: Linear,
    pub middle: Vec<Linear>,
    pub output: Linear,
}

impl SpatialFeedForward {
    pub(super) fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let mut x = self.input.forward(op, x)?;
        for layer in self.middle.iter().chain(std::iter::once(&self.output)) {
            x = Activation::Relu.forward(op, x)?;
            x = layer.forward(op, x)?;
        }
        Ok(x)
    }
}

pub struct TwoWaySpatialLayer {
    pub self_attention: PromptAttention,
    pub token_to_image: PromptAttention,
    pub image_to_token: PromptAttention,
    pub norms: [LayerNorm; 4],
    pub mlp: SpatialFeedForward,
}

pub struct TwoWaySpatialAttention {
    pub width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub layers: Vec<TwoWaySpatialLayer>,
    pub final_attention: PromptAttention,
    pub final_norm: LayerNorm,
}

impl TwoWaySpatialAttention {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("two_way_spatial_attention");
        let batch = graph.symbol("prompt_batch")?;
        let tokens = graph.symbol("tokens")?;
        let pixels = graph.symbol("pixels")?;
        let width = self.width.get().into();
        let token = graph.input(
            "point_embeddings",
            DataType::Float32,
            vec![batch, tokens, width],
        )?;
        let image_shape = vec![batch, pixels, width];
        let image = graph.input("image_embeddings", DataType::Float32, image_shape.clone())?;
        let positions = graph.input("image_positions", DataType::Float32, image_shape)?;
        let [tokens, image] = self.forward(&mut graph.ops(), &token, &image, &positions)?;
        graph.output("point_embeddings_out", &tokens)?;
        graph.output("image_embeddings_out", &image)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        tokens: &Value,
        image: &Value,
        positions: &Value,
    ) -> Result<[Value; 2]> {
        let heads = i64::try_from(self.heads.get()).ok()
            .filter(|_| self.width.get().is_multiple_of(self.heads.get()) && !self.layers.is_empty())
            .ok_or_else(|| MobiusError::InvalidArgument(
                "two-way spatial attention requires nonempty layers and hidden width divisible by its head count".into(),
            ))?;
        let mut query = tokens.clone();
        let mut image = image.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            [query, image] = op.with_scope(format!("layers/{i}"), |op| {
                let x = if i == 0 {
                    // The first SAM-style layer replaces the tokens rather than adding a residual.
                    layer
                        .self_attention
                        .forward(op, [&query, &query, &query], heads, None)?
                } else {
                    let positioned = op.add(&query, tokens)?;
                    let update = layer.self_attention.forward(
                        op,
                        [&positioned, &positioned, &query],
                        heads,
                        None,
                    )?;
                    op.add(&query, &update)?
                };
                let x = layer.norms[0].forward(op, x)?;
                let positioned = op.add(&x, tokens)?;
                let key = op.add(&image, positions)?;
                let update =
                    layer
                        .token_to_image
                        .forward(op, [&positioned, &key, &image], heads, None)?;
                let x = op.add(&x, &update)?;
                let x = layer.norms[1].forward(op, x)?;
                let update = layer.mlp.forward(op, x.clone())?;
                let x = op.add(&x, &update)?;
                let x = layer.norms[2].forward(op, x)?;
                let positioned = op.add(&x, tokens)?;
                let update =
                    layer
                        .image_to_token
                        .forward(op, [&key, &positioned, &x], heads, None)?;
                let image = op.add(&image, &update)?;
                let image = layer.norms[3].forward(op, image)?;
                Ok([x, image])
            })?;
        }
        let positioned = op.add(&query, tokens)?;
        let key = op.add(&image, positions)?;
        let update = self
            .final_attention
            .forward(op, [&positioned, &key, &image], heads, None)?;
        let query = op.add(&query, &update)?;
        Ok([self.final_norm.forward(op, query)?, image])
    }
}
