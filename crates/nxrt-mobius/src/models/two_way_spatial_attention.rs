//! Update sparse tokens and dense image rows with bidirectional cross-attention.

use super::spatial_prompt_encoder::PromptAttention;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    nn::{Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Dim, Graph};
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

/// Optional Float32 inputs for target-guided two-way attention.
#[derive(Clone, Copy, Debug, Default)]
pub struct TwoWayGuidance {
    /// Additive bias `[batch_or_1, heads_or_1, tokens_or_1, pixels]`.
    pub attention_similarity: bool,
    /// Target embedding broadcastable to `[prompt_batch, tokens, width]`.
    pub target_embedding: bool,
}

#[derive(Default)]
pub(super) struct GuidanceInputs {
    similarity: Option<Value>,
    target: Option<Value>,
}

impl TwoWayGuidance {
    pub(super) fn inputs(
        self,
        graph: &mut GraphBuilder,
        pixels: Option<Dim>,
        width: Dim,
    ) -> Result<GuidanceInputs> {
        let similarity = if self.attention_similarity {
            let batch = graph.symbol("similarity_batch")?;
            let heads = graph.symbol("similarity_heads")?;
            let tokens = graph.symbol("similarity_tokens")?;
            let pixels = match pixels {
                Some(pixels) => pixels,
                None => graph.symbol("similarity_pixels")?,
            };
            Some(graph.input(
                "attention_similarity",
                DataType::Float32,
                vec![batch, heads, tokens, pixels],
            )?)
        } else {
            None
        };
        let target = if self.target_embedding {
            let batch = graph.symbol("target_batch")?;
            let tokens = graph.symbol("target_tokens")?;
            Some(graph.input(
                "target_embedding",
                DataType::Float32,
                vec![batch, tokens, width],
            )?)
        } else {
            None
        };
        Ok(GuidanceInputs { similarity, target })
    }
}

impl TwoWaySpatialAttention {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_with_guidance(TwoWayGuidance::default(), limits)
    }

    pub fn build_with_guidance(&self, guidance: TwoWayGuidance, limits: Limits) -> Result<Graph> {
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
        let guidance = guidance.inputs(&mut graph, Some(pixels), width)?;
        let [tokens, image] =
            self.forward(&mut graph.ops(), &token, &image, &positions, &guidance)?;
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
        guidance: &GuidanceInputs,
    ) -> Result<[Value; 2]> {
        let heads = i64::try_from(self.heads.get()).ok()
            .filter(|_| self.width.get().is_multiple_of(self.heads.get()) && !self.layers.is_empty())
            .ok_or_else(|| MobiusError::InvalidArgument(
                "two-way spatial attention requires nonempty layers and hidden width divisible by its head count".into(),
            ))?;
        // The source's first in-place update also shifts the shared token positions.
        let tokens = match &guidance.target {
            Some(target) => op.add(tokens, target)?,
            None => tokens.clone(),
        };
        let mut query = tokens.clone();
        let mut previous = None;
        let mut image = image.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            [query, image] = op.with_scope(format!("layers/{i}"), |op| {
                let query = match (i, &guidance.target) {
                    (1.., Some(target)) => op.add(&query, target)?,
                    _ => query,
                };
                let x = if i == 0 {
                    // The first SAM-style layer replaces the tokens rather than adding a residual.
                    layer
                        .self_attention
                        .forward(op, [&query, &query, &query], heads, None)?
                } else {
                    let positioned = match previous.take() {
                        Some(value) if guidance.target.is_none() => value,
                        _ => op.add(&query, &tokens)?,
                    };
                    let update = layer.self_attention.forward(
                        op,
                        [&positioned, &positioned, &query],
                        heads,
                        None,
                    )?;
                    op.add(&query, &update)?
                };
                let x = layer.norms[0].forward(op, x)?;
                let positioned = op.add(&x, &tokens)?;
                let key = op.add(&image, positions)?;
                let update = layer.token_to_image.forward(
                    op,
                    [&positioned, &key, &image],
                    heads,
                    guidance.similarity.as_ref(),
                )?;
                let x = op.add(&x, &update)?;
                let x = layer.norms[1].forward(op, x)?;
                let update = layer.mlp.forward(op, x.clone())?;
                let x = op.add(&x, &update)?;
                let x = layer.norms[2].forward(op, x)?;
                let positioned = op.add(&x, &tokens)?;
                let update =
                    layer
                        .image_to_token
                        .forward(op, [&key, &positioned, &x], heads, None)?;
                let image = op.add(&image, &update)?;
                let image = layer.norms[3].forward(op, image)?;
                previous = Some(positioned);
                Ok([x, image])
            })?;
        }
        let positioned =
            previous.ok_or_else(|| MobiusError::InvalidArgument("missing two-way layer".into()))?;
        let key = op.add(&image, positions)?;
        let update = self
            .final_attention
            .forward(op, [&positioned, &key, &image], heads, None)?;
        let query = op.add(&query, &update)?;
        Ok([self.final_norm.forward(op, query)?, image])
    }
}
