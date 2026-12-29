//! Compose the detector and mask readouts over prepared vision and prompts.

use super::{
    absolute_seq2seq::{AbsoluteSequence, EncoderStack, TextReadout, unsqueeze},
    box_prompt_embedding::BoxPromptEmbedding,
    prompt_pixel_decoder::PromptPixelDecoder,
    prompt_query_scoring::PromptQueryScoring,
    spatial_feature_pyramid::{self, PyramidLevel},
    spatial_prompt_encoder::{PromptConditionedVisionEncoder, SpatialPromptEncoder},
    spatial_query_decoder::SpatialQueryDecoder,
    text_repmixer::TextMixerEdges,
    tiled_patch_transformer::TiledPatchTransformer,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
    component::LinearWeights,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct PromptedImageHead {
    pub encoder: PromptConditionedVisionEncoder,
    pub decoder: SpatialQueryDecoder,
    pub scoring: PromptQueryScoring,
    pub masks: PromptPixelDecoder,
}

pub struct GeometricPrompts {
    pub embedding: BoxPromptEmbedding,
    pub encoder: SpatialPromptEncoder,
}

pub enum ImageTextAttention<'a> {
    Causal,
    Bidirectional(Option<&'a TextMixerEdges>),
}

impl PromptedImageHead {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.encoder.width;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("prompted_image_head");
        let batch = graph.symbol("batch")?;
        let height = graph.symbol("height")?;
        let spatial_width = graph.symbol("width")?;
        let tokens = graph.symbol("prompt_rows")?;
        let dims = vec![batch, width.get().into(), height, spatial_width];
        let image = graph.input("vision_features", DataType::Float32, dims.clone())?;
        let positions = graph.input("vision_positions", DataType::Float32, dims)?;
        let prompt = graph.input(
            "prompt_features",
            DataType::Float32,
            vec![batch, tokens, width.get().into()],
        )?;
        let mask = graph.input("prompt_mask", DataType::Bool, vec![batch, tokens])?;
        let skips = self.masks.skip_inputs(&mut graph, batch)?;
        let outputs = self.forward(
            &mut graph.ops(),
            [&image, &positions, &prompt, &mask],
            &skips,
        )?;
        finish(graph, outputs)
    }

    /// Compose a vision tower and causal text projection with the detector.
    pub fn build_text_prompted(
        &self,
        vision: (&TiledPatchTransformer, &[PyramidLevel], usize),
        text: (&AbsoluteSequence, &EncoderStack, &LinearWeights),
        limits: Limits,
    ) -> Result<Graph> {
        self.build_image(vision, text, ImageTextAttention::Causal, None, limits)
    }

    /// Compose pixels, causal text, and a nonempty right-padded box input.
    pub fn build_text_and_box_prompted(
        &self,
        vision: (&TiledPatchTransformer, &[PyramidLevel], usize),
        text: (&AbsoluteSequence, &EncoderStack, &LinearWeights),
        geometry: &GeometricPrompts,
        limits: Limits,
    ) -> Result<Graph> {
        self.build_image(
            vision,
            text,
            ImageTextAttention::Causal,
            Some(geometry),
            limits,
        )
    }

    pub fn build_image(
        &self,
        vision: (&TiledPatchTransformer, &[PyramidLevel], usize),
        text: (&AbsoluteSequence, &EncoderStack, &LinearWeights),
        attention: ImageTextAttention<'_>,
        geometry: Option<&GeometricPrompts>,
        limits: Limits,
    ) -> Result<Graph> {
        let (tower, levels, width) = vision;
        if width != self.encoder.width.get()
            || levels.len().checked_sub(2) != Some(self.masks.stages.len())
        {
            return Err(MobiusError::InvalidArgument(
                "image detector requires matching pyramid width and exactly one retained detector map plus one finer map per mask stage".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("text_prompted_image");
        let pixels = tower.input(&mut graph)?;
        let [_, prompt, mask] = match attention {
            ImageTextAttention::Causal => {
                text.0.causal_projected_text(&mut graph, text.1, text.2)?
            }
            ImageTextAttention::Bidirectional(mixers) => text.0.bidirectional_text(
                &mut graph,
                text.1,
                mixers,
                TextReadout::PerToken(text.2),
            )?,
        };
        let box_inputs = if let Some(geometry) = geometry {
            if geometry.embedding.width != width || geometry.encoder.width.get() != width {
                return Err(MobiusError::InvalidArgument(
                    "box embedding, geometry encoder, and detector pyramid widths must agree"
                        .into(),
                ));
            }
            let batch = graph.symbol("batch")?;
            let count = graph.symbol("boxes")?;
            let boxes = graph.input(
                "input_boxes",
                DataType::Float32,
                vec![batch, count, 4.into()],
            )?;
            let labels = graph.input("input_boxes_labels", DataType::Int64, vec![batch, count])?;
            Some((geometry, boxes, labels))
        } else {
            None
        };
        let mut op = graph.ops();
        let mask = super::absolute_seq2seq::boolean_mask(&mut op, &mask)?;
        // The source parent discards its final pyramid level before detection.
        let (_, mut features) = op.with_scope("vision", |op| {
            spatial_feature_pyramid::forward(op, tower, &levels[..levels.len() - 1], width, &pixels)
        })?;
        let (image, pos) = features.pop().ok_or_else(|| {
            MobiusError::InvalidArgument("image detector requires a retained pyramid level".into())
        })?;
        let skips = features
            .into_iter()
            .rev()
            .map(|(feature, _)| feature)
            .collect::<Vec<_>>();
        let (prompt, mask) = if let Some((geometry, boxes, labels)) = box_inputs {
            op.with_scope("geometry", |op| {
                let padding = op.onnx("Equal", &[(&labels).into(), Input::I64(-10)], &[])?;
                let keep = op.unary("Not", &padding)?;
                let labels = op.onnx(
                    "Where",
                    &[(&padding).into(), Input::I64(0), (&labels).into()],
                    &[],
                )?;
                let boxes = geometry.embedding.forward(op, &boxes, &labels, &image)?;
                let [boxes, keep] = geometry.encoder.forward(op, &boxes, &keep, &image, &pos)?;
                Ok((
                    Self::concat_rows(op, &prompt, &boxes)?,
                    Self::concat_rows(op, &mask, &keep)?,
                ))
            })?
        } else {
            (prompt, mask)
        };
        let outputs = self.forward(&mut op, [&image, &pos, &prompt, &mask], &skips)?;
        finish(graph, outputs)
    }

    fn concat_rows(op: &mut OpBuilder<'_>, left: &Value, right: &Value) -> Result<Value> {
        op.onnx(
            "Concat",
            &[left.into(), right.into()],
            &[("axis", Attribute::Int(1))],
        )
    }

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        [image, positions, prompt, mask]: [&Value; 4],
        skips: &[Value],
    ) -> Result<[Value; 5]> {
        let width = self.encoder.width;
        if self.decoder.width != width || self.scoring.width != width || self.masks.width != width {
            return Err(MobiusError::InvalidArgument(
                "prompted image head requires encoder, decoder, scoring, and mask feature widths to agree".into(),
            ));
        }
        let c = i64::try_from(width.get()).map_err(|_| {
            MobiusError::InvalidArgument(
                "prompted image head width exceeds ONNX Int64; reduce hidden_size".into(),
            )
        })?;
        let image = spatial_feature_pyramid::channels_last(op, image)?;
        let positions = op.transpose(positions, &[0, 2, 3, 1])?;
        let shape = op.shape(&image)?;
        let rows = op.reshape_to(&image, &[0, -1, c])?;
        let pos_rows = op.reshape_to(&positions, &[0, -1, c])?;
        let rows = op.with_scope("encoder", |op| {
            self.encoder.forward(op, rows, &pos_rows, prompt, mask)
        })?;
        let memory = op.onnx("Reshape", &[(&rows).into(), (&shape).into()], &[])?;
        let query = op.with_scope("decoder", |op| {
            self.decoder
                .forward(op, (&memory, Some(&rows)), &positions, prompt, mask, false)
        })?;
        let queries = query.hidden;
        let scores = op.with_scope("scoring", |op| {
            self.scoring.forward(op, queries.clone(), prompt, mask)
        })?;
        let scores = op.onnx("Squeeze", &[(&scores).into(), Input::Ints(&[2])], &[])?;
        let presence = query.presence;
        let boxes = corners(op, &query.boxes)?;
        let [instances, semantic] = op.with_scope("masks", |op| {
            self.masks.forward(
                op,
                (&memory, Some((&shape, &rows))),
                queries,
                prompt,
                mask,
                skips,
            )
        })?;
        Ok([instances, boxes, scores, presence, semantic])
    }
}

fn finish(mut graph: GraphBuilder, outputs: [Value; 5]) -> Result<Graph> {
    for (name, value) in [
        "pred_masks",
        "pred_boxes",
        "pred_logits",
        "presence_logits",
        "semantic_seg",
    ]
    .into_iter()
    .zip(outputs)
    {
        graph.output(name, &value)?;
    }
    graph.finish()
}

fn take(op: &mut OpBuilder<'_>, x: &Value, axis: i64, index: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), Input::I64(index)],
        &[("axis", Attribute::Int(axis))],
    )
}

fn corners(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let cx = take(op, x, 2, 0)?;
    let cy = take(op, x, 2, 1)?;
    let w = take(op, x, 2, 2)?;
    let h = take(op, x, 2, 3)?;
    let w = op.onnx("Mul", &[(&w).into(), Input::F32(0.5)], &[])?;
    let h = op.onnx("Mul", &[(&h).into(), Input::F32(0.5)], &[])?;
    let coords = [
        op.sub(&cx, &w)?,
        op.sub(&cy, &h)?,
        op.add(&cx, &w)?,
        op.add(&cy, &h)?,
    ];
    let coords = coords
        .iter()
        .map(|x| unsqueeze(op, x, &[2]))
        .collect::<Result<Vec<_>>>()?;
    let inputs = coords.iter().map(Input::from).collect::<Vec<_>>();
    op.onnx("Concat", &inputs, &[("axis", Attribute::Int(2))])
}
