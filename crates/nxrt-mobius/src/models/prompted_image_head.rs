//! Compose the detector and mask readouts over prepared vision and prompts.

use super::{
    absolute_seq2seq::unsqueeze, prompt_pixel_decoder::PromptPixelDecoder,
    prompt_query_scoring::PromptQueryScoring,
    spatial_prompt_encoder::PromptConditionedVisionEncoder,
    spatial_query_decoder::SpatialQueryDecoder,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct PromptedImageHead {
    pub encoder: PromptConditionedVisionEncoder,
    pub decoder: SpatialQueryDecoder,
    pub scoring: PromptQueryScoring,
    pub masks: PromptPixelDecoder,
}

impl PromptedImageHead {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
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
        let mut op = graph.ops();
        let image = op.transpose(&image, &[0, 2, 3, 1])?;
        let positions = op.transpose(&positions, &[0, 2, 3, 1])?;
        let shape = op.shape(&image)?;
        let rows = op.reshape_to(&image, &[0, -1, c])?;
        let pos_rows = op.reshape_to(&positions, &[0, -1, c])?;
        let rows = op.with_scope("encoder", |op| {
            self.encoder.forward(op, rows, &pos_rows, &prompt, &mask)
        })?;
        let memory = op.onnx("Reshape", &[(&rows).into(), (&shape).into()], &[])?;
        let query = op.with_scope("decoder", |op| {
            self.decoder
                .forward(op, &memory, &positions, &prompt, &mask)
        })?;
        let queries = take(&mut op, &query.hidden, 0, -1)?;
        let scores = op.with_scope("scoring", |op| {
            self.scoring.forward(op, query.hidden, &prompt, &mask)
        })?;
        let scores = take(&mut op, &scores, 0, -1)?;
        let scores = op.onnx("Squeeze", &[(&scores).into(), Input::Ints(&[2])], &[])?;
        let presence = take(&mut op, &query.presence, 0, -1)?;
        let boxes = corners(&mut op, &query.boxes)?;
        let [instances, semantic] = op.with_scope("masks", |op| {
            self.masks
                .forward(op, &memory, queries, &prompt, &mask, &skips)
        })?;
        graph.output("pred_masks", &instances)?;
        graph.output("pred_boxes", &boxes)?;
        graph.output("pred_logits", &scores)?;
        graph.output("presence_logits", &presence)?;
        graph.output("semantic_seg", &semantic)?;
        graph.finish()
    }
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
