//! Select matching mask and token rows for the next video memory entry.

use super::{
    absolute_seq2seq::unsqueeze,
    spatial_memory_pointers::{SpatialPointerProjection, squeeze_prompt},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub fn build(
    projection: &SpatialPointerProjection,
    image_side: NonZeroUsize,
    absent_logit: f32,
    limits: Limits,
) -> Result<Graph> {
    let side = i64::try_from(image_side.get()).map_err(|_| {
        MobiusError::InvalidArgument("tracking readout image size exceeds ONNX Int64".into())
    })?;
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("spatial_tracking_readout");
    let batch = graph.symbol("batch")?;
    let candidates = graph.symbol("mask_candidates")?;
    let h = graph.symbol("mask_height")?;
    let w = graph.symbol("mask_width")?;
    let width = projection.projection.input.input_width().into();
    let float = DataType::Float32;
    let masks = graph.input(
        "mask_logits",
        float,
        vec![batch, 1.into(), candidates, h, w],
    )?;
    let scores = graph.input("iou_scores", float, vec![batch, 1.into(), candidates])?;
    let tokens = graph.input(
        "mask_tokens",
        float,
        vec![batch, 1.into(), candidates, width],
    )?;
    let score = graph.input(
        "object_score_logits",
        float,
        vec![batch, 1.into(), 1.into()],
    )?;
    let mut op = graph.ops();
    let best = best_candidate(&mut op, &scores)?;
    let mask = gather_candidate(&mut op, &masks, &best)?;
    let score = squeeze_prompt(&mut op, &score)?;
    let pointer = project_candidate(&mut op, projection, &tokens, &best, &score)?;
    let present = op.onnx("Greater", &[(&score).into(), Input::F32(0.)], &[])?;
    let present = unsqueeze(&mut op, &present, &[2, 3])?;
    let mask = op.onnx(
        "Where",
        &[(&present).into(), (&mask).into(), Input::F32(absent_logit)],
        &[],
    )?;
    let high = op.onnx(
        "Resize",
        &[
            (&mask).into(),
            Input::Missing,
            Input::Missing,
            Input::Ints(&[side; 2]),
        ],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"linear".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"half_pixel".to_vec()),
            ),
        ],
    )?;
    graph.output("selected_mask_logits", &mask)?;
    graph.output("high_res_mask_logits", &high)?;
    graph.output("object_pointer", &pointer)?;
    graph.finish()
}

pub(super) fn best_candidate(op: &mut OpBuilder<'_>, scores: &Value) -> Result<Value> {
    let best = op.onnx(
        "ArgMax",
        &[scores.into()],
        &[
            ("axis", Attribute::Int(2)),
            ("keepdims", Attribute::Int(0)),
            ("select_last_index", Attribute::Int(0)),
        ],
    )?;
    unsqueeze(op, &best, &[2])
}

fn gather_candidate(op: &mut OpBuilder<'_>, values: &Value, best: &Value) -> Result<Value> {
    op.onnx(
        "GatherND",
        &[values.into(), best.into()],
        &[("batch_dims", Attribute::Int(2))],
    )
}

pub(super) fn project_candidate(
    op: &mut OpBuilder<'_>,
    projection: &SpatialPointerProjection,
    tokens: &Value,
    best: &Value,
    score: &Value,
) -> Result<Value> {
    let token = gather_candidate(op, tokens, best)?;
    let token = squeeze_prompt(op, &token)?;
    projection.forward(op, token, score)
}
