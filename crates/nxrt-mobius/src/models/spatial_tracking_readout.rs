//! Select matching mask and token rows for the next video memory entry.

use super::{absolute_seq2seq::unsqueeze, spatial_memory_pointers::SpatialPointerProjection};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits},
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
    let best = op.onnx(
        "ArgMax",
        &[(&scores).into()],
        &[
            ("axis", Attribute::Int(2)),
            ("keepdims", Attribute::Int(0)),
            ("select_last_index", Attribute::Int(0)),
        ],
    )?;
    let best = unsqueeze(&mut op, &best, &[2])?;
    let gather = |op: &mut crate::builder::OpBuilder<'_>, x: &crate::builder::Value| {
        op.onnx(
            "GatherND",
            &[x.into(), (&best).into()],
            &[("batch_dims", Attribute::Int(2))],
        )
    };
    let mask = gather(&mut op, &masks)?;
    let token = gather(&mut op, &tokens)?;
    let token = op.onnx("Squeeze", &[(&token).into(), Input::Ints(&[1])], &[])?;
    let score = op.onnx("Squeeze", &[(&score).into(), Input::Ints(&[1])], &[])?;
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
    let pointer = projection.forward(&mut op, token, &score)?;
    graph.output("selected_mask_logits", &mask)?;
    graph.output("high_res_mask_logits", &high)?;
    graph.output("object_pointer", &pointer)?;
    graph.finish()
}
