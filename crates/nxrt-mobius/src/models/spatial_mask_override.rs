//! Prepare an external mask as a tracking prediction and pointer prompt.

use super::{
    absolute_seq2seq::unsqueeze,
    spatial_mask_downsampler::{convolution, resize_mask},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub fn build(
    image_side: NonZeroUsize,
    logits_side: NonZeroUsize,
    pointer_downsample: &[Parameter; 2],
    limits: Limits,
) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("spatial_mask_override");
    let mask = mask_input(&mut graph)?;
    let [low, high, iou, score, pointer] = forward(
        &mut graph.ops(),
        &mask,
        image_side,
        logits_side,
        pointer_downsample,
    )?;
    graph.output("selected_mask_logits", &low)?;
    graph.output("high_res_mask_logits", &high)?;
    graph.output("iou_scores", &iou)?;
    graph.output("object_score_logits", &score)?;
    graph.output("pointer_mask_input", &pointer)?;
    graph.finish()
}

pub(super) fn mask_input(graph: &mut GraphBuilder) -> Result<Value> {
    let batch = graph.symbol("batch")?;
    let height = graph.symbol("mask_height")?;
    let width = graph.symbol("mask_width")?;
    graph.input(
        "input_masks",
        DataType::Float32,
        vec![batch, 1.into(), height, width],
    )
}

pub(super) fn forward(
    op: &mut OpBuilder<'_>,
    mask: &Value,
    image_side: NonZeroUsize,
    logits_side: NonZeroUsize,
    pointer_downsample: &[Parameter; 2],
) -> Result<[Value; 5]> {
    let extent = |n: NonZeroUsize| {
        i64::try_from(n.get()).map_err(|_| {
            MobiusError::InvalidArgument("tracking mask override size exceeds ONNX Int64".into())
        })
    };
    let image_extent = extent(image_side)?;
    let logits_extent = extent(logits_side)?;
    let dtype = DataType::Float32;
    let positive = op.onnx("Greater", &[mask.into(), Input::F32(0.)], &[])?;
    let positive = op.cast(&positive, dtype)?;
    let present = op.onnx(
        "ReduceMax",
        &[(&positive).into(), Input::Ints(&[2, 3])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let score = mask_logits(op, &present)?;
    let shape = op.shape(&present)?;
    let iou = op.onnx(
        "ConstantOfShape",
        &[(&shape).into()],
        &[(
            "value",
            Attribute::Tensor(nxrt_ir::TensorData::from_raw(
                dtype,
                vec![1],
                1_f32.to_le_bytes().to_vec(),
            )),
        )],
    )?;
    let resized = resize_mask(op, mask, [image_extent; 2])?;
    let high = mask_logits(op, &resized)?;
    let low = resize_mask(op, &high, [logits_extent; 2])?;
    let pointer = convolution(op, &resized, pointer_downsample, 4, 0, 1)?;
    let score = unsqueeze(op, &score, &[2])?;
    Ok([low, high, iou, score, pointer])
}

fn mask_logits(
    op: &mut crate::builder::OpBuilder<'_>,
    x: &crate::builder::Value,
) -> Result<crate::builder::Value> {
    let x = op.onnx("Mul", &[x.into(), Input::F32(20.)], &[])?;
    op.onnx("Add", &[(&x).into(), Input::F32(-10.)], &[])
}
