use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub(super) fn resize_logits(
    op: &mut OpBuilder<'_>,
    logits: &Value,
    size: Input<'_>,
) -> Result<Value> {
    op.onnx(
        "Resize",
        &[logits.into(), Input::Missing, Input::Missing, size],
        &[
            ("axes", Attribute::Ints(vec![2, 3])),
            ("mode", Attribute::String(b"linear".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"half_pixel".to_vec()),
            ),
        ],
    )
}

/// Project low-resolution mask logits onto a caller-selected raster and
/// threshold them at zero after interpolation.
pub fn build(source: [NonZeroUsize; 2], limits: Limits) -> Result<Graph> {
    let mut graph = GraphBuilder::new(limits);
    graph.set_name("spatial_mask_projection");
    let objects = graph.symbol("objects")?;
    let logits = graph.input(
        "mask_logits",
        DataType::Float32,
        vec![
            objects,
            1.into(),
            source[0].get().into(),
            source[1].get().into(),
        ],
    )?;
    let size = graph.input("output_size", DataType::Int64, vec![2.into()])?;
    let mut op = graph.ops();
    let resized = resize_logits(&mut op, &logits, (&size).into())?;
    let binary = op.onnx("Greater", &[(&resized).into(), Input::F32(0.)], &[])?;
    graph.output("binary_masks", &binary)?;
    graph.finish()
}
