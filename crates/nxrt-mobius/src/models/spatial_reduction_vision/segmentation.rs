use super::{SpatialProjection, SpatialReductionVision, StageShape, invalid, to_grid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    models::conv_norm::ConvBatchNorm,
};
use nxrt_ir::Attribute;

pub struct SpatialSegmentation {
    pub projections: Vec<LinearWeights>,
    pub decoder_width: usize,
    pub fusion: ConvBatchNorm,
    pub classifier: SpatialProjection,
}

impl SpatialSegmentation {
    pub(super) fn forward(
        &self,
        encoder: &SpatialReductionVision,
        op: &mut OpBuilder<'_>,
        stages: &[(Value, usize, StageShape)],
    ) -> Result<(Value, usize)> {
        let Some((_, _, target_size)) = stages.first() else {
            return Err(invalid("segmentation needs at least one encoder stage"));
        };
        if stages.len() != self.projections.len() {
            return Err(invalid(format!(
                "segmentation got {} stage outputs and {} projections; supply one projection per stage",
                stages.len(),
                self.projections.len()
            )));
        }
        let channels = self
            .decoder_width
            .checked_mul(stages.len())
            .ok_or_else(|| invalid("segmentation fusion channel count overflow"))?;
        let mut maps = Vec::with_capacity(stages.len());
        for (i, ((tokens, width, size), projection)) in
            stages.iter().zip(&self.projections).enumerate()
        {
            let x = op.with_scope(format!("decode_head/stage/{i}"), |op| {
                let x = encoder
                    .linear(projection, *width, Some(self.decoder_width))?
                    .forward(op, tokens.clone())?;
                let x = to_grid(op, &x, size)?;
                if i == 0 {
                    Ok(x)
                } else {
                    op.onnx(
                        "Resize",
                        &[
                            (&x).into(),
                            Input::Missing,
                            Input::Missing,
                            (&target_size.height_width).into(),
                        ],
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
            })?;
            maps.push(x);
        }
        let inputs: Vec<Input<'_>> = maps.iter().rev().map(Into::into).collect();
        let fused = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?;
        let (fused, width) = self
            .fusion
            .forward(op, &encoder.tensors, &fused, channels, 1e-5)?;
        self.classifier.forward(op, &encoder.tensors, &fused, width)
    }
}
