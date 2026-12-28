//! Optional video-to-caption attention after joint self-attention.
use super::*;

pub struct CaptionAttention {
    pub stream: AttentionStream,
    pub output: Linear,
}

/// Joint rows are ordered as vision, caption and raster. Only the
/// raster queries carry phases and only the caption supplies K/V.
pub(super) struct CaptionQuery<'a> {
    pub layer: &'a CaptionAttention,
    pub rotary: &'a JointAttention,
    pub start: i64,
    pub split: i64,
}
impl CaptionQuery<'_> {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        context: &Value,
    ) -> Result<Value> {
        let caption = slice(op, context, self.start, self.split)?;
        self.layer.forward(op, self.rotary, query, &caption)
    }
    pub(super) fn add_to_raster(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        context: &Value,
    ) -> Result<Value> {
        let left = slice(op, x, 0, self.split)?;
        let right = slice(op, x, self.split, i64::MAX)?;
        let extra = self.forward(op, &right, context)?;
        let right = op.add(&right, &extra)?;
        op.onnx(
            "Concat",
            &[(&left).into(), (&right).into()],
            &[("axis", Attribute::Int(1))],
        )
    }
}

impl CaptionAttention {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        rotary: &JointAttention,
        query: &Value,
        caption: &Value,
    ) -> Result<Value> {
        let [q, k, v] = rotary.project_from(op, &self.stream, query, caption)?;
        let q = rotary.rotate(op, &q)?;
        let y = rotary.attend(op, &q, &k, &v, None)?;
        self.output.forward(op, y)
    }
}
