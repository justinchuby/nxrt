//! Pre-normalized self attention, text cross attention and a gated feed-forward layer.
use super::{StreamAttention, invalid};
use crate::{
    Result,
    builder::{Module, OpBuilder, Value},
    models::spatial_prompt_encoder::PromptAttention,
    nn::{Activation, LayerNorm, Linear, ProjectionPair},
};
use std::num::NonZeroUsize;

impl From<PromptAttention> for StreamAttention {
    fn from(projection: PromptAttention) -> Self {
        Self {
            projection,
            norms: None,
        }
    }
}
impl StreamAttention {
    /// Spatial Q/K normalization is per head. Keep grouped K/V packed.
    pub(super) fn spatial_forward(
        &self,
        op: &mut OpBuilder<'_>,
        [x, source]: [&Value; 2],
        heads: i64,
        mask: Option<&Value>,
    ) -> Result<Value> {
        use crate::functional::{SdpaLayout, SdpaOptions, sdpa};
        let p = &self.projection;
        if self.norms.is_none() && p.key.output_width() == p.query.output_width() {
            return p.forward(op, [x, source, source], heads, mask);
        }
        let d = p.query.output_width() as i64 / heads;
        let kv = p.key.output_width() as i64 / d;
        let mut q = p.query.forward(op, x.clone())?;
        let mut k = p.key.forward(op, source.clone())?;
        let v = p.value.forward(op, source.clone())?;
        if let Some([qn, kn]) = &self.norms {
            let normalize = |op: &mut OpBuilder<'_>,
                             norm: &crate::nn::RmsNorm,
                             y: Value,
                             n: i64|
             -> Result<Value> {
                let y = op.reshape_to(&y, &[0, 0, n, d])?;
                let y = norm.forward(op, y)?;
                op.reshape_to(&y, &[0, 0, n * d])
            };
            q = normalize(op, qn, q, heads)?;
            k = normalize(op, kn, k, kv)?;
        }
        let y = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::Packed {
                    query_heads: heads,
                    kv_heads: kv,
                },
                mask,
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        p.output.forward(op, y)
    }
}

/// External key/value rows with optional additive attention bias.
#[derive(Clone, Copy)]
pub struct EncoderContext<'a> {
    pub states: &'a Value,
    pub bias: Option<&'a Value>,
}
impl<'a> From<&'a Value> for EncoderContext<'a> {
    fn from(states: &'a Value) -> Self {
        Self { states, bias: None }
    }
}

/// A context-conditioned block over raster rows. The first half of the
/// feed-forward projection contains values, the second half contains gates.
pub struct ContextBlock {
    /// Independent sequences and frames per sequence. Each query uses its sequence's first frame.
    pub frame_layout: Option<[NonZeroUsize; 2]>,
    pub heads: NonZeroUsize,
    pub norms: [LayerNorm; 3],
    pub spatial: Option<StreamAttention>,
    pub context: StreamAttention,
    pub value_gate: ProjectionPair,
    pub output: Linear,
}

impl Module for ContextBlock {
    type Inputs = (Value, Value);
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, (rows, context): Self::Inputs) -> Result<Value> {
        self.attend(op, rows, Some((&context).into()), None, None)
    }
}

impl ContextBlock {
    pub(super) fn clip_attention(
        &self,
        op: &mut OpBuilder<'_>,
        rows: Value,
        context: &Value,
        batch: i64,
    ) -> Result<Value> {
        self.attend(op, rows, Some(context.into()), None, Some(batch))
    }
    // Temporal blocks use a second self-attention and add the same position
    // table after both norms. Spatial blocks use external keys and values.
    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        rows: Value,
        context: Option<EncoderContext<'_>>,
        positions: Option<&Value>,
        clips: Option<i64>,
    ) -> Result<Value> {
        let normalize = |op: &mut OpBuilder<'_>, i: usize, x: &Value| -> Result<Value> {
            let norm = self.norms[i].forward(op, x.clone())?;
            match positions {
                Some(p) => op.add(&norm, p),
                None => Ok(norm),
            }
        };
        let heads = i64::try_from(self.heads.get())
            .map_err(|_| invalid("head count exceeds Int64; check the attention profile"))?;
        let width = self.output.output_width();
        for stream in self.spatial.iter().chain([&self.context]) {
            let layer = &stream.projection;
            let inner = layer.query.output_width();
            let kv = layer.key.output_width();
            if inner == 0
                || kv == 0
                || !inner.is_multiple_of(self.heads.get())
                || !kv.is_multiple_of(inner / self.heads)
                || !inner.is_multiple_of(kv)
                || layer.value.output_width() != kv
                || layer.output.input_width() != inner
                || layer.query.input_width() != width
                || layer.output.output_width() != width
                || layer.key.input_width() != layer.value.input_width()
            {
                return Err(invalid(format!(
                    "attention projections must join at width {inner} over {heads} heads and return {width} channels; check projection shapes"
                )));
            }
        }
        if self
            .spatial
            .as_ref()
            .is_some_and(|s| s.projection.key.input_width() != width)
            || self.value_gate.input_width() != width
            || self.value_gate.output_widths() != [self.output.input_width(); 2]
        {
            return Err(invalid(
                "self attention and gated projection do not match the residual width; check the original matrices",
            ));
        }
        let norm = normalize(op, 0, &rows)?;
        let rows = if let Some(spatial) = &self.spatial {
            let attended = if let Some([groups, frames]) = self.frame_layout {
                let groups =
                    i64::try_from(groups.get()).map_err(|_| invalid("too many frame groups"))?;
                let frames = i64::try_from(frames.get()).map_err(|_| invalid("too many frames"))?;
                let width = i64::try_from(width).map_err(|_| invalid("frame width exceeds i64"))?;
                // Fold queries into the sequence axis. Project each anchor's keys and
                // values just once, without duplicating them for every frame.
                let shape = op.shape(&norm)?;
                let queries = op.reshape_to(&norm, &[groups, -1, width])?;
                let grouped = op.reshape_to(&norm, &[groups, frames, -1, width])?;
                let anchors = op.onnx(
                    "Gather",
                    &[(&grouped).into(), crate::builder::Input::I64(0)],
                    &[("axis", nxrt_ir::Attribute::Int(1))],
                )?;
                let result = spatial.spatial_forward(op, [&queries, &anchors], heads, None)?;
                op.reshape(&result, &shape)?
            } else {
                spatial.spatial_forward(op, [&norm, &norm], heads, None)?
            };
            op.add(&rows, &attended)?
        } else {
            norm
        };
        let norm = normalize(op, 1, &rows)?;
        let EncoderContext { states, bias } = context.unwrap_or_else(|| (&norm).into());
        // Fold spatial sites or frames into the query axis. Each clip's
        // context K/V is projected just once for the entire block.
        let attended = if let Some(b) = clips {
            let shape = op.shape(&norm)?;
            let q = op.reshape_to(&norm, &[b, -1, width as i64])?;
            let y = self
                .context
                .spatial_forward(op, [&q, states], heads, bias)?;
            op.reshape(&y, &shape)?
        } else {
            self.context
                .spatial_forward(op, [&norm, states], heads, bias)?
        };
        let rows = op.add(&rows, &attended)?;
        let norm = self.norms[2].forward(op, rows.clone())?;
        let (value, gate) = self.value_gate.forward(op, norm)?;
        let product = Activation::GeluErf.gated(op, gate, value)?;
        let update = self.output.forward(op, product)?;
        op.add(&rows, &update)
    }
}

use super::{GroupNorm, SpatialContext};
use crate::models::spatial_conv::SpatialProjection;

/// Map between NCHW feature maps and raster rows without transposing weights.
pub enum RasterProjection {
    Pointwise([SpatialProjection; 2]),
    Affine([Linear; 2]),
}

pub struct SpatialTransformer {
    pub temporal: Option<Box<super::TemporalAttention>>,
    pub norm: GroupNorm,
    pub projections: RasterProjection,
    pub layers: Vec<ContextBlock>,
}

impl SpatialTransformer {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
        text: &Value,
    ) -> Result<Value> {
        self.conditioned(op, ctx, x, channels, Some(text.into()))
    }
    pub(super) fn conditioned(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
        context: Option<EncoderContext<'_>>,
    ) -> Result<Value> {
        if self.layers.is_empty() {
            return Err(invalid(
                "a spatial transformer requires at least one context block",
            ));
        }
        let mut y = self.norm.forward(op, ctx, x, channels)?;
        if let RasterProjection::Pointwise(pair) = &self.projections {
            let (projected, width) = ctx.conv(op, &pair[0], &y, channels, 1)?;
            if width != channels {
                return Err(invalid(
                    "pointwise attention input projection must preserve channel width",
                ));
            }
            y = projected;
        }
        let (mut rows, shape) = raster_rows(op, &y, channels)?;
        if let RasterProjection::Affine(pair) = &self.projections {
            if pair
                .iter()
                .any(|p| p.input_width() != channels || p.output_width() != channels)
            {
                return Err(invalid(
                    "affine spatial projections must preserve channel width",
                ));
            }
            rows = pair[0].forward(op, rows)?;
        }
        if let Some(time) = &self.temporal {
            let Some(EncoderContext { states, bias: None }) = context else {
                return Err(invalid("temporal attention requires unmasked clip context"));
            };
            rows = time.forward(op, &self.layers, rows, states)?;
        } else {
            for layer in &self.layers {
                rows = layer.attend(op, rows, context, None, None)?;
            }
        }
        if let RasterProjection::Affine(pair) = &self.projections {
            rows = pair[1].forward(op, rows)?;
        }
        let mut update = restore_raster(op, &rows, &shape)?;
        if let RasterProjection::Pointwise(pair) = &self.projections {
            let (projected, width) = ctx.conv(op, &pair[1], &update, channels, 1)?;
            if width != channels {
                return Err(invalid(
                    "pointwise attention output projection must preserve channel width",
                ));
            }
            update = projected;
        }
        op.add(x, &update)
    }
}

pub(super) fn raster_rows(
    op: &mut OpBuilder<'_>,
    y: &Value,
    channels: usize,
) -> Result<(Value, Value)> {
    let shape = op.shape(y)?;
    let mut rows = op.reshape_to(
        y,
        &[
            0,
            i64::try_from(channels).map_err(|_| invalid("raster channels exceed Int64"))?,
            -1,
        ],
    )?;
    rows = op.transpose(&rows, &[0, 2, 1])?;
    Ok((rows, shape))
}
pub(super) fn restore_raster(op: &mut OpBuilder<'_>, rows: &Value, shape: &Value) -> Result<Value> {
    let raster = op.transpose(rows, &[0, 2, 1])?;
    op.reshape(&raster, shape)
}

/// A sequence of frame-wise self-attention pairs at each spatial location.
pub struct MotionTransformer {
    pub norm: GroupNorm,
    pub input: Linear,
    pub layers: Vec<(ContextBlock, crate::builder::Parameter)>,
    pub output: Linear,
}
impl MotionTransformer {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
        axes: &super::unet::MotionAxes,
    ) -> Result<Value> {
        use super::{policy::concatenate_dims, unet::MotionAxes};
        use crate::builder::Input;
        let c = i64::try_from(channels).map_err(|_| invalid("invalid motion width"))?;
        if self.layers.is_empty() {
            return Err(invalid("empty motion module"));
        }
        let shape = op.shape(x)?;
        // Normalize the whole clip per channel group, including the frame axis.
        let y = match axes {
            MotionAxes::Fixed(b, f) => op.reshape_to(x, &[*b, *f, c, -1])?,
            MotionAxes::Dynamic(b, f) => {
                let dims = concatenate_dims(op, &[b.into(), f.into(), Input::Ints(&[c, -1])])?;
                op.reshape(x, &dims)?
            }
        };
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = self.norm.forward(op, ctx, &y, channels)?;
        let y = op.transpose(&y, &[0, 3, 2, 1])?;
        let y = match axes {
            MotionAxes::Fixed(_, f) => op.reshape_to(&y, &[-1, *f, c])?,
            MotionAxes::Dynamic(_, f) => {
                let dims =
                    concatenate_dims(op, &[Input::Ints(&[-1]), f.into(), Input::Ints(&[c])])?;
                op.reshape(&y, &dims)?
            }
        };
        let mut rows = self.input.forward(op, y)?;
        for (block, table) in &self.layers {
            let pos = crate::nn::read_parameter(op, table, ctx.dtype)?;
            let pos = match axes {
                MotionAxes::Fixed(_, f) => super::flow::slice_axis(op, &pos, 0, *f, 1)?,
                MotionAxes::Dynamic(_, f) => op.onnx(
                    "Slice",
                    &[
                        (&pos).into(),
                        Input::Ints(&[0]),
                        f.into(),
                        Input::Ints(&[1]),
                    ],
                    &[],
                )?,
            };
            rows = block.attend(op, rows, None, Some(&pos), None)?;
        }
        let y = self.output.forward(op, rows)?;
        let y = match axes {
            MotionAxes::Fixed(b, f) => op.reshape_to(&y, &[*b, -1, *f, c])?,
            MotionAxes::Dynamic(b, f) => {
                let dims = concatenate_dims(
                    op,
                    &[b.into(), Input::Ints(&[-1]), f.into(), Input::Ints(&[c])],
                )?;
                op.reshape(&y, &dims)?
            }
        };
        let y = op.transpose(&y, &[0, 2, 3, 1])?;
        let y = op.reshape(&y, &shape)?;
        op.add(x, &y)
    }
}
