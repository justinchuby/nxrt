//! Decode model-space NCHW latents. The workflow owns scheduler scaling.
use super::{
    GroupNorm, ResidualBlock, SpatialContext,
    attention::{raster_rows, restore_raster},
    invalid,
};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    models::{
        prompt_pixel_decoder::nearest_resize, spatial_conv::SpatialProjection,
        spatial_prompt_encoder::PromptAttention,
    },
    nn::Activation,
};
use nxrt_ir::{DataType, TensorData};

pub struct DecoderStage {
    pub layers: Vec<ResidualBlock>,
    pub upsample: Option<SpatialProjection>,
}

pub struct LatentDecoder {
    pub latent_channels: usize,
    pub post_quant: Option<SpatialProjection>,
    pub input: SpatialProjection,
    pub middle: [ResidualBlock; 2],
    pub attention: Option<(GroupNorm, PromptAttention)>,
    pub stages: Vec<DecoderStage>,
    pub norm: GroupNorm,
    pub output: SpatialProjection,
}

impl LatentDecoder {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        latent: &Value,
    ) -> Result<Value> {
        if self.stages.is_empty() || self.latent_channels == 0 {
            return Err(invalid(
                "provide decoder stages and positive latent channels",
            ));
        }
        let mut x = latent.clone();
        if let Some(post) = &self.post_quant {
            let (projected, width) = ctx.conv(op, post, &x, self.latent_channels, 1)?;
            if width != self.latent_channels {
                return Err(invalid(
                    "post-quant projection must preserve latent channels",
                ));
            }
            x = projected;
        }
        let (x, c) = ctx.conv(op, &self.input, &x, self.latent_channels, 3)?;
        let mut h = bottleneck(op, ctx, x, c, &self.middle, &self.attention)?;
        for (i, stage) in self.stages.iter().enumerate() {
            if stage.layers.is_empty() || stage.upsample.is_some() != (i + 1 < self.stages.len()) {
                return Err(invalid(format!(
                    "decoder stage {i} requires residual layers and upsampling only between resolutions"
                )));
            }
            for layer in &stage.layers {
                h = layer.forward(op, ctx, &h.0, h.1, None)?;
            }
            if let Some(conv) = &stage.upsample {
                let scales =
                    TensorData::from_raw(DataType::Float32, vec![2], 2f32.to_le_bytes().repeat(2));
                let y = nearest_resize(op, &h.0, Input::Tensor(&scales), Input::Missing)?;
                h = ctx.conv(op, conv, &y, h.1, 3)?;
            }
        }
        let x = self.norm.forward(op, ctx, &h.0, h.1)?;
        let x = Activation::Silu.forward(op, x)?;
        Ok(ctx.conv(op, &self.output, &x, h.1, 3)?.0)
    }
}

fn bottleneck(
    op: &mut OpBuilder<'_>,
    ctx: &SpatialContext<'_>,
    x: Value,
    c: usize,
    middle: &[ResidualBlock; 2],
    attention: &Option<(GroupNorm, PromptAttention)>,
) -> Result<(Value, usize)> {
    let (mut x, c) = middle[0].forward(op, ctx, &x, c, None)?;
    if let Some((norm, attention)) = attention {
        x = raster_attention(op, ctx, &x, c, norm, attention, 1)?;
    }
    middle[1].forward(op, ctx, &x, c, None)
}

pub struct EncoderStage {
    pub layers: Vec<ResidualBlock>,
    pub downsample: Option<SpatialProjection>,
}

/// Deterministic diagonal-Gaussian posterior mode. The workflow owns RGB and latent scaling.
pub struct LatentEncoder {
    pub input: SpatialProjection,
    pub stages: Vec<EncoderStage>,
    pub middle: [ResidualBlock; 2],
    pub attention: Option<(GroupNorm, PromptAttention)>,
    pub norm: GroupNorm,
    pub output: SpatialProjection,
    pub quant: Option<SpatialProjection>,
}

impl LatentEncoder {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        rgb: &Value,
    ) -> Result<Value> {
        let mut h = ctx.conv(op, &self.input, rgb, 3, 3)?;
        for (i, stage) in self.stages.iter().enumerate() {
            if stage.layers.is_empty() || stage.downsample.is_some() != (i + 1 < self.stages.len())
            {
                return Err(invalid(format!(
                    "encoder stage {i} requires layers and downsampling only between resolutions"
                )));
            }
            for layer in &stage.layers {
                h = layer.forward(op, ctx, &h.0, h.1, None)?;
            }
            if let Some(conv) = &stage.downsample {
                if conv.stride != 2 || conv.padding != 0 {
                    return Err(invalid(
                        "VAE encoder requires unpadded stride-two downsampling",
                    ));
                }
                let padded = op.onnx(
                    "Pad",
                    &[(&h.0).into(), Input::Ints(&[0, 0, 0, 0, 0, 0, 1, 1])],
                    &[],
                )?;
                h = conv.forward_typed(op, ctx.tensors, &padded, h.1, ctx.dtype)?;
            }
        }
        let (x, c) = bottleneck(op, ctx, h.0, h.1, &self.middle, &self.attention)?;
        let x = self.norm.forward(op, ctx, &x, c)?;
        let x = Activation::Silu.forward(op, x)?;
        let (mut moments, width) = ctx.conv(op, &self.output, &x, c, 3)?;
        if let Some(quant) = &self.quant {
            let (y, out) = ctx.conv(op, quant, &moments, width, 1)?;
            if width != out {
                return Err(invalid("quant projection must preserve moment channels"));
            }
            moments = y;
        }
        if width == 0 || !width.is_multiple_of(2) {
            return Err(invalid("expected paired posterior mean and log variance"));
        }
        let end = i64::try_from(width / 2).map_err(|_| invalid("too many latent channels"))?;
        op.onnx(
            "Slice",
            &[
                (&moments).into(),
                Input::Ints(&[0]),
                Input::Ints(&[end]),
                Input::Ints(&[1]),
            ],
            &[],
        )
    }
}

pub(super) fn raster_attention(
    op: &mut OpBuilder<'_>,
    ctx: &SpatialContext<'_>,
    x: &Value,
    c: usize,
    norm: &GroupNorm,
    attention: &PromptAttention,
    heads: i64,
) -> Result<Value> {
    if heads <= 0 || !c.is_multiple_of(heads as usize) {
        return Err(invalid("raster attention heads must divide channels"));
    }
    for p in [
        &attention.query,
        &attention.key,
        &attention.value,
        &attention.output,
    ] {
        if p.input_width() != c || p.output_width() != c {
            return Err(invalid("raster attention must preserve channel width"));
        }
    }
    let normalized = norm.forward(op, ctx, x, c)?;
    let (rows, shape) = raster_rows(op, &normalized, c)?;
    let attended = attention.forward(op, [&rows; 3], heads, None)?;
    let update = restore_raster(op, &attended, &shape)?;
    op.add(x, &update)
}
