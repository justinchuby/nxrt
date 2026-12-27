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
        let (mut x, c) = self.middle[0].forward(op, ctx, &x, c, None)?;
        if let Some((norm, attention)) = &self.attention {
            for p in [
                &attention.query,
                &attention.key,
                &attention.value,
                &attention.output,
            ] {
                if p.input_width() != c || p.output_width() != c {
                    return Err(invalid("decoder attention must preserve channel width"));
                }
            }
            let normalized = norm.forward(op, ctx, &x, c)?;
            let (rows, shape) = raster_rows(op, &normalized, c)?;
            let attended = attention.forward(op, [&rows; 3], 1, None)?;
            let update = restore_raster(op, &attended, &shape)?;
            x = op.add(&x, &update)?;
        }
        let mut h = self.middle[1].forward(op, ctx, &x, c, None)?;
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
