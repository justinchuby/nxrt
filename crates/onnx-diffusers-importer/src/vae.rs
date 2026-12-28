//! AutoencoderKL. The workflow owns inverse latent scaling.
use super::*;
use crate::spatial::{Bindings, SpatialProfile, port_cast};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits},
    models::{
        diffusion::{
            DecoderStage, EncoderStage, GroupNorm, LatentDecoder, LatentEncoder, SpatialContext,
        },
        spatial_prompt_encoder::PromptAttention,
    },
};
use std::sync::Arc;

pub struct DecoderGraph {
    pub component: ComponentGraph,
    /// Supply z = latents / scaling_factor + shift_factor to the decoder.
    pub scaling_factor: f32,
    pub shift_factor: f32,
    pub spatial_factor: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(skip)]
    encoding: bool,
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    sample_size: Option<usize>,
    in_channels: usize,
    latent_channels: usize,
    out_channels: usize,
    block_out_channels: Vec<usize>,
    up_block_types: Vec<String>,
    down_block_types: Vec<String>,
    layers_per_block: usize,
    norm_num_groups: usize,
    act_fn: String,
    scaling_factor: Option<f32>,
    shift_factor: Option<f32>,
    latents_mean: Option<Vec<f32>>,
    latents_std: Option<Vec<f32>>,
    #[serde(default = "enabled")]
    force_upcast: bool,
    #[serde(default = "enabled")]
    mid_block_add_attention: bool,
    #[serde(default = "enabled")]
    use_post_quant_conv: bool,
    #[serde(default = "enabled")]
    use_quant_conv: bool,
}
fn enabled() -> bool {
    true
}

impl SpatialProfile for Config {
    fn groups(&self) -> usize {
        self.norm_num_groups
    }
    fn epsilon(&self) -> f32 {
        1e-6
    }
}
impl crate::spatial::SourceProfile for Config {
    fn skip(&self, name: &str) -> bool {
        if self.encoding {
            return name.starts_with("decoder.")
                || (self.use_post_quant_conv
                    && matches!(name, "post_quant_conv.weight" | "post_quant_conv.bias"));
        }
        name.starts_with("encoder.")
            || (self.use_quant_conv && matches!(name, "quant_conv.weight" | "quant_conv.bias"))
    }
    fn compute_dtype(&self, stored: DataType) -> DataType {
        if self.force_upcast && stored == DataType::Float16 {
            DataType::Float32
        } else {
            stored
        }
    }
}

impl Inventory {
    pub fn import_decoder(
        &self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<DecoderGraph> {
        Ok(self
            .autoencoder(variant, limits, budget, admission, false, None)?
            .0)
    }

    pub(super) fn autoencoder(
        &self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        encode: bool,
        ports: Option<DataType>,
    ) -> Result<(DecoderGraph, Option<nxrt_ir::Graph>)> {
        let source = self
            .components
            .get(&Role::Autoencoder)
            .context("missing VAE")?;
        Codec {
            source,
            channels: usize::try_from(self.latent_channels)?,
            default_scale: (self.pipeline == Pipeline::StableDiffusionPipeline).then_some(0.18215),
            fixed_grid: None,
            default_shift: (self.pipeline != Pipeline::FluxPipeline).then_some(0.),
        }
        .build(variant, limits, budget, admission, encode, ports)
    }
}

pub(super) struct Codec<'a> {
    pub source: &'a Component,
    pub channels: usize,
    pub default_scale: Option<f32>,
    pub default_shift: Option<f32>,
    pub fixed_grid: Option<[usize; 3]>,
}

impl Codec<'_> {
    pub fn build(
        self,
        variant: Option<&str>,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        encode: bool,
        ports: Option<DataType>,
    ) -> Result<(DecoderGraph, Option<nxrt_ir::Graph>)> {
        let source = self.source;
        let mut c: Config =
            serde_json::from_value(source.config.clone()).context("vae/config.json")?;
        let n = c.block_out_channels.len();
        ensure!(
            c._class_name == "AutoencoderKL"
                && c.act_fn == "silu"
                && c.in_channels == 3
                && c.out_channels == 3
                && c.latent_channels > 0
                && c.latent_channels == self.channels
                && c.sample_size != Some(0),
            "expected an RGB AutoencoderKL with matching latent channels"
        );
        ensure!(
            (1..=16).contains(&n)
                && c.norm_num_groups > 0
                && (1..=16).contains(&c.layers_per_block)
                && c.block_out_channels
                    .iter()
                    .all(|&d| (1..=65536).contains(&d) && d.is_multiple_of(c.norm_num_groups)),
            "invalid VAE stages, groups or channel widths"
        );
        ensure!(
            c.up_block_types.len() == n
                && c.up_block_types.iter().all(|s| s == "UpDecoderBlock2D")
                && c.down_block_types.len() == n
                && c.down_block_types.iter().all(|s| s == "DownEncoderBlock2D"),
            "unsupported VAE block types"
        );
        ensure!(
            c.latents_mean.is_none() && c.latents_std.is_none(),
            "per-channel latent statistics are unsupported"
        );
        let scaling_factor = c
            .scaling_factor
            .or(self.default_scale)
            .context("missing explicit VAE scaling_factor")?;
        let shift_factor = c
            .shift_factor
            .or(self.default_shift)
            .context("missing explicit VAE shift_factor")?;
        ensure!(
            scaling_factor.is_finite() && scaling_factor > 0. && shift_factor.is_finite(),
            "invalid VAE latent transform"
        );
        let inspected = source.inspect_weights(Role::Autoencoder, variant, limits)?;
        let encoder = if encode {
            c.encoding = true;
            let b = Bindings::new(&c, &inspected)?;
            let io = ports.unwrap_or(b.dtype);
            let mut g = GraphBuilder::new(budget);
            let dims = vec![
                g.symbol("batch")?,
                3.into(),
                g.symbol("height")?,
                g.symbol("width")?,
            ];
            let rgb = g.input("rgb", io, dims)?;
            let rgb = port_cast(&mut g.ops(), rgb, io, b.dtype)?;
            let ctx = SpatialContext {
                tensors: &b.tensors,
                dtype: b.dtype,
            };
            let z = b.encoder()?.forward(&mut g.ops(), &ctx, &rgb)?;
            let z = port_cast(&mut g.ops(), z, b.dtype, io)?;
            g.output("mean", &z)?;
            let graph = g.finish()?;
            b.validate_usage(&graph)?;
            c.encoding = false;
            Some(graph)
        } else {
            None
        };
        let bindings = Bindings::new(&c, &inspected)?;
        let decoder = bindings.decoder()?;
        let mut g = GraphBuilder::new(budget);
        let [b, h, w] = match self.fixed_grid {
            Some(dims) => dims.map(Into::into),
            None => [g.symbol("batch")?, g.symbol("height")?, g.symbol("width")?],
        };
        let io = ports.unwrap_or(bindings.dtype);
        let x = g.input("latent", io, vec![b, c.latent_channels.into(), h, w])?;
        let ctx = SpatialContext {
            tensors: &bindings.tensors,
            dtype: bindings.dtype,
        };
        let x = port_cast(&mut g.ops(), x, io, bindings.dtype)?;
        let y = decoder.forward(&mut g.ops(), &ctx, &x)?;
        let y = port_cast(&mut g.ops(), y, bindings.dtype, io)?;
        g.output("image", &y)?;
        Ok((
            DecoderGraph {
                component: bindings.finish(g.finish()?, inspected, admission)?,
                scaling_factor,
                shift_factor,
                spatial_factor: 1 << (n - 1),
            },
            encoder,
        ))
    }
}

impl Bindings<'_, Config> {
    fn decoder(&self) -> Result<LatentDecoder> {
        let cfg = self.config;
        let latent = cfg.latent_channels;
        let c = *cfg.block_out_channels.last().context("empty VAE")?;
        let mut width = c;
        let mut stages = Vec::new();
        for (j, &out) in cfg.block_out_channels.iter().rev().enumerate() {
            let n = format!("decoder.up_blocks.{j}");
            let mut layers = Vec::new();
            for k in 0..=cfg.layers_per_block {
                layers.push(self.residual(&format!("{n}.resnets.{k}"), width, out)?);
                width = out;
            }
            stages.push(DecoderStage {
                layers,
                upsample: (j + 1 < cfg.block_out_channels.len())
                    .then(|| self.conv(&format!("{n}.upsamplers.0.conv"), out, out, 3, 1))
                    .transpose()?,
            });
        }
        let attention = self.vae_attention("decoder", c)?;
        Ok(LatentDecoder {
            latent_channels: latent,
            post_quant: cfg
                .use_post_quant_conv
                .then(|| self.conv("post_quant_conv", latent, latent, 1, 1))
                .transpose()?,
            input: self.conv("decoder.conv_in", latent, c, 3, 1)?,
            middle: [
                self.residual("decoder.mid_block.resnets.0", c, c)?,
                self.residual("decoder.mid_block.resnets.1", c, c)?,
            ],
            attention,
            stages,
            norm: self.norm("decoder.conv_norm_out", cfg.epsilon()),
            output: self.conv("decoder.conv_out", width, cfg.out_channels, 3, 1)?,
        })
    }

    fn vae_attention(&self, side: &str, c: usize) -> Result<Option<(GroupNorm, PromptAttention)>> {
        let cfg = self.config;
        let attention = if cfg.mid_block_add_attention {
            let n = format!("{side}.mid_block.attentions.0");
            Some(self.raster_attention(&n, c, cfg.epsilon())?)
        } else {
            None
        };
        Ok(attention)
    }
    fn encoder(&self) -> Result<LatentEncoder> {
        let cfg = self.config;
        let first = *cfg
            .block_out_channels
            .first()
            .context("empty VAE encoder")?;
        let mut width = first;
        let mut stages = vec![];
        for (i, &out) in cfg.block_out_channels.iter().enumerate() {
            let n = format!("encoder.down_blocks.{i}");
            let mut layers = vec![];
            for j in 0..cfg.layers_per_block {
                layers.push(self.residual(&format!("{n}.resnets.{j}"), width, out)?);
                width = out;
            }
            let downsample = if i + 1 < cfg.block_out_channels.len() {
                let mut conv = self.conv(&format!("{n}.downsamplers.0.conv"), out, out, 3, 2)?;
                conv.padding = 0;
                Some(conv)
            } else {
                None
            };
            stages.push(EncoderStage { layers, downsample });
        }
        let moments = cfg
            .latent_channels
            .checked_mul(2)
            .context("VAE moment width overflow")?;
        Ok(LatentEncoder {
            input: self.conv("encoder.conv_in", 3, first, 3, 1)?,
            stages,
            middle: [
                self.residual("encoder.mid_block.resnets.0", width, width)?,
                self.residual("encoder.mid_block.resnets.1", width, width)?,
            ],
            attention: self.vae_attention("encoder", width)?,
            norm: self.norm("encoder.conv_norm_out", cfg.epsilon()),
            output: self.conv("encoder.conv_out", width, moments, 3, 1)?,
            quant: cfg
                .use_quant_conv
                .then(|| self.conv("quant_conv", moments, moments, 1, 1))
                .transpose()?,
        })
    }
}
