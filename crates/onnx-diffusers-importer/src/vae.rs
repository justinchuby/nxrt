//! Decode-only AutoencoderKL. The workflow owns inverse latent scaling.
use super::*;
use crate::spatial::{Bindings, SpatialProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits},
    models::{
        diffusion::{DecoderStage, LatentDecoder, SpatialContext},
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
        let source = self
            .components
            .get(&Role::Autoencoder)
            .context("missing VAE")?;
        let c: Config = serde_json::from_value(source.config.clone()).context("vae/config.json")?;
        let n = c.block_out_channels.len();
        ensure!(
            c._class_name == "AutoencoderKL"
                && c.act_fn == "silu"
                && c.in_channels == 3
                && c.out_channels == 3
                && c.latent_channels > 0
                && c.latent_channels == usize::try_from(self.latent_channels)?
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
        let scaling_factor = match (c.scaling_factor, self.pipeline) {
            (Some(scale), _) => scale,
            (None, Pipeline::StableDiffusionPipeline) => 0.18215,
            _ => bail!(
                "missing explicit VAE scaling_factor for {:?}",
                self.pipeline
            ),
        };
        let shift_factor = match (c.shift_factor, self.pipeline) {
            (None, Pipeline::FluxPipeline) => bail!("missing FLUX shift_factor"),
            (value, _) => value.unwrap_or(0.),
        };
        ensure!(
            scaling_factor.is_finite() && scaling_factor > 0. && shift_factor.is_finite(),
            "invalid VAE latent transform"
        );
        let inspected = self.inspect_weights(Role::Autoencoder, variant, limits)?;
        let bindings = Bindings::new(&c, &inspected)?;
        let decoder = bindings.decoder()?;
        let mut g = GraphBuilder::new(budget);
        let b = g.symbol("batch")?;
        let h = g.symbol("height")?;
        let w = g.symbol("width")?;
        let x = g.input(
            "latent",
            bindings.dtype,
            vec![b, c.latent_channels.into(), h, w],
        )?;
        let ctx = SpatialContext {
            tensors: &bindings.tensors,
            dtype: bindings.dtype,
        };
        let y = decoder.forward(&mut g.ops(), &ctx, &x)?;
        g.output("image", &y)?;
        Ok(DecoderGraph {
            component: bindings.finish(g.finish()?, inspected, admission)?,
            scaling_factor,
            shift_factor,
            spatial_factor: 1 << (n - 1),
        })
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
        let attention = if cfg.mid_block_add_attention {
            let n = "decoder.mid_block.attentions.0";
            let [q, k, v, out] = if self.tensors.contains_key(&format!("{n}.query.weight")) {
                ["query", "key", "value", "proj_attn"]
            } else {
                ["to_q", "to_k", "to_v", "to_out.0"]
            };
            let project = |key: &str| self.linear(&format!("{n}.{key}"), c, c, true);
            Some((
                self.norm(&format!("{n}.group_norm"), cfg.epsilon()),
                PromptAttention {
                    query: project(q)?,
                    key: project(k)?,
                    value: project(v)?,
                    output: project(out)?,
                },
            ))
        } else {
            None
        };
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
}
