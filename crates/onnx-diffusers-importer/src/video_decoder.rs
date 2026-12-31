//! Local, fixed-extent latent video decoders.
use super::*;
use crate::spatial::{Bindings, SourceProfile, SpatialProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::{GraphBuilder, Limits as GraphLimits},
    models::diffusion::{SpatialContext, volume::*},
};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    act_fn: String,
    block_out_channels: Vec<usize>,
    down_block_types: Vec<String>,
    up_block_types: Vec<String>,
    force_upcast: bool,
    in_channels: usize,
    latent_channels: usize,
    latents_mean: Option<Vec<f32>>,
    latents_std: Option<Vec<f32>>,
    layers_per_block: usize,
    norm_eps: f32,
    norm_num_groups: usize,
    out_channels: usize,
    #[serde(rename = "sample_height")]
    _height: Option<usize>,
    #[serde(rename = "sample_width")]
    _width: Option<usize>,
    scaling_factor: f32,
    shift_factor: Option<f32>,
    temporal_compression_ratio: usize,
    use_post_quant_conv: bool,
    use_quant_conv: bool,
    #[serde(default)]
    invert_scale_latents: bool,
}
impl SourceProfile for Config {
    fn skip(&self, n: &str) -> bool {
        n.starts_with("encoder.")
    }
    fn compute_dtype(&self, d: DataType) -> DataType {
        if self.force_upcast && d == DataType::Float16 {
            DataType::Float32
        } else {
            d
        }
    }
}
impl SpatialProfile for Config {
    fn groups(&self) -> usize {
        self.norm_num_groups
    }
    fn epsilon(&self) -> f32 {
        self.norm_eps
    }
}

impl<C: SourceProfile> Bindings<'_, C> {
    fn volume_filter(&self, n: &str, i: usize, o: usize, k: usize) -> Result<VolumeFilter> {
        Ok(VolumeFilter {
            weight: self.parameter(format!("{n}.weight"), &[o, i, k, k, k])?,
            bias: self.parameter(format!("{n}.bias"), &[o])?,
        })
    }
}
impl Bindings<'_, Config> {
    fn modulation(&self, n: &str, channels: usize) -> Result<SpatialModulation> {
        let z = self.config.latent_channels;
        Ok(SpatialModulation {
            norm: self.norm(&format!("{n}.norm_layer"), self.config.norm_eps),
            channels,
            scale: self.volume_filter(&format!("{n}.conv_y.conv"), z, channels, 1)?,
            offset: self.volume_filter(&format!("{n}.conv_b.conv"), z, channels, 1)?,
        })
    }
    fn block3(&self, n: &str, i: usize, o: usize) -> Result<VolumeResidual> {
        let layer = |j, c| -> Result<_> {
            Ok((
                self.modulation(&format!("{n}.norm{j}"), c)?,
                self.volume_filter(&format!("{n}.conv{j}.conv"), c, o, 3)?,
            ))
        };
        Ok(VolumeResidual {
            layers: [layer(1, i)?, layer(2, o)?],
            shortcut: (i != o)
                .then(|| self.volume_filter(&format!("{n}.conv_shortcut"), i, o, 1))
                .transpose()?,
        })
    }
    fn video_decoder(&self) -> Result<VolumeDecoder> {
        let c = self.config;
        let mut width = *c
            .block_out_channels
            .last()
            .context("missing decoder widths")?;
        let input = self.volume_filter("decoder.conv_in.conv", c.latent_channels, width, 3)?;
        let mut stages = Vec::new();
        let mut blocks = (0..2)
            .map(|j| self.block3(&format!("decoder.mid_block.resnets.{j}"), width, width))
            .collect::<Result<Vec<_>>>()?;
        for (j, &out) in c.block_out_channels.iter().rev().enumerate() {
            let n = format!("decoder.up_blocks.{j}");
            for l in 0..=c.layers_per_block {
                blocks.push(self.block3(&format!("{n}.resnets.{l}"), width, out)?);
                width = out;
            }
            stages.push(VolumeStage {
                blocks: std::mem::take(&mut blocks),
                channels: width,
                double_time: j < (c.temporal_compression_ratio.ilog2() as usize),
                upsample: (j + 1 < c.block_out_channels.len())
                    .then(|| self.conv(&format!("{n}.upsamplers.0.conv"), width, width, 3, 1))
                    .transpose()?,
            });
        }
        Ok(VolumeDecoder {
            input,
            stages,
            norm: self.modulation("decoder.norm_out", width)?,
            output: self.volume_filter("decoder.conv_out.conv", width, 3, 3)?,
        })
    }
}

/// Import the decoder half of AutoencoderKLCogVideoX. The caller supplies
/// unscaled NCTHW latents and receives raw NCTHW video.
pub fn import_cogvideo_decoder(
    dir: &Path,
    extent: [usize; 3],
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<DecoderGraph> {
    let source = Component::read(
        dir.into(),
        Role::Autoencoder,
        "AutoencoderKLCogVideoX".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("video vae/config.json")?;
    let n = c.block_out_channels.len();
    ensure!(
        n > 0
            && n < usize::BITS as usize
            && c.up_block_types.len() == n
            && c.down_block_types.len() == n
            && c.up_block_types.iter().all(|v| v == "CogVideoXUpBlock3D")
            && c.down_block_types
                .iter()
                .all(|v| v == "CogVideoXDownBlock3D")
            && c.act_fn == "silu"
            && c.layers_per_block > 0
            && c.norm_eps == 1e-6
            && c.norm_num_groups > 0
            && c.block_out_channels
                .iter()
                .all(|&v| v > 0 && v.is_multiple_of(c.norm_num_groups))
            && c.in_channels == 3
            && c.out_channels == 3
            && c.latent_channels > 0,
        "expected grouped SiLU CogVideoX RGB decoder blocks"
    );
    let spatial_factor = 1usize << (n - 1);
    ensure!(
        c.temporal_compression_ratio.is_power_of_two()
            && c.temporal_compression_ratio <= spatial_factor
            && !c.use_post_quant_conv
            && !c.use_quant_conv
            && !c.invert_scale_latents
            && c.latents_mean.is_none()
            && c.latents_std.is_none()
            && c.shift_factor.unwrap_or_default() == 0.
            && c.scaling_factor.is_finite()
            && c.scaling_factor > 0.,
        "unsupported CogVideoX latent transform or temporal compression"
    );
    let [t, h, w] = extent;
    ensure!(
        !extent.contains(&0)
            && t.checked_mul(c.temporal_compression_ratio)
                .is_some_and(|v| i64::try_from(v).is_ok())
            && [h, w].iter().all(|v| v
                .checked_mul(spatial_factor)
                .is_some_and(|v| i64::try_from(v).is_ok())),
        "expected positive video dimensions with representable decoded extents"
    );
    let inspected = source.inspect_weights(Role::Autoencoder, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let decoder = b.video_decoder()?;
    let mut g = GraphBuilder::new(budget);
    let x = g.input(
        "latent",
        b.dtype,
        vec![
            1usize.into(),
            c.latent_channels.into(),
            t.into(),
            h.into(),
            w.into(),
        ],
    )?;
    let ctx = SpatialContext {
        tensors: &b.tensors,
        dtype: b.dtype,
    };
    let y = decoder.forward(&mut g.ops(), &ctx, &x, extent.map(|v| v as i64), 2)?;
    g.output("video", &y)?;
    Ok(DecoderGraph {
        component: b.finish(g.finish()?, inspected, admission)?,
        scaling_factor: c.scaling_factor,
        shift_factor: 0.,
        spatial_factor,
    })
}

pub(super) mod wan;
pub use wan::import_wan_decoder;

mod grouped;
pub use grouped::import_hunyuan_video_decoder;
