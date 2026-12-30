//! Original Wan 2.1 causal video decoder.
use super::*;
use nxrt_mobius::models::diffusion::volume::temporal::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wan {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    base_dim: usize,
    dim_mult: Vec<usize>,
    z_dim: usize,
    num_res_blocks: usize,
    attn_scales: Vec<f32>,
    dropout: f32,
    temperal_downsample: Vec<bool>,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}
impl SourceProfile for Wan {
    fn skip(&self, n: &str) -> bool {
        n.starts_with("encoder.") || n.starts_with("quant_conv.")
    }
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl Bindings<'_, Wan> {
    fn gain(&self, n: &str, c: usize) -> Result<ChannelGain> {
        Ok(ChannelGain {
            gamma: self.parameter(format!("{n}.gamma"), &[c, 1, 1, 1])?,
            channels: c,
        })
    }
    fn causal_block(&self, n: &str, i: usize, o: usize) -> Result<CausalResidual> {
        Ok(CausalResidual {
            layers: [
                (
                    self.gain(&format!("{n}.norm1"), i)?,
                    self.volume_filter(&format!("{n}.conv1"), i, o, 3)?,
                ),
                (
                    self.gain(&format!("{n}.norm2"), o)?,
                    self.volume_filter(&format!("{n}.conv2"), o, o, 3)?,
                ),
            ],
            shortcut: (i != o)
                .then(|| self.volume_filter(&format!("{n}.conv_shortcut"), i, o, 1))
                .transpose()?,
        })
    }
    fn causal_decoder(&self) -> Result<CausalDecoder> {
        let cfg = self.config;
        let widths = cfg
            .dim_mult
            .iter()
            .rev()
            .map(|&v| cfg.base_dim * v)
            .collect::<Vec<_>>();
        let d = widths[0];
        let a = "decoder.mid_block.attentions.0";
        let attention = FrameAttention {
            norm: ChannelGain {
                gamma: self.parameter(format!("{a}.norm.gamma"), &[d, 1, 1])?,
                channels: d,
            },
            qkv: self.conv(&format!("{a}.to_qkv"), d, 3 * d, 1, 1)?,
            output: self.conv(&format!("{a}.proj"), d, d, 1, 1)?,
        };
        let mut stages = Vec::new();
        let mut current = d;
        for (i, &channels) in widths.iter().enumerate() {
            let mut blocks = Vec::new();
            for j in 0..=cfg.num_res_blocks {
                blocks.push(self.causal_block(
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    current,
                    channels,
                )?);
                current = channels;
            }
            let name = format!("decoder.up_blocks.{i}.upsamplers.0");
            let temporal = if cfg.temperal_downsample.iter().rev().nth(i) == Some(&true) {
                Some(VolumeFilter {
                    weight: self.parameter(
                        format!("{name}.time_conv.weight"),
                        &[2 * channels, channels, 3, 1, 1],
                    )?,
                    bias: self.parameter(format!("{name}.time_conv.bias"), &[2 * channels])?,
                })
            } else {
                None
            };
            let spatial = if i + 1 < widths.len() {
                ensure!(
                    channels.is_multiple_of(2),
                    "expected even video upsampling channels"
                );
                current = channels / 2;
                Some(self.conv(&format!("{name}.resample.1"), channels, current, 3, 1)?)
            } else {
                None
            };
            stages.push(CausalStage {
                blocks,
                channels,
                temporal,
                spatial,
            });
        }
        Ok(CausalDecoder {
            latent: self.volume_filter("post_quant_conv", cfg.z_dim, cfg.z_dim, 1)?,
            input: self.volume_filter("decoder.conv_in", cfg.z_dim, d, 3)?,
            mid: [
                self.causal_block("decoder.mid_block.resnets.0", d, d)?,
                self.causal_block("decoder.mid_block.resnets.1", d, d)?,
            ],
            attention,
            stages,
            norm: self.gain("decoder.norm_out", current)?,
            output: self.volume_filter("decoder.conv_out", current, 3, 3)?,
        })
    }
}

/// Decode unstandardized FP32 NCTHW latents to clipped NCTHW RGB video.
/// The caller applies the checkpoint's per-channel latent statistics before decode.
pub fn import_wan_decoder(
    dir: &Path,
    extent: [usize; 3],
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Autoencoder,
        "AutoencoderKLWan".into(),
        config,
    )?;
    profile(source, extent)?.build(limits, budget, admission)
}
pub(crate) struct Profile {
    config: Wan,
    source: Component,
    extent: [usize; 3],
    pub spatial: usize,
    pub temporal: usize,
}
pub(crate) fn profile(source: Component, extent: [usize; 3]) -> Result<Profile> {
    let c: Wan =
        serde_json::from_value(source.config.clone()).context("Wan decoder configuration")?;
    ensure!(
        (1..=16).contains(&c.dim_mult.len())
            && c.temperal_downsample.len() == c.dim_mult.len() - 1
            && (1..=64).contains(&c.num_res_blocks)
            && (1..=65536).contains(&c.z_dim)
            && c.dim_mult.iter().all(|v| c
                .base_dim
                .checked_mul(*v)
                .is_some_and(|w| (1..=65536).contains(&w)))
            && c.attn_scales.is_empty()
            && (0.0..=1.0).contains(&c.dropout),
        "expected Wan 2.1 decoder widths, temporal stages and mid-block attention"
    );
    ensure!(
        c.latents_mean.len() == c.z_dim
            && c.latents_std.len() == c.z_dim
            && c.latents_mean.iter().all(|v| v.is_finite())
            && c.latents_std.iter().all(|v| v.is_finite() && *v > 0.),
        "expected finite per-channel means and positive scales"
    );
    let [t, h, w] = extent;
    let spatial = 1usize << (c.dim_mult.len() - 1);
    let temporal = 1usize << c.temperal_downsample.iter().filter(|&&v| v).count();
    ensure!(
        !extent.contains(&0)
            && [t, h, w, spatial, spatial, temporal, 3, 4]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_some_and(|v| v <= isize::MAX as usize),
        "expected positive addressable video extent"
    );
    Ok(Profile {
        config: c,
        source,
        extent,
        spatial,
        temporal,
    })
}
impl Profile {
    pub fn statistics(&self) -> (&[f32], &[f32]) {
        (&self.config.latents_std, &self.config.latents_mean)
    }
    pub fn build(
        self,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let source = self.source;
        let extent = self.extent;
        let [t, h, w] = extent;
        let c = self.config;
        let inspected = source.inspect_weights(Role::Autoencoder, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let decoder = b.causal_decoder()?;
        let mut g = GraphBuilder::new(budget);
        let x = g.input(
            "latent",
            b.dtype,
            [1, c.z_dim, t, h, w].map(Into::into).to_vec(),
        )?;
        let ctx = SpatialContext {
            tensors: &b.tensors,
            dtype: b.dtype,
        };
        let y = decoder.forward(&mut g.ops(), &ctx, &x, extent.map(|v| v as i64))?;
        g.output("video", &y)?;
        let omitted = c
            .temperal_downsample
            .iter()
            .rev()
            .enumerate()
            .filter(|&(_, enabled)| t == 1 && *enabled)
            .flat_map(|(i, _)| {
                ["weight", "bias"]
                    .map(move |key| format!("decoder.up_blocks.{i}.upsamplers.0.time_conv.{key}"))
            });
        b.finish_omitting(g.finish()?, inspected, admission, omitted)
    }
}
