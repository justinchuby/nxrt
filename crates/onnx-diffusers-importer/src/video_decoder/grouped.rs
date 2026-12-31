//! HunyuanVideo's original full-volume variational decoder.
use super::*;
use nxrt_mobius::models::diffusion::volume::grouped::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grouped {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    act_fn: String,
    block_out_channels: Vec<usize>,
    down_block_types: Vec<String>,
    up_block_types: Vec<String>,
    in_channels: usize,
    out_channels: usize,
    latent_channels: usize,
    layers_per_block: usize,
    norm_num_groups: usize,
    scaling_factor: f32,
    spatial_compression_ratio: usize,
    temporal_compression_ratio: usize,
    mid_block_add_attention: bool,
}
impl SourceProfile for Grouped {
    fn skip(&self, n: &str) -> bool {
        n.starts_with("encoder.") || n.starts_with("quant_conv.")
    }
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl SpatialProfile for Grouped {
    fn groups(&self) -> usize {
        self.norm_num_groups
    }
    fn epsilon(&self) -> f32 {
        1e-6
    }
}
impl Bindings<'_, Grouped> {
    fn grouped_block(&self, n: &str, i: usize, o: usize) -> Result<GroupedResidual> {
        let layer = |j, c| {
            Ok::<_, anyhow::Error>((
                c,
                self.norm(&format!("{n}.norm{j}"), self.config.epsilon()),
                self.volume_filter(&format!("{n}.conv{j}.conv"), c, o, 3)?,
            ))
        };
        Ok(GroupedResidual {
            layers: [layer(1, i)?, layer(2, o)?],
            shortcut: (i != o)
                .then(|| self.volume_filter(&format!("{n}.conv_shortcut.conv"), i, o, 1))
                .transpose()?,
        })
    }
    fn grouped_decoder(&self) -> Result<GroupedDecoder> {
        let cfg = self.config;
        let widths = &cfg.block_out_channels;
        let d = widths[widths.len() - 1];
        let mut current = d;
        let mut stages = Vec::new();
        for (i, &channels) in widths.iter().rev().enumerate() {
            let mut blocks = Vec::new();
            for j in 0..=cfg.layers_per_block {
                blocks.push(self.grouped_block(
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    current,
                    channels,
                )?);
                current = channels;
            }
            let remaining = widths.len() - 1 - i;
            stages.push(GroupedStage {
                blocks,
                upsample: (remaining > 0)
                    .then(|| {
                        self.volume_filter(
                            &format!("decoder.up_blocks.{i}.upsamplers.0.conv.conv"),
                            channels,
                            channels,
                            3,
                        )
                    })
                    .transpose()?,
                double_time: matches!(remaining, 1 | 2),
            });
        }
        let z = cfg.latent_channels;
        Ok(GroupedDecoder {
            post_quant: self.volume_filter("post_quant_conv", z, z, 1)?,
            input: self.volume_filter("decoder.conv_in.conv", z, d, 3)?,
            mid: [
                self.grouped_block("decoder.mid_block.resnets.0", d, d)?,
                self.grouped_block("decoder.mid_block.resnets.1", d, d)?,
            ],
            attention: cfg
                .mid_block_add_attention
                .then(|| self.raster_attention("decoder.mid_block.attentions.0", d, cfg.epsilon()))
                .transpose()?,
            stages,
            norm: self.norm("decoder.conv_norm_out", cfg.epsilon()),
            output: self.volume_filter("decoder.conv_out.conv", current, 3, 3)?,
        })
    }
}

/// Decode one clip of unscaled NCTHW latents to unclipped RGB in NCTHW order.
pub fn import_hunyuan_video_decoder(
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
        "AutoencoderKLHunyuanVideo".into(),
        config,
    )?;
    let c: Grouped =
        serde_json::from_value(source.config.clone()).context("HunyuanVideo VAE configuration")?;
    let n = c.block_out_channels.len();
    ensure!(
        (3..=16).contains(&n)
            && c.in_channels == 3
            && c.out_channels == 3
            && c.act_fn == "silu"
            && c.down_block_types.len() == n
            && c.up_block_types.len() == n
            && c.down_block_types
                .iter()
                .all(|v| v == "HunyuanVideoDownBlock3D")
            && c.up_block_types
                .iter()
                .all(|v| v == "HunyuanVideoUpBlock3D")
            && c.temporal_compression_ratio == 4
            && c.spatial_compression_ratio == 1usize << (n - 1)
            && c.scaling_factor.is_finite()
            && c.scaling_factor > 0.
            && (1..=65536).contains(&c.latent_channels)
            && (1..=64).contains(&c.layers_per_block)
            && c.norm_num_groups > 0
            && c.block_out_channels
                .iter()
                .all(|v| (1..=65536).contains(v) && v.is_multiple_of(c.norm_num_groups)),
        "expected HunyuanVideo RGB decoder with valid group widths, 4x time compression and spatial expansion at each transition"
    );
    let [t, h, w] = extent;
    let spatial_factor = c.spatial_compression_ratio;
    ensure!(
        !extent.contains(&0)
            && [t, h, w, spatial_factor, spatial_factor, 4, 3, 4]
                .into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_some_and(|v| v <= isize::MAX as usize),
        "expected positive addressable video extent"
    );
    let inspected = source.inspect_weights(Role::Autoencoder, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let decoder = b.grouped_decoder()?;
    let mut g = GraphBuilder::new(budget);
    let x = g.input(
        "latent",
        b.dtype,
        [1, c.latent_channels, t, h, w].map(Into::into).to_vec(),
    )?;
    let ctx = SpatialContext {
        tensors: &b.tensors,
        dtype: b.dtype,
    };
    // The stock decoder advances 12 RGB frames at a time, blending
    // the next 4 frames. One latent interval spans four RGB frames.
    let y = decoder.forward(&mut g.ops(), &ctx, &x, extent.map(|v| v as i64), 3)?;
    g.output("video", &y)?;
    Ok(DecoderGraph {
        component: b.finish(g.finish()?, inspected, admission)?,
        scaling_factor: c.scaling_factor,
        shift_factor: 0.,
        spatial_factor,
    })
}
