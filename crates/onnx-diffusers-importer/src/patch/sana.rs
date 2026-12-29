use super::*;
use nxrt_mobius::{models::diffusion::patch::linear::*, nn::RmsNorm};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(untagged)]
enum Size {
    Image(usize),
    Video([usize; 3]),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    num_layers: usize,
    num_cross_attention_heads: usize,
    cross_attention_head_dim: usize,
    cross_attention_dim: usize,
    caption_channels: usize,
    mlp_ratio: f64,
    #[serde(rename = "dropout")]
    _dropout: Option<f32>,
    attention_bias: bool,
    sample_size: usize,
    patch_size: Size,
    rope_max_seq_len: Option<usize>,
    norm_elementwise_affine: bool,
    norm_eps: f32,
    interpolation_scale: Option<f32>,
    #[serde(default)]
    guidance_embeds: bool,
    // Pipeline scaling happens before calling the transformer.
    #[serde(rename = "guidance_embeds_scale")]
    _guidance_embeds_scale: Option<f32>,
    #[serde(rename = "timestep_scale")]
    _timestep_scale: Option<f32>,
    qk_norm: Option<String>,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

/// A fixed caption length and the square grid specified in transformer/config.json.
pub struct SanaImage {
    pub batch: usize,
    pub text_tokens: usize,
}
/// Fixed NCTHW clip, with extent in frames, height and width.
pub struct SanaVideo {
    pub batch: usize,
    pub text_tokens: usize,
    pub extent: [usize; 3],
    /// Accept one timestep per projected patch for image-conditioned clips.
    pub patch_timesteps: bool,
}
struct Profile {
    batch: usize,
    text_tokens: usize,
    extent: Option<[usize; 3]>,
    patch_timesteps: bool,
}
impl SanaImage {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        Profile {
            batch: self.batch,
            text_tokens: self.text_tokens,
            extent: None,
            patch_timesteps: false,
        }
        .import(dir, config, limits, budget, admission)
    }
}
impl SanaVideo {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        Profile {
            batch: self.batch,
            text_tokens: self.text_tokens,
            extent: Some(self.extent),
            patch_timesteps: self.patch_timesteps,
        }
        .import(dir, config, limits, budget, admission)
    }
}
impl Profile {
    fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            if self.extent.is_some() {
                "SanaVideoTransformer3DModel"
            } else {
                "SanaTransformer2DModel"
            }
            .into(),
            config,
        )?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        let d = c
            .num_attention_heads
            .checked_mul(c.attention_head_dim)
            .filter(|d| (1..=65536).contains(d))
            .context("invalid Sana width")?;
        let (p, extent, video, key, kernel) = match (&c.patch_size, self.extent) {
            (Size::Image(p), None) if c.rope_max_seq_len.is_none() => (
                *p,
                [c.sample_size; 2],
                None,
                "patch_embed.proj",
                vec![d, c.in_channels, *p, *p],
            ),
            (Size::Video([pt, p, pw]), Some([frames, h, w]))
                if *p == *pw && c.interpolation_scale.is_none() =>
            {
                let limit = c.rope_max_seq_len.unwrap_or(1024);
                ensure!(
                    [frames, h, w]
                        .into_iter()
                        .zip([*pt, *p, *p])
                        .all(|(n, stride)| stride > 0
                            && n > 0
                            && n.is_multiple_of(stride)
                            && n / stride <= limit),
                    "invalid video patch or rotary extent"
                );
                (
                    *p,
                    [h, w],
                    Some(VideoAxis {
                        frames,
                        patch: *pt,
                        patch_timesteps: self.patch_timesteps,
                    }),
                    "patch_embedding",
                    vec![d, c.in_channels, *pt, *p, *p],
                )
            }
            _ => bail!("incompatible Sana patch layout"),
        };
        let norms = match c.qk_norm.as_deref() {
            None => None,
            Some("rms_norm_across_heads") => Some(["norm_q", "norm_k"]),
            _ => bail!("unsupported query/key normalization"),
        };
        let out = c.out_channels.unwrap_or(c.in_channels);
        let hidden = (c.mlp_ratio * d as f64) as usize;
        ensure!(
            (1..=256).contains(&c.num_layers)
                && (1..=262144).contains(&hidden)
                && ![
                    self.batch,
                    self.text_tokens,
                    c.caption_channels,
                    c.in_channels,
                    out,
                    c.sample_size,
                    p
                ]
                .contains(&0)
                && extent.iter().all(|n| n.is_multiple_of(p))
                && c.num_cross_attention_heads
                    .checked_mul(c.cross_attention_head_dim)
                    == Some(d)
                && c.cross_attention_dim == d
                && !c.norm_elementwise_affine
                && c.norm_eps.is_finite()
                && c.norm_eps > 0.,
            "unsupported Sana dimensions or normalization"
        );
        let output_width = p
            .checked_mul(p)
            .and_then(|n| n.checked_mul(video.as_ref().map_or(1, |v| v.patch)))
            .and_then(|n| n.checked_mul(out))
            .context("patch output overflow")?;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let grid = PatchGrid {
            batch: self.batch,
            channels: c.in_channels,
            extent,
            patch: p,
            width: d,
            positions: c
                .interpolation_scale
                .map_or(PatchPositions::None, |interpolation| {
                    PatchPositions::Spatial {
                        interpolation,
                        base_size: c.sample_size / p,
                    }
                }),
            kernel: b.parameter(format!("{key}.weight"), &kernel)?,
            bias: b.parameter(format!("{key}.bias"), &[d])?,
        };
        let projection = |n: &str, i, act| embedding_projection(&b, n, i, d, act);
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let n = format!("transformer_blocks.{i}");
                let conv = |k: &str, shape: &[usize]| -> Result<_> {
                    Ok([
                        b.parameter(format!("{n}.ff.{k}.weight"), shape)?,
                        b.parameter(format!("{n}.ff.{k}.bias"), &shape[..1])?,
                    ])
                };
                Ok(LinearPatchLayer {
                    attention: b.stream_attention_with_bias(
                        &format!("{n}.attn1"),
                        d,
                        1e-5,
                        norms,
                        c.attention_bias,
                    )?,
                    table: b.parameter(format!("{n}.scale_shift_table"), &[6, d])?,
                    cross: b.stream_attention(&format!("{n}.attn2"), d, 1e-5, norms)?,
                    ff: GatedSpatialConv {
                        temporal: video
                            .as_ref()
                            .map(|_| b.parameter(format!("{n}.ff.conv_temp.weight"), &[d, d, 3, 1]))
                            .transpose()?,
                        expand: conv("conv_inverted", &[2 * hidden, d, 1, 1])?,
                        depthwise: conv("conv_depth", &[2 * hidden, 1, 3, 3])?,
                        point: b
                            .parameter(format!("{n}.ff.conv_point.weight"), &[d, hidden, 1, 1])?,
                    },
                })
            })
            .collect::<Result<_>>()?;
        let time = if c.guidance_embeds {
            "time_embed.timestep_embedder"
        } else {
            "time_embed.emb.timestep_embedder"
        };
        let graph = LinearPatchTransformer {
            video,
            grid,
            heads: c.num_attention_heads,
            cross_heads: c.num_cross_attention_heads,
            epsilon: c.norm_eps,
            tokens: self.text_tokens,
            channels: c.caption_channels,
            caption: projection(
                "caption_projection",
                c.caption_channels,
                Activation::GeluTanh,
            )?,
            norm: RmsNorm::new(
                b.parameter("caption_norm.weight".into(), &[d])?,
                1e-5,
                b.dtype,
            )?,
            time: projection(time, 256, Activation::Silu)?,
            guidance: c
                .guidance_embeds
                .then(|| projection("time_embed.guidance_embedder", 256, Activation::Silu))
                .transpose()?,
            modulation: b.linear("time_embed.linear", d, 6 * d, true)?,
            layers,
            output_table: b.parameter("scale_shift_table".into(), &[2, d])?,
            output: b.linear("proj_out", d, output_width, true)?,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
