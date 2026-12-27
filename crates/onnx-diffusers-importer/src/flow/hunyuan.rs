//! Fixed-grid image and video prediction with unpadded conditioning.
use super::*;
use nxrt_mobius::{
    models::diffusion::flow::video::{
        ExtraContext, JointVideo, PackedHistory, ReferenceTime, RefinerBlock, TextProjection,
        TokenRefiner, VideoContext,
    },
    nn::LayerNorm,
};

#[derive(Clone, Copy)]
pub enum HunyuanVideo<'a> {
    Framepack {
        image_tokens: usize,
        /// Frame indices for current, clean, 2x history and 4x history.
        indices: [&'a [i64]; 4],
    },
    Base,
    V15 {
        byt5_tokens: usize,
        image_tokens: usize,
    },
}
#[derive(Clone, Copy)]
enum Profile<'a> {
    Video(HunyuanVideo<'a>),
    Image { byt5_tokens: Option<usize> },
}
#[derive(Deserialize)]
#[serde(untagged)]
enum PatchSize {
    Side(usize),
    Axes(Vec<usize>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    out_channels: Option<usize>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    num_layers: usize,
    num_single_layers: Option<usize>,
    num_refiner_layers: usize,
    mlp_ratio: f64,
    patch_size: PatchSize,
    patch_size_t: Option<usize>,
    qk_norm: String,
    guidance_embeds: Option<bool>,
    has_image_proj: Option<bool>,
    has_clean_x_embedder: Option<bool>,
    image_proj_dim: Option<usize>,
    text_embed_dim: usize,
    pooled_projection_dim: Option<usize>,
    image_condition_type: Option<String>,
    text_embed_2_dim: Option<usize>,
    image_embed_dim: Option<usize>,
    rope_theta: f64,
    rope_axes_dim: Vec<usize>,
    use_meanflow: Option<bool>,
    #[serde(rename = "target_size")]
    _target_size: Option<usize>,
    #[serde(rename = "task_type")]
    _task_type: Option<String>,
}
impl SourceProfile for Snapshot {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
/// Extent is measured in latent frames, height and width before patching.
#[derive(Clone, Copy)]
pub struct VideoGeometry {
    pub batch: usize,
    pub text_tokens: usize,
    pub extent: [usize; 3],
}

/// Import a joint video backbone for fixed unpadded conditioning lengths.
pub fn import_hunyuan_video(
    dir: &Path,
    model: HunyuanVideo<'_>,
    geometry: VideoGeometry,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let class = match model {
        HunyuanVideo::Base => "HunyuanVideoTransformer3DModel",
        HunyuanVideo::Framepack { .. } => "HunyuanVideoFramepackTransformer3DModel",
        HunyuanVideo::V15 { .. } => "HunyuanVideo15Transformer3DModel",
    };
    let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    bind::<3>(
        source,
        c,
        Profile::Video(model),
        geometry,
        limits,
        budget,
        admission,
    )
}

/// Use a frame extent of one for a spatial checkpoint. The source config
/// selects the rank of the sample and prediction ports.
pub fn import_hunyuan_image(
    dir: &Path,
    geometry: VideoGeometry,
    byt5_tokens: Option<usize>,
    config: Limits,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let source = Component::read(
        dir.into(),
        Role::Denoiser,
        "HunyuanImageTransformer2DModel".into(),
        config,
    )?;
    let c: Snapshot =
        serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
    let profile = Profile::Image { byt5_tokens };
    match c.rope_axes_dim.len() {
        2 => bind::<2>(source, c, profile, geometry, limits, budget, admission),
        3 => bind::<3>(source, c, profile, geometry, limits, budget, admission),
        _ => anyhow::bail!("expected two or three rotary axes"),
    }
}
fn bind<const N: usize>(
    source: Component,
    c: Snapshot,
    model: Profile<'_>,
    geometry: VideoGeometry,
    limits: WeightLimits,
    budget: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ComponentGraph> {
    let VideoGeometry {
        batch,
        text_tokens,
        extent,
    } = geometry;
    let head = c.attention_head_dim;
    let axes: [usize; N] = c
        .rope_axes_dim
        .as_slice()
        .try_into()
        .context("invalid rotary rank")?;
    let d = hidden_width(axes, head, c.num_attention_heads)?;
    let patch = match (model, &c.patch_size, c.patch_size_t) {
        (Profile::Video(_), PatchSize::Side(p), Some(t)) => [t, *p, *p],
        (Profile::Image { .. }, PatchSize::Axes(ps), None) if ps.len() == N => {
            let mut patch = [1; 3];
            patch[3 - N..].copy_from_slice(ps);
            ensure!(N == 3 || extent[0] == 1, "spatial image requires one frame");
            patch
        }
        _ => anyhow::bail!("invalid patch configuration for joint transformer"),
    };
    let out = c.out_channels.unwrap_or(c.in_channels);
    let valid = |v: usize| (1..=262144).contains(&v);
    ensure!(
        [batch, text_tokens, c.text_embed_dim, c.in_channels, out]
            .into_iter()
            .all(valid)
            && extent
                .into_iter()
                .zip(patch)
                .all(|(n, p)| valid(n) && p > 0 && n.is_multiple_of(p)),
        "invalid raster grid or feature dimensions"
    );
    let width = patch
        .into_iter()
        .try_fold(out, usize::checked_mul)
        .filter(|&n| valid(n))
        .context("invalid output patch width")?;
    ensure!(
        c.qk_norm == "rms_norm"
            && c.mlp_ratio == 4.
            && (1..=256).contains(&c.num_layers)
            && (1..=64).contains(&c.num_refiner_layers),
        "expected RMS QK, 4x feed-forward and bounded nonempty layers"
    );
    let single_depth = || {
        c.num_single_layers
            .filter(|&n| n <= 256)
            .context("invalid single layer count")
    };
    let (stem, single) = match model {
        Profile::Image { byt5_tokens } => {
            ensure!(
                c.pooled_projection_dim.is_none()
                    && c.image_condition_type.is_none()
                    && c.image_embed_dim.is_none()
                    && c.guidance_embeds.is_some()
                    && byt5_tokens.is_some() == c.text_embed_2_dim.is_some()
                    && byt5_tokens.is_none_or(valid)
                    && c.text_embed_2_dim.is_none_or(valid),
                "invalid image conditioning"
            );
            ("time_guidance_embed", single_depth()?)
        }
        Profile::Video(HunyuanVideo::Base | HunyuanVideo::Framepack { .. }) => {
            ensure!(
                matches!(
                    c.image_condition_type.as_deref(),
                    None | Some("latent_concat")
                ) && c.pooled_projection_dim.is_some_and(valid)
                    && c.use_meanflow.is_none()
                    && c.image_embed_dim.is_none()
                    && c.text_embed_2_dim.is_none(),
                "invalid pooled video conditioning"
            );
            ensure!(c.guidance_embeds.is_some(), "missing guidance setting");
            ("time_text_embed", single_depth()?)
        }
        Profile::Video(HunyuanVideo::V15 {
            byt5_tokens,
            image_tokens,
        }) => {
            ensure!(
                valid(byt5_tokens)
                    && valid(image_tokens)
                    && c.image_embed_dim.is_some_and(valid)
                    && c.text_embed_2_dim.is_some_and(valid)
                    && c.guidance_embeds.is_none()
                    && c.num_single_layers.is_none()
                    && c.pooled_projection_dim.is_none()
                    && c.image_condition_type.is_none(),
                "invalid multimodal video conditioning"
            );
            ("time_embed", 0)
        }
    };
    if !matches!(model, Profile::Video(HunyuanVideo::Framepack { .. })) {
        ensure!(
            c.has_image_proj.is_none()
                && c.has_clean_x_embedder.is_none()
                && c.image_proj_dim.is_none(),
            "unexpected history or image projection settings"
        );
    }
    let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
    let b = Bindings::new(&c, &inspected)?;
    let linear = |key: &str, i, o| b.linear(key, i, o, true);
    let norm = |key: &str, width, eps| -> Result<_> {
        Ok(LayerNorm::new(
            b.parameter(format!("{key}.weight"), &[width])?,
            Some(b.parameter(format!("{key}.bias"), &[width])?),
            eps,
            b.dtype,
        )?)
    };
    let time = |key: &str| b.flow_time(key, d, 10000., true);
    let pooled = |key: &str, i| -> Result<_> {
        Ok([
            linear(&format!("{key}.text_embedder.linear_1"), i, d)?,
            linear(&format!("{key}.text_embedder.linear_2"), d, d)?,
        ])
    };
    let history = if let Profile::Video(HunyuanVideo::Framepack {
        image_tokens,
        indices,
    }) = model
    {
        ensure!(
            patch == [1, 2, 2]
                && valid(image_tokens)
                && indices[0].len() == extent[0]
                && indices
                    .iter()
                    .all(|ids| valid(ids.len()) && ids.iter().all(|i| i.unsigned_abs() <= 1 << 24))
                && c.has_image_proj == Some(true)
                && c.has_clean_x_embedder == Some(true)
                && c.image_condition_type.is_none(),
            "invalid Framepack conditioning or frame indices"
        );
        let i = c
            .image_proj_dim
            .filter(|&i| valid(i))
            .context("missing image projection width")?;
        let kernel = |suffix: &str, s| -> Result<_> {
            let name = format!("clean_x_embedder.proj{suffix}");
            Ok([
                b.parameter(
                    format!("{name}.weight"),
                    &[d, c.in_channels, s, 2 * s, 2 * s],
                )?,
                b.parameter(format!("{name}.bias"), &[d])?,
            ])
        };
        Some(PackedHistory {
            image_tokens,
            indices: indices.map(|x| x.to_vec()),
            image: [
                linear("image_projection.up", i, 3 * d)?,
                linear("image_projection.down", 3 * d, d)?,
            ],
            kernels: [kernel("", 1)?, kernel("_2x", 2)?, kernel("_4x", 4)?],
        })
    } else {
        None
    };
    let byt5 = |tokens| -> Result<_> {
        let t = c.text_embed_2_dim.context("missing ByT5 width")?;
        Ok(TextProjection {
            tokens,
            norm: norm("context_embedder_2.norm", t, 1e-5)?,
            layers: [
                linear("context_embedder_2.linear_1", t, 2048)?,
                linear("context_embedder_2.linear_2", 2048, 2048)?,
                linear("context_embedder_2.linear_3", 2048, d)?,
            ],
        })
    };
    let context = match model {
        Profile::Image { byt5_tokens } => {
            VideoContext::Text(byt5_tokens.map(byt5).transpose()?.map(Box::new))
        }

        Profile::Video(HunyuanVideo::Base | HunyuanVideo::Framepack { .. }) => {
            VideoContext::Pooled(pooled(
                stem,
                c.pooled_projection_dim.context("missing pooled width")?,
            )?)
        }
        Profile::Video(HunyuanVideo::V15 {
            byt5_tokens,
            image_tokens,
        }) => {
            let i = c.image_embed_dim.context("missing vision width")?;
            VideoContext::Multimodal(Box::new(ExtraContext {
                types: b.parameter("cond_type_embed.weight".into(), &[3, d])?,
                text: byt5(byt5_tokens)?,
                image_tokens,
                image_norms: [
                    norm("image_embedder.norm_in", i, 1e-5)?,
                    norm("image_embedder.norm_out", d, 1e-5)?,
                ],
                image: [
                    linear("image_embedder.linear_1", i, i)?,
                    linear("image_embedder.linear_2", i, d)?,
                ],
            }))
        }
    };
    let refiner = TokenRefiner {
        input: linear("context_embedder.proj_in", c.text_embed_dim, d)?,
        time: time("context_embedder.time_text_embed.timestep_embedder")?,
        pooled: pooled("context_embedder.time_text_embed", c.text_embed_dim)?,
        blocks: (0..c.num_refiner_layers)
            .map(|i| {
                let n = format!("context_embedder.token_refiner.refiner_blocks.{i}");
                Ok(RefinerBlock {
                    norms: [
                        norm(&format!("{n}.norm1"), d, 1e-6)?,
                        norm(&format!("{n}.norm2"), d, 1e-6)?,
                    ],
                    attention: b.flow_stream(&format!("{n}.attn"), false, d, head, None, true)?,
                    output: linear(&format!("{n}.attn.to_out.0"), d, d)?,
                    gates: linear(&format!("{n}.norm_out.linear"), d, 2 * d)?,
                    ff: [
                        linear(&format!("{n}.ff.net.0.proj"), d, 4 * d)?,
                        linear(&format!("{n}.ff.net.2"), 4 * d, d)?,
                    ],
                })
            })
            .collect::<Result<_>>()?,
    };
    let (dual, single) = b.flow_blocks([c.num_layers, single], d, head, 4 * d, |key, count| {
        linear(key, d, count * d)
    })?;
    let mut kernel = vec![d, c.in_channels];
    kernel.extend_from_slice(&patch[3 - N..]);
    let graph = JointVideo {
        grid: JointGrid {
            batch,
            text: text_tokens,
            rows: extent[1] / patch[1],
            columns: extent[2] / patch[2],
            heads: c.num_attention_heads,
            axes,
        },
        frames: extent[0] / patch[0],
        patch,
        channels: c.in_channels,
        out,
        projection: [
            b.parameter("x_embedder.proj.weight".into(), &kernel)?,
            b.parameter("x_embedder.proj.bias".into(), &[d])?,
        ],
        theta: c.rope_theta,
        time: time(&format!("{stem}.timestep_embedder"))?,
        guidance: c
            .guidance_embeds
            .unwrap_or(false)
            .then(|| time(&format!("{stem}.guidance_embedder")))
            .transpose()?,
        reference_time: if c.use_meanflow.unwrap_or(false) {
            let r = time(&format!("{stem}.timestep_embedder_r"))?;
            Some(match model {
                Profile::Image { .. } => ReferenceTime::Mean(r),
                Profile::Video(_) => ReferenceTime::Sum(r),
            })
        } else {
            None
        },
        history,
        context,
        refiner,
        dual,
        single,
        final_modulation: linear("norm_out.linear", d, 2 * d)?,
        output: linear("proj_out", d, width)?,
    }
    .build(budget)?;
    b.finish(graph, inspected, admission)
}
