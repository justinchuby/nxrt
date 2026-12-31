//! Patch transformers with external labels or caption states.
use super::*;
mod joint;
mod joy;
mod kandinsky;
pub use joy::JoyImage;
pub use kandinsky::{Kandinsky5, Kandinsky6, Kandinsky6Sr};
mod view;
pub use view::{CogView, CogViewModel};
mod ltx;
pub use joint::{JointClip, JointVideoModel};
mod sana;
mod world;
use crate::spatial::{Bindings, SourceProfile};
pub use ltx::{LtxModel, LtxVideo};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::diffusion::patch::*,
    nn::{Activation, Mlp},
};
pub use sana::{SanaImage, SanaVideo};
use std::sync::Arc;
pub use world::SanaWorld;

pub(crate) const PIXART_CLASSES: &[&str] = &["PixArtTransformer2DModel", "Transformer2DModel"];

#[derive(Clone, Copy)]
pub enum PatchImageModel {
    DiT,
    PixArt { text_tokens: usize },
    Latte { text_tokens: usize },
    Allegro { text_tokens: usize },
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
    #[serde(rename = "dropout")]
    _dropout: Option<f32>,
    #[serde(rename = "norm_num_groups")]
    _norm_num_groups: Option<usize>,
    attention_bias: bool,
    sample_size: Option<usize>,
    sample_height: Option<usize>,
    sample_width: Option<usize>,
    sample_frames: Option<usize>,
    patch_size_t: Option<usize>,
    interpolation_scale_t: Option<f32>,
    interpolation_scale_h: Option<f32>,
    interpolation_scale_w: Option<f32>,
    patch_size: usize,
    activation_fn: String,
    num_embeds_ada_norm: Option<usize>,
    video_length: Option<usize>,
    #[serde(default)]
    upcast_attention: bool,
    norm_type: Option<String>,
    norm_elementwise_affine: bool,
    norm_eps: f32,
    cross_attention_dim: Option<usize>,
    caption_channels: Option<usize>,
    interpolation_scale: Option<f32>,
    use_additional_conditions: Option<bool>,
    attention_type: Option<String>,
    #[serde(default)]
    double_self_attention: bool,
    #[serde(default)]
    only_cross_attention: bool,
    #[serde(default)]
    use_linear_projection: bool,
    num_vector_embeds: Option<usize>,
}

impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prediction {
    Standalone,
    Noise { extent: [usize; 2], masked: bool },
}

impl PatchImageModel {
    /// Import a standalone transformer directory at the configured sample size.
    /// Inputs use raw time, NCHW images or NCTHW videos and class labels or caption states. Allegro also requires a caption mask.
    pub fn import(
        self,
        dir: &Path,
        batch: usize,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let classes: &[&str] = match self {
            Self::DiT => &["DiTTransformer2DModel"],
            Self::PixArt { .. } => PIXART_CLASSES,
            Self::Latte { .. } => &["LatteTransformer3DModel"],
            Self::Allegro { .. } => &["AllegroTransformer3DModel"],
        };
        let source = Component::read_one_of(dir.into(), Role::Denoiser, classes, config)?;
        self.bind_transformer(
            &source,
            batch,
            limits,
            budget,
            admission,
            Prediction::Standalone,
        )
        .map(|(model, _)| model)
    }

    pub(crate) fn bind_transformer(
        self,
        source: &Component,
        batch: usize,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
        prediction: Prediction,
    ) -> Result<(ComponentGraph, Option<nxrt_ir::Graph>)> {
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        ensure!(
            !c.double_self_attention
                && !c.only_cross_attention
                && !c.use_linear_projection
                && c.num_vector_embeds.is_none(),
            "transformer/config.json: expected continuous patch inputs and standard attention, got double_self_attention={}, only_cross_attention={}, use_linear_projection={}, num_vector_embeds={:?}",
            c.double_self_attention,
            c.only_cross_attention,
            c.use_linear_projection,
            c.num_vector_embeds
        );
        let d = c
            .num_attention_heads
            .checked_mul(c.attention_head_dim)
            .filter(|&d| {
                (4..=65536).contains(&d)
                    && (matches!(self, Self::Allegro { .. }) || d.is_multiple_of(4))
            })
            .context("invalid patch transformer width")?;
        let p = c.patch_size;
        let scales = [
            c.interpolation_scale_t,
            c.interpolation_scale_h,
            c.interpolation_scale_w,
        ];
        let extent = if matches!(self, Self::Allegro { .. }) {
            ensure!(
                c.sample_size.is_none()
                    && c.patch_size_t == Some(1)
                    && c.video_length.is_none()
                    && c.norm_type.is_none()
                    && c.num_embeds_ada_norm.is_none()
                    && c.interpolation_scale.is_none()
                    && c.attention_type.is_none()
                    && c.use_additional_conditions.is_none()
                    && c.attention_head_dim.is_multiple_of(6),
                "invalid Allegro patch or rotary configuration"
            );
            [
                c.sample_height.context("missing height")?,
                c.sample_width.context("missing width")?,
            ]
        } else {
            ensure!(
                c.sample_height.is_none()
                    && c.sample_width.is_none()
                    && c.sample_frames.is_none()
                    && c.patch_size_t.is_none()
                    && scales.iter().all(Option::is_none),
                "unexpected volume configuration"
            );
            [c.sample_size.context("missing sample size")?; 2]
        };
        let size = extent[0];
        let extent = match prediction {
            Prediction::Standalone => extent,
            Prediction::Noise { extent, .. } => extent,
        };
        let out = c.out_channels.unwrap_or(c.in_channels);
        ensure!(
            batch > 0
                && p > 0
                && size > 0
                && size.is_multiple_of(p)
                && extent.iter().all(|n| *n > 0 && n.is_multiple_of(p))
                && c.in_channels > 0
                && out > 0
                && (1..=256).contains(&c.num_layers),
            "invalid patch geometry or depth"
        );
        let output_width = p
            .checked_mul(p)
            .and_then(|n| n.checked_mul(out))
            .context("patch output overflow")?;
        ensure!(
            c.activation_fn == "gelu-approximate"
                && !c.norm_elementwise_affine
                && !c.upcast_attention
                && c.norm_eps.is_finite()
                && c.norm_eps > 0.
                && (matches!(self, Self::Latte { .. } | Self::Allegro { .. })
                    || c.num_embeds_ada_norm.is_some_and(|n| n > 0)),
            "unsupported patch activation or normalization"
        );
        let frames = match self {
            Self::Latte { .. } => {
                ensure!(
                    c.video_length.is_some_and(|n| n > 0)
                        && c.interpolation_scale.is_none()
                        && c.use_additional_conditions.is_none()
                        && c.attention_type.is_none(),
                    "invalid Latte video configuration"
                );
                c.video_length
            }
            _ => {
                ensure!(c.video_length.is_none(), "unexpected video length");
                None
            }
        };
        let positions = match self {
            Self::DiT => {
                ensure!(
                    c.norm_type.as_deref() == Some("ada_norm_zero")
                        && c.cross_attention_dim.is_none()
                        && c.caption_channels.is_none()
                        && c.interpolation_scale.is_none()
                        && c.use_additional_conditions.is_none()
                        && c.attention_type.is_none(),
                    "expected label-conditioned DiT"
                );
                PatchPositions::Spatial {
                    base_size: size / p,
                    interpolation: 1.,
                }
            }
            Self::PixArt { text_tokens } | Self::Latte { text_tokens } => {
                ensure!(
                    text_tokens > 0
                        && c.norm_type.as_deref() == Some("ada_norm_single")
                        && c.cross_attention_dim == Some(d)
                        && c.caption_channels.is_some_and(|n| n > 0)
                        && !c
                            .use_additional_conditions
                            .unwrap_or(frames.is_none() && size == 128)
                        && c.attention_type.as_deref().unwrap_or("default") == "default",
                    "expected captions without size conditioning"
                );
                PatchPositions::Spatial {
                    base_size: size / p,
                    interpolation: c.interpolation_scale.unwrap_or((size / 64).max(1) as f32),
                }
            }
            Self::Allegro { text_tokens } => {
                ensure!(
                    text_tokens > 0
                        && c.cross_attention_dim == Some(d)
                        && c.caption_channels.is_some_and(|n| n > 0),
                    "expected Allegro captions"
                );
                let [Some(t), Some(h), Some(w)] = scales else {
                    bail!("missing Allegro axis scale")
                };
                PatchPositions::Volume {
                    frames: c.sample_frames.context("missing frame count")?,
                    scales: [t, h, w],
                }
            }
        };
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let bind = Bindings::new(&c, &inspected)?;
        let grid = PatchGrid {
            batch,
            extent,
            patch: p,
            channels: c.in_channels,
            width: d,
            positions,
            kernel: bind.parameter("pos_embed.proj.weight".into(), &[d, c.in_channels, p, p])?,
            bias: bind.parameter("pos_embed.proj.bias".into(), &[d])?,
        };
        let linear = |n: &str, i, o| bind.linear(n, i, o, true);
        let projection = |n: &str, i, act| embedding_projection(&bind, n, i, d, act);
        let time =
            |n: &str| projection(&format!("{n}.emb.timestep_embedder"), 256, Activation::Silu);
        let modulation = |n: &str| linear(&format!("{n}.linear"), d, 6 * d);
        let block = |name: &str| -> Result<PatchBlock> {
            let ff = format!("{name}.ff.net");
            Ok(PatchBlock {
                attention: bind.prompt_attention(
                    &format!("{name}.attn1"),
                    d,
                    d,
                    c.attention_bias,
                )?,
                mlp: Mlp::new(
                    linear(&format!("{ff}.0.proj"), d, 4 * d)?,
                    linear(&format!("{ff}.2"), 4 * d, d)?,
                    Activation::GeluTanh,
                )?,
            })
        };
        let blocks = (0..c.num_layers)
            .map(|i| block(&format!("transformer_blocks.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let (conditioning, output) = match self {
            Self::DiT => {
                let rows = c
                    .num_embeds_ada_norm
                    .context("missing class count")?
                    .checked_add(1)
                    .context("class count overflow")?;
                let layers = (0..c.num_layers)
                    .map(|i| {
                        let n = format!("transformer_blocks.{i}.norm1");
                        Ok(LabelBlock {
                            time: time(&n)?,
                            classes: bind.parameter(
                                format!("{n}.emb.class_embedder.embedding_table.weight"),
                                &[rows, d],
                            )?,
                            modulation: modulation(&n)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                (
                    PatchConditioning::Labels {
                        layers,
                        output: linear("proj_out_1", d, 2 * d)?,
                    },
                    "proj_out_2",
                )
            }
            Self::PixArt { text_tokens }
            | Self::Latte { text_tokens }
            | Self::Allegro { text_tokens } => {
                let channels = c.caption_channels.context("missing caption width")?;
                let layers = (0..c.num_layers)
                    .map(|i| {
                        Ok(CaptionBlock {
                            attention: bind.prompt_attention(
                                &format!("transformer_blocks.{i}.attn2"),
                                d,
                                d,
                                c.attention_bias,
                            )?,
                            table: bind.parameter(
                                format!("transformer_blocks.{i}.scale_shift_table"),
                                &[6, d],
                            )?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let temporal = frames
                    .map(|frames| -> Result<_> {
                        let layers = (0..c.num_layers)
                            .map(|i| {
                                let n = format!("temporal_transformer_blocks.{i}");
                                Ok((
                                    block(&n)?,
                                    bind.parameter(format!("{n}.scale_shift_table"), &[6, d])?,
                                ))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Ok(TemporalBlocks { frames, layers })
                    })
                    .transpose()?;
                (
                    PatchConditioning::Caption {
                        masked: matches!(self, Self::Allegro { .. })
                            || matches!(prediction, Prediction::Noise { masked: true, .. }),
                        temporal,
                        tokens: text_tokens,
                        channels,
                        projection: projection(
                            "caption_projection",
                            channels,
                            Activation::GeluTanh,
                        )?,
                        time: Box::new(time("adaln_single")?),
                        modulation: modulation("adaln_single")?,
                        layers,
                        output: bind.parameter("scale_shift_table".into(), &[2, d])?,
                    },
                    "proj_out",
                )
            }
        };
        let transformer = PatchTransformer {
            grid,
            heads: c.num_attention_heads,
            epsilon: c.norm_eps,
            blocks,
            conditioning,
            output: linear(output, d, output_width)?,
        };
        let (graph, positions) = match prediction {
            Prediction::Standalone => (transformer.build(budget)?, None),
            Prediction::Noise { .. } => {
                let (graph, positions) = transformer.build_spatial_prediction(budget)?;
                (graph, Some(positions))
            }
        };
        // Some original PixArt checkpoints save a training-only caption
        // dropout table. Inference receives explicit positive/negative states.
        const TABLE: &str = "caption_projection.y_embedding";
        let model = if matches!(self, Self::PixArt { .. })
            && let Some(table) = bind.tensors.get(TABLE)
        {
            ensure!(
                matches!(table.logical_shape.as_slice(), [rows, width] if *rows > 0 && Some(*width) == c.caption_channels),
                "{TABLE} must contain one or more rows of caption features, got {:?}",
                table.logical_shape
            );
            bind.finish_omitting(graph, inspected, admission, [TABLE.into()])?
        } else {
            bind.finish(graph, inspected, admission)?
        };
        Ok((model, positions))
    }
}

fn embedding_projection<C: SourceProfile>(
    b: &Bindings<'_, C>,
    n: &str,
    i: usize,
    d: usize,
    act: Activation,
) -> Result<Mlp> {
    Ok(Mlp::new(
        b.linear(&format!("{n}.linear_1"), i, d, true)?,
        b.linear(&format!("{n}.linear_2"), d, d, true)?,
        act,
    )?)
}
