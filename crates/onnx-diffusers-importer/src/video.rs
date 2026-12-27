//! Volumetric video and image editing with caption and optional visual context.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::diffusion::{TimeEmbedding, TimeFeatures, patch::video::*},
    nn::{Activation, LayerNorm, Mlp, RmsNorm},
};
use std::sync::Arc;

/// Fixed latent extent in frames, height, width order before patching.
#[derive(Clone, Copy)]
pub enum VideoDenoiser {
    ChronoEdit {
        extent: [usize; 3],
    },
    Wan {
        extent: [usize; 3],
    },
    WanVace {
        extent: [usize; 3],
        control_frames: usize,
    },
    SkyReelsV2 {
        extent: [usize; 3],
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    patch_size: [usize; 3],
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    out_channels: Option<usize>,
    text_dim: usize,
    freq_dim: usize,
    ffn_dim: usize,
    num_layers: usize,
    cross_attn_norm: bool,
    qk_norm: String,
    eps: f32,
    image_dim: Option<usize>,
    added_kv_proj_dim: Option<usize>,
    rope_max_seq_len: usize,
    rope_temporal_skip_len: Option<usize>,
    pos_embed_seq_len: Option<usize>,
    inject_sample_info: Option<bool>,
    num_frame_per_block: Option<usize>,
    vace_layers: Option<Vec<usize>>,
    vace_in_channels: Option<usize>,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl VideoDenoiser {
    /// Bind one scalar timestep per batch element and an external caption sequence.
    pub fn import(
        self,
        dir: &Path,
        batch: usize,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let (name, extent) = match self {
            Self::ChronoEdit { extent } => ("ChronoEditTransformer3DModel", extent),
            Self::Wan { extent } => ("WanTransformer3DModel", extent),
            Self::WanVace { extent, .. } => ("WanVACETransformer3DModel", extent),
            Self::SkyReelsV2 { extent } => ("SkyReelsV2Transformer3DModel", extent),
        };
        let source = Component::read(dir.into(), Role::Denoiser, name.into(), config)?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        ensure!(
            !c.inject_sample_info.unwrap_or(false),
            "FPS injection is unsupported"
        );
        let d = c
            .num_attention_heads
            .checked_mul(c.attention_head_dim)
            .context("video head width overflow")?;
        ensure!(
            (1..=65536).contains(&d)
                && c.attention_head_dim >= 6
                && c.attention_head_dim.is_multiple_of(2)
                && c.qk_norm == "rms_norm_across_heads"
                && (1..=256).contains(&c.num_layers)
                && c.eps.is_finite()
                && c.eps > 0.,
            "invalid video attention profile"
        );
        let out = c.out_channels.unwrap_or(c.in_channels);
        ensure!(
            [out, c.in_channels, c.text_dim, c.freq_dim, c.ffn_dim]
                .into_iter()
                .all(|v| (1..=262144).contains(&v))
                && c.freq_dim.is_multiple_of(2),
            "invalid video channel or conditioning dimensions"
        );
        ensure!(
            batch > 0
                && extent.into_iter().zip(c.patch_size).all(|(n, p)| p > 0
                    && n > 0
                    && n.is_multiple_of(p)
                    && n / p <= c.rope_max_seq_len),
            "expected complete patches within the rotary grid"
        );
        let [t, h, w] = c.patch_size;
        let width = c
            .patch_size
            .into_iter()
            .try_fold(out, usize::checked_mul)
            .context("video patch width overflow")?;
        let frames = extent[0] / t;
        let temporal_stride = if matches!(self, Self::ChronoEdit { .. }) {
            // ChronoEdit selects the endpoints of a prefix of the temporal RoPE
            // table only for two-frame edits. Longer clips use consecutive rows.
            let skip = c
                .rope_temporal_skip_len
                .unwrap_or(8)
                .min(c.rope_max_seq_len);
            ensure!(
                skip > 0 && (c.attention_head_dim / 3).is_multiple_of(2),
                "invalid ChronoEdit temporal span or rotary axis width"
            );
            if extent[0] == 2 {
                ensure!(
                    t == 1,
                    "two-frame edits require one frame per temporal patch"
                );
                skip - 1
            } else {
                1
            }
        } else {
            ensure!(
                c.rope_temporal_skip_len.is_none(),
                "unexpected temporal skip for {name}"
            );
            1
        };
        match c.image_dim {
            Some(n) => ensure!(
                (1..=65536).contains(&n)
                    && c.added_kv_proj_dim == Some(d)
                    && c.pos_embed_seq_len
                        .is_none_or(|len| (2..=65536).contains(&len) && len.is_multiple_of(2)),
                "expected image K/V width matching the backbone and even paired positions"
            ),
            None => ensure!(
                c.added_kv_proj_dim.is_none() && c.pos_embed_seq_len.is_none(),
                "image projections require image_dim"
            ),
        }
        let frame_group = match self {
            Self::Wan { .. } | Self::WanVace { .. } | Self::ChronoEdit { .. } => {
                ensure!(
                    c.num_frame_per_block.is_none() && c.inject_sample_info.is_none(),
                    "unexpected SkyReels configuration for Wan"
                );
                None
            }
            Self::SkyReelsV2 { .. } => {
                let n = c.num_frame_per_block.unwrap_or(1);
                ensure!(
                    n > 0 && frames.is_multiple_of(n),
                    "expected complete SkyReels frame groups"
                );
                (n > 1).then_some(n)
            }
        };
        let control_config = if let Self::WanVace { control_frames, .. } = self {
            let layers = c.vace_layers.as_deref().context("missing vace_layers")?;
            let channels = c.vace_in_channels.context("missing vace_in_channels")?;
            ensure!(
                layers.first() == Some(&0)
                    && layers.windows(2).all(|pair| pair[0] < pair[1])
                    && layers.iter().all(|&i| i < c.num_layers),
                "VACE requires increasing layer indices starting at zero within the backbone"
            );
            ensure!(
                (1..=262144).contains(&channels)
                    && control_frames > 0
                    && control_frames <= extent[0]
                    && control_frames.is_multiple_of(t),
                "expected positive VACE channels and whole control patches within the sample"
            );
            Some((layers, channels, control_frames))
        } else {
            ensure!(
                c.vace_layers.is_none() && c.vace_in_channels.is_none(),
                "unexpected VACE controls for {name}"
            );
            None
        };
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let linear = |n: &str, i, o| b.linear(n, i, o, true);
        let norm = |key: &str, width, eps| -> Result<_> {
            Ok(LayerNorm::new(
                b.parameter(format!("{key}.weight"), &[width])?,
                Some(b.parameter(format!("{key}.bias"), &[width])?),
                eps,
                b.dtype,
            )?)
        };
        let image = if let Some(width) = c.image_dim {
            let n = "condition_embedder.image_embedder";
            Some(ImageCondition {
                width,
                // Upstream splits the concatenated memory at the final 512 caption rows.
                text_tokens: 512,
                paired_positions: if let Some(len) = c.pos_embed_seq_len {
                    Some((
                        len,
                        b.parameter(format!("{n}.pos_embed"), &[1, len, width])?,
                    ))
                } else {
                    None
                },
                input_norm: norm(&format!("{n}.norm1"), width, 1e-5)?,
                projection: Mlp::new(
                    linear(&format!("{n}.ff.net.0.proj"), width, width)?,
                    linear(&format!("{n}.ff.net.2"), width, d)?,
                    Activation::GeluErf,
                )?,
                output_norm: norm(&format!("{n}.norm2"), d, 1e-5)?,
            })
        } else {
            None
        };
        let block = |n: String| -> Result<VideoBlock> {
            let attention = |idx| {
                b.stream_attention(
                    &format!("{n}.attn{idx}"),
                    d,
                    c.eps,
                    Some(["norm_q", "norm_k"]),
                )
            };
            Ok(VideoBlock {
                image: if image.is_some() {
                    Some(ImageMemory {
                        key: linear(&format!("{n}.attn2.add_k_proj"), d, d)?,
                        value: linear(&format!("{n}.attn2.add_v_proj"), d, d)?,
                        norm: RmsNorm::new(
                            b.parameter(format!("{n}.attn2.norm_added_k.weight"), &[d])?,
                            c.eps,
                            b.dtype,
                        )?,
                    })
                } else {
                    None
                },
                table: b.parameter(format!("{n}.scale_shift_table"), &[1, 6, d])?,
                attention: attention(1)?,
                cross: attention(2)?,
                cross_norm: if c.cross_attn_norm {
                    Some(norm(&format!("{n}.norm2"), d, c.eps)?)
                } else {
                    None
                },
                ff: Mlp::new(
                    linear(&format!("{n}.ffn.net.0.proj"), d, c.ffn_dim)?,
                    linear(&format!("{n}.ffn.net.2"), c.ffn_dim, d)?,
                    Activation::GeluTanh,
                )?,
            })
        };
        let blocks = (0..c.num_layers)
            .map(|i| block(format!("blocks.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let projection = |name: &str, channels| -> Result<_> {
            Ok([
                b.parameter(format!("{name}.weight"), &[d, channels, t, h, w])?,
                b.parameter(format!("{name}.bias"), &[d])?,
            ])
        };
        let control = if let Some((layers, channels, frames)) = control_config {
            let stages = layers
                .iter()
                .enumerate()
                .map(|(i, &layer)| {
                    let n = format!("vace_blocks.{i}");
                    Ok(ControlStage {
                        layer,
                        output: linear(&format!("{n}.proj_out"), d, d)?,
                        block: block(n)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Some(VideoControl {
                channels,
                frames,
                projection: projection("vace_patch_embedding", channels)?,
                input: linear("vace_blocks.0.proj_in", d, d)?,
                stages,
            })
        } else {
            None
        };
        let graph = VideoTransformer {
            image,
            temporal_stride,
            control,
            batch,
            extent,
            patch: c.patch_size,
            channels: c.in_channels,
            output_channels: out,
            text_width: c.text_dim,
            heads: c.num_attention_heads,
            epsilon: c.eps,
            frame_group,
            projection: projection("patch_embedding", c.in_channels)?,
            time: TimeEmbedding {
                features: TimeFeatures {
                    width: c.freq_dim,
                    frequency_shift: 0.,
                    max_period: 10000.,
                    cosine_first: true,
                },
                input: linear("condition_embedder.time_embedder.linear_1", c.freq_dim, d)?,
                output: linear("condition_embedder.time_embedder.linear_2", d, d)?,
                dtype: b.dtype,
            },
            modulation: linear("condition_embedder.time_proj", d, 6 * d)?,
            text: Mlp::new(
                linear("condition_embedder.text_embedder.linear_1", c.text_dim, d)?,
                linear("condition_embedder.text_embedder.linear_2", d, d)?,
                Activation::GeluTanh,
            )?,
            blocks,
            table: b.parameter("scale_shift_table".into(), &[1, 2, d])?,
            output: linear("proj_out", d, width)?,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
