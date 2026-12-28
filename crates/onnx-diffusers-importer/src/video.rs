//! Volumetric video and image editing with caption and optional visual context.
use super::*;
mod motion;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::diffusion::{
        TimeEmbedding, TimeFeatures,
        flow::video::{FrameHistory, HistoryAttention},
        patch::video::*,
    },
    nn::{Activation, LayerNorm, Mlp, RmsNorm},
};
use std::sync::Arc;

/// Fixed latent extent in frames, height, width order before patching.
#[derive(Clone, Copy)]
pub enum VideoDenoiser<'a> {
    Helios {
        extent: [usize; 3],
        /// Current, short, medium and long history frame positions.
        indices: [&'a [i64]; 4],
    },
    AnyFlow {
        extent: [usize; 3],
    },
    AnyFlowFar {
        extent: [usize; 3],
        last_only: bool,
    },
    ChronoEdit {
        extent: [usize; 3],
    },
    Wan {
        extent: [usize; 3],
    },
    WanAnimate {
        /// Includes the leading reference frame.
        extent: [usize; 3],
        /// RGB frames before two causal stride-two reductions.
        face_frames: usize,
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
    qk_norm: Option<String>,
    gate_value: Option<f32>,
    deltatime_type: Option<String>,
    compressed_patch_size: Option<[usize; 3]>,
    full_chunk_limit: Option<usize>,
    chunk_partition: Option<Vec<usize>>,
    eps: f32,
    image_dim: Option<usize>,
    added_kv_proj_dim: Option<usize>,
    rope_max_seq_len: Option<usize>,
    rope_dim: Option<[usize; 3]>,
    rope_theta: Option<f64>,
    guidance_cross_attn: Option<bool>,
    zero_history_timestep: Option<bool>,
    has_multi_term_memory_patch: Option<bool>,
    is_amplify_history: Option<bool>,
    history_scale_mode: Option<String>,
    rope_temporal_skip_len: Option<usize>,
    pos_embed_seq_len: Option<usize>,
    inject_sample_info: Option<bool>,
    num_frame_per_block: Option<usize>,
    vace_layers: Option<Vec<usize>>,
    vace_in_channels: Option<usize>,
}
impl SourceProfile for Config {
    fn skip(&self, name: &str) -> bool {
        matches!(
            name,
            "far_patch_embedding.weight" | "far_patch_embedding.bias"
        ) && self
            .full_chunk_limit
            .zip(self.chunk_partition.as_ref())
            .is_some_and(|(limit, chunks)| chunks.len() <= limit)
    }

    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl VideoDenoiser<'_> {
    /// Bind an external caption and either scalar or dual per-frame timesteps.
    pub fn import(
        self,
        dir: &Path,
        batch: usize,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let helios = matches!(self, Self::Helios { .. });
        let dual = matches!(self, Self::AnyFlow { .. } | Self::AnyFlowFar { .. });
        let far = matches!(self, Self::AnyFlowFar { .. });
        let (name, extent) = match self {
            Self::Helios { extent, .. } => ("HeliosTransformer3DModel", extent),
            Self::AnyFlow { extent } => ("AnyFlowTransformer3DModel", extent),
            Self::AnyFlowFar { extent, .. } => ("AnyFlowFARTransformer3DModel", extent),
            Self::ChronoEdit { extent } => ("ChronoEditTransformer3DModel", extent),
            Self::WanAnimate { extent, .. } => ("WanAnimateTransformer3DModel", extent),
            Self::Wan { extent } => ("WanTransformer3DModel", extent),
            Self::WanVace { extent, .. } => ("WanVACETransformer3DModel", extent),
            Self::SkyReelsV2 { extent } => ("SkyReelsV2Transformer3DModel", extent),
        };
        let source = Component::read(dir.into(), Role::Denoiser, name.into(), config)?;
        let mut cfg = source.config.clone();
        let motion = if let Self::WanAnimate { face_frames, .. } = self {
            Some((motion::Settings::extract(&mut cfg)?, face_frames))
        } else {
            None
        };
        let c: Config = serde_json::from_value(cfg).context("transformer/config.json")?;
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
                && c.qk_norm.as_deref()
                    == if dual {
                        None
                    } else {
                        Some("rms_norm_across_heads")
                    }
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
        let max_seq = if helios {
            let axes = c.rope_dim.context("missing history rotary dimensions")?;
            ensure!(
                c.patch_size == [1, 2, 2]
                    && c.has_multi_term_memory_patch == Some(true)
                    && c.image_dim.is_none()
                    && c.rope_max_seq_len.is_none()
                    && c.rope_theta.is_some_and(|x| x.is_finite() && x > 1.)
                    && axes.iter().all(|&x| x > 0 && x.is_multiple_of(2))
                    && axes.into_iter().try_fold(0usize, usize::checked_add)
                        == Some(c.attention_head_dim)
                    && matches!(c.history_scale_mode.as_deref(), Some("per_head" | "scalar")),
                "invalid multi-resolution history settings"
            );
            262144
        } else {
            ensure!(
                c.rope_dim.is_none()
                    && c.rope_theta.is_none()
                    && c.guidance_cross_attn.is_none()
                    && c.zero_history_timestep.is_none()
                    && c.has_multi_term_memory_patch.is_none()
                    && c.is_amplify_history.is_none()
                    && c.history_scale_mode.is_none(),
                "unexpected history settings for {name}"
            );
            c.rope_max_seq_len
                .context("missing maximum rotary length")?
        };
        ensure!(
            batch > 0
                && extent
                    .into_iter()
                    .zip(c.patch_size)
                    .all(|(n, p)| p > 0 && n > 0 && n.is_multiple_of(p) && n / p <= max_seq),
            "expected complete patches within the rotary grid"
        );
        let [t, h, w] = c.patch_size;
        if dual {
            ensure!(
                t == 1
                    && h == w
                    && c.gate_value.is_some_and(f32::is_finite)
                    && matches!(c.deltatime_type.as_deref(), Some("r" | "t-r"))
                    && c.pos_embed_seq_len.is_none()
                    && c.added_kv_proj_dim.is_none(),
                "unsupported dual-timestep video settings"
            );
        } else {
            ensure!(
                c.gate_value.is_none() && c.deltatime_type.is_none(),
                "unexpected dual time settings"
            );
        }
        if far {
            let chunks = c
                .chunk_partition
                .as_deref()
                .context("missing FAR chunk partition")?;
            ensure!(
                c.full_chunk_limit.is_some_and(|v| v > 0)
                    && !chunks.contains(&0)
                    && chunks.iter().try_fold(0usize, |s, &n| s.checked_add(n)) == Some(extent[0])
                    && c.compressed_patch_size
                        == Some([
                            1,
                            h.checked_mul(2).context("patch overflow")?,
                            w.checked_mul(2).context("patch overflow")?
                        ]),
                "invalid FAR chunk partition or compression"
            );
        } else {
            ensure!(
                c.chunk_partition.is_none()
                    && c.compressed_patch_size.is_none()
                    && c.full_chunk_limit.is_none(),
                "unexpected FAR settings"
            );
        }
        let width = c
            .patch_size
            .into_iter()
            .try_fold(out, usize::checked_mul)
            .context("video patch width overflow")?;
        let frames = extent[0] / t;
        let temporal_stride = if matches!(self, Self::ChronoEdit { .. }) {
            // ChronoEdit selects the endpoints of a prefix of the temporal RoPE
            // table only for two-frame edits. Longer clips use consecutive rows.
            let skip = c.rope_temporal_skip_len.unwrap_or(8).min(max_seq);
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
                    && (dual || c.added_kv_proj_dim == Some(d))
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
            Self::Helios { .. }
            | Self::AnyFlow { .. }
            | Self::AnyFlowFar { .. }
            | Self::WanAnimate { .. }
            | Self::Wan { .. }
            | Self::WanVace { .. }
            | Self::ChronoEdit { .. } => {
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
                image: if !dual && image.is_some() {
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
        let embedding = |name: &str| -> Result<TimeEmbedding> {
            Ok(TimeEmbedding {
                features: TimeFeatures {
                    width: c.freq_dim,
                    frequency_shift: 0.,
                    max_period: 10000.,
                    cosine_first: true,
                },
                input: linear(
                    &format!("condition_embedder.{name}_embedder.linear_1"),
                    c.freq_dim,
                    d,
                )?,
                output: linear(
                    &format!("condition_embedder.{name}_embedder.linear_2"),
                    d,
                    d,
                )?,
                dtype: b.dtype,
            })
        };
        let model = VideoTransformer {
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
            time: embedding("time")?,
            modulation: linear("condition_embedder.time_proj", d, 6 * d)?,
            text: Mlp::new(
                linear("condition_embedder.text_embedder.linear_1", c.text_dim, d)?,
                linear("condition_embedder.text_embedder.linear_2", d, d)?,
                Activation::GeluTanh,
            )?,
            blocks,
            table: b.parameter(
                if helios {
                    "norm_out.scale_shift_table"
                } else {
                    "scale_shift_table"
                }
                .into(),
                &[1, 2, d],
            )?,
            output: linear("proj_out", d, width)?,
        };
        let graph = if let Self::Helios { indices, .. } = self {
            let key_scales = if c
                .is_amplify_history
                .context("missing history amplification setting")?
            {
                let n = if c.history_scale_mode.as_deref() == Some("scalar") {
                    1
                } else {
                    c.num_attention_heads
                };
                Some(
                    (0..c.num_layers)
                        .map(|i| b.parameter(format!("blocks.{i}.attn1.history_key_scale"), &[n]))
                        .collect::<Result<_>>()?,
                )
            } else {
                None
            };
            HistoryAttention {
                frames: b.frame_history(
                    indices,
                    extent[0],
                    ["patch_short", "patch_mid", "patch_long"],
                    c.in_channels,
                    d,
                )?,
                axes: c.rope_dim.context("missing rotary dimensions")?,
                theta: c.rope_theta.context("missing rotary base")?,
                current_only_cross: c
                    .guidance_cross_attn
                    .context("missing cross attention mode")?,
                zero_history_time: c
                    .zero_history_timestep
                    .context("missing history time setting")?,
                key_scales,
            }
            .build(&model, budget)?
        } else if dual {
            let history = if let Self::AnyFlowFar { last_only, .. } = self {
                let chunks = c.chunk_partition.clone().context("missing chunks")?;
                let full_limit = c.full_chunk_limit.context("missing full chunk limit")?;
                let projection = if chunks.len() > full_limit {
                    Some([
                        b.parameter(
                            "far_patch_embedding.weight".into(),
                            &[d, c.in_channels, 1, h * 2, w * 2],
                        )?,
                        b.parameter("far_patch_embedding.bias".into(), &[d])?,
                    ])
                } else {
                    None
                };
                Some(History {
                    chunks,
                    full_limit,
                    projection,
                    last_only,
                })
            } else {
                None
            };
            let dual = DualTime {
                delta: embedding("delta")?,
                difference: c.deltatime_type.as_deref() == Some("t-r"),
                gate: c.gate_value.context("missing time gate")?,
                history,
            };
            model.build_dual(budget, &dual)?
        } else if let Some((motion, frames)) = motion {
            model.build_animation(budget, &motion.bind(&b, d, frames)?)?
        } else {
            model.build(budget)?
        };
        b.finish(graph, inspected, admission)
    }
}

impl<C: SourceProfile> Bindings<'_, C> {
    pub(crate) fn frame_history(
        &self,
        indices: [&[i64]; 4],
        frames: usize,
        names: [&str; 3],
        channels: usize,
        d: usize,
    ) -> Result<FrameHistory> {
        ensure!(
            indices[0].len() == frames
                && indices.iter().all(|ids| (1..=262144).contains(&ids.len())
                    && ids.iter().all(|i| i.unsigned_abs() <= 1 << 24)),
            "invalid packed frame indices"
        );
        let kernel = |name: &str, s| -> Result<_> {
            Ok([
                self.parameter(format!("{name}.weight"), &[d, channels, s, 2 * s, 2 * s])?,
                self.parameter(format!("{name}.bias"), &[d])?,
            ])
        };
        Ok(FrameHistory {
            indices: indices.map(|x| x.to_vec()),
            kernels: [
                kernel(names[0], 1)?,
                kernel(names[1], 2)?,
                kernel(names[2], 4)?,
            ],
        })
    }
}
