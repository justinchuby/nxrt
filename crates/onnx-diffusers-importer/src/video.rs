//! Original Wan and SkyReels V2 weights for volumetric text-conditioned video.
use super::*;
use crate::spatial::{Bindings, SourceProfile};
use nxrt_ir::DataType;
use nxrt_loader::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Limits as GraphLimits,
    models::diffusion::{TimeEmbedding, TimeFeatures, patch::video::*},
    nn::{Activation, LayerNorm, Mlp},
};
use std::sync::Arc;

/// Fixed latent extent in frames, height, width order before patching.
#[derive(Clone, Copy)]
pub enum VideoDenoiser {
    Wan { extent: [usize; 3] },
    SkyReelsV2 { extent: [usize; 3] },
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
    pos_embed_seq_len: Option<usize>,
    inject_sample_info: Option<bool>,
    num_frame_per_block: Option<usize>,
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
            Self::Wan { extent } => ("WanTransformer3DModel", extent),
            Self::SkyReelsV2 { extent } => ("SkyReelsV2Transformer3DModel", extent),
        };
        let source = Component::read(dir.into(), Role::Denoiser, name.into(), config)?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        ensure!(
            c.image_dim.is_none()
                && c.added_kv_proj_dim.is_none()
                && c.pos_embed_seq_len.is_none()
                && !c.inject_sample_info.unwrap_or(false),
            "expected text-only video conditioning without FPS injection"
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
        let frame_group = match self {
            Self::Wan { .. } => {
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
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let linear = |n: &str, i, o| b.linear(n, i, o, true);
        let blocks = (0..c.num_layers)
            .map(|i| {
                let n = format!("blocks.{i}");
                let attention = |idx| {
                    b.stream_attention(
                        &format!("{n}.attn{idx}"),
                        d,
                        c.eps,
                        Some(["norm_q", "norm_k"]),
                    )
                };
                Ok(VideoBlock {
                    table: b.parameter(format!("{n}.scale_shift_table"), &[1, 6, d])?,
                    attention: attention(1)?,
                    cross: attention(2)?,
                    cross_norm: if c.cross_attn_norm {
                        Some(LayerNorm::new(
                            b.parameter(format!("{n}.norm2.weight"), &[d])?,
                            Some(b.parameter(format!("{n}.norm2.bias"), &[d])?),
                            c.eps,
                            b.dtype,
                        )?)
                    } else {
                        None
                    },
                    ff: Mlp::new(
                        linear(&format!("{n}.ffn.net.0.proj"), d, c.ffn_dim)?,
                        linear(&format!("{n}.ffn.net.2"), c.ffn_dim, d)?,
                        Activation::GeluTanh,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let graph = VideoTransformer {
            batch,
            extent,
            patch: c.patch_size,
            channels: c.in_channels,
            output_channels: out,
            text_width: c.text_dim,
            heads: c.num_attention_heads,
            epsilon: c.eps,
            frame_group,
            projection: [
                b.parameter(
                    "patch_embedding.weight".into(),
                    &[d, c.in_channels, t, h, w],
                )?,
                b.parameter("patch_embedding.bias".into(), &[d])?,
            ],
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
