//! Packed LTX video and the video-only Sana WM refiner forward.
use super::*;
use nxrt_mobius::models::diffusion::patch::packed::{PackedLayer, PackedVideo};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LtxModel {
    Video,
    SanaWmRefiner,
}

pub struct LtxVideo {
    pub model: LtxModel,
    pub batch: usize,
    pub video_tokens: usize,
    pub text_tokens: usize,
}

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    in_channels: usize,
    out_channels: Option<usize>,
    patch_size: usize,
    patch_size_t: usize,
    num_attention_heads: usize,
    attention_head_dim: usize,
    cross_attention_dim: usize,
    num_layers: usize,
    activation_fn: String,
    qk_norm: String,
    norm_elementwise_affine: bool,
    norm_eps: f32,
    caption_channels: usize,
    attention_bias: bool,
    attention_out_bias: bool,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Refinement {
    pos_embed_max_pos: Option<usize>,
    base_height: Option<usize>,
    base_width: Option<usize>,
    rope_theta: Option<f64>,
    rope_double_precision: Option<bool>,
    rope_type: Option<String>,
    gated_attn: Option<bool>,
    cross_attn_mod: Option<bool>,
    use_prompt_embeddings: Option<bool>,
    ff_bias: Option<bool>,
}
const REFINER: &str = "SanaWMLTX2RefinerTransformer3DModel";
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
    fn skip(&self, name: &str) -> bool {
        // The original refiner retains the audio path for checkpoint round trips.
        if self._class_name != REFINER {
            return false;
        }
        let mut parts = name.split('.');
        let Some(top) = parts.next() else {
            return false;
        };
        if top == "transformer_blocks" {
            return parts
                .next()
                .and_then(|i| i.parse::<usize>().ok())
                .is_some_and(|i| i < self.num_layers)
                && matches!(
                    parts.next(),
                    Some(
                        "audio_attn1"
                            | "audio_attn2"
                            | "audio_ff"
                            | "audio_scale_shift_table"
                            | "audio_a2v_cross_attn_scale_shift_table"
                            | "video_a2v_cross_attn_scale_shift_table"
                            | "audio_to_video_attn"
                            | "video_to_audio_attn"
                    )
                );
        }
        matches!(
            top,
            "audio_scale_shift_table"
                | "audio_proj_in"
                | "audio_proj_out"
                | "audio_time_embed"
                | "audio_caption_projection"
                | "av_cross_attn_audio_scale_shift"
                | "av_cross_attn_audio_v2a_gate"
                | "av_cross_attn_video_a2v_gate"
                | "av_cross_attn_video_scale_shift"
                | "keyframes_abs_pos_embedding"
        )
    }
}

impl LtxVideo {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let refiner = self.model == LtxModel::SanaWmRefiner;
        let class = if refiner {
            REFINER
        } else {
            "LTXVideoTransformer3DModel"
        };
        let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
        let mut c: Config =
            serde_json::from_value(source.config.clone()).context("packed video config")?;
        let mut extra = std::mem::take(&mut c.extra);
        if refiner {
            // Audio-only settings and patch-to-pixel conversions do not participate
            // in the packed forward. The caller supplies absolute patch centers.
            for key in [
                "audio_in_channels",
                "audio_out_channels",
                "audio_patch_size",
                "audio_patch_size_t",
                "audio_num_attention_heads",
                "audio_attention_head_dim",
                "audio_cross_attention_dim",
                "audio_scale_factor",
                "audio_pos_embed_max_pos",
                "audio_sampling_rate",
                "audio_hop_length",
                "audio_gated_attn",
                "audio_cross_attn_mod",
                "audio_ff_bias",
                "vae_scale_factors",
                "causal_offset",
                "timestep_scale_multiplier",
                "cross_attn_timestep_scale_multiplier",
                "use_keyframes_abs_pos_embedding",
                "use_prompt_adaln_single",
                "perturbed_attn",
            ] {
                extra.remove(key);
            }
        } else {
            ensure!(
                extra.is_empty(),
                "unknown LTX video fields {:?}",
                extra.keys()
            );
        }
        let r: Refinement = serde_json::from_value(serde_json::Value::Object(extra))?;
        let d = c
            .num_attention_heads
            .checked_mul(c.attention_head_dim)
            .filter(|n| (6..=65536).contains(n) && n.is_multiple_of(2))
            .context("invalid packed width")?;
        let out = c.out_channels.unwrap_or(c.in_channels);
        ensure!(
            c._class_name == class
                && c.cross_attention_dim == d
                && c.qk_norm == "rms_norm_across_heads"
                && c.activation_fn == "gelu-approximate"
                && !c.norm_elementwise_affine
                && c.attention_out_bias
                && ![
                    out,
                    c.in_channels,
                    c.caption_channels,
                    c.patch_size,
                    c.patch_size_t
                ]
                .contains(&0)
                && (1..=256).contains(&c.num_layers)
                && r.rope_type.as_deref().unwrap_or("interleaved") == "interleaved"
                && !r.gated_attn.unwrap_or(false)
                && !r.cross_attn_mod.unwrap_or(false)
                && r.use_prompt_embeddings.unwrap_or(true),
            "unsupported packed video projection or conditioning"
        );
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let ff_bias = r.ff_bias.unwrap_or(true);
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let n = format!("transformer_blocks.{i}");
                let attention = |j| {
                    b.stream_attention_with_bias(
                        &format!("{n}.attn{j}"),
                        d,
                        if refiner { 1e-6 } else { 1e-5 },
                        Some(["norm_q", "norm_k"]),
                        c.attention_bias,
                    )
                };
                Ok(PackedLayer {
                    table: b.parameter(format!("{n}.scale_shift_table"), &[6, d])?,
                    attention: attention(1)?,
                    cross: attention(2)?,
                    ff: Mlp::new(
                        b.linear(&format!("{n}.ff.net.0.proj"), d, 4 * d, ff_bias)?,
                        b.linear(&format!("{n}.ff.net.2"), 4 * d, d, ff_bias)?,
                        Activation::GeluTanh,
                    )?,
                })
            })
            .collect::<Result<_>>()?;
        let graph = PackedVideo {
            batch: self.batch,
            tokens: self.video_tokens,
            captions: self.text_tokens,
            caption_channels: c.caption_channels,
            heads: c.num_attention_heads,
            epsilon: c.norm_eps,
            normalize_cross: refiner,
            base: [
                r.pos_embed_max_pos.unwrap_or(20),
                r.base_height.unwrap_or(2048),
                r.base_width.unwrap_or(2048),
            ],
            theta: r.rope_theta.unwrap_or(10000.),
            double_precision: r.rope_double_precision.unwrap_or(refiner),
            input: b.linear("proj_in", c.in_channels, d, true)?,
            caption: embedding_projection(
                &b,
                "caption_projection",
                c.caption_channels,
                d,
                Activation::GeluTanh,
            )?,
            time: embedding_projection(
                &b,
                "time_embed.emb.timestep_embedder",
                256,
                d,
                Activation::Silu,
            )?,
            modulation: b.linear("time_embed.linear", d, 6 * d, true)?,
            layers,
            output_table: b.parameter("scale_shift_table".into(), &[2, d])?,
            output: b.linear("proj_out", d, out, true)?,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
