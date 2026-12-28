//! Packed video, audio and joint LTX predictions.
use super::*;
use nxrt_mobius::models::{
    diffusion::{StreamAttention, patch::packed::*},
    spatial_prompt_encoder::PromptAttention,
};
use nxrt_mobius::nn::RmsNorm;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LtxModel {
    Video,
    SanaWmRefiner,
    AudioVideo {
        audio_tokens: usize,
        audio_text_tokens: usize,
    },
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
    audio_in_channels: Option<usize>,
    audio_out_channels: Option<usize>,
    audio_num_attention_heads: Option<usize>,
    audio_attention_head_dim: Option<usize>,
    audio_cross_attention_dim: Option<usize>,
    audio_pos_embed_max_pos: Option<usize>,
    audio_gated_attn: Option<bool>,
    audio_cross_attn_mod: Option<bool>,
    audio_ff_bias: Option<bool>,
    timestep_scale_multiplier: Option<f32>,
    cross_attn_timestep_scale_multiplier: Option<f32>,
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
        let class = match self.model {
            LtxModel::Video => "LTXVideoTransformer3DModel",
            LtxModel::SanaWmRefiner => REFINER,
            LtxModel::AudioVideo { .. } => "LTX2VideoTransformer3DModel",
        };
        let second_gen = self.model != LtxModel::Video;
        let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
        let mut c: Config =
            serde_json::from_value(source.config.clone()).context("packed video config")?;
        let mut extra = std::mem::take(&mut c.extra);
        if second_gen {
            // Patch-to-pixel conversions and optional runtime switches do not participate
            // in the packed forward. The caller supplies absolute patch centers.
            for key in [
                "audio_patch_size",
                "audio_patch_size_t",
                "audio_scale_factor",
                "audio_sampling_rate",
                "audio_hop_length",
                "vae_scale_factors",
                "causal_offset",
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
        struct Layout {
            width: usize,
            heads: usize,
            input: usize,
            output: usize,
            tokens: usize,
            captions: usize,
            positions: usize,
            ff_bias: bool,
        }
        let stream = |prefix: &str, layout: Layout| -> Result<PackedStream> {
            let Layout {
                width: d,
                heads,
                input,
                output,
                tokens,
                captions,
                positions,
                ff_bias,
            } = layout;
            let layers = (0..c.num_layers)
                .map(|i| -> Result<_> {
                    let n = format!("transformer_blocks.{i}");
                    let attention = |j| {
                        b.stream_attention_with_bias(
                            &format!("{n}.{prefix}attn{j}"),
                            d,
                            if second_gen { 1e-6 } else { 1e-5 },
                            Some(["norm_q", "norm_k"]),
                            c.attention_bias,
                        )
                    };
                    Ok(PackedLayer {
                        table: b.parameter(format!("{n}.{prefix}scale_shift_table"), &[6, d])?,
                        attention: attention(1)?,
                        cross: attention(2)?,
                        ff: Mlp::new(
                            b.linear(&format!("{n}.{prefix}ff.net.0.proj"), d, 4 * d, ff_bias)?,
                            b.linear(&format!("{n}.{prefix}ff.net.2"), 4 * d, d, ff_bias)?,
                            Activation::GeluTanh,
                        )?,
                    })
                })
                .collect::<Result<_>>()?;
            Ok(PackedStream {
                batch: self.batch,
                tokens,
                captions,
                caption_channels: c.caption_channels,
                heads,
                epsilon: c.norm_eps,
                normalize_cross: second_gen,
                base: [
                    positions,
                    r.base_height.unwrap_or(2048),
                    r.base_width.unwrap_or(2048),
                ],
                theta: r.rope_theta.unwrap_or(10000.),
                double_precision: r.rope_double_precision.unwrap_or(second_gen),
                input: b.linear(&format!("{prefix}proj_in"), input, d, true)?,
                caption: embedding_projection(
                    &b,
                    &format!("{prefix}caption_projection"),
                    c.caption_channels,
                    d,
                    Activation::GeluTanh,
                )?,
                time: embedding_projection(
                    &b,
                    &format!("{prefix}time_embed.emb.timestep_embedder"),
                    256,
                    d,
                    Activation::Silu,
                )?,
                modulation: b.linear(&format!("{prefix}time_embed.linear"), d, 6 * d, true)?,
                layers,
                output_table: b.parameter(format!("{prefix}scale_shift_table"), &[2, d])?,
                output: b.linear(&format!("{prefix}proj_out"), d, output, true)?,
            })
        };
        let video = stream(
            "",
            Layout {
                width: d,
                heads: c.num_attention_heads,
                input: c.in_channels,
                output: out,
                tokens: self.video_tokens,
                captions: self.text_tokens,
                positions: r.pos_embed_max_pos.unwrap_or(20),
                ff_bias: r.ff_bias.unwrap_or(true),
            },
        )?;
        let graph = if let LtxModel::AudioVideo {
            audio_tokens,
            audio_text_tokens,
        } = self.model
        {
            let heads = r.audio_num_attention_heads.context("missing audio heads")?;
            let width = heads
                .checked_mul(
                    r.audio_attention_head_dim
                        .context("missing audio head width")?,
                )
                .filter(|n| (6..=65536).contains(n) && n.is_multiple_of(2))
                .context("invalid audio width")?;
            let input = r.audio_in_channels.context("missing audio channels")?;
            let output = r.audio_out_channels.unwrap_or(input);
            ensure!(
                input > 0
                    && output > 0
                    && r.audio_cross_attention_dim == Some(width)
                    && !r.audio_gated_attn.unwrap_or(false)
                    && !r.audio_cross_attn_mod.unwrap_or(false),
                "unsupported audio projections"
            );
            let audio = stream(
                "audio_",
                Layout {
                    width,
                    heads,
                    input,
                    output,
                    tokens: audio_tokens,
                    captions: audio_text_tokens,
                    positions: r.audio_pos_embed_max_pos.unwrap_or(20),
                    ff_bias: r.audio_ff_bias.unwrap_or(true),
                },
            )?;
            let scale = r.timestep_scale_multiplier.unwrap_or(1000.);
            let cross = r.cross_attn_timestep_scale_multiplier.unwrap_or(1000.);
            ensure!(scale > 0. && cross > 0., "invalid timestep scale");
            JointPrediction {
                video,
                audio,
                gate_scale: cross / scale,
                to_video: exchange(&b, "video", "audio_to_video", "a2v", d, width, width)?,
                to_audio: exchange(&b, "audio", "video_to_audio", "v2a", width, d, width)?,
            }
            .build(budget)?
        } else {
            video.build(budget)?
        };
        b.finish(graph, inspected, admission)
    }
}

// Both directions use the audio head geometry, even when their inputs have
// different widths. Each query returns to its own stream through to_out.
fn exchange(
    b: &Bindings<'_, Config>,
    target: &str,
    direction: &str,
    gate: &str,
    query: usize,
    context: usize,
    width: usize,
) -> Result<Exchange> {
    let project = |key: &str, n: usize| -> Result<_> {
        let name = format!("av_cross_attn_{target}_{key}");
        Ok((
            embedding_projection(
                b,
                &format!("{name}.emb.timestep_embedder"),
                256,
                query,
                Activation::Silu,
            )?,
            b.linear(&format!("{name}.linear"), query, n * query, true)?,
        ))
    };
    let layers = (0..b.config.num_layers)
        .map(|i| -> Result<_> {
            let prefix = format!("transformer_blocks.{i}");
            let name = format!("{prefix}.{direction}_attn");
            let linear = |key: &str, input| {
                b.linear(
                    &format!("{name}.{key}"),
                    input,
                    width,
                    b.config.attention_bias,
                )
            };
            let norm = |key: &str| -> Result<_> {
                Ok(RmsNorm::new(
                    b.parameter(format!("{name}.{key}.weight"), &[width])?,
                    1e-6,
                    b.dtype,
                )?)
            };
            Ok(ExchangeLayer {
                table: b.parameter(
                    format!("{prefix}.{target}_a2v_cross_attn_scale_shift_table"),
                    &[5, query],
                )?,
                attention: StreamAttention {
                    projection: PromptAttention {
                        query: linear("to_q", query)?,
                        key: linear("to_k", context)?,
                        value: linear("to_v", context)?,
                        output: b.linear(&format!("{name}.to_out.0"), width, query, true)?,
                    },
                    norms: Some([norm("norm_q")?, norm("norm_k")?]),
                },
            })
        })
        .collect::<Result<_>>()?;
    Ok(Exchange {
        scale_shift: project("scale_shift", 4)?,
        gate: project(&format!("{gate}_gate"), 1)?,
        layers,
    })
}
