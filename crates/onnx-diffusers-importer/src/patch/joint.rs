//! Joint video and caption transformer profiles.
use super::*;
mod face;
use nxrt_mobius::{
    models::diffusion::{TimeFeatures, flow::HeadNorm, patch::joint::*},
    nn::LayerNorm,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum JointVideoModel {
    CogVideoX,
    ConsisId { vision_tokens: usize },
    EasyAnimate,
}
pub struct JointClip {
    pub model: JointVideoModel,
    pub batch: usize,
    pub frames: usize,
    /// Latent [height, width]. Defaults to the checkpoint training extent.
    pub latent_size: Option<[usize; 2]>,
    pub text_tokens: usize,
}
#[derive(Deserialize)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    num_attention_heads: usize,
    attention_head_dim: usize,
    in_channels: usize,
    out_channels: usize,
    flip_sin_to_cos: bool,
    freq_shift: f32,
    time_embed_dim: usize,
    text_embed_dim: usize,
    num_layers: usize,
    #[serde(rename = "dropout")]
    _dropout: Option<f32>,
    sample_width: usize,
    sample_height: usize,
    patch_size: usize,
    activation_fn: String,
    timestep_activation_fn: String,
    norm_elementwise_affine: bool,
    norm_eps: f32,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cog {
    attention_bias: bool,
    sample_frames: usize,
    patch_size_t: Option<usize>,
    temporal_compression_ratio: usize,
    max_text_seq_length: usize,
    ofs_embed_dim: Option<usize>,
    spatial_interpolation_scale: f32,
    temporal_interpolation_scale: f32,
    use_rotary_positional_embeddings: bool,
    #[serde(default)]
    use_learned_positional_embeddings: bool,
    patch_bias: Option<bool>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Easy {
    mmdit_layers: usize,
    add_norm_text_encoder: bool,
    text_embed_dim_t5: Option<usize>,
    time_position_encoding_type: String,
    after_norm: bool,
    #[serde(rename = "resize_inpaint_mask_directly")]
    _resize: Option<bool>,
    #[serde(rename = "enable_text_attention_mask")]
    _mask: Option<bool>,
    #[serde(rename = "add_noise_in_inpaint_model")]
    _noise: Option<bool>,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}
impl JointClip {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ComponentGraph> {
        let easy = self.model == JointVideoModel::EasyAnimate;
        let class = match self.model {
            JointVideoModel::CogVideoX => "CogVideoXTransformer3DModel",
            JointVideoModel::EasyAnimate => "EasyAnimateTransformer3DModel",
            JointVideoModel::ConsisId { .. } => "ConsisIDTransformer3DModel",
        };
        let source = Component::read(dir.into(), Role::Denoiser, class.into(), config)?;
        let mut c: Config =
            serde_json::from_value(source.config.clone()).context("joint clip config")?;
        let head = c.attention_head_dim;
        let d = c
            .num_attention_heads
            .checked_mul(head)
            .filter(|d| (2..=65536).contains(d) && d.is_multiple_of(2))
            .context("invalid joint video width")?;
        let p = c.patch_size;
        let time = c.time_embed_dim;
        let training = [c.sample_height, c.sample_width];
        let extent = self.latent_size.unwrap_or(training);
        ensure!(
            p > 0
                && training
                    .iter()
                    .chain(&extent)
                    .all(|n| *n > 0 && n.is_multiple_of(p)),
            "expected positive latent and training sizes divisible by patch size {p}, got {extent:?} and {training:?}"
        );
        ensure!(
            ![
                c.in_channels,
                c.out_channels,
                c.text_embed_dim,
                time,
                self.batch,
                self.frames,
                self.text_tokens
            ]
            .contains(&0)
                && (1..=256).contains(&c.num_layers)
                && c.activation_fn == "gelu-approximate"
                && c.timestep_activation_fn == "silu"
                && c.norm_elementwise_affine
                && c.norm_eps > 0.
                && c.norm_eps.is_finite(),
            "unsupported joint video layout or normalization"
        );
        let extra = serde_json::Value::Object(std::mem::take(&mut c.extra));
        let mut face = None;
        let (temporal, offset, bias, dual, after, positions) = if easy {
            let e: Easy = serde_json::from_value(extra)?;
            ensure!(
                !e.add_norm_text_encoder
                    && e.text_embed_dim_t5.is_none()
                    && e.time_position_encoding_type == "3d_rope"
                    && p <= 60,
                "unsupported EasyAnimate caption or position settings"
            );
            (
                None,
                false,
                true,
                e.mmdit_layers,
                e.after_norm,
                Positions::Rotary {
                    base: [60 / p, 90 / p],
                },
            )
        } else {
            let v: Cog = if let JointVideoModel::ConsisId { vision_tokens } = self.model {
                let mut f: face::Config = serde_json::from_value(extra)?;
                let v: Cog = serde_json::from_value(serde_json::Value::Object(std::mem::take(
                    &mut f.video,
                )))?;
                ensure!(
                    v.patch_size_t.is_none() && v.ofs_embed_dim.is_none(),
                    "ConsisID requires spatial patches without offsets"
                );
                face = Some((f, vision_tokens));
                v
            } else {
                serde_json::from_value(extra)?
            };
            ensure!(
                v.sample_frames > 0
                    && v.temporal_compression_ratio > 0
                    && v.max_text_seq_length > 0
                    && !v.use_learned_positional_embeddings
                    && v.patch_bias.unwrap_or(true)
                    && v.ofs_embed_dim.is_none_or(|n| n == time)
                    && v.patch_size_t.is_none_or(|n| n > 0
                        && self.frames.is_multiple_of(n)
                        && v.use_rotary_positional_embeddings),
                "unsupported CogVideoX patch or offset configuration"
            );
            let positions = if v.use_rotary_positional_embeddings {
                // Temporal patches slice the upper-left of the frequency grid.
                // Spatial patches use a centered crop of the training grid.
                let base = if v.patch_size_t.is_some() {
                    ensure!(
                        extent.iter().zip(training).all(|(&n, limit)| n <= limit),
                        "rotary slice {extent:?} exceeds training grid {training:?}; reduce the latent size"
                    );
                    extent
                } else {
                    training
                };
                Positions::Rotary {
                    base: base.map(|n| n / p),
                }
            } else {
                ensure!(
                    self.text_tokens == v.max_text_seq_length,
                    "caption length must match additive grid"
                );
                Positions::Additive {
                    spatial: v.spatial_interpolation_scale,
                    temporal: v.temporal_interpolation_scale,
                }
            };
            (
                v.patch_size_t,
                v.ofs_embed_dim.is_some(),
                v.attention_bias,
                0,
                false,
                positions,
            )
        };
        let pt = temporal.unwrap_or(1);
        let volume = p
            .checked_mul(p)
            .and_then(|n| n.checked_mul(pt))
            .context("patch overflow")?;
        let output = volume
            .checked_mul(c.out_channels)
            .context("output width overflow")?;
        let kernel = if temporal.is_some() {
            vec![
                d,
                volume
                    .checked_mul(c.in_channels)
                    .context("input width overflow")?,
            ]
        } else {
            vec![d, c.in_channels, p, p]
        };
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let b = Bindings::new(&c, &inspected)?;
        let norm = |key: &str, width, eps| -> Result<_> {
            Ok(LayerNorm::new(
                b.parameter(format!("{key}.weight"), &[width])?,
                Some(b.parameter(format!("{key}.bias"), &[width])?),
                eps,
                b.dtype,
            )?)
        };
        let layers = (0..c.num_layers)
            .map(|i| -> Result<_> {
                let n = format!("transformer_blocks.{i}");
                let attn = format!("{n}.attn1");
                let stream = |text| -> Result<_> {
                    let mut s = b.flow_stream(&attn, text, d, head, None, bias)?;
                    let stem = if text { "norm_added" } else { "norm" };
                    s.norms = Some(HeadNorm::PerHead(Box::new([
                        norm(&format!("{attn}.{stem}_q"), head, 1e-6)?,
                        norm(&format!("{attn}.{stem}_k"), head, 1e-6)?,
                    ])));
                    Ok(s)
                };
                let adaptive = |j| -> Result<_> {
                    Ok(ModulatedPair {
                        norm: norm(&format!("{n}.norm{j}.norm"), d, c.norm_eps)?,
                        projection: b.linear(&format!("{n}.norm{j}.linear"), time, 6 * d, true)?,
                    })
                };
                let ff = |name: &str| -> Result<_> {
                    Ok(Mlp::new(
                        b.linear(&format!("{n}.{name}.net.0.proj"), d, 4 * d, true)?,
                        b.linear(&format!("{n}.{name}.net.2"), 4 * d, d, true)?,
                        Activation::GeluTanh,
                    )?)
                };
                let text = if i < dual {
                    TextProjection::Separate(Box::new(TextBranch {
                        stream: stream(true)?,
                        projection: b.linear(&format!("{attn}.to_add_out"), d, d, true)?,
                        ff: ff("txt_ff")?,
                    }))
                } else if easy {
                    TextProjection::BypassOutput
                } else {
                    TextProjection::Shared
                };
                Ok(JointLayer {
                    attention_norm: adaptive(1)?,
                    stream: stream(false)?,
                    projection: b.linear(&format!("{attn}.to_out.0"), d, d, true)?,
                    text,
                    ff_norm: adaptive(2)?,
                    ff: ff("ff")?,
                    after: after
                        .then(|| norm(&format!("{n}.norm3"), d, c.norm_eps))
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let prefix = if easy { "" } else { "patch_embed." };
        let graph = JointVideo {
            identity: face
                .map(|(f, n)| f.bind(&b, d, n, &norm).map(Box::new))
                .transpose()?,
            batch: self.batch,
            frames: self.frames,
            extent,
            channels: c.in_channels,
            output_channels: c.out_channels,
            patch: p,
            temporal: pt,
            channels_first: easy,
            text_tokens: self.text_tokens,
            heads: c.num_attention_heads,
            positions,
            input: [
                b.parameter(format!("{prefix}proj.weight"), &kernel)?,
                b.parameter(format!("{prefix}proj.bias"), &[d])?,
            ],
            caption: b.linear(&format!("{prefix}text_proj"), c.text_embed_dim, d, true)?,
            features: TimeFeatures {
                width: d,
                frequency_shift: c.freq_shift,
                max_period: 10000.,
                cosine_first: c.flip_sin_to_cos,
            },
            time: embedding_projection(&b, "time_embedding", d, time, Activation::Silu)?,
            offset: offset
                .then(|| embedding_projection(&b, "ofs_embedding", time, time, Activation::Silu))
                .transpose()?,
            layers,
            final_norm: norm("norm_final", d, c.norm_eps)?,
            output_norm: norm("norm_out.norm", d, c.norm_eps)?,
            modulation: b.linear("norm_out.linear", time, 2 * d, true)?,
            output: b.linear("proj_out", d, output, true)?,
        }
        .build(budget)?;
        if dual < c.num_layers {
            return b.finish(graph, inspected, admission);
        }
        let last = format!("transformer_blocks.{}", c.num_layers - 1);
        b.finish_without_text_update(
            graph,
            inspected,
            admission,
            [
                format!("{last}.attn1.to_add_out"),
                format!("{last}.txt_ff.net.0.proj"),
                format!("{last}.txt_ff.net.2"),
            ],
        )
    }
}
