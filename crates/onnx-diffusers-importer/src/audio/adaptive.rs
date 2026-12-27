//! Stable Audio 3 ordinary and locally conditioned prediction profiles.
use super::*;
use nxrt_mobius::{models::diffusion::audio::adaptive::*, nn::RmsNorm};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StableAudio3 {
    Generate,
    Inpaint,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    io_channels: usize,
    patch_size: usize,
    embed_dim: usize,
    depth: usize,
    num_heads: usize,
    cond_token_dim: usize,
    global_cond_dim: usize,
    local_add_cond_dim: usize,
    timestep_features_dim: usize,
    ff_mult: f64,
    num_memory_tokens: usize,
    use_differential_attention: bool,
}
impl SourceProfile for Config {
    fn compute_dtype(&self, _: DataType) -> DataType {
        DataType::Float32
    }
}

impl StableAudio3 {
    /// Both modes bind the same original transformer. Inpainting consumes a
    /// local mask and masked latent concatenated on the channel axis.
    pub fn import(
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
            "StableAudio3DiTModel".into(),
            config,
        )?;
        let c: Config =
            serde_json::from_value(source.config.clone()).context("transformer/config.json")?;
        let d = c.embed_dim;
        ensure!(
            (1..=65536).contains(&d)
                && c.num_heads > 0
                && d.is_multiple_of(c.num_heads)
                && (d / c.num_heads).is_multiple_of(4),
            "invalid Stable Audio 3 rotary geometry"
        );
        let head = d / c.num_heads;
        let inner = (d as f64 * c.ff_mult).floor();
        ensure!(
            (1.0..=1048576.).contains(&inner)
                && (1..=256).contains(&c.depth)
                && c.patch_size == 1
                && ![
                    c.io_channels,
                    c.cond_token_dim,
                    c.global_cond_dim,
                    c.local_add_cond_dim
                ]
                .contains(&0)
                && (2..=65536).contains(&c.timestep_features_dim)
                && c.timestep_features_dim.is_multiple_of(2),
            "invalid Stable Audio 3 projection geometry"
        );
        let inner = inner as usize;
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let mut b = Bindings::new(&c, &inspected)?;
        let (input, output) = b.audio_io(c.io_channels, c.io_channels, d)?;
        let paths = if c.use_differential_attention { 2 } else { 1 };
        let local_width = (self == Self::Inpaint).then_some(c.local_add_cond_dim);
        let blocks = (0..c.depth)
            .map(|i| {
                let n = format!("transformer_blocks.{i}");
                let norm = |name: &str, width| -> Result<_> {
                    Ok(RmsNorm::new(
                        b.parameter(format!("{n}.{name}.gamma"), &[width])?,
                        1e-6,
                        b.dtype,
                    )?)
                };
                let attention = |cross: bool| -> Result<_> {
                    let a = if cross { "cross_attn" } else { "self_attn" };
                    let project =
                        |key: &str, count| b.linear(&format!("{n}.{a}.{key}"), d, count * d, false);
                    Ok(NormalizedAttention {
                        queries: if cross {
                            project("to_q", paths)?
                        } else {
                            project("to_qkv", 2 * paths + 1)?
                        },
                        context: cross.then(|| project("to_kv", paths + 1)).transpose()?,
                        output: project("to_out", 1)?,
                        query_norm: norm(&format!("{a}.q_norm"), head)?,
                        key_norm: norm(&format!("{a}.k_norm"), head)?,
                    })
                };
                // Validate local weights even for ordinary generation, which omits their computation.
                let local = b.audio_mlp(
                    &format!("{n}.to_local_embed"),
                    c.local_add_cond_dim,
                    d,
                    d,
                    true,
                )?;
                Ok(AdaptiveBlock {
                    norms: [
                        norm("pre_norm", d)?,
                        norm("cross_attend_norm", d)?,
                        norm("ff_norm", d)?,
                    ],
                    attention: attention(false)?,
                    cross: attention(true)?,
                    local: local_width.map(|_| local),
                    modulation: b.parameter(format!("{n}.to_scale_shift_gate"), &[6 * d])?,
                    ff: AudioFeedForward {
                        up: b.linear(&format!("{n}.ff.proj_in"), d, 2 * inner, true)?,
                        down: b.linear(&format!("{n}.ff.proj_out"), inner, d, true)?,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if local_width.is_none() {
            for i in 0..c.depth {
                for suffix in ["0.weight", "0.bias", "2.weight", "2.bias"] {
                    b.tensors
                        .remove(&format!("transformer_blocks.{i}.to_local_embed.{suffix}"));
                }
            }
        }
        let graph = AdaptiveAudio {
            heads: c.num_heads,
            channels: c.io_channels,
            global_width: c.global_cond_dim,
            text_width: c.cond_token_dim,
            local_width,
            input,
            output,
            time_width: c.timestep_features_dim,
            time: b.audio_mlp("to_timestep_embed", c.timestep_features_dim, d, d, true)?,
            global: b.audio_mlp("to_global_embed", c.global_cond_dim, d, d, false)?,
            text: b.audio_mlp("to_cond_embed", c.cond_token_dim, d, d, false)?,
            modulate: b.audio_mlp("global_cond_embedder", d, d, d * 6, true)?,
            padding: b.parameter("prompt_padding_embedding".into(), &[c.cond_token_dim])?,
            frequencies: b.parameter("rotary_pos_emb.inv_freq".into(), &[head / 4])?,
            memory: (c.num_memory_tokens > 0)
                .then(|| b.parameter("memory_tokens".into(), &[c.num_memory_tokens, d]))
                .transpose()?,
            blocks,
        }
        .build(budget)?;
        b.finish(graph, inspected, admission)
    }
}
