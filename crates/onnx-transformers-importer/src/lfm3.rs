//! Native LFM3 text binding for the released and built-in checkpoint layouts.

use crate::{
    CONFIG, ComponentArtifact, EMBEDDING, HEAD, ImportOptions, ImportedCheckpoint, Roles,
    absolute_seq2seq::check_alias, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::PreparedComponentDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    builder::Parameter,
    component::TensorBinding,
    models::{
        decoder::TaskOptions,
        dense::{Rotary, RotaryLayout},
        lfm3::{Attention, Layer, Lfm3, Lfm3Definition, Mixer, ShortConv},
    },
    nn::{
        Activation, CausalDepthwiseConv, GatedMlp, Linear, Projection3, ProjectionPair, RmsNorm,
        ShortConvActivation, SlidingWindowMask,
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::{path::Path, sync::Arc};

const MODEL: &str = "lfm3";
const CLASS: &str = "Lfm3ForCausalLM";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(MODEL)
    .with_component_decoder(|bytes, _| prepare(bytes))
    .with_explicit_component("import_lfm3_checkpoint");

/// Import the LFM3 causal decoder with explicit attention and convolution feedback.
/// The published legacy mapping names are validated as data; no Python is loaded.
pub fn import_lfm3_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let build = prepare(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let task = TaskOptions {
        context_limit: options.context_limit,
        ..TaskOptions::default()
    };
    let mut model = build(&source, task, options.graph_limits)?;
    let (component, weights) = bind_component(
        "lfm3_text",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = component.into_parts();
    Ok(ImportedCheckpoint { model, weights })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyMap {
    #[serde(rename = "AutoConfig")]
    config: String,
    #[serde(rename = "AutoModel")]
    model: String,
    #[serde(rename = "AutoModelForCausalLM")]
    causal: String,
}

impl LegacyMap {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.config == "configuration_lfm3.Lfm3Config"
                && self.model == "modeling_lfm3.Lfm3Model"
                && self.causal == "modeling_lfm3.Lfm3ForCausalLM",
            "LFM3 auto_map does not match the published LFM3 metadata; use the original checkpoint, not a custom Python architecture"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Conv,
    FullAttention,
    SlidingAttention,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeByAttention {
    full_attention: Option<Rope>,
    sliding_attention: Option<Rope>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    auto_map: Option<LegacyMap>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    max_position_embeddings: usize,
    vocab_size: usize,
    layer_types: Vec<Kind>,
    sliding_window: Option<usize>,
    #[serde(rename = "conv_L_cache")]
    conv_l_cache: Option<usize>,
    conv_bias: Option<bool>,
    attention_bias: Option<bool>,
    use_attention_gate: Option<bool>,
    use_sandwich_norm: Option<bool>,
    #[serde(alias = "rms_norm_eps")]
    norm_eps: Option<f32>,
    #[serde(alias = "rope_scaling")]
    rope_parameters: Option<RopeByAttention>,
    tie_word_embeddings: Option<bool>,
    use_cache: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
}

struct Geometry {
    head: usize,
    query: usize,
    kv: usize,
    convolution: usize,
    epsilon: f32,
    kernel: usize,
    full: Option<Rotary>,
    local: Option<(Rotary, SlidingWindowMask)>,
}

fn extent(role: &str, dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| format!("LFM3 {role} {dims:?} needs a positive Int64 product; restore the original decoder geometry"))
}

impl Config {
    fn rotary(&self, head: usize, local: bool) -> Result<Rotary> {
        let declared = self
            .rope_parameters
            .as_ref()
            .map(|p| {
                if local {
                    &p.sliding_attention
                } else {
                    &p.full_attention
                }
            })
            .map(|r| {
                r.as_ref().with_context(|| {
                    format!(
                        "LFM3 rope_parameters lacks the original {}_attention entry",
                        if local { "sliding" } else { "full" }
                    )
                })
            })
            .transpose()?;
        let kind = declared
            .and_then(|r| r.rope_type.as_deref())
            .unwrap_or(if local { "default" } else { "proportional" });
        let theta =
            declared
                .and_then(|r| r.rope_theta)
                .unwrap_or(if local { 10_000. } else { 1_000_000. });
        let fraction = declared.and_then(|r| r.partial_rotary_factor).unwrap_or(
            if !local && kind == "proportional" {
                0.5
            } else {
                1.
            },
        );
        let factor = declared.and_then(|r| r.factor).unwrap_or(1.);
        match kind {
            "proportional" => Ok(Rotary::new_proportional(head, theta, factor, fraction)?),
            "default" if factor == 1. && fraction == 1. => Ok(Rotary::new(
                head,
                theta,
                1.,
                RotaryLayout::SplitHalves,
                None,
                1.,
            )?),
            "default" if factor == 1. && self.auto_map.is_some() => {
                // The published pre-upstream config spells zero-tail full-head RoPE "default".
                Ok(Rotary::new_proportional(head, theta, 1., fraction)?)
            }
            _ => anyhow::bail!(
                "unsupported LFM3 RoPE type={kind:?}, factor={factor}, partial_rotary_factor={fraction}; use original default or proportional RoPE"
            ),
        }
    }

    fn geometry(&self) -> Result<Geometry> {
        ensure!(
            self.model_type == MODEL && self.architectures.as_deref().is_none_or(|a| a == [CLASS]),
            "LFM3 requires model_type={MODEL} and {CLASS}, got {:?} {:?}; supply the original text checkpoint",
            self.model_type,
            self.architectures
        );
        if let Some(map) = self.auto_map.as_ref() {
            map.validate()?;
        }
        ensure!(
            self.use_cache != Some(false),
            "LFM3 causal import requires recurrent feedback; use a checkpoint with use_cache enabled"
        );
        ensure!(
            self.layer_types.len() == self.num_hidden_layers
                && (1..=512).contains(&self.num_hidden_layers),
            "LFM3 layer_types must declare exactly num_hidden_layers={} entries in 1..=512; restore the original schedule",
            self.num_hidden_layers
        );
        for (role, n) in [
            ("hidden_size", self.hidden_size),
            ("vocab_size", self.vocab_size),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            extent(role, &[n])?;
        }
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads),
            "LFM3 positive num_attention_heads={} must divide into num_key_value_heads={} groups; restore the declared head geometry",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        let head = self.head_dim.unwrap_or(128);
        ensure!(
            head.is_multiple_of(2),
            "LFM3 head_dim={head} must be a positive even width"
        );
        let query = extent("query width", &[self.num_attention_heads, head])?;
        let kv = extent("KV width", &[self.num_key_value_heads, head])?;
        let convolution = extent("short-convolution projection", &[3, self.hidden_size])?;
        let kernel = extent("conv_L_cache", &[self.conv_l_cache.unwrap_or(7)])?;
        let epsilon = self.norm_eps.unwrap_or(1e-5);
        ensure!(
            epsilon.is_finite() && epsilon > 0.,
            "invalid LFM3 norm_eps={epsilon}; restore the original positive epsilon"
        );
        let full = self
            .layer_types
            .contains(&Kind::FullAttention)
            .then(|| self.rotary(head, false))
            .transpose()?;
        let local = self
            .layer_types
            .contains(&Kind::SlidingAttention)
            .then(|| {
                Ok::<_, anyhow::Error>((
                    self.rotary(head, true)?,
                    SlidingWindowMask::new(self.sliding_window.unwrap_or(256))?,
                ))
            })
            .transpose()?;
        Ok(Geometry {
            head,
            query,
            kv,
            convolution,
            epsilon,
            kernel,
            full,
            local,
        })
    }
}

struct Bindings<'a> {
    roles: Roles<'a>,
    sources: Vec<TensorBinding>,
}

impl Bindings<'_> {
    fn parameter(&mut self, key: &str, dims: &[usize]) -> Result<Parameter> {
        let parameter = self.roles.take_parameter(key, dims)?;
        self.sources.push(parameter.binding().clone());
        Ok(parameter)
    }

    fn linear(&mut self, stem: &str, out: usize, input: usize, bias: bool) -> Result<Linear> {
        let weight = self.parameter(&format!("{stem}.weight"), &[out, input])?;
        let bias = bias
            .then(|| self.parameter(&format!("{stem}.bias"), &[out]))
            .transpose()?;
        Ok(Linear::new(weight, bias, DataType::Float32)?)
    }

    fn norm(&mut self, stem: &str, width: usize, epsilon: f32) -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            self.parameter(&format!("{stem}.weight"), &[width])?,
            epsilon,
            DataType::Float32,
        )?)
    }
}

fn bind(
    source: &AdmittedSafeTensors,
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
) -> Result<Lfm3> {
    ensure!(
        source.tensors().count() <= 16_384,
        "LFM3 exceeds the 16384-tensor admission limit; supply the original text checkpoint"
    );
    let mut b = Bindings {
        roles: Roles::new(source, EMBEDDING, dtype)?,
        sources: Vec::new(),
    };
    let (hidden, vocab) = (c.hidden_size, c.vocab_size);
    let embedding = b.parameter(EMBEDDING, &[vocab, hidden])?;
    let output = if c.tie_word_embeddings.unwrap_or(true) {
        check_alias(
            &mut b.roles,
            source,
            HEAD,
            EMBEDDING,
            [vocab, hidden],
            CLASS,
        )?;
        Linear::new(embedding.clone(), None, DataType::Float32)?
    } else {
        b.linear("lm_head", vocab, hidden, false)?
    };
    let final_norm = b.norm("model.embedding_norm", hidden, g.epsilon)?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for (i, &kind) in c.layer_types.iter().enumerate() {
        let key = |role| format!("model.layers.{i}.{role}");
        let mixer = match kind {
            Kind::Conv => {
                let with_bias = c.conv_bias.unwrap_or(false);
                let kernel = b.parameter(&key("conv.conv.weight"), &[hidden, 1, g.kernel])?;
                let bias = with_bias
                    .then(|| b.parameter(&key("conv.conv.bias"), &[hidden]))
                    .transpose()?;
                Mixer::ShortConv(ShortConv {
                    input: b.linear(&key("conv.in_proj"), g.convolution, hidden, with_bias)?,
                    conv: CausalDepthwiseConv::new(
                        kernel,
                        bias,
                        DataType::Float32,
                        ShortConvActivation::None,
                        1,
                    )?,
                    out: b.linear(&key("conv.out_proj"), hidden, hidden, with_bias)?,
                })
            }
            Kind::FullAttention | Kind::SlidingAttention => {
                let (rotary, window) = if kind == Kind::SlidingAttention {
                    let (rotary, window) = g
                        .local
                        .as_ref()
                        .context("missing LFM3 sliding rotary geometry")?;
                    (rotary, Some(window.clone()))
                } else {
                    (
                        g.full
                            .as_ref()
                            .context("missing LFM3 full rotary geometry")?,
                        None,
                    )
                };
                let has_bias = c.attention_bias.unwrap_or(false);
                let gate = if c.use_attention_gate.unwrap_or(true) {
                    let canonical = key("self_attn.g_proj");
                    let legacy = key("self_attn.gate_proj");
                    let mut stems =
                        [canonical.as_str(), legacy.as_str()]
                            .into_iter()
                            .filter(|stem| {
                                b.roles
                                    .source
                                    .contains_key(format!("{stem}.weight").as_str())
                            });
                    let (Some(stem), None) = (stems.next(), stems.next()) else {
                        anyhow::bail!(
                            "LFM3 layer {i} needs exactly one original attention gate ({canonical}.weight or {legacy}.weight)"
                        );
                    };
                    Some(b.linear(stem, c.num_attention_heads, hidden, false)?)
                } else {
                    None
                };
                Mixer::Attention(Box::new(Attention {
                    qkv: Projection3::separate(
                        b.linear(&key("self_attn.q_proj"), g.query, hidden, has_bias)?,
                        b.linear(&key("self_attn.k_proj"), g.kv, hidden, has_bias)?,
                        b.linear(&key("self_attn.v_proj"), g.kv, hidden, has_bias)?,
                    )?,
                    q_norm: b.norm(&key("self_attn.q_norm"), g.head, g.epsilon)?,
                    k_norm: b.norm(&key("self_attn.k_norm"), g.head, g.epsilon)?,
                    rotary: rotary.clone(),
                    gate,
                    out: b.linear(&key("self_attn.o_proj"), hidden, g.query, has_bias)?,
                    heads: c.num_attention_heads,
                    kv_heads: c.num_key_value_heads,
                    head_width: g.head,
                    window,
                }))
            }
        };
        let ff = c.intermediate_size;
        let ffn = GatedMlp::new(
            ProjectionPair::separate(
                b.linear(&key("feed_forward.w1"), ff, hidden, false)?,
                b.linear(&key("feed_forward.w3"), ff, hidden, false)?,
            )?,
            b.linear(&key("feed_forward.w2"), hidden, ff, false)?,
            Activation::Silu,
        )?;
        let sandwich = c
            .use_sandwich_norm
            .unwrap_or(true)
            .then(|| -> Result<_> {
                Ok((
                    b.norm(&key("post_operator_norm"), hidden, g.epsilon)?,
                    b.norm(&key("post_ffn_norm"), hidden, g.epsilon)?,
                ))
            })
            .transpose()?;
        layers.push(Layer {
            pre_mixer: b.norm(&key("operator_norm"), hidden, g.epsilon)?,
            pre_ffn: b.norm(&key("ffn_norm"), hidden, g.epsilon)?,
            sandwich,
            mixer,
            ffn,
        });
    }
    ensure!(
        b.roles.source.is_empty(),
        "unexpected LFM3 tensor {:?}; restore the original decoder weights and layer schedule",
        b.roles.source.keys().next()
    );
    Ok(Lfm3::new(Lfm3Definition {
        hidden,
        vocab,
        context: c.max_position_embeddings,
        embedding,
        output,
        final_norm,
        layers,
        rotary_factors: None,
        sources: b.sources,
    })?)
}

fn prepare(bytes: &[u8]) -> Result<PreparedComponentDecoder> {
    let c: Config = serde_json::from_slice(bytes).context("read original LFM3 text config.json")?;
    let g = c.geometry()?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    Ok(Box::new(move |source, task, limits| {
        bind(source, c, g, dtype)?.build_with_logits_indices(task, limits, None, false)
            .context("build the standard ONNX LFM3 decoder with local/full attention and short-convolution feedback")
    }))
}
