//! Text-only Qwen3_5ForCausalLM from Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
//! The decoder contract is unpadded batch-one token IDs with scalar text
//! positions and typed feedback. Admit FP32 only until the source's narrow
//! projection, convolution, gate and attention rounding is represented.
use crate::{
    EMBEDDING, HEAD, Roles, config::declared_dtype, family_registry::FamilyRegistration,
    resolver::PreparedComponentDecoder,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        dense::{FeedForwardWeights, GateUpWeights, RotaryLayout},
        sequential_hybrid::{
            AttentionDefinition, AttentionProjection, Definition, DeltaWeights, FfnDefinition,
            HeadNormalization, LayerDefinition, MixerDefinition, SourcePair,
            text_hybrid_delta_decoder,
        },
    },
    nn::{
        Activation, GatedDeltaConfig, GatedDeltaMixerConfig, GatedDeltaOutputGate, ValueHeadLayout,
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::num::NonZeroUsize;

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("qwen3_5")
    .with_component_decoder(prepare)
    .with_explicit_component(crate::vision::qwen4_vision::ENTRY_35);
// The pinned Qwen3_5TextConfig serializes this identity.
pub(crate) const TEXT_REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("qwen3_5_text").with_component_decoder(prepare);

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Layer {
    LinearAttention,
    FullAttention,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: Option<String>,
    #[serde(rename = "type")]
    legacy_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    mrope_section: Option<[usize; 3]>,
    #[serde(rename = "mrope_interleaved")]
    _mrope_interleaved: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    max_position_embeddings: usize,
    rms_norm_eps: Option<f32>,
    hidden_act: Option<String>,
    layer_types: Option<Vec<Layer>>,
    full_attention_interval: Option<usize>,
    attention_bias: Option<bool>,
    // Dropout and initialization affect training only.
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<f64>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<f64>,
    attn_output_gate: Option<bool>,
    tie_word_embeddings: Option<bool>,
    use_cache: Option<bool>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    mamba_ssm_dtype: Option<String>,
    mlp_only_layers: Option<Vec<usize>>,
    mtp_num_hidden_layers: Option<usize>,
    mtp_use_dedicated_embeddings: Option<bool>,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<Rope>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<String>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<u64>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<u64>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
}

struct Geometry {
    layers: Vec<Layer>,
    head: usize,
    query: usize,
    query_gate: usize,
    kv: usize,
    rotary_width: usize,
    rotary_base: f64,
    epsilon: f32,
    conv_kernel: usize,
    conv_channels: usize,
    delta_value: usize,
    delta: GatedDeltaMixerConfig,
}

fn extent(name: &str, value: Option<usize>) -> Result<usize> {
    value
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .with_context(|| {
            format!("Qwen3_5 {name} must be a positive INT64 extent; check config.json")
        })
}

impl Config {
    fn geometry(&mut self) -> Result<Geometry> {
        ensure!(
            matches!(self.model_type.as_str(), "qwen3_5" | "qwen3_5_text")
                && self.architectures.as_slice() == ["Qwen3_5ForCausalLM"],
            "Qwen3_5 requires a flat Qwen3_5ForCausalLM text config; vision and conditional generation are not supported"
        );
        ensure!(
            self.mtp_num_hidden_layers.unwrap_or(0) == 0
                && !self.mtp_use_dedicated_embeddings.unwrap_or(false),
            "Qwen3_5 speculative/MTP heads are unsupported; use a checkpoint without MTP"
        );
        ensure!(
            self.hidden_act.as_deref().unwrap_or("silu") == "silu"
                && self.attn_output_gate.unwrap_or(true)
                && self.mlp_only_layers.as_ref().is_none_or(Vec::is_empty),
            "Qwen3_5 requires SiLU, the source headwise attention gate, and a mixer at every layer"
        );
        ensure!(
            self.use_cache.unwrap_or(true)
                && self.mamba_ssm_dtype.as_deref().unwrap_or("float32") == "float32",
            "Qwen3_5 requires use_cache=true and a float32 recurrent state"
        );
        ensure!(
            declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?
                == Some(DataType::Float32),
            "Qwen3_5 requires explicitly declared float32 storage for source-precision execution; BF16/F16 projection, gate and convolution rounding are not implemented"
        );
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            extent(name, Some(value))?;
        }
        let count = self.num_hidden_layers;
        ensure!(
            (1..=512).contains(&count),
            "Qwen3_5 num_hidden_layers must be in 1..=512, got {count}"
        );
        let layers = match self.layer_types.take() {
            Some(layers) => {
                ensure!(
                    layers.len() == count,
                    "Qwen3_5 layer_types has {} entries; num_hidden_layers is {count}",
                    layers.len()
                );
                layers
            }
            None => {
                let interval = self.full_attention_interval.unwrap_or(4);
                ensure!(
                    interval > 0,
                    "Qwen3_5 full_attention_interval must be positive"
                );
                (1..=count)
                    .map(|i| {
                        if i % interval == 0 {
                            Layer::FullAttention
                        } else {
                            Layer::LinearAttention
                        }
                    })
                    .collect()
            }
        };
        ensure!(
            layers.contains(&Layer::FullAttention) && layers.contains(&Layer::LinearAttention),
            "Qwen3_5 requires a hybrid layer_types schedule with both linear_attention and full_attention"
        );

        let heads = extent("num_attention_heads", Some(self.num_attention_heads))?;
        let kv_heads = extent("num_key_value_heads", Some(self.num_key_value_heads))?;
        let head = extent("head_dim", Some(self.head_dim.unwrap_or(256)))?;
        ensure!(
            heads.is_multiple_of(kv_heads),
            "Qwen3_5 num_attention_heads must be divisible by num_key_value_heads"
        );
        let query = extent("query width", heads.checked_mul(head))?;
        let query_gate = extent("headwise query/gate packed width", query.checked_mul(2))?;
        let kv = extent("KV width", kv_heads.checked_mul(head))?;

        // The text port broadcasts the same positions across all three rotary axes.
        // Thus recomposition leaves the frequency values unchanged for any section sizes.
        ensure!(
            self.rope_scaling.is_none() || self.rope_parameters.is_none(),
            "Qwen3_5 has both rope_parameters and legacy rope_scaling; supply one unambiguous default RoPE declaration"
        );
        let rope = self
            .rope_scaling
            .take()
            .or(self.rope_parameters.take())
            .unwrap_or_default();
        ensure!(
            rope.rope_type
                .or(rope.legacy_type)
                .as_deref()
                .unwrap_or("default")
                == "default",
            "Qwen3_5 supports only default, unscaled text RoPE"
        );
        ensure!(
            rope.mrope_section.is_none_or(|sections| {
                sections.into_iter().all(|n| n <= (i64::MAX as usize) / 3)
            }),
            "Qwen3_5 mrope_section extents must fit the source stride-three slices"
        );
        let rotary_base = rope.rope_theta.or(self.rope_theta).unwrap_or(10_000.);
        let fraction = rope
            .partial_rotary_factor
            .or(self.partial_rotary_factor)
            .unwrap_or(0.25);
        ensure!(
            rotary_base.is_finite() && rotary_base > 0. && fraction > 0. && fraction <= 1.,
            "Qwen3_5 rope_theta must be finite and positive and partial_rotary_factor must be in (0,1]"
        );
        let rotary_width = ((head as f64) * fraction) as usize;
        ensure!(
            rotary_width > 0 && rotary_width.is_multiple_of(2),
            "Qwen3_5 head_dim times partial_rotary_factor must truncate to a positive even rotary width"
        );

        let epsilon = self.rms_norm_eps.unwrap_or(1e-6);
        ensure!(
            epsilon.is_finite() && epsilon > 0.,
            "Qwen3_5 rms_norm_eps must be finite and positive"
        );
        let key_heads = extent(
            "linear_num_key_heads",
            Some(self.linear_num_key_heads.unwrap_or(16)),
        )?;
        let value_heads = extent(
            "linear_num_value_heads",
            Some(self.linear_num_value_heads.unwrap_or(32)),
        )?;
        let key_width = extent(
            "linear_key_head_dim",
            Some(self.linear_key_head_dim.unwrap_or(128)),
        )?;
        let value_width = extent(
            "linear_value_head_dim",
            Some(self.linear_value_head_dim.unwrap_or(128)),
        )?;
        ensure!(
            value_heads.is_multiple_of(key_heads),
            "Qwen3_5 linear_num_value_heads must be divisible by linear_num_key_heads"
        );
        let conv_kernel = extent(
            "linear_conv_kernel_dim",
            Some(self.linear_conv_kernel_dim.unwrap_or(4)),
        )?;
        ensure!(
            conv_kernel >= 2,
            "Qwen3_5 linear_conv_kernel_dim must be at least 2 for the typed convolution feedback"
        );
        let delta_key = extent("linear key width", key_heads.checked_mul(key_width))?;
        let delta_value = extent("linear value width", value_heads.checked_mul(value_width))?;
        let conv_channels = extent(
            "linear QKV convolution width",
            delta_key
                .checked_mul(2)
                .and_then(|n| n.checked_add(delta_value)),
        )?;
        let delta = GatedDeltaMixerConfig {
            hidden: self.hidden_size,
            core: GatedDeltaConfig {
                key_heads,
                value_heads,
                key_width,
                value_width,
                l2_epsilon: 1e-6,
                query_scale: (key_width as f64).sqrt().recip() as f32,
                trajectory: false,
            },
            dtype: DataType::Float32,
            norm_epsilon: epsilon,
            output_gate: GatedDeltaOutputGate::Silu,
            stored_value_layout: ValueHeadLayout::Grouped,
            output_value_layout: ValueHeadLayout::Grouped,
        };
        Ok(Geometry {
            layers,
            head,
            query,
            query_gate,
            kv,
            rotary_width,
            rotary_base,
            epsilon,
            conv_kernel,
            conv_channels,
            delta_value,
            delta,
        })
    }
}

pub(crate) fn prepare(
    bytes: &[u8],
    _context: Option<NonZeroUsize>,
) -> Result<PreparedComponentDecoder> {
    let mut config: Config = serde_json::from_slice(bytes)
        .context("read flat Qwen3_5ForCausalLM config.json; vision, speculative heads and unknown options are unsupported")?;
    let g = config.geometry()?;
    Ok(Box::new(move |source, task, limits| {
        let definition = bind(config, g, source)?;
        Ok(text_hybrid_delta_decoder::resolve(
            definition,
            1.,
            512,
            16_384,
            limits.max_inline_bytes,
        )?
        .build(task, limits)?)
    }))
}

fn bind(config: Config, g: Geometry, source: &AdmittedSafeTensors) -> Result<Definition> {
    for (name, _) in source.tensors() {
        ensure!(
            !name.starts_with("mtp.") && !name.starts_with("model.mtp."),
            "Qwen3_5 speculative/MTP tensor {name:?} is unsupported; supply a text checkpoint without a speculative head"
        );
        ensure!(
            !name.starts_with("visual.") && !name.starts_with("model.visual."),
            "Qwen3_5 vision tensor {name:?} is unsupported; supply only the original causal text weights"
        );
    }
    let mut roles = Roles::new(source, EMBEDDING, Some(DataType::Float32))?;
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let intermediate = config.intermediate_size;
    let embedding = roles.take(EMBEDDING, &[vocab, hidden])?;
    let output = if config.tie_word_embeddings.unwrap_or(false) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(EMBEDDING),
                "Qwen3_5 tie_word_embeddings=true but {HEAD} differs from {EMBEDDING}; restore the original tied weights"
            );
            roles.bindings.remove(HEAD);
        }
        LinearWeights {
            weight: embedding.clone(),
            bias: None,
            scale: None,
        }
    } else {
        roles
            .linear("lm_head", vocab, hidden, false)
            .context("Qwen3_5 tie_word_embeddings=false requires an independent lm_head.weight")?
    };
    let output_norm = roles.take("model.norm.weight", &[hidden])?;
    let mut layers = Vec::with_capacity(g.layers.len());
    for (index, kind) in g.layers.into_iter().enumerate() {
        let path = |role: &str| format!("model.layers.{index}.{role}");
        let weight = |role: &str| path(&format!("{role}.weight"));
        let mixer = match kind {
            Layer::FullAttention => {
                let biased = config.attention_bias.unwrap_or(false);
                MixerDefinition::Attention(AttentionDefinition {
                    projection: AttentionProjection::HeadwiseGate {
                        query: roles.linear(
                            &path("self_attn.q_proj"),
                            g.query_gate,
                            hidden,
                            biased,
                        )?,
                        key: roles.linear(&path("self_attn.k_proj"), g.kv, hidden, biased)?,
                        value: roles.linear(&path("self_attn.v_proj"), g.kv, hidden, biased)?,
                    },
                    head_norm: HeadNormalization::Rms {
                        query: roles.take(&weight("self_attn.q_norm"), &[g.head])?,
                        key: roles.take(&weight("self_attn.k_norm"), &[g.head])?,
                    },
                    output: roles.linear(&path("self_attn.o_proj"), hidden, g.query, biased)?,
                    query_heads: config.num_attention_heads,
                    kv_heads: config.num_key_value_heads,
                    head_width: g.head,
                    rotary_width: g.rotary_width,
                    rotary_base: g.rotary_base,
                    rotary_scale: 1.,
                    rotary_layout: RotaryLayout::SplitHalves,
                })
            }
            Layer::LinearAttention => {
                let heads = g.delta.core.value_heads;
                let weights = DeltaWeights {
                    qkv_gate: SourcePair::Separate {
                        first: roles.take(
                            &weight("linear_attn.in_proj_qkv"),
                            &[g.conv_channels, hidden],
                        )?,
                        second: roles
                            .take(&weight("linear_attn.in_proj_z"), &[g.delta_value, hidden])?,
                    },
                    beta_alpha: SourcePair::Separate {
                        first: roles.take(&weight("linear_attn.in_proj_b"), &[heads, hidden])?,
                        second: roles.take(&weight("linear_attn.in_proj_a"), &[heads, hidden])?,
                    },
                    convolution: roles.take(
                        &weight("linear_attn.conv1d"),
                        &[g.conv_channels, 1, g.conv_kernel],
                    )?,
                    decay: roles.take(&path("linear_attn.A_log"), &[heads])?,
                    dt_bias: roles.take(&path("linear_attn.dt_bias"), &[heads])?,
                    norm: roles.take(&weight("linear_attn.norm"), &[g.delta.core.value_width])?,
                    output: roles
                        .take(&weight("linear_attn.out_proj"), &[hidden, g.delta_value])?,
                };
                MixerDefinition::GatedDelta {
                    config: g.delta,
                    weights,
                }
            }
        };
        layers.push(LayerDefinition {
            mixer_norm: roles.take(&weight("input_layernorm"), &[hidden])?,
            ffn_norm: roles.take(&weight("post_attention_layernorm"), &[hidden])?,
            mixer,
            ffn: FfnDefinition::Dense(FeedForwardWeights::Gated {
                gate_up: GateUpWeights::Separate {
                    gate: roles.linear(&path("mlp.gate_proj"), intermediate, hidden, false)?,
                    up: roles.linear(&path("mlp.up_proj"), intermediate, hidden, false)?,
                },
                down: roles.linear(&path("mlp.down_proj"), hidden, intermediate, false)?,
            }),
            declared_ffn: Some(intermediate),
        });
    }
    ensure!(
        roles.source.is_empty(),
        "unexpected Qwen3_5 original SafeTensors key {:?}; use the declared text layer schedule and bias geometry without extra components",
        roles.source.keys().next()
    );
    Ok(Definition {
        hidden,
        context: config.max_position_embeddings,
        input_vocab: Some(vocab),
        epsilon: g.epsilon,
        activation: Activation::Silu,
        embedding,
        output_norm,
        output,
        layers,
        tensors: roles.bindings,
    })
}
