use crate::{DecoderDefinition, HEAD, Roles, config::declared_dtype, resolver::PreparedDecoder};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseWeights, FeedForwardWeights, FinishDefinition,
        NormalizationKind, PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind, RotaryFactors,
        RotaryLayout,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const EMBEDDING: &str = "transformer.word_embeddings.weight";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(alias = "n_embed")]
    hidden_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_kv_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    max_position_embeddings: Option<usize>,
    vocab_size: usize,
    ffn_hidden_size: Option<usize>,
    ff_factor: Option<usize>,
    layer_norm_epsilon: f32,
    activation: Option<String>,
    alibi: Option<bool>,
    new_decoder_architecture: Option<bool>,
    multi_query: Option<bool>,
    parallel_attn: Option<bool>,
    num_ln_in_parallel_attn: Option<usize>,
    apply_residual_connection_post_layernorm: Option<bool>,
    bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    rope_theta: Option<f64>,
    #[serde(alias = "rope_scaling")]
    rope_parameters: Option<Rope>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
}

struct Layout {
    residual: ResidualKind,
    kv_heads: usize,
    contiguous: bool,
}

impl Config {
    fn layout(&self) -> Result<Layout> {
        let heads = self.num_attention_heads;
        let modern = self.new_decoder_architecture.unwrap_or(false);
        let parallel = self.parallel_attn.unwrap_or(true);
        let norms = self
            .num_ln_in_parallel_attn
            .unwrap_or(if modern { 2 } else { 1 });
        ensure!(
            matches!(norms, 1 | 2),
            "Falcon num_ln_in_parallel_attn={norms} must be 1 or 2"
        );
        let residual = match (modern, parallel, norms) {
            (true, true, 2) => ResidualKind::ParallelDualNorm,
            (_, true, 1) => ResidualKind::ParallelSharedNorm,
            (false, false, 1) => ResidualKind::Sequential,
            _ => anyhow::bail!(
                "Falcon new_decoder_architecture={modern}, parallel_attn={parallel}, num_ln_in_parallel_attn={norms} disagree; supply a coherent original layer layout"
            ),
        };
        let contiguous = !modern && self.multi_query.unwrap_or(true);
        let kv_heads = if modern {
            self.num_kv_heads.unwrap_or(heads)
        } else if contiguous {
            1
        } else {
            ensure!(
                self.num_kv_heads.is_none_or(|kv| kv == heads),
                "legacy Falcon MHA requires num_kv_heads={heads}; use new_decoder_architecture for grouped-query weights"
            );
            heads
        };
        ensure!(
            kv_heads > 0
                && heads.is_multiple_of(kv_heads)
                && self
                    .num_key_value_heads
                    .is_none_or(|declared| declared == kv_heads),
            "Falcon KV head count {kv_heads} must divide num_attention_heads={heads} and agree with any serialized num_key_value_heads"
        );
        Ok(Layout {
            residual,
            kv_heads,
            contiguous,
        })
    }
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let config: Config = serde_json::from_slice(bytes)
        .context("read Falcon config.json; supply the original data-only FalconForCausalLM config with default RoPE")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["FalconForCausalLM"]),
        "Falcon causal import requires FalconForCausalLM, got {:?}",
        config.architectures
    );
    ensure!(
        config.apply_residual_connection_post_layernorm != Some(true),
        "Falcon apply_residual_connection_post_layernorm=true is unsupported; supply an original pre-normalized checkpoint"
    );
    let positions = config.max_position_embeddings.unwrap_or(2048);
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("num_attention_heads", config.num_attention_heads),
        ("num_hidden_layers", config.num_hidden_layers),
        ("max_position_embeddings", positions),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "Falcon {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "Falcon num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "Falcon hidden_size={} must divide evenly across num_attention_heads={}; restore the original attention dimensions",
        config.hidden_size,
        config.num_attention_heads
    );
    let head_width = config.hidden_size / config.num_attention_heads;
    ensure!(
        config.alibi == Some(true) || head_width.is_multiple_of(2),
        "Falcon rotary head width {head_width} must be even; restore the original rotary dimensions"
    );
    let factor_width = config
        .ff_factor
        .map(|factor| {
            config.hidden_size.checked_mul(factor).context(
                "Falcon hidden_size*ff_factor overflows; restore the original MLP dimensions",
            )
        })
        .transpose()?;
    ensure!(
        config
            .ffn_hidden_size
            .zip(factor_width)
            .is_none_or(|(a, b)| a == b),
        "Falcon ffn_hidden_size disagrees with hidden_size*ff_factor; restore the original MLP width"
    );
    let inner = config
        .ffn_hidden_size
        .or(factor_width)
        .or_else(|| config.hidden_size.checked_mul(4))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .context("Falcon ffn_hidden_size must be positive and fit ONNX Int64")?;
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "Falcon layer_norm_epsilon={} must be finite and positive; restore the original epsilon",
        config.layer_norm_epsilon
    );
    let nested_base = if let Some(rope) = &config.rope_parameters {
        ensure!(
            rope.rope_type
                .as_deref()
                .is_none_or(|kind| kind == "default"),
            "Falcon rope_type={:?} is unsupported; supply the original default RoPE configuration",
            rope.rope_type
        );
        rope.rope_theta
    } else {
        None
    };
    ensure!(
        config
            .rope_theta
            .zip(nested_base)
            .is_none_or(|(a, b)| a == b),
        "Falcon top-level and nested rope_theta disagree; restore the original base"
    );
    let base = nested_base.or(config.rope_theta).unwrap_or(10_000.);
    ensure!(
        base.is_finite() && base > 0.,
        "Falcon rope_theta={base} must be finite and positive"
    );
    let activation = match config.activation.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "Falcon activation={other:?} is unsupported; supply a GELU or ReLU checkpoint"
        ),
    };
    let layout = config.layout()?;
    let kv_width = layout.kv_heads * head_width;
    let fused_width = kv_width
        .checked_mul(2)
        .and_then(|n| config.hidden_size.checked_add(n))
        .filter(|&n| i64::try_from(n).is_ok())
        .context(
            "Falcon fused QKV width exceeds ONNX Int64; restore the original attention dimensions",
        )?;
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let profile = Profile {
        positions,
        inner,
        head_width,
        fused_width,
        base,
        activation,
        layout,
    };
    Ok(Box::new(move |source| {
        definition(config, profile, dtype, source)
    }))
}

struct Profile {
    positions: usize,
    inner: usize,
    head_width: usize,
    fused_width: usize,
    base: f64,
    activation: Activation,
    layout: Layout,
}

fn alibi_slopes(heads: usize, head_width: usize) -> Vec<f32> {
    let power = 1usize << heads.ilog2();
    let base = (-8. / power as f64).exp2() as f32;
    let extra_base = (-4. / power as f64).exp2() as f32;
    let scale = (head_width as f32).sqrt().recip();
    (1..=power)
        .map(|p| base.powf(p as f32) * scale)
        .chain((0..heads - power).map(|p| extra_base.powf((p * 2 + 1) as f32) * scale))
        .collect()
}

fn definition(
    config: Config,
    profile: Profile,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "Falcon checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let heads = config.num_attention_heads;
    let kv_heads = profile.layout.kv_heads;
    let mut roles = Roles::new(source, EMBEDDING, dtype)?;
    let embedding = roles.take(EMBEDDING, &[vocab, hidden])?;
    let slopes = config
        .alibi
        .unwrap_or(false)
        .then(|| alibi_slopes(heads, profile.head_width));
    let head = if config.tie_word_embeddings.unwrap_or(true) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(EMBEDDING),
                "Falcon tied {HEAD} differs from {EMBEDDING}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        embedding.clone()
    } else {
        roles.take(HEAD, &[vocab, hidden])?
    };
    let (attn_norm, ff_norm) = match profile.layout.residual {
        ResidualKind::ParallelDualNorm => ("ln_attn", Some("ln_mlp")),
        ResidualKind::ParallelSharedNorm => ("input_layernorm", None),
        ResidualKind::Sequential => ("input_layernorm", Some("post_attention_layernorm")),
    };
    let bias = config.bias.unwrap_or(false);
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let stem = format!("transformer.h.{i}");
        let attention = format!("{stem}.self_attention");
        let projection = roles.linear(
            &format!("{attention}.query_key_value"),
            profile.fused_width,
            hidden,
            bias,
        )?;
        let width = profile.head_width;
        let qkv = if profile.layout.contiguous {
            QkvWeights::Fused {
                projection,
                widths: [hidden, width, width],
                output_biases: None,
            }
        } else {
            QkvWeights::Grouped {
                projection,
                groups: kv_heads,
                widths: [hidden / kv_heads, width, width],
            }
        };
        layers.push(DenseLayerDefinition {
            residual: profile.layout.residual,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: Some(roles.affine_layer_norm(&format!("{stem}.{attn_norm}"), hidden)?),
                post_norm: None,
                qkv,
                output: roles.linear(&format!("{attention}.dense"), hidden, hidden, bias)?,
                query_key_norm: QueryKeyNorm::None,
                mask: match &slopes {
                    Some(slopes) => CausalMaskPolicy::AppendLinearBias {
                        slopes: slopes.clone(),
                    },
                    None => CausalMaskPolicy::AppendOrder { window: None },
                },
                query_heads: heads,
                kv_heads,
                rotary_width: None,
                declared_key_width: Some(width),
                declared_value_width: Some(width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: roles.linear(
                        &format!("{stem}.mlp.dense_h_to_4h"),
                        profile.inner,
                        hidden,
                        bias,
                    )?,
                    down: roles.linear(
                        &format!("{stem}.mlp.dense_4h_to_h"),
                        hidden,
                        profile.inner,
                        bias,
                    )?,
                }),
                norm: ff_norm
                    .map(|norm| roles.affine_layer_norm(&format!("{stem}.{norm}"), hidden))
                    .transpose()?,
                post_norm: None,
                declared_width: Some(profile.inner),
            },
        });
    }
    let output_norm = roles.affine_layer_norm("transformer.ln_f", hidden)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!("unexpected Falcon tensor {name:?}; restore the original decoder layout");
    }
    Ok(DecoderDefinition {
        model: DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: profile.activation,
            hidden,
            max_sequence_length: profile.positions,
            declared_input_vocab: Some(vocab),
            epsilon: config.layer_norm_epsilon,
            position: if slopes.is_some() {
                PositionEncoding::None
            } else {
                PositionEncoding::Rotary {
                    base: profile.base,
                    scale: 1.,
                    layout: RotaryLayout::SplitHalves,
                    factors: RotaryFactors::None,
                    cos_sin_scale: 1.,
                }
            },
            attention_scale: None,
            weights: DenseWeights {
                embedding,
                output_norm,
                output: LinearWeights {
                    weight: head,
                    bias: None,
                    scale: None,
                },
            },
            layers,
            tensors: roles.bindings,
        },
        attention_extensions: BTreeMap::new(),
        model_extensions: Default::default(),
    })
}
