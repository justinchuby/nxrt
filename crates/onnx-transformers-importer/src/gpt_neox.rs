use crate::{
    DecoderDefinition, Roles, affine_decoder::omit_legacy_attention_buffers,
    config::declared_dtype, resolver::PreparedDecoder,
};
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

const EMBEDDING: &str = "gpt_neox.embed_in.weight";
const HEAD: &str = "embed_out.weight";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    max_position_embeddings: usize,
    vocab_size: usize,
    layer_norm_eps: f32,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    use_parallel_residual: Option<bool>,
    tie_word_embeddings: Option<bool>,
    rotary_pct: Option<f64>,
    rotary_emb_base: Option<f64>,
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
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "is_decoder")]
    _is_decoder: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

struct Geometry {
    head_width: usize,
    rotary_width: usize,
    rotary_base: f64,
    fused_width: usize,
    activation: Activation,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let mut config: Config = serde_json::from_slice(bytes)
        .context("read GPT-NeoX config.json; supply the original data-only GPTNeoXForCausalLM config with default RoPE")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["GPTNeoXForCausalLM"]),
        "GPT-NeoX causal import requires GPTNeoXForCausalLM, got {:?}",
        config.architectures
    );
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_attention_heads", config.num_attention_heads),
        ("num_hidden_layers", config.num_hidden_layers),
        ("max_position_embeddings", config.max_position_embeddings),
        ("vocab_size", config.vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "GPT-NeoX {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "GPT-NeoX num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "GPT-NeoX hidden_size={} must divide evenly across num_attention_heads={}; restore the original MHA dimensions",
        config.hidden_size,
        config.num_attention_heads
    );
    ensure!(
        config.layer_norm_eps.is_finite() && config.layer_norm_eps > 0.,
        "GPT-NeoX layer_norm_eps={} must be finite and positive; restore the original epsilon",
        config.layer_norm_eps
    );
    let fused_width = config
        .hidden_size
        .checked_mul(3)
        .filter(|&n| i64::try_from(n).is_ok())
        .context(
            "GPT-NeoX 3*hidden_size exceeds ONNX Int64; restore the original fused QKV dimensions",
        )?;
    let head_width = config.hidden_size / config.num_attention_heads;
    let rope = config.rope_parameters.take().unwrap_or_default();
    ensure!(
        rope.rope_type
            .as_deref()
            .is_none_or(|kind| kind == "default"),
        "GPT-NeoX rope_type={:?} is unsupported; supply the original default RoPE configuration",
        rope.rope_type
    );
    let resolve = |legacy: Option<f64>, modern: Option<f64>, name: &str, default| {
        ensure!(
            legacy.zip(modern).is_none_or(|(a, b)| a == b),
            "GPT-NeoX legacy and nested {name} disagree ({legacy:?} vs {modern:?}); restore the original RoPE declaration"
        );
        Ok(modern.or(legacy).unwrap_or(default))
    };
    let rotary_base = resolve(
        config.rotary_emb_base,
        rope.rope_theta,
        "RoPE base",
        10_000.,
    )?;
    ensure!(
        rotary_base.is_finite() && rotary_base > 0.,
        "GPT-NeoX RoPE base={rotary_base} must be finite and positive; restore rotary_emb_base or rope_theta"
    );
    let fraction = resolve(
        config.rotary_pct,
        rope.partial_rotary_factor,
        "rotary fraction",
        0.25,
    )?;
    ensure!(
        fraction.is_finite() && fraction > 0. && fraction <= 1.,
        "GPT-NeoX rotary fraction={fraction} must be in (0, 1]; restore rotary_pct or partial_rotary_factor"
    );
    let rotary_width = (head_width as f64 * fraction) as usize;
    ensure!(
        rotary_width > 0 && rotary_width <= head_width && rotary_width.is_multiple_of(2),
        "GPT-NeoX rotary prefix {rotary_width} from fraction {fraction} and head width {head_width} must be positive, even, and fit in the head"
    );
    let activation = match config.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "GPT-NeoX hidden_act={other:?} is unsupported; supply a GELU or ReLU checkpoint"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    let geometry = Geometry {
        head_width,
        rotary_width,
        rotary_base,
        fused_width,
        activation,
    };
    Ok(Box::new(move |source| {
        definition(config, geometry, dtype, source)
    }))
}

fn definition(
    config: Config,
    geometry: Geometry,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "GPT-NeoX checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let heads = config.num_attention_heads;
    let inner = config.intermediate_size;
    let mut roles = Roles::new(source, EMBEDDING, dtype)?;
    let embedding = roles.take(EMBEDDING, &[vocab, hidden])?;
    let head = if config.tie_word_embeddings.unwrap_or(false) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(EMBEDDING),
                "GPT-NeoX tied {HEAD} differs from {EMBEDDING}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        embedding.clone()
    } else {
        roles.take(HEAD, &[vocab, hidden])?
    };
    let residual = if config.use_parallel_residual.unwrap_or(true) {
        ResidualKind::ParallelDualNorm
    } else {
        ResidualKind::Sequential
    };
    let bias = config.attention_bias.unwrap_or(true);
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let stem = format!("gpt_neox.layers.{i}");
        let attention = format!("{stem}.attention");
        omit_legacy_attention_buffers(&mut roles, &attention, config.max_position_embeddings)?;
        let inv_freq = format!("{attention}.rotary_emb.inv_freq");
        if let Some(tensor) = roles.source.remove(inv_freq.as_str()) {
            // Current NeoX reconstructs the frequencies from config, not the old per-layer buffer.
            ensure!(
                tensor.shape == [geometry.rotary_width / 2]
                    && matches!(
                        tensor.dtype,
                        DataType::Float16 | DataType::BFloat16 | DataType::Float32
                    ),
                "legacy {inv_freq} must be floating [rotary_width/2]; restore the original GPT-NeoX RoPE metadata"
            );
        }
        layers.push(DenseLayerDefinition {
            residual,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: Some(roles.affine_layer_norm(&format!("{stem}.input_layernorm"), hidden)?),
                post_norm: None,
                qkv: QkvWeights::Grouped {
                    projection: roles.linear(
                        &format!("{attention}.query_key_value"),
                        geometry.fused_width,
                        hidden,
                        bias,
                    )?,
                    groups: heads,
                    widths: [geometry.head_width; 3],
                    output_biases: Default::default(),
                },
                output: roles.linear(&format!("{attention}.dense"), hidden, hidden, bias)?,
                query_key_norm: QueryKeyNorm::None,
                mask: CausalMaskPolicy::AppendOrder { window: None },
                query_heads: heads,
                kv_heads: heads,
                rotary_width: Some(geometry.rotary_width),
                declared_key_width: Some(geometry.head_width),
                declared_value_width: Some(geometry.head_width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: roles.linear(&format!("{stem}.mlp.dense_h_to_4h"), inner, hidden, true)?,
                    down: roles.linear(
                        &format!("{stem}.mlp.dense_4h_to_h"),
                        hidden,
                        inner,
                        true,
                    )?,
                }),
                norm: Some(
                    roles.affine_layer_norm(&format!("{stem}.post_attention_layernorm"), hidden)?,
                ),
                post_norm: None,
                declared_width: Some(inner),
            },
        });
    }
    let output_norm = roles.affine_layer_norm("gpt_neox.final_layer_norm", hidden)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected GPT-NeoX tensor {name:?}; restore the original causal decoder layout"
        );
    }
    Ok(DecoderDefinition {
        model: DenseDefinition {
            attention_softcap: None,
            final_softcap: None,
            normalization: NormalizationKind::Layer,
            embedding_gain: 1.,
            residual_gain: 1.,
            logits_gain: 1.,
            activation: geometry.activation,
            hidden,
            max_sequence_length: config.max_position_embeddings,
            declared_input_vocab: Some(vocab),
            epsilon: config.layer_norm_eps,
            position: PositionEncoding::Rotary {
                base: geometry.rotary_base,
                scale: 1.,
                layout: RotaryLayout::SplitHalves,
                factors: RotaryFactors::None,
                cos_sin_scale: 1.,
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
