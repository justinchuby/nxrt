use crate::{DecoderDefinition, HEAD, Roles, config::declared_dtype, resolver::PreparedDecoder};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseModelExtensions, DenseWeights, EmbeddingNormalization,
        FeedForwardWeights, FinishDefinition, NormalizationKind, PositionEncoding, QkvWeights,
        QueryKeyNorm, ResidualKind,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, num::NonZeroUsize};

const EMBEDDING: &str = "word_embeddings.weight";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: Option<usize>,
    n_embed: Option<usize>,
    #[serde(alias = "num_attention_heads")]
    n_head: usize,
    #[serde(alias = "num_hidden_layers")]
    n_layer: usize,
    vocab_size: usize,
    n_inner: Option<usize>,
    #[serde(default = "layer_norm_epsilon")]
    layer_norm_epsilon: f32,
    apply_residual_connection_post_layernorm: Option<bool>,
    attention_softmax_in_fp32: Option<bool>,
    pretraining_tp: Option<NonZeroUsize>,
    slow_but_exact: Option<bool>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bias_dropout_fusion")]
    _bias_dropout_fusion: Option<IgnoredAny>,
    #[serde(rename = "masked_softmax_fusion")]
    _masked_softmax_fusion: Option<IgnoredAny>,
    #[serde(rename = "offset_alibi")]
    _offset_alibi: Option<IgnoredAny>,
    #[serde(rename = "skip_bias_add")]
    _skip_bias_add: Option<IgnoredAny>,
    #[serde(rename = "skip_bias_add_qkv")]
    _skip_bias_add_qkv: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "unk_token_id")]
    _unk_token_id: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

fn layer_norm_epsilon() -> f32 {
    1e-5
}

struct Geometry {
    hidden: usize,
    fused: usize,
    inner: usize,
    capacity: NonZeroUsize,
}

pub(crate) fn prepare(bytes: &[u8], context: Option<NonZeroUsize>) -> Result<PreparedDecoder> {
    let config: Config = serde_json::from_slice(bytes)
        .context("read BLOOM config.json; supply the original data-only BloomForCausalLM config")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|names| names.as_slice() == ["BloomForCausalLM"]),
        "BLOOM causal import requires BloomForCausalLM, got {:?}",
        config.architectures
    );
    ensure!(
        config
            .hidden_size
            .zip(config.n_embed)
            .is_none_or(|(a, b)| a == b),
        "BLOOM hidden_size disagrees with n_embed; restore matching original model dimensions"
    );
    let hidden = config.hidden_size.or(config.n_embed).context(
        "BLOOM requires hidden_size or legacy n_embed; restore the original model geometry",
    )?;
    ensure!(
        hidden > 0
            && config.n_head > 0
            && hidden.is_multiple_of(config.n_head)
            && (1..=512).contains(&config.n_layer)
            && config.vocab_size > 0,
        "invalid BLOOM geometry: hidden={hidden}, heads={}, layers={}, vocabulary={}; restore positive dimensions with hidden divisible by heads and at most 512 layers",
        config.n_head,
        config.n_layer,
        config.vocab_size
    );
    let inner = hidden
        .checked_mul(4)
        .context("BLOOM MLP width overflows; restore the original hidden size")?;
    ensure!(
        config.n_inner.is_none_or(|value| value == inner),
        "BLOOM n_inner={:?} disagrees with its fourfold MLP width {inner}; restore the original config",
        config.n_inner
    );
    ensure!(
        config.layer_norm_epsilon.is_finite() && config.layer_norm_epsilon > 0.,
        "BLOOM layer_norm_epsilon must be finite and positive; restore the original epsilon"
    );
    ensure!(
        config.apply_residual_connection_post_layernorm != Some(true),
        "BLOOM apply_residual_connection_post_layernorm=true is unsupported; supply a checkpoint that adds the unnormalized residual"
    );
    ensure!(
        config.attention_softmax_in_fp32 != Some(false),
        "BLOOM attention_softmax_in_fp32=false is unsupported; supply an original Float32-softmax checkpoint"
    );
    ensure!(
        !(config.slow_but_exact == Some(true)
            && config.pretraining_tp.is_some_and(|tp| tp.get() > 1)),
        "BLOOM slow_but_exact with pretraining_tp > 1 requires sliced projections; supply an original unsliced inference checkpoint"
    );
    let capacity = context.context("BLOOM does not declare a positional limit; set ImportOptions.context_limit to the desired positive KV capacity")?;
    let geometry = Geometry {
        hidden,
        inner,
        capacity,
        fused: hidden
            .checked_mul(3)
            .context("BLOOM fused Q/K/V width overflows; restore the original hidden size")?,
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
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
        "BLOOM checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = geometry.hidden;
    let heads = config.n_head;
    let width = hidden / heads;
    let vocab = config.vocab_size;
    let prefix = if source.tensors().any(|(name, _)| name == EMBEDDING) {
        ""
    } else {
        "transformer."
    };
    let path = |name| format!("{prefix}{name}");
    let embedding_name = path(EMBEDDING);
    let mut roles = Roles::new(source, &embedding_name, dtype)?;
    let embedding = roles.take(&embedding_name, &[vocab, hidden])?;
    let output = if config.tie_word_embeddings.unwrap_or(true) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(&embedding_name),
                "BLOOM tied {HEAD} differs from {embedding_name}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        LinearWeights {
            weight: embedding.clone(),
            bias: None,
            scale: None,
        }
    } else {
        roles.linear("lm_head", vocab, hidden, false)?
    };
    let norm = roles.affine_layer_norm(&path("word_embeddings_layernorm"), hidden)?;
    let output_norm = roles.affine_layer_norm(&path("ln_f"), hidden)?;
    let slopes: Vec<_> = crate::alibi::power_of_two_slopes(heads).collect();
    let mut layers = Vec::with_capacity(config.n_layer);
    for i in 0..config.n_layer {
        let stem = format!("{prefix}h.{i}");
        let layer = |name| format!("{stem}.{name}");
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: Some(roles.affine_layer_norm(&layer("input_layernorm"), hidden)?),
                post_norm: None,
                qkv: QkvWeights::Grouped {
                    projection: roles.linear(
                        &layer("self_attention.query_key_value"),
                        geometry.fused,
                        hidden,
                        true,
                    )?,
                    groups: heads,
                    widths: [width; 3],
                    output_biases: Default::default(),
                },
                output: roles.linear(&layer("self_attention.dense"), hidden, hidden, true)?,
                query_key_norm: QueryKeyNorm::None,
                mask: CausalMaskPolicy::AppendLinearBias {
                    slopes: slopes.clone(),
                },
                query_heads: heads,
                kv_heads: heads,
                rotary_width: None,
                declared_key_width: Some(width),
                declared_value_width: Some(width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: roles.linear(&layer("mlp.dense_h_to_4h"), geometry.inner, hidden, true)?,
                    down: roles.linear(
                        &layer("mlp.dense_4h_to_h"),
                        hidden,
                        geometry.inner,
                        true,
                    )?,
                }),
                norm: Some(roles.affine_layer_norm(&layer("post_attention_layernorm"), hidden)?),
                post_norm: None,
                declared_width: Some(geometry.inner),
            },
        });
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected BLOOM checkpoint tensor {name:?}; restore one original namespace and the matching tied or untied head"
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
            activation: Activation::GeluTanh,
            hidden,
            max_sequence_length: geometry.capacity.get(),
            declared_input_vocab: Some(vocab),
            epsilon: config.layer_norm_epsilon,
            position: PositionEncoding::None,
            attention_scale: None,
            weights: DenseWeights {
                embedding,
                output_norm,
                output,
            },
            layers,
            tensors: roles.bindings,
        },
        attention_extensions: BTreeMap::new(),
        model_extensions: DenseModelExtensions {
            embedding_norm: Some(EmbeddingNormalization::Weights(norm)),
            ..Default::default()
        },
    })
}
