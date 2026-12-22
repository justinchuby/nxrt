use crate::{DecoderDefinition, HEAD, Roles, config::declared_dtype, resolver::PreparedDecoder};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    component::LinearWeights,
    models::dense::{
        AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
        DenseLayerDefinition, DenseModelExtensions, DenseWeights, EmbeddingProjections,
        FeedForwardWeights, FinishDefinition, LayerAttentionExtensions, NormalizationKind,
        NormalizationWeights, PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

const EMBEDDING: &str = "model.decoder.embed_tokens.weight";
const POSITION: &str = "model.decoder.embed_positions.weight";
const POSITION_OFFSET: usize = 2;
const EPSILON: f32 = 1e-5;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    ffn_dim: usize,
    max_position_embeddings: usize,
    vocab_size: usize,
    word_embed_proj_dim: Option<usize>,
    activation_function: Option<String>,
    do_layer_norm_before: Option<bool>,
    #[serde(rename = "_remove_final_layer_norm")]
    remove_final_layer_norm: Option<bool>,
    layer_norm_elementwise_affine: Option<bool>,
    enable_bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "activation_dropout")]
    _activation_dropout: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "dropout")]
    _dropout: Option<IgnoredAny>,
    #[serde(rename = "init_std")]
    _init_std: Option<IgnoredAny>,
    #[serde(rename = "layerdrop")]
    _layerdrop: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "prefix")]
    _prefix: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedDecoder> {
    let config: Config = serde_json::from_slice(bytes)
        .context("read OPT config.json; supply the original data-only OPTForCausalLM config")?;
    ensure!(
        config
            .architectures
            .as_ref()
            .is_none_or(|a| a.as_slice() == ["OPTForCausalLM"]),
        "OPT causal import requires OPTForCausalLM, got {:?}",
        config.architectures
    );
    ensure!(
        config.layer_norm_elementwise_affine.unwrap_or(true),
        "OPT import requires affine LayerNorm; supply the original affine normalization parameters"
    );
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("num_attention_heads", config.num_attention_heads),
        ("num_hidden_layers", config.num_hidden_layers),
        ("ffn_dim", config.ffn_dim),
        ("max_position_embeddings", config.max_position_embeddings),
        ("vocab_size", config.vocab_size),
        (
            "word_embed_proj_dim",
            config.word_embed_proj_dim.unwrap_or(config.hidden_size),
        ),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "OPT {field}={value} must be positive and fit ONNX Int64"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "OPT num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "OPT hidden_size={} must divide evenly across num_attention_heads={}; restore the original attention dimensions",
        config.hidden_size,
        config.num_attention_heads
    );
    let rows = config.max_position_embeddings.checked_add(POSITION_OFFSET)
        .filter(|&n| i64::try_from(n).is_ok())
        .context("OPT max_position_embeddings plus two reserved rows exceeds ONNX Int64; restore the original position table geometry")?;
    let activation = match config.activation_function.as_deref().unwrap_or("relu") {
        "relu" => Activation::Relu,
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "OPT activation_function={other:?} is unsupported; supply a ReLU or GELU checkpoint"
        ),
    };
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(config, rows, activation, dtype, source)
    }))
}

fn definition(
    config: Config,
    rows: usize,
    activation: Activation,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "OPT checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    let hidden = config.hidden_size;
    let embedding_width = config.word_embed_proj_dim.unwrap_or(hidden);
    let vocab = config.vocab_size;
    let inner = config.ffn_dim;
    let heads = config.num_attention_heads;
    let head_width = hidden / heads;
    let bias = config.enable_bias.unwrap_or(true);
    let mut roles = Roles::new(source, EMBEDDING, dtype)?;
    let embedding = roles.take(EMBEDDING, &[vocab, embedding_width])?;
    let position = roles.take(POSITION, &[rows, hidden])?;
    let head = if config.tie_word_embeddings.unwrap_or(true) {
        if roles.source.contains_key(HEAD) {
            roles.take(HEAD, &[vocab, embedding_width])?;
            ensure!(
                source.tensor_bytes(HEAD) == source.tensor_bytes(EMBEDDING),
                "OPT tied {HEAD} differs from {EMBEDDING}; restore the original tied checkpoint"
            );
            roles.bindings.remove(HEAD);
        }
        embedding.clone()
    } else {
        roles.take(HEAD, &[vocab, embedding_width])?
    };
    let embedding_projections = if embedding_width != hidden {
        Some(EmbeddingProjections {
            input: roles.linear("model.decoder.project_in", hidden, embedding_width, false)?,
            output: roles.linear("model.decoder.project_out", embedding_width, hidden, false)?,
        })
    } else {
        None
    };
    let pre_norm = config.do_layer_norm_before.unwrap_or(true);
    let mut attention_extensions = BTreeMap::new();
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let stem = format!("model.decoder.layers.{i}");
        let attention = format!("{stem}.self_attn");
        let attention_norm =
            roles.affine_layer_norm(&format!("{stem}.self_attn_layer_norm"), hidden)?;
        let ff_norm = roles.affine_layer_norm(&format!("{stem}.final_layer_norm"), hidden)?;
        let (attention_norm, ff_norm) = if pre_norm {
            (Some(attention_norm), Some(ff_norm))
        } else {
            attention_extensions.insert(
                i,
                LayerAttentionExtensions {
                    attention_residual_norm: Some(attention_norm),
                    loop_post_norm: Some(ff_norm),
                    ..Default::default()
                },
            );
            (None, None)
        };
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: None,
                norm: attention_norm,
                post_norm: None,
                qkv: QkvWeights::Separate {
                    query: roles.linear(&format!("{attention}.q_proj"), hidden, hidden, bias)?,
                    key: roles.linear(&format!("{attention}.k_proj"), hidden, hidden, bias)?,
                    value: roles.linear(&format!("{attention}.v_proj"), hidden, hidden, bias)?,
                },
                output: roles.linear(&format!("{attention}.out_proj"), hidden, hidden, bias)?,
                query_key_norm: QueryKeyNorm::None,
                mask: CausalMaskPolicy::AppendOrder { window: None },
                query_heads: heads,
                kv_heads: heads,
                rotary_width: None,
                declared_key_width: Some(head_width),
                declared_value_width: Some(head_width),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: roles.linear(&format!("{stem}.fc1"), inner, hidden, bias)?,
                    down: roles.linear(&format!("{stem}.fc2"), hidden, inner, bias)?,
                }),
                norm: ff_norm,
                post_norm: None,
                declared_width: Some(inner),
            },
        });
    }
    let output_norm = if pre_norm && !config.remove_final_layer_norm.unwrap_or(false) {
        roles.affine_layer_norm("model.decoder.final_layer_norm", hidden)?
    } else {
        NormalizationWeights::Identity
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected OPT tensor {name:?}; restore the original decoder layout and final norm declaration"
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
            activation,
            hidden,
            max_sequence_length: config.max_position_embeddings,
            declared_input_vocab: Some(vocab),
            epsilon: EPSILON,
            position: PositionEncoding::LearnedAbsolute {
                embedding: position,
                index_offset: POSITION_OFFSET,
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
        attention_extensions,
        model_extensions: DenseModelExtensions {
            embedding_projections,
            ..Default::default()
        },
    })
}
