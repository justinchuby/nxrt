use super::{
    EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, LayerLayout, hidden_states_head},
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{models::encoder::EncoderPositions, nn::Activation};
use serde::{Deserialize, de::IgnoredAny};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read BertGeneration config.json; supply the original data-only encoder config")?;
    ensure!(
        task == EncoderTask::Features,
        "BertGenerationEncoder has no prediction head; use the feature encoder import"
    );
    ensure!(
        c.architectures
            .as_ref()
            .is_none_or(|classes| classes.as_slice() == ["BertGenerationEncoder"]),
        "BertGeneration feature import requires BertGenerationEncoder, got {:?}; use a modern standalone encoder checkpoint",
        c.architectures
    );
    ensure!(
        c.is_decoder != Some(true)
            && c.is_encoder_decoder != Some(true)
            && c.add_cross_attention != Some(true),
        "BertGeneration feature import requires a bidirectional standalone encoder; decoder and cross-attention checkpoints are not supported here"
    );
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|kind| kind == "absolute"),
        "BertGeneration position_embedding_type={:?} is unsupported; supply the learned absolute-position encoder",
        c.position_embedding_type
    );
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "BertGeneration {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        c.num_hidden_layers <= 512 && c.hidden_size.is_multiple_of(c.num_attention_heads),
        "BertGeneration requires at most 512 layers and a hidden size divisible by the number of heads; got num_hidden_layers={}, hidden_size={}, num_attention_heads={}",
        c.num_hidden_layers,
        c.hidden_size,
        c.num_attention_heads
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "BertGeneration layer_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "BertGeneration hidden_act={value:?} is unsupported; supply an original GELU, ReLU or SiLU encoder"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let encoder = AbsoluteEncoder {
        namespace: "bert-generation",
        weight_prefix: "bert",
        hidden: c.hidden_size,
        embedding_projection: None,
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: None,
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon,
        activation,
    };
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: &BERT_LAYERS,
                heads: c.num_attention_heads,
            },
            |_, _, _| Ok(hidden_states_head(encoder.hidden)),
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
