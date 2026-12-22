use super::{
    PreparedEncoder,
    absolute::{AbsoluteEncoder, LayerRoles, omit, qualified},
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{models::encoder::EncoderDefinition, nn::Activation};
use serde::{Deserialize, de::IgnoredAny};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BertConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    position_embedding_type: Option<String>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "tie_word_embeddings")]
    _tie_word_embeddings: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8]) -> Result<PreparedEncoder> {
    let config: BertConfig = serde_json::from_slice(bytes)
        .context("read BERT config.json; supply the original data-only absolute-position config")?;
    let masked_lm = match config.architectures.as_deref() {
        None => false,
        Some([class]) if class == "BertModel" => false,
        Some([class]) if class == "BertForMaskedLM" => true,
        unsupported => anyhow::bail!(
            "BERT architectures {unsupported:?} are unsupported for feature extraction; supply BertModel or BertForMaskedLM"
        ),
    };
    ensure!(
        !config.is_decoder.unwrap_or(false) && !config.add_cross_attention.unwrap_or(false),
        "BERT feature extraction requires bidirectional self-attention without decoder or cross-attention settings"
    );
    ensure!(
        config
            .position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "position_embedding_type {:?} is unsupported for BERT feature extraction; use absolute positions",
        config.position_embedding_type
    );
    let activation = match config.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "hidden_act={value:?} is unsupported for BERT; supply the original GELU activation"
        ),
    };
    ensure!(
        config.layer_norm_eps.is_finite() && config.layer_norm_eps > 0.,
        "layer_norm_eps={} must be finite and positive; restore the original BERT normalization epsilon",
        config.layer_norm_eps
    );
    for (field, value) in [
        ("hidden_size", config.hidden_size),
        ("intermediate_size", config.intermediate_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("vocab_size", config.vocab_size),
        ("max_position_embeddings", config.max_position_embeddings),
        ("type_vocab_size", config.type_vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "BERT {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "BERT num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "BERT hidden_size={} must divide evenly across num_attention_heads={}; restore the original head geometry",
        config.hidden_size,
        config.num_attention_heads
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(config, activation, dtype, masked_lm, source)
    }))
}

fn definition(
    config: BertConfig,
    activation: Activation,
    dtype: Option<DataType>,
    masked_lm: bool,
    set: &AdmittedSafeTensors,
) -> Result<EncoderDefinition> {
    let hidden = config.hidden_size;
    AbsoluteEncoder {
        namespace: "bert",
        hidden,
        intermediate: config.intermediate_size,
        layers: config.num_hidden_layers,
        heads: config.num_attention_heads,
        vocab: config.vocab_size,
        positions: config.max_position_embeddings,
        token_types: Some(config.type_vocab_size),
        epsilon: config.layer_norm_eps,
        activation,
    }
    .definition(
        set,
        dtype,
        &LayerRoles {
            root: "encoder.layer",
            query: "attention.self.query",
            key: "attention.self.key",
            value: "attention.self.value",
            attention_output: "attention.output.dense",
            attention_norm: "attention.output.LayerNorm",
            ffn_up: "intermediate.dense",
            ffn_down: "output.dense",
            ffn_norm: "output.LayerNorm",
        },
        |roles, prefix| {
            if masked_lm {
                for (name, shape) in [
                    (
                        "cls.predictions.transform.dense.weight",
                        &[hidden, hidden][..],
                    ),
                    ("cls.predictions.transform.dense.bias", &[hidden][..]),
                    ("cls.predictions.transform.LayerNorm.weight", &[hidden][..]),
                    ("cls.predictions.transform.LayerNorm.bias", &[hidden][..]),
                    (
                        "cls.predictions.decoder.weight",
                        &[config.vocab_size, hidden][..],
                    ),
                    ("cls.predictions.decoder.bias", &[config.vocab_size][..]),
                    ("cls.predictions.bias", &[config.vocab_size][..]),
                ] {
                    omit(roles, name, shape)?;
                }
            } else {
                omit(
                    roles,
                    &qualified(prefix, "pooler.dense.weight"),
                    &[hidden, hidden],
                )?;
                omit(roles, &qualified(prefix, "pooler.dense.bias"), &[hidden])?;
            }
            Ok(())
        },
    )
}
