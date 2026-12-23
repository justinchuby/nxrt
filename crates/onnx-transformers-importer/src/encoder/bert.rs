use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, hidden_states_head, omit, qualified},
    checkpoint_head,
    classification::{ClassifierRoles, label_count, token_classifier},
    masked_lm::MaskedLmRoles,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::encoder::{ClassifierActivation, EncoderDefinition, EncoderPositions},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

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
    tie_word_embeddings: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
}

const HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "cls.predictions.transform.dense",
    norm: "cls.predictions.transform.LayerNorm",
    decoder_weight: "cls.predictions.decoder.weight",
    decoder_biases: &["cls.predictions.bias", "cls.predictions.decoder.bias"],
};
const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "pooler.dense",
    output: "classifier",
    activation: ClassifierActivation::Tanh,
};

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let config: BertConfig = serde_json::from_slice(bytes)
        .context("read BERT config.json; supply the original data-only absolute-position config")?;
    let head = checkpoint_head(config.architectures.as_deref(), "Bert")?;
    task.validate_checkpoint(head, "BERT")?;
    let labels = head
        .uses_label_mapping()
        .then(|| {
            label_count(
                config.num_labels,
                config.id2label.as_ref(),
                config.label2id.as_ref(),
            )
        })
        .transpose()?;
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
        definition(config, activation, dtype, head, labels, task, source)
            .map(|definition| (definition, EncoderPositions::SequenceOrder))
    }))
}

fn definition(
    config: BertConfig,
    activation: Activation,
    dtype: Option<DataType>,
    head: CheckpointHead,
    labels: Option<usize>,
    task: EncoderTask,
    set: &AdmittedSafeTensors,
) -> Result<EncoderDefinition> {
    let hidden = config.hidden_size;
    let encoder = AbsoluteEncoder {
        namespace: "bert",
        weight_prefix: "bert",
        hidden,
        embedding_projection: None,
        intermediate: config.intermediate_size,
        layers: config.num_hidden_layers,
        shared_groups: None,
        heads: config.num_attention_heads,
        vocab: config.vocab_size,
        positions: config.max_position_embeddings,
        context: config.max_position_embeddings,
        token_types: Some(config.type_vocab_size),
        relative_bias: None,
        normalization: Default::default(),
        epsilon: config.layer_norm_eps,
        activation,
    };
    encoder.definition(set, dtype, &BERT_LAYERS, |roles, prefix, embedding| {
        if task == EncoderTask::MaskedLanguage {
            return HEAD.bind(
                roles,
                set,
                &encoder,
                embedding,
                config.tie_word_embeddings.unwrap_or(true),
                activation,
            );
        }
        let pooler = qualified(prefix, CLASSIFIER.transform);
        if let Some(labels) = labels {
            if head == CheckpointHead::TokenClassification {
                return token_classifier(roles, hidden, labels, task);
            }
            if task == EncoderTask::SequenceClassification {
                return CLASSIFIER.bind(roles, &pooler, hidden, labels);
            }
            CLASSIFIER.omit(roles, &pooler, hidden, labels)?;
        } else if head == CheckpointHead::MaskedLanguage {
            HEAD.omit(roles, &encoder)?;
        } else {
            omit(roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
            omit(roles, &format!("{pooler}.bias"), &[hidden])?;
        }
        Ok(hidden_states_head(hidden))
    })
}
