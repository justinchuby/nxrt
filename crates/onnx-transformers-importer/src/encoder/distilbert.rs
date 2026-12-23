use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, LayerLayout, LayerRoles, hidden_states_head},
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::MaskedLmRoles,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::encoder::{ClassifierActivation, EncoderPositions},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistilBertConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    dim: usize,
    hidden_dim: usize,
    n_layers: usize,
    n_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    activation: String,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "dropout")]
    _dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "qa_dropout")]
    _qa_dropout: Option<IgnoredAny>,
    #[serde(rename = "output_past")]
    _output_past: Option<IgnoredAny>,
    #[serde(rename = "seq_classif_dropout")]
    _seq_classif_dropout: Option<IgnoredAny>,
    // This affects initialization, not the table used in forward.
    #[serde(rename = "sinusoidal_pos_embds")]
    _sinusoidal_pos_embds: Option<bool>,
    #[serde(rename = "tie_weights_")]
    tie_weights_legacy: Option<bool>,
    tie_word_embeddings: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

const HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "vocab_transform",
    norm: "vocab_layer_norm",
    decoder_weight: "vocab_projector.weight",
    decoder_biases: &["vocab_projector.bias"],
};
const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "pre_classifier",
    output: "classifier",
    activation: ClassifierActivation::Elementwise(Activation::Relu),
};

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let config: DistilBertConfig = serde_json::from_slice(bytes)
        .context("read DistilBERT config.json; supply the original data-only encoder config")?;
    let head = checkpoint_head(config.architectures.as_deref(), "DistilBert")?;
    task.validate_checkpoint(head, "DistilBERT")?;
    let labels = task_labels(
        head,
        config.num_labels,
        config.id2label.as_ref(),
        config.label2id.as_ref(),
    )?;
    if task == EncoderTask::MaskedLanguage {
        ensure!(
            config
                .tie_weights_legacy
                .zip(config.tie_word_embeddings)
                .is_none_or(|(legacy, current)| legacy == current),
            "DistilBERT tie_weights_ and tie_word_embeddings disagree; restore the original decoder tying configuration"
        );
    }
    let activation = match config.activation.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        value => anyhow::bail!(
            "activation={value:?} is unsupported for DistilBERT; supply the original GELU or ReLU activation"
        ),
    };
    for (field, value) in [
        ("dim", config.dim),
        ("hidden_dim", config.hidden_dim),
        ("n_layers", config.n_layers),
        ("n_heads", config.n_heads),
        ("vocab_size", config.vocab_size),
        ("max_position_embeddings", config.max_position_embeddings),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "DistilBERT {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        config.n_layers <= 512,
        "DistilBERT n_layers={} exceeds the 512-layer import limit",
        config.n_layers
    );
    ensure!(
        config.dim.is_multiple_of(config.n_heads),
        "DistilBERT dim={} must divide evenly across n_heads={}; restore the original head geometry",
        config.dim,
        config.n_heads
    );
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        let hidden = config.dim;
        let vocab = config.vocab_size;
        let encoder = AbsoluteEncoder {
            embedding_projection: None,
            shared_groups: None,
            position_encoding: Default::default(),
            normalization: Default::default(),
            norm_names: Default::default(),
            namespace: "distilbert",
            weight_prefix: "distilbert",
            hidden,
            intermediate: config.hidden_dim,
            layers: config.n_layers,
            vocab,
            positions: config.max_position_embeddings,
            context: config.max_position_embeddings,
            token_types: None,
            epsilon: 1e-12,
            activation,
        };
        encoder
            .definition(
                source,
                dtype,
                LayerLayout::Attention {
                    heads: config.n_heads,
                    roles: &LayerRoles {
                        root: "transformer.layer",
                        query: "attention.q_lin",
                        key: "attention.k_lin",
                        value: "attention.v_lin",
                        attention_output: "attention.out_lin",
                        attention_norm: "sa_layer_norm",
                        ffn_up: "ffn.lin1",
                        ffn_down: "ffn.lin2",
                        ffn_norm: "output_layer_norm",
                    },
                },
                |roles, _, embedding| {
                    if task == EncoderTask::MaskedLanguage {
                        let tied = config
                            .tie_word_embeddings
                            .or(config.tie_weights_legacy)
                            .unwrap_or(true);
                        return HEAD.bind(roles, source, &encoder, embedding, tied, activation);
                    }
                    if head == CheckpointHead::QuestionAnswering {
                        return span_prediction(roles, hidden, task);
                    }
                    if let Some(labels) = labels {
                        if head == CheckpointHead::TokenClassification {
                            return token_classifier(roles, hidden, labels, task);
                        }
                        if task == EncoderTask::SequenceClassification {
                            return CLASSIFIER.bind(roles, CLASSIFIER.transform, hidden, labels);
                        }
                        CLASSIFIER.omit(roles, CLASSIFIER.transform, hidden, labels)?;
                    } else if head == CheckpointHead::MaskedLanguage {
                        HEAD.omit(roles, &encoder)?;
                    }
                    Ok(hidden_states_head(hidden))
                },
            )
            .map(|definition| (definition, EncoderPositions::SequenceOrder))
    }))
}
