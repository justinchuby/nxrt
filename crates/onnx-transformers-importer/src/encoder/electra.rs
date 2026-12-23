use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, LayerLayout, hidden_states_head, omit},
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::MaskedLmRoles,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::encoder::{ClassifierActivation, EncoderHead, EncoderPositions, TokenScoreHead},
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    embedding_size: usize,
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
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "use_cache")]
    _use_cache: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "summary_type")]
    _summary_type: Option<IgnoredAny>,
    #[serde(rename = "summary_activation")]
    _summary_activation: Option<IgnoredAny>,
    #[serde(rename = "summary_use_proj")]
    _summary_use_proj: Option<IgnoredAny>,
    #[serde(rename = "summary_last_dropout")]
    _summary_last_dropout: Option<IgnoredAny>,
}

enum Head {
    Encoder(CheckpointHead),
    Discriminator,
}

const GENERATOR: MaskedLmRoles = MaskedLmRoles {
    transform: "generator_predictions.dense",
    norm: "generator_predictions.LayerNorm",
    decoder_weight: "generator_lm_head.weight",
    decoder_biases: &["generator_lm_head.bias"],
};

const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "classifier.dense",
    output: "classifier.out_proj",
    activation: ClassifierActivation::Elementwise(Activation::GeluErf),
};

const DISC_TRANSFORM: &str = "discriminator_predictions.dense";
const DISC_OUTPUT: &str = "discriminator_predictions.dense_prediction";

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read ELECTRA config.json; supply the original data-only ELECTRA config")?;
    let head = match c.architectures.as_deref() {
        Some([class]) if class == "ElectraForPreTraining" => {
            ensure!(
                matches!(
                    task,
                    EncoderTask::Features | EncoderTask::ReplacedTokenDetection
                ),
                "ElectraForPreTraining is a replaced-token discriminator; use replaced-token detection or feature extraction instead"
            );
            Head::Discriminator
        }
        arch => {
            let head = checkpoint_head(arch, "Electra")?;
            task.validate_checkpoint(head, "ELECTRA")?;
            Head::Encoder(head)
        }
    };
    let labels = match head {
        Head::Encoder(h) => task_labels(h, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?,
        Head::Discriminator => None,
    };
    ensure!(
        !c.is_decoder.unwrap_or(false) && !c.add_cross_attention.unwrap_or(false),
        "ELECTRA requires bidirectional self-attention; disable decoder and cross-attention settings or use an encoder checkpoint"
    );
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "ELECTRA position_embedding_type={:?} is unsupported; supply an absolute-position checkpoint",
        c.position_embedding_type
    );
    for (field, n) in [
        ("embedding_size", c.embedding_size),
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "ELECTRA {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        c.num_hidden_layers <= 512 && c.hidden_size.is_multiple_of(c.num_attention_heads),
        "ELECTRA requires at most 512 layers and a head-divisible hidden width; got layers={}, hidden_size={}, num_attention_heads={}",
        c.num_hidden_layers,
        c.hidden_size,
        c.num_attention_heads
    );
    ensure!(
        c.layer_norm_eps.is_finite() && c.layer_norm_eps > 0.,
        "ELECTRA layer_norm_eps={} must be finite and positive; restore the original normalization epsilon",
        c.layer_norm_eps
    );
    let activation = match c.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "ELECTRA hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let hidden = c.hidden_size;
    let encoder = AbsoluteEncoder {
        namespace: "electra",
        weight_prefix: "electra",
        hidden,
        embedding_projection: (c.embedding_size != hidden)
            .then_some((c.embedding_size, "embeddings_project")),
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon: c.layer_norm_eps,
        activation,
    };
    let tied = c.tie_word_embeddings.unwrap_or(true);
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: &BERT_LAYERS,
                heads: c.num_attention_heads,
            },
            |roles, _, embedding| {
                match head {
                    Head::Encoder(CheckpointHead::MaskedLanguage) => {
                        if task == EncoderTask::MaskedLanguage {
                            return GENERATOR.bind(
                                roles,
                                source,
                                &encoder,
                                embedding,
                                tied,
                                Activation::GeluErf,
                            );
                        }
                        GENERATOR.omit(roles, &encoder)?;
                    }
                    Head::Encoder(CheckpointHead::SequenceClassification) => {
                        let labels = labels.context("resolve the ELECTRA sequence label count")?;
                        if task == EncoderTask::SequenceClassification {
                            return CLASSIFIER.bind(roles, CLASSIFIER.transform, hidden, labels);
                        }
                        CLASSIFIER.omit(roles, CLASSIFIER.transform, hidden, labels)?;
                    }
                    Head::Encoder(CheckpointHead::TokenClassification) => {
                        return token_classifier(
                            roles,
                            hidden,
                            labels.context("resolve the ELECTRA token label count")?,
                            task,
                        );
                    }
                    Head::Encoder(CheckpointHead::QuestionAnswering) => {
                        return span_prediction(roles, hidden, task);
                    }
                    Head::Discriminator => {
                        if task == EncoderTask::ReplacedTokenDetection {
                            return Ok(EncoderHead::TokenScores(Box::new(TokenScoreHead {
                                transform: roles.linear(DISC_TRANSFORM, hidden, hidden, true)?,
                                activation,
                                output: roles.linear(DISC_OUTPUT, 1, hidden, true)?,
                            })));
                        }
                        for (stem, rows) in [(DISC_TRANSFORM, hidden), (DISC_OUTPUT, 1)] {
                            omit(roles, &format!("{stem}.weight"), &[rows, hidden])?;
                            omit(roles, &format!("{stem}.bias"), &[rows])?;
                        }
                    }
                    Head::Encoder(CheckpointHead::Base) => {}
                }
                Ok(hidden_states_head(hidden))
            },
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
