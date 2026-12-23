use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{AbsoluteEncoder, BERT_LAYERS, LayerLayout, PositionEncoding, hidden_states_head},
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::BERT_HEAD,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::{
        dense::RotaryLayout,
        encoder::{ClassifierActivation, EncoderPositions},
    },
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
    embedding_size: Option<usize>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    rotary_value: Option<bool>,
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
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read RoFormer config.json; supply the original data-only RoFormer config")?;
    let head = checkpoint_head(c.architectures.as_deref(), "RoFormer")?;
    task.validate_checkpoint(head, "RoFormer")?;
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    ensure!(
        !c.is_decoder.unwrap_or(false) && !c.add_cross_attention.unwrap_or(false),
        "RoFormer encoder import requires bidirectional self-attention; supply a checkpoint without decoder or cross-attention settings"
    );
    let hidden = c.hidden_size;
    let embedding_size = c.embedding_size.unwrap_or(hidden);
    for (field, n) in [
        ("hidden_size", hidden),
        ("embedding_size", embedding_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "RoFormer {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    let heads = c.num_attention_heads;
    ensure!(
        c.num_hidden_layers <= 512
            && hidden.is_multiple_of(heads)
            && (hidden / heads).is_multiple_of(2),
        "RoFormer requires at most 512 layers and a positive even width per attention head; got layers={}, hidden_size={hidden}, num_attention_heads={heads}",
        c.num_hidden_layers
    );
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "RoFormer layer_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        value => anyhow::bail!(
            "RoFormer hidden_act={value:?} is unsupported; supply a GELU, ReLU or SiLU checkpoint"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let tied = c.tie_word_embeddings.unwrap_or(true);
    let encoder = AbsoluteEncoder {
        namespace: "roformer",
        weight_prefix: "roformer",
        hidden,
        embedding_projection: (embedding_size != hidden)
            .then_some((embedding_size, "embeddings_project")),
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        position_encoding: PositionEncoding::RotaryTable {
            table: "encoder.embed_positions.weight",
            layout: RotaryLayout::AdjacentPairs,
            rotate_value: c.rotary_value.unwrap_or(false),
        },
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon,
        activation,
    };
    let classifier = ClassifierRoles {
        transform: "classifier.dense",
        output: "classifier.out_proj",
        activation: ClassifierActivation::Elementwise(activation),
    };
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: &BERT_LAYERS,
                heads,
            },
            |roles, _, embedding| {
                match head {
                    CheckpointHead::MaskedLanguage => {
                        if task == EncoderTask::MaskedLanguage {
                            return BERT_HEAD
                                .bind(roles, source, &encoder, embedding, tied, activation);
                        }
                        BERT_HEAD.omit(roles, &encoder)?;
                    }
                    CheckpointHead::SequenceClassification => {
                        let labels = labels.context("resolve the RoFormer sequence label count")?;
                        if task == EncoderTask::SequenceClassification {
                            return classifier.bind(roles, classifier.transform, hidden, labels);
                        }
                        classifier.omit(roles, classifier.transform, hidden, labels)?;
                    }
                    CheckpointHead::TokenClassification => {
                        return token_classifier(
                            roles,
                            hidden,
                            labels.context("resolve the RoFormer token label count")?,
                            task,
                        );
                    }
                    CheckpointHead::QuestionAnswering => {
                        return span_prediction(roles, hidden, task);
                    }
                    CheckpointHead::Base => {}
                }
                Ok(hidden_states_head(hidden))
            },
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
