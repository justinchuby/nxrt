use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{
        AbsoluteEncoder, LayerLayout, LayerRoles, SharedLayerGroups, hidden_states_head, omit,
        qualified,
    },
    checkpoint_head,
    classification::{
        ClassifierRoles, label_count, span_prediction, task_labels, token_classifier,
    },
    masked_lm::MaskedLmRoles,
};
use crate::config::declared_dtype;
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::encoder::{
        ClassifierActivation, EncoderHead, EncoderPositions, EncoderPretrainingHead,
        SentenceObjective,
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
    embedding_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_hidden_groups: Option<usize>,
    inner_group_num: Option<usize>,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: usize,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    position_embedding_type: Option<String>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    down_scale_factor: Option<usize>,
    gap_size: Option<usize>,
    net_structure_type: Option<usize>,
    num_memory_blocks: Option<usize>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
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
}

const LAYERS: LayerRoles = LayerRoles {
    root: "encoder.albert_layer_groups",
    query: "attention.query",
    key: "attention.key",
    value: "attention.value",
    attention_output: "attention.dense",
    attention_norm: "attention.LayerNorm",
    ffn_up: "ffn",
    ffn_down: "ffn_output",
    ffn_norm: "full_layer_layer_norm",
};

const HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "predictions.dense",
    norm: "predictions.LayerNorm",
    decoder_weight: "predictions.decoder.weight",
    decoder_biases: &["predictions.bias", "predictions.decoder.bias"],
};
const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "pooler",
    output: "classifier",
    activation: ClassifierActivation::Tanh,
};
const SOP: ClassifierRoles = ClassifierRoles {
    output: "sop_classifier.classifier",
    ..CLASSIFIER
};

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read ALBERT config.json; supply the original data-only ALBERT config")?;
    let pretraining =
        matches!(c.architectures.as_deref(), Some([class]) if class == "AlbertForPreTraining");
    let head = if pretraining {
        ensure!(
            matches!(
                task,
                EncoderTask::Features
                    | EncoderTask::MaskedLanguage
                    | EncoderTask::AlbertPretraining
            ),
            "ALBERT pretraining has masked-language and sentence-order heads; select pretraining, masked-language logits or features"
        );
        let rows = label_count(c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
        ensure!(
            rows == 2,
            "ALBERT sentence-order prediction requires two output rows, got num_labels={rows}; restore the original pretraining config"
        );
        CheckpointHead::MaskedLanguage
    } else {
        let head = checkpoint_head(c.architectures.as_deref(), "Albert")?;
        task.validate_checkpoint(head, "ALBERT")?;
        head
    };
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "ALBERT position_embedding_type={:?} is unsupported; supply original absolute positions",
        c.position_embedding_type
    );
    ensure!(
        c.down_scale_factor.unwrap_or(1) == 1
            && c.gap_size.unwrap_or(0) == 0
            && c.net_structure_type.unwrap_or(0) == 0
            && c.num_memory_blocks.unwrap_or(0) == 0,
        "ALBERT legacy geometry flags {:?} require the original down_scale_factor=1, gap_size=0, net_structure_type=0 and num_memory_blocks=0",
        (
            c.down_scale_factor,
            c.gap_size,
            c.net_structure_type,
            c.num_memory_blocks
        )
    );
    for (field, value) in [
        ("embedding_size", c.embedding_size),
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("type_vocab_size", c.type_vocab_size),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "ALBERT {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        c.hidden_size.is_multiple_of(c.num_attention_heads),
        "ALBERT hidden_size={} must divide evenly across num_attention_heads={}; restore the original head geometry",
        c.hidden_size,
        c.num_attention_heads
    );
    let groups = c.num_hidden_groups.unwrap_or(1);
    let inner = c.inner_group_num.unwrap_or(1);
    ensure!(
        groups > 0
            && groups <= c.num_hidden_layers
            && inner > 0
            && c.num_hidden_layers
                .checked_mul(inner)
                .is_some_and(|count| count <= 512),
        "invalid ALBERT schedule: num_hidden_layers={}, num_hidden_groups={groups}, inner_group_num={inner}; require positive counts, at least one depth per group and at most 512 layer applications",
        c.num_hidden_layers
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu_new") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "ALBERT hidden_act={value:?} is unsupported; use the original GELU activation"
        ),
    };
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "ALBERT layer_norm_eps={epsilon} must be finite and positive; restore the original LayerNorm epsilon"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let encoder = AbsoluteEncoder {
        namespace: "albert",
        weight_prefix: "albert",
        hidden: c.hidden_size,
        embedding_projection: Some((c.embedding_size, "encoder.embedding_hidden_mapping_in")),
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: Some(SharedLayerGroups {
            groups,
            inner,
            inner_role: "albert_layers",
        }),
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        position_encoding: Default::default(),
        normalization: Default::default(),
        norm_names: Default::default(),
        epsilon,
        activation,
    };
    let tied = c.tie_word_embeddings.unwrap_or(true);
    Ok(Box::new(move |source| {
        let definition = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: &LAYERS,
                heads: c.num_attention_heads,
            },
            |roles, prefix, embedding| {
                let pooler = qualified(prefix, CLASSIFIER.transform);
                let hidden = encoder.hidden;
                if task == EncoderTask::AlbertPretraining {
                    return Ok(EncoderHead::Pretraining(Box::new(EncoderPretrainingHead {
                        masked: HEAD
                            .bind_head(roles, source, &encoder, embedding, tied, activation)?,
                        sentence: SOP.bind_head(roles, &pooler, hidden, 2)?,
                        objective: SentenceObjective::SentenceOrder,
                    })));
                }
                if pretraining {
                    SOP.omit(roles, &pooler, hidden, 2)?;
                } else if head != CheckpointHead::SequenceClassification {
                    omit(roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
                    omit(roles, &format!("{pooler}.bias"), &[hidden])?;
                }
                match head {
                    CheckpointHead::MaskedLanguage if task == EncoderTask::MaskedLanguage => {
                        HEAD.bind(roles, source, &encoder, embedding, tied, activation)
                    }
                    CheckpointHead::MaskedLanguage => {
                        HEAD.omit(roles, &encoder)?;
                        Ok(hidden_states_head(hidden))
                    }
                    CheckpointHead::TokenClassification => token_classifier(
                        roles,
                        hidden,
                        labels.context("resolve the ALBERT token label count")?,
                        task,
                    ),
                    CheckpointHead::QuestionAnswering => span_prediction(roles, hidden, task),
                    CheckpointHead::Base => Ok(hidden_states_head(hidden)),
                    CheckpointHead::SequenceClassification => {
                        let labels = labels.context("resolve the ALBERT sequence label count")?;
                        if task == EncoderTask::SequenceClassification {
                            CLASSIFIER.bind(roles, &pooler, hidden, labels)
                        } else {
                            CLASSIFIER.omit(roles, &pooler, hidden, labels)?;
                            Ok(hidden_states_head(hidden))
                        }
                    }
                }
            },
        )?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
