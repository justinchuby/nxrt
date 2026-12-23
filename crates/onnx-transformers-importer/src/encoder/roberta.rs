use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{
        AbsoluteEncoder, AbsoluteNormalization, BERT_LAYERS, LayerLayout, LayerRoles,
        hidden_states_head, omit, qualified,
    },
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
struct RobertaConfig {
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
    pad_token_id: usize,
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
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "output_past")]
    _output_past: Option<IgnoredAny>,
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
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
    #[serde(rename = "mask_token_id")]
    _mask_token_id: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "language")]
    _language: Option<IgnoredAny>,
    #[serde(rename = "name")]
    _name: Option<IgnoredAny>,
}

const HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "lm_head.dense",
    norm: "lm_head.layer_norm",
    decoder_weight: "lm_head.decoder.weight",
    decoder_biases: &["lm_head.bias", "lm_head.decoder.bias"],
};
const CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "classifier.dense",
    output: "classifier.out_proj",
    activation: ClassifierActivation::Tanh,
};

struct Profile {
    namespace: &'static str,
    class_stem: &'static str,
    weight_prefix: &'static str,
    layers: &'static LayerRoles,
    normalization: AbsoluteNormalization,
}

impl Profile {
    fn post_residual(
        namespace: &'static str,
        class_stem: &'static str,
        weight_prefix: &'static str,
    ) -> Self {
        Self {
            namespace,
            class_stem,
            weight_prefix,
            layers: &BERT_LAYERS,
            normalization: AbsoluteNormalization::PostResidual,
        }
    }
}

const XLM_XL_LAYERS: LayerRoles = LayerRoles {
    attention_norm: "attention.self_attn_layer_norm",
    ffn_norm: "LayerNorm",
    ..BERT_LAYERS
};

const PRELAYERNORM_LAYERS: LayerRoles = LayerRoles {
    attention_norm: "attention.LayerNorm",
    ffn_norm: "intermediate.LayerNorm",
    ..BERT_LAYERS
};

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile::post_residual("roberta", "Roberta", "roberta"),
    )
}

pub(crate) fn prepare_xlm(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile::post_residual("xlm-roberta", "XLMRoberta", "roberta"),
    )
}

pub(crate) fn prepare_xlm_xl(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile {
            namespace: "xlm-roberta-xl",
            class_stem: "XLMRobertaXL",
            weight_prefix: "roberta",
            layers: &XLM_XL_LAYERS,
            normalization: AbsoluteNormalization::PreResidual {
                embedding: None,
                final_norm: "encoder.LayerNorm",
            },
        },
    )
}

pub(crate) fn prepare_prelayernorm(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile {
            namespace: "roberta-prelayernorm",
            class_stem: "RobertaPreLayerNorm",
            weight_prefix: "roberta_prelayernorm",
            layers: &PRELAYERNORM_LAYERS,
            normalization: AbsoluteNormalization::PreResidual {
                embedding: Some("embeddings.LayerNorm"),
                final_norm: "LayerNorm",
            },
        },
    )
}

pub(crate) fn prepare_camembert(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile::post_residual("camembert", "Camembert", "roberta"),
    )
}

pub(crate) fn prepare_data2vec_text(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare_profile(
        bytes,
        task,
        Profile::post_residual("data2vec-text", "Data2VecText", "data2vec_text"),
    )
}

fn prepare_profile(bytes: &[u8], task: EncoderTask, profile: Profile) -> Result<PreparedEncoder> {
    let namespace = profile.namespace;
    let config: RobertaConfig = serde_json::from_slice(bytes).with_context(|| {
        format!(
            "read {namespace} config.json; supply the original data-only absolute-position config"
        )
    })?;
    let head = checkpoint_head(config.architectures.as_deref(), profile.class_stem)?;
    task.validate_checkpoint(head, namespace)?;
    let labels = task_labels(
        head,
        config.num_labels,
        config.id2label.as_ref(),
        config.label2id.as_ref(),
    )?;
    ensure!(
        !config.is_decoder.unwrap_or(false) && !config.add_cross_attention.unwrap_or(false),
        "{namespace} feature extraction requires bidirectional self-attention without decoder or cross-attention settings"
    );
    ensure!(
        config
            .position_embedding_type
            .as_deref()
            .is_none_or(|value| value == "absolute"),
        "position_embedding_type {:?} is unsupported for {namespace}; use absolute positions",
        config.position_embedding_type
    );
    let activation = match config.hidden_act.as_str() {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        value => anyhow::bail!(
            "hidden_act={value:?} is unsupported for {namespace}; supply the original GELU activation"
        ),
    };
    ensure!(
        config.layer_norm_eps.is_finite() && config.layer_norm_eps > 0.,
        "layer_norm_eps={} must be finite and positive; restore the original {namespace} normalization epsilon",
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
            "{namespace} {field}={value} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    ensure!(
        config.num_hidden_layers <= 512,
        "{namespace} num_hidden_layers={} exceeds the 512-layer import limit",
        config.num_hidden_layers
    );
    ensure!(
        config
            .hidden_size
            .is_multiple_of(config.num_attention_heads),
        "{namespace} hidden_size={} must divide evenly across num_attention_heads={}; restore the original head geometry",
        config.hidden_size,
        config.num_attention_heads
    );
    ensure!(
        config.pad_token_id < config.vocab_size,
        "{namespace} pad_token_id={} is not a token row in vocab_size={}; restore the original padding token",
        config.pad_token_id,
        config.vocab_size
    );
    let context = config.max_position_embeddings
        .checked_sub(config.pad_token_id + 1)
        .filter(|&count| count > 0)
        .with_context(|| format!(
            "{namespace} max_position_embeddings={} leaves no non-padding position rows after pad_token_id={}; restore the original position table geometry",
            config.max_position_embeddings, config.pad_token_id
        ))?;
    let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        let hidden = config.hidden_size;
        let vocab = config.vocab_size;
        let encoder = AbsoluteEncoder {
            embedding_projection: None,
            shared_groups: None,
            position_encoding: Default::default(),
            normalization: profile.normalization,
            norm_names: Default::default(),
            namespace,
            weight_prefix: profile.weight_prefix,
            hidden,
            intermediate: config.intermediate_size,
            layers: config.num_hidden_layers,
            vocab,
            positions: config.max_position_embeddings,
            context,
            token_types: Some(config.type_vocab_size),
            epsilon: config.layer_norm_eps,
            activation,
        };
        let model = encoder.definition(
            source,
            dtype,
            LayerLayout::Attention {
                roles: profile.layers,
                heads: config.num_attention_heads,
            },
            |roles, prefix, embedding| {
                if task == EncoderTask::MaskedLanguage {
                    return HEAD.bind(
                        roles,
                        source,
                        &encoder,
                        embedding,
                        config.tie_word_embeddings.unwrap_or(true),
                        Activation::GeluErf,
                    );
                }
                if matches!(
                    head,
                    CheckpointHead::Base | CheckpointHead::QuestionAnswering
                ) {
                    omit(
                        roles,
                        &qualified(prefix, "pooler.dense.weight"),
                        &[hidden, hidden],
                    )?;
                    omit(roles, &qualified(prefix, "pooler.dense.bias"), &[hidden])?;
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
        )?;
        Ok((
            model,
            EncoderPositions::PaddingOffset {
                pad_id: config.pad_token_id as i64,
            },
        ))
    }))
}
