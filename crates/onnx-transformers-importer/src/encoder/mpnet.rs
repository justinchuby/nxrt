use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{
        AbsoluteEncoder, LayerLayout, LayerRoles, PositionEncoding, SharedRelativeBias,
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

const PAD_ID: i64 = 1;
const BUCKETS: usize = 32;
const MAX_DISTANCE: usize = 128;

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
    relative_attention_num_buckets: Option<usize>,
    pad_token_id: Option<i64>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    tie_word_embeddings: Option<bool>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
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
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
}

const LAYERS: LayerRoles = LayerRoles {
    root: "encoder.layer",
    query: "attention.attn.q",
    key: "attention.attn.k",
    value: "attention.attn.v",
    attention_output: "attention.attn.o",
    attention_norm: "attention.LayerNorm",
    ffn_up: "intermediate.dense",
    ffn_down: "output.dense",
    ffn_norm: "output.LayerNorm",
};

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

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read MPNet config.json; supply the original data-only MPNet config")?;
    let head = checkpoint_head(c.architectures.as_deref(), "MPNet")?;
    task.validate_checkpoint(head, "MPNet")?;
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    ensure!(
        c.pad_token_id.is_none_or(|id| id == PAD_ID)
            && c.relative_attention_num_buckets
                .is_none_or(|count| count == BUCKETS),
        "MPNet requires pad_token_id={PAD_ID} and relative_attention_num_buckets={BUCKETS}; got {:?} and {:?}, restore the original configuration",
        c.pad_token_id,
        c.relative_attention_num_buckets
    );
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "MPNet {field}={n} must be positive and fit ONNX Int64; restore the original geometry"
        );
    }
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.hidden_size.is_multiple_of(c.num_attention_heads)
            && c.vocab_size > PAD_ID as usize,
        "MPNet expects 1 to 512 layers, a hidden width divisible by the head count and padding id inside the vocabulary; got {} layers, hidden {}, heads {}, vocab {}",
        c.num_hidden_layers,
        c.hidden_size,
        c.num_attention_heads,
        c.vocab_size
    );
    let context = c.max_position_embeddings.checked_sub(PAD_ID as usize + 1).filter(|&n| n > 0)
        .context("MPNet max_position_embeddings does not leave any rows after its reserved positions; restore the original table")?;
    let epsilon = c.layer_norm_eps.unwrap_or(1e-12);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "MPNet layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        other => anyhow::bail!(
            "MPNet hidden_act={other:?} is unsupported; supply the original GELU activation"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let encoder = AbsoluteEncoder {
        namespace: "mpnet",
        weight_prefix: "mpnet",
        hidden: c.hidden_size,
        embedding_projection: None,
        intermediate: c.intermediate_size,
        layers: c.num_hidden_layers,
        shared_groups: None,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context,
        token_types: None,
        position_encoding: PositionEncoding::LearnedWithRelativeBias(SharedRelativeBias {
            table: "encoder.relative_attention_bias.weight",
            buckets: BUCKETS,
            max_distance: MAX_DISTANCE,
        }),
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
                let pooler = qualified(prefix, "pooler.dense");
                let hidden = encoder.hidden;
                omit(roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
                omit(roles, &format!("{pooler}.bias"), &[hidden])?;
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
                }
                if task == EncoderTask::MaskedLanguage {
                    HEAD.bind(
                        roles,
                        source,
                        &encoder,
                        embedding,
                        tied,
                        Activation::GeluErf,
                    )
                } else {
                    if head == CheckpointHead::MaskedLanguage {
                        HEAD.omit(roles, &encoder)?;
                    }
                    Ok(hidden_states_head(hidden))
                }
            },
        )?;
        Ok((
            definition,
            EncoderPositions::PaddingOffset { pad_id: PAD_ID },
        ))
    }))
}
