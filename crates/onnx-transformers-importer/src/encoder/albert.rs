use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{
        AbsoluteEncoder, LayerRoles, SharedLayerGroups, hidden_states_head, omit, qualified,
    },
    checkpoint_head,
    masked_lm::MaskedLmRoles,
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
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_probs_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout_prob")]
    _classifier_dropout_prob: Option<IgnoredAny>,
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

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read ALBERT config.json; supply the original data-only ALBERT config")?;
    let head = checkpoint_head(c.architectures.as_deref(), "Albert")?;
    ensure!(
        matches!(head, CheckpointHead::Base | CheckpointHead::MaskedLanguage)
            && matches!(task, EncoderTask::Features | EncoderTask::MaskedLanguage),
        "ALBERT import supports feature extraction and masked-language logits; supply an AlbertModel or AlbertForMaskedLM checkpoint and select a matching task"
    );
    task.validate_checkpoint(head, "ALBERT")?;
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
        heads: c.num_attention_heads,
        vocab: c.vocab_size,
        positions: c.max_position_embeddings,
        context: c.max_position_embeddings,
        token_types: Some(c.type_vocab_size),
        epsilon,
        activation,
    };
    let tied = c.tie_word_embeddings.unwrap_or(true);
    Ok(Box::new(move |source| {
        let definition =
            encoder.definition(source, dtype, &LAYERS, |roles, prefix, embedding| {
                let pooler = qualified(prefix, "pooler");
                let hidden = encoder.hidden;
                omit(roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
                omit(roles, &format!("{pooler}.bias"), &[hidden])?;
                if task == EncoderTask::MaskedLanguage {
                    HEAD.bind(roles, source, &encoder, embedding, tied, activation)
                } else {
                    if head == CheckpointHead::MaskedLanguage {
                        HEAD.omit(roles, &encoder)?;
                    }
                    Ok(hidden_states_head(hidden))
                }
            })?;
        Ok((definition, EncoderPositions::SequenceOrder))
    }))
}
