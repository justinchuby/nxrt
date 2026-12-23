use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{hidden_states_head, omit_position_ids, qualified},
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::{BERT_HEAD, MaskedLmGeometry, MaskedLmRoles},
};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights},
        encoder::{
            DisentangledPosition, DisentangledScale, EmbeddingProjectionOrder, EncoderActivation,
            EncoderDefinition, EncoderEmbeddingProjection, EncoderFfn, EncoderLayerDefinition,
            EncoderNormPlacement, EncoderPooling, EncoderPosEncoding, EncoderPositions,
            EncoderQkNorm, FirstLayerConvolution, NormSpec, RelativeProjection,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(untagged)]
enum PositionTerms {
    Pipe(String),
    List(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    embedding_size: Option<usize>,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    attention_head_size: Option<usize>,
    vocab_size: usize,
    max_position_embeddings: usize,
    max_relative_positions: Option<i64>,
    position_buckets: Option<i64>,
    type_vocab_size: Option<usize>,
    position_biased_input: Option<bool>,
    relative_attention: Option<bool>,
    pos_att_type: Option<PositionTerms>,
    norm_rel_ebd: Option<String>,
    share_att_key: Option<bool>,
    talking_head: Option<bool>,
    conv_kernel_size: Option<usize>,
    conv_groups: Option<usize>,
    conv_act: Option<String>,
    hidden_act: Option<String>,
    pooler_hidden_act: Option<String>,
    pooler_hidden_size: Option<usize>,
    layer_norm_eps: Option<f32>,
    tie_word_embeddings: Option<bool>,
    legacy: Option<bool>,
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
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "pooler_dropout")]
    _pooler_dropout: Option<IgnoredAny>,
    #[serde(rename = "cls_dropout")]
    _cls_dropout: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
}

const MLM: MaskedLmRoles = MaskedLmRoles {
    transform: "lm_predictions.lm_head.dense",
    norm: "lm_predictions.lm_head.LayerNorm",
    decoder_weight: "lm_predictions.lm_head.decoder.weight",
    decoder_biases: &["lm_predictions.lm_head.bias"],
};

struct Geometry {
    embedding_width: usize,
    type_vocab: usize,
    convolution: Option<(usize, usize, EncoderActivation)>,
    c2p: bool,
    p2c: bool,
    max_distance: usize,
    buckets: Option<usize>,
    norm_relative: bool,
    epsilon: f32,
    activation: Activation,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Original,
    V2,
}

fn activation(name: &str, field: &str) -> Result<Activation> {
    Ok(match name {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        _ => anyhow::bail!(
            "DeBERTa {field}={name:?} is unsupported; supply an original GELU, ReLU or SiLU profile"
        ),
    })
}

fn encoder_activation(name: &str, field: &str) -> Result<EncoderActivation> {
    if name == "tanh" {
        Ok(EncoderActivation::Tanh)
    } else {
        activation(name, field).map(EncoderActivation::Elementwise)
    }
}

fn geometry(c: &Config) -> Result<Geometry> {
    let embedding_width = c.embedding_size.unwrap_or(c.hidden_size);
    let type_vocab = c.type_vocab_size.unwrap_or(0);
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
        ("embedding_size", embedding_width),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "DeBERTa {field}={n} must be positive and fit ONNX Int64; restore the original dimensions"
        );
    }
    let hidden = c.hidden_size;
    let heads = c.num_attention_heads;
    ensure!(
        c.num_hidden_layers <= 512
            && hidden.is_multiple_of(heads)
            && c.attention_head_size.is_none_or(|n| n == hidden / heads),
        "DeBERTa requires at most 512 layers and equal head widths summing to hidden_size; restore the original supported geometry"
    );
    ensure!(
        i64::try_from(type_vocab).is_ok(),
        "DeBERTa type_vocab_size={type_vocab} exceeds ONNX Int64; restore the original segment table"
    );
    ensure!(
        c.relative_attention == Some(true),
        "DeBERTa requires disentangled relative attention; supply an original relative-attention v2/v3 checkpoint"
    );
    let kernel = c.conv_kernel_size.unwrap_or(0);
    let convolution = if kernel == 0 {
        None
    } else {
        let groups = c.conv_groups.unwrap_or(1);
        ensure!(
            !kernel.is_multiple_of(2)
                && i64::try_from(kernel).is_ok()
                && groups > 0
                && hidden.is_multiple_of(groups),
            "DeBERTa conv_kernel_size={kernel} and conv_groups={groups} require an odd Int64 kernel and positive groups dividing hidden_size={hidden}; restore the original convolution geometry"
        );
        Some((
            kernel,
            groups,
            encoder_activation(c.conv_act.as_deref().unwrap_or("tanh"), "conv_act")?,
        ))
    };
    let mut c2p = false;
    let mut p2c = false;
    let mut admit = |term: &str| {
        match term.trim() {
            "c2p" if !c2p => c2p = true,
            "p2c" if !p2c => p2c = true,
            _ => anyhow::bail!(
                "DeBERTa pos_att_type contains unsupported or duplicate term {term:?}; restore the original c2p/p2c list"
            ),
        }
        Ok(())
    };
    match &c.pos_att_type {
        Some(PositionTerms::Pipe(terms)) => terms.split('|').try_for_each(&mut admit)?,
        Some(PositionTerms::List(terms)) => terms.iter().try_for_each(|term| admit(term))?,
        None => (),
    }
    ensure!(
        c2p || p2c,
        "DeBERTa pos_att_type must declare c2p and/or p2c for disentangled attention"
    );
    let positive = |n: Option<i64>| n.filter(|&n| n > 0).map(usize::try_from).transpose();
    let max_distance = positive(c.max_relative_positions)
        .context("DeBERTa max_relative_positions exceeds platform dimensions")?
        .unwrap_or(c.max_position_embeddings);
    let buckets = positive(c.position_buckets)
        .context("DeBERTa position_buckets exceeds platform dimensions")?;
    let span = buckets.unwrap_or(max_distance);
    ensure!(
        span.checked_mul(2)
            .is_some_and(|n| i64::try_from(n).is_ok())
            && buckets.is_none_or(|b| b >= 4 && b.is_multiple_of(2) && max_distance > b / 2 + 1),
        "DeBERTa relative position span is invalid: max distance {max_distance}, buckets {buckets:?}; logarithmic buckets require at least four even buckets and max distance above the midpoint"
    );
    let norm_relative = match c.norm_rel_ebd.as_deref().unwrap_or("none") {
        "none" => false,
        "layer_norm" => true,
        value => anyhow::bail!(
            "DeBERTa norm_rel_ebd={value:?} is unsupported; use the original none or layer_norm profile"
        ),
    };
    let epsilon = c.layer_norm_eps.unwrap_or(1e-7);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "DeBERTa layer_norm_eps={epsilon} must be finite and positive; restore the original normalization epsilon"
    );
    Ok(Geometry {
        embedding_width,
        type_vocab,
        convolution,
        c2p,
        p2c,
        max_distance,
        buckets,
        norm_relative,
        epsilon,
        activation: activation(c.hidden_act.as_deref().unwrap_or("gelu"), "hidden_act")?,
    })
}

pub(crate) fn prepare_original(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare(bytes, task, Family::Original)
}

pub(crate) fn prepare_v2(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    prepare(bytes, task, Family::V2)
}

fn prepare(bytes: &[u8], task: EncoderTask, family: Family) -> Result<PreparedEncoder> {
    let (name, class, arch) = match family {
        Family::Original => ("DeBERTa", "Deberta", "deberta"),
        Family::V2 => ("DeBERTa-v2/v3", "DebertaV2", "deberta-v2"),
    };
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {name} config.json; supply the original data-only config")
    })?;
    let head = checkpoint_head(c.architectures.as_deref(), class)?;
    task.validate_checkpoint(head, name)?;
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    let g = geometry(&c)?;
    ensure!(
        !c.talking_head.unwrap_or(false),
        "{name} talking-head projections are unsupported; use a checkpoint without talking_head"
    );
    let grouped_width = if family == Family::Original {
        ensure!(
            g.buckets.is_none()
                && !g.norm_relative
                && g.convolution.is_none()
                && !c.share_att_key.unwrap_or(false),
            "original DeBERTa requires linear relative offsets and separate position projections; remove v2-only bucket, normalization, convolution or shared-key settings"
        );
        Some(
            c.hidden_size
                .checked_mul(3)
                .filter(|&n| i64::try_from(n).is_ok())
                .context("DeBERTa head-interleaved QKV width exceeds ONNX Int64")?,
        )
    } else {
        None
    };
    let classifier = ClassifierRoles {
        transform: "pooler.dense",
        output: "classifier",
        activation: encoder_activation(
            c.pooler_hidden_act.as_deref().unwrap_or("gelu"),
            "pooler_hidden_act",
        )?,
    };
    ensure!(
        head != CheckpointHead::SequenceClassification
            || c.pooler_hidden_size.is_none_or(|n| n == c.hidden_size),
        "DeBERTa pooler_hidden_size must match hidden_size; restore the original classifier geometry"
    );
    ensure!(
        head != CheckpointHead::MaskedLanguage
            || c.legacy.unwrap_or(true)
            || g.embedding_width == c.hidden_size,
        "non-legacy DeBERTa masked-language projection requires embedding_size equal to hidden_size; restore the original compatible MLM head"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        const WORDS: &str = "embeddings.word_embeddings.weight";
        const PREFIXED: &str = "deberta.embeddings.word_embeddings.weight";
        let bare = source.tensors().any(|(name, _)| name == WORDS);
        let wrapped = source.tensors().any(|(name, _)| name == PREFIXED);
        ensure!(
            bare != wrapped,
            "DeBERTa must contain exactly one of {WORDS:?} or {PREFIXED:?}; restore the original checkpoint namespace"
        );
        let prefix = if bare { "" } else { "deberta" };
        let key = |role: &str| qualified(prefix, role);
        let mut roles = Roles::new(source, &key(WORDS), dtype)?;
        let hidden = c.hidden_size;
        let heads = c.num_attention_heads;
        let head_width = hidden / heads;
        let attention_scale = ((head_width as f32)
            * f32::from(1 + u8::from(g.c2p) + u8::from(g.p2c)))
        .sqrt()
        .recip();
        let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<_> {
            Ok(NormSpec {
                kind: NormalizationKind::Layer,
                weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
                bias: Some(roles.take(&format!("{stem}.bias"), &[hidden])?),
                epsilon: g.epsilon,
            })
        };
        let embedding = roles.take(&key(WORDS), &[c.vocab_size, g.embedding_width])?;
        let token_types = (g.type_vocab > 0)
            .then(|| {
                roles.take(
                    &key("embeddings.token_type_embeddings.weight"),
                    &[g.type_vocab, g.embedding_width],
                )
            })
            .transpose()?;
        let token_embd_proj = (g.embedding_width != hidden)
            .then(|| -> Result<_> {
                Ok(EncoderEmbeddingProjection {
                    input_width: g.embedding_width,
                    weights: roles.linear(
                        &key("embeddings.embed_proj"),
                        hidden,
                        g.embedding_width,
                        false,
                    )?,
                    order: EmbeddingProjectionOrder::ProjectThenNormalize,
                })
            })
            .transpose()?;
        let embedding_norm = Some(norm(&mut roles, &key("embeddings.LayerNorm"))?);
        let position_embedding = c
            .position_biased_input
            .unwrap_or(true)
            .then(|| {
                roles.take(
                    &key("embeddings.position_embeddings.weight"),
                    &[c.max_position_embeddings, g.embedding_width],
                )
            })
            .transpose()?;
        omit_position_ids(
            &mut roles,
            source,
            &key("embeddings.position_ids"),
            c.max_position_embeddings,
        )?;
        let table = roles.take(
            &key("encoder.rel_embeddings.weight"),
            &[2 * g.buckets.unwrap_or(g.max_distance), hidden],
        )?;
        let relative_norm = g
            .norm_relative
            .then(|| norm(&mut roles, &key("encoder.LayerNorm")))
            .transpose()?;
        let first_layer_convolution = g
            .convolution
            .map(|(kernel, groups, activation)| -> Result<_> {
                Ok(FirstLayerConvolution {
                    weight: roles.take(
                        &key("encoder.conv.conv.weight"),
                        &[hidden, hidden / groups, kernel],
                    )?,
                    bias: roles.take(&key("encoder.conv.conv.bias"), &[hidden])?,
                    groups,
                    activation,
                    norm: norm(&mut roles, &key("encoder.conv.LayerNorm"))?,
                })
            })
            .transpose()?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let path = |role: &str| key(&format!("encoder.layer.{i}.{role}"));
            let mut relative = |role, bias| -> Result<_> {
                if c.share_att_key.unwrap_or(false) {
                    Ok(RelativeProjection::Shared)
                } else {
                    Ok(RelativeProjection::Separate(roles.linear(
                        &path(role),
                        hidden,
                        hidden,
                        bias,
                    )?))
                }
            };
            let (position_key, position_query, scale) = match family {
                Family::Original => (
                    ("attention.self.pos_proj", false),
                    ("attention.self.pos_q_proj", true),
                    DisentangledScale::QueriesAndPositionQueries,
                ),
                Family::V2 => (
                    ("attention.self.pos_key_proj", true),
                    ("attention.self.pos_query_proj", false),
                    DisentangledScale::KeysAndRelativeScores,
                ),
            };
            let content_to_position = g
                .c2p
                .then(|| relative(position_key.0, position_key.1))
                .transpose()?;
            let position_to_content = g
                .p2c
                .then(|| relative(position_query.0, position_query.1))
                .transpose()?;
            let qkv = if let Some(width) = grouped_width {
                QkvWeights::Grouped {
                    projection: roles.linear(
                        &path("attention.self.in_proj"),
                        width,
                        hidden,
                        false,
                    )?,
                    groups: heads,
                    widths: [head_width; 3],
                    output_biases: [
                        Some(roles.take(&path("attention.self.q_bias"), &[hidden])?),
                        None,
                        Some(roles.take(&path("attention.self.v_bias"), &[hidden])?),
                    ],
                }
            } else {
                QkvWeights::Separate {
                    query: roles.linear(
                        &path("attention.self.query_proj"),
                        hidden,
                        hidden,
                        true,
                    )?,
                    key: roles.linear(&path("attention.self.key_proj"), hidden, hidden, true)?,
                    value: roles.linear(
                        &path("attention.self.value_proj"),
                        hidden,
                        hidden,
                        true,
                    )?,
                }
            };
            layers.push(
                EncoderLayerDefinition {
                    heads,
                    kv_heads: heads,
                    head_width,
                    attention_scale,
                    qkv,
                    qk_norm: EncoderQkNorm::None,
                    attn_out: roles.linear(
                        &path("attention.output.dense"),
                        hidden,
                        hidden,
                        true,
                    )?,
                    positional: EncoderPosEncoding::Disentangled(Box::new(DisentangledPosition {
                        table: table.clone(),
                        norm: relative_norm.clone(),
                        max_distance: g.max_distance,
                        buckets: g.buckets,
                        scale,
                        content_to_position,
                        position_to_content,
                    })),
                    symmetric_window: None,
                    attn_norm: None,
                    attn_post_norm: Some(norm(&mut roles, &path("attention.output.LayerNorm"))?),
                    attn_norm_2: None,
                    ffn_norm: None,
                    ffn_post_norm: Some(norm(&mut roles, &path("output.LayerNorm"))?),
                    ffn_pre_dwconv: None,
                    ffn: EncoderFfn::Plain {
                        up: roles.linear(
                            &path("intermediate.dense"),
                            c.intermediate_size,
                            hidden,
                            true,
                        )?,
                        down: roles.linear(
                            &path("output.dense"),
                            hidden,
                            c.intermediate_size,
                            true,
                        )?,
                        activation: g.activation,
                    },
                    per_layer_embed: None,
                }
                .into(),
            );
        }
        let task_head = match head {
            CheckpointHead::MaskedLanguage => {
                let legacy = c.legacy.unwrap_or(true);
                let mlm = if legacy { &BERT_HEAD } else { &MLM };
                let geometry = MaskedLmGeometry {
                    hidden,
                    width: g.embedding_width,
                    vocab: c.vocab_size,
                    epsilon: g.epsilon,
                    transform_bias: true,
                    norm_bias: true,
                    norm_names: Default::default(),
                    decoder_bias: true,
                };
                if task == EncoderTask::MaskedLanguage {
                    mlm.bind(
                        &mut roles,
                        source,
                        geometry,
                        &embedding,
                        !legacy || c.tie_word_embeddings.unwrap_or(true),
                        g.activation,
                    )?
                } else {
                    mlm.omit(&mut roles, geometry)?;
                    hidden_states_head(hidden)
                }
            }
            CheckpointHead::SequenceClassification => {
                let labels = labels.context("resolve DeBERTa sequence label count")?;
                if task == EncoderTask::SequenceClassification {
                    classifier.bind(&mut roles, classifier.transform, hidden, labels)?
                } else {
                    classifier.omit(&mut roles, classifier.transform, hidden, labels)?;
                    hidden_states_head(hidden)
                }
            }
            CheckpointHead::TokenClassification => token_classifier(
                &mut roles,
                hidden,
                labels.context("resolve DeBERTa token label count")?,
                task,
            )?,
            CheckpointHead::QuestionAnswering => span_prediction(&mut roles, hidden, task)?,
            CheckpointHead::Base => hidden_states_head(hidden),
        };
        if let Some(name) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected DeBERTa tensor {name:?}; restore the original encoder and declared task weights"
            );
        }
        Ok((
            EncoderDefinition {
                arch: arch.into(),
                hidden,
                context: c.max_position_embeddings,
                input_vocab: c.vocab_size,
                embedding,
                embedding_scale: 1.,
                token_embd_proj,
                token_types,
                position_embedding,
                embedding_norm,
                mask_embeddings: true,
                norm_placement: EncoderNormPlacement::PostNorm,
                per_layer_input: None,
                layers,
                first_layer_convolution,
                final_norm: None,
                head: task_head,
                pooling: EncoderPooling::None,
                t5_decoder: None,
                tensors: roles.bindings,
            },
            EncoderPositions::SequenceOrder,
        ))
    }))
}
