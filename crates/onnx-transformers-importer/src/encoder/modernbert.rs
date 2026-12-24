use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{hidden_states_head, qualified},
    checkpoint_head,
    classification::task_labels,
    masked_lm::{MaskedLmGeometry, MaskedLmRoles},
};
use crate::{Roles, config::declared_dtype};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights, RotaryFactors, RotaryLayout},
        encoder::{
            ClassificationHead, ClassificationTask, EncoderDefinition, EncoderFfn, EncoderHead,
            EncoderLayerDefinition, EncoderNormPlacement, EncoderPooling, EncoderPosEncoding,
            EncoderPositions, EncoderQkNorm, NormSpec, SplitGateOrder,
        },
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum AttentionKind {
    FullAttention,
    SlidingAttention,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: Option<String>,
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RopeByAttention {
    full_attention: Option<Rope>,
    sliding_attention: Option<Rope>,
}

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
    hidden_activation: Option<String>,
    classifier_activation: Option<String>,
    classifier_pooling: Option<String>,
    layer_norm_eps: Option<f32>,
    norm_eps: Option<f32>,
    norm_bias: Option<bool>,
    attention_bias: Option<bool>,
    mlp_bias: Option<bool>,
    classifier_bias: Option<bool>,
    decoder_bias: Option<bool>,
    tie_word_embeddings: Option<bool>,
    position_embedding_type: Option<String>,
    global_attn_every_n_layers: Option<NonZeroUsize>,
    layer_types: Option<Vec<AttentionKind>>,
    local_attention: Option<usize>,
    global_rope_theta: Option<f64>,
    local_rope_theta: Option<f64>,
    rope_parameters: Option<RopeByAttention>,
    rope_scaling: Option<IgnoredAny>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "classifier_dropout")]
    _classifier_dropout: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "embedding_dropout")]
    _embedding_dropout: Option<IgnoredAny>,
    #[serde(rename = "mlp_dropout")]
    _mlp_dropout: Option<IgnoredAny>,
    #[serde(rename = "deterministic_flash_attn")]
    _deterministic_flash_attn: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "reference_compile")]
    _reference_compile: Option<IgnoredAny>,
    #[serde(rename = "unpad_no_grad")]
    _unpad_no_grad: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "initializer_cutoff_factor")]
    _initializer_cutoff_factor: Option<IgnoredAny>,
    #[serde(rename = "sparse_prediction")]
    _sparse_prediction: Option<IgnoredAny>,
    #[serde(rename = "sparse_pred_ignore_index")]
    _sparse_pred_ignore_index: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "pad_token_id")]
    _pad_token_id: Option<IgnoredAny>,
    #[serde(rename = "cls_token_id")]
    _cls_token_id: Option<IgnoredAny>,
    #[serde(rename = "sep_token_id")]
    _sep_token_id: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

struct Geometry {
    head_width: usize,
    qkv_rows: usize,
    gate_up_rows: usize,
    ffn_activation: Activation,
    head_activation: Activation,
    epsilon: f32,
    global_base: f64,
    local_base: f64,
    local_width: usize,
    attention: Vec<AttentionKind>,
    classification: Option<(ClassificationTask, usize)>,
}

fn activation(value: Option<&str>, field: &str) -> Result<Activation> {
    match value.unwrap_or("gelu") {
        "gelu" => Ok(Activation::GeluErf),
        "gelu_new" | "gelu_pytorch_tanh" => Ok(Activation::GeluTanh),
        value => anyhow::bail!(
            "ModernBERT {field}={value:?} is unsupported; supply the original GELU activation"
        ),
    }
}

fn rope_base(spec: Option<&Rope>, legacy: Option<f64>, default: f64, field: &str) -> Result<f64> {
    if let Some(spec) = spec {
        ensure!(
            spec.rope_type
                .as_deref()
                .is_none_or(|value| value == "default"),
            "ModernBERT {field}.rope_type={:?} is unsupported; use the original default RoPE profile",
            spec.rope_type
        );
        ensure!(
            spec.rope_theta.zip(legacy).is_none_or(|(a, b)| a == b),
            "ModernBERT {field}.rope_theta disagrees with the legacy rotary base; restore consistent source configuration"
        );
    }
    let theta = spec
        .and_then(|s| s.rope_theta)
        .or(legacy)
        .unwrap_or(default);
    ensure!(
        theta.is_finite() && theta >= 1.,
        "ModernBERT {field} rotary base {theta} must be finite and at least one; restore the original base"
    );
    Ok(theta)
}

pub(crate) fn prepare(bytes: &[u8], task: EncoderTask) -> Result<PreparedEncoder> {
    let mut c: Config = serde_json::from_slice(bytes)
        .context("read ModernBERT config.json; supply the original data-only ModernBERT config")?;
    let head = checkpoint_head(c.architectures.as_deref(), "ModernBert")?;
    task.validate_checkpoint(head, "ModernBERT")?;
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    let classification = match head {
        CheckpointHead::SequenceClassification => {
            let pooling = match c.classifier_pooling.as_deref().unwrap_or("cls") {
                "cls" => ClassificationTask::SequenceCls,
                "mean" => ClassificationTask::SequenceMean,
                value => anyhow::bail!(
                    "ModernBERT classifier_pooling={value:?} is unsupported; restore the checkpoint's original cls or mean pooling"
                ),
            };
            Some((
                pooling,
                labels.context("resolve ModernBERT sequence label count")?,
            ))
        }
        CheckpointHead::TokenClassification => Some((
            ClassificationTask::Token,
            labels.context("resolve ModernBERT token label count")?,
        )),
        CheckpointHead::QuestionAnswering => Some((ClassificationTask::Span, 2)),
        CheckpointHead::Base | CheckpointHead::MaskedLanguage => None,
    };
    for (field, n) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
    ] {
        ensure!(
            n > 0 && i64::try_from(n).is_ok(),
            "ModernBERT {field}={n} must be positive and fit ONNX Int64; restore the original geometry"
        );
    }
    ensure!(
        (1..=512).contains(&c.num_hidden_layers)
            && c.hidden_size.is_multiple_of(c.num_attention_heads),
        "ModernBERT expects 1 to 512 layers and a hidden width divisible by the attention head count; got {} layers, hidden {}, heads {}",
        c.num_hidden_layers,
        c.hidden_size,
        c.num_attention_heads
    );
    let head_width = c.hidden_size / c.num_attention_heads;
    ensure!(
        head_width.is_multiple_of(2),
        "ModernBERT head width {head_width} must be even for full-head RoPE; restore the original head count"
    );
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|v| v == "absolute")
            && c.rope_scaling.is_none(),
        "ModernBERT requires its original default per-layer RoPE; scaled rotary or a different legacy position_embedding_type is unsupported"
    );
    ensure!(
        c.norm_eps.zip(c.layer_norm_eps).is_none_or(|(a, b)| a == b),
        "ModernBERT norm_eps disagrees with layer_norm_eps; restore the original LayerNorm epsilon"
    );
    let epsilon = c.norm_eps.or(c.layer_norm_eps).unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "ModernBERT LayerNorm epsilon {epsilon} must be finite and positive; restore norm_eps"
    );
    let interval = c.global_attn_every_n_layers.map_or(3, NonZeroUsize::get);
    let legacy_kind = |i: usize| {
        if i.is_multiple_of(interval) {
            AttentionKind::FullAttention
        } else {
            AttentionKind::SlidingAttention
        }
    };
    let attention = match c.layer_types.take() {
        Some(types) => {
            ensure!(
                types.len() == c.num_hidden_layers,
                "ModernBERT layer_types must declare one attention kind for each of {} layers; got {}",
                c.num_hidden_layers,
                types.len()
            );
            ensure!(
                c.global_attn_every_n_layers.is_none()
                    || types
                        .iter()
                        .copied()
                        .eq((0..c.num_hidden_layers).map(legacy_kind)),
                "ModernBERT layer_types disagrees with global_attn_every_n_layers; restore one original schedule"
            );
            types
        }
        None => (0..c.num_hidden_layers).map(legacy_kind).collect(),
    };
    let rope = c.rope_parameters.as_ref();
    let local_width = c.local_attention.unwrap_or(128);
    ensure!(
        i64::try_from(local_width).is_ok(),
        "ModernBERT local_attention={local_width} must fit ONNX Int64; restore the original window"
    );
    let g = Geometry {
        head_width,
        qkv_rows: c
            .hidden_size
            .checked_mul(3)
            .context("ModernBERT fused Q/K/V rows overflow; restore hidden_size")?,
        gate_up_rows: c
            .intermediate_size
            .checked_mul(2)
            .context("ModernBERT GeGLU rows overflow; restore intermediate_size")?,
        ffn_activation: activation(c.hidden_activation.as_deref(), "hidden_activation")?,
        head_activation: activation(c.classifier_activation.as_deref(), "classifier_activation")?,
        epsilon,
        global_base: rope_base(
            rope.and_then(|r| r.full_attention.as_ref()),
            c.global_rope_theta,
            160_000.,
            "full_attention",
        )?,
        local_base: rope_base(
            rope.and_then(|r| r.sliding_attention.as_ref()),
            c.local_rope_theta,
            10_000.,
            "sliding_attention",
        )?,
        local_width,
        attention,
        classification,
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    Ok(Box::new(move |source| {
        definition(c, g, dtype, head, task, source).map(|d| (d, EncoderPositions::SequenceOrder))
    }))
}

const HEAD: MaskedLmRoles = MaskedLmRoles {
    transform: "head.dense",
    norm: "head.norm",
    decoder_weight: "decoder.weight",
    decoder_biases: &["decoder.bias"],
};

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    head: CheckpointHead,
    task: EncoderTask,
    source: &AdmittedSafeTensors,
) -> Result<EncoderDefinition> {
    const WORDS: &str = "embeddings.tok_embeddings.weight";
    let prefixed = qualified("model", WORDS);
    let bare = source.tensors().any(|(name, _)| name == WORDS);
    let has_prefix = source.tensors().any(|(name, _)| name == prefixed);
    ensure!(
        bare != has_prefix,
        "ModernBERT requires exactly one embedding key ({WORDS} or {prefixed}); restore a single encoder namespace"
    );
    let prefix = if bare { "" } else { "model" };
    let key = |role: &str| qualified(prefix, role);
    let mut roles = Roles::new(source, &key(WORDS), dtype)?;
    let hidden = c.hidden_size;
    let norm_bias = c.norm_bias.unwrap_or(false);
    let attention_bias = c.attention_bias.unwrap_or(false);
    let mlp_bias = c.mlp_bias.unwrap_or(false);
    let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<_> {
        Ok(NormSpec {
            kind: NormalizationKind::Layer,
            weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: norm_bias
                .then(|| roles.take(&format!("{stem}.bias"), &[hidden]))
                .transpose()?,
            epsilon: g.epsilon,
        })
    };
    let embedding = roles.take(&key(WORDS), &[c.vocab_size, hidden])?;
    let embedding_norm = norm(&mut roles, &key("embeddings.norm"))?;
    let final_norm = norm(&mut roles, &key("final_norm"))?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for (index, kind) in g.attention.into_iter().enumerate() {
        let path = |role: &str| key(&format!("layers.{index}.{role}"));
        let local = kind == AttentionKind::SlidingAttention;
        layers.push(
            EncoderLayerDefinition {
                heads: c.num_attention_heads,
                kv_heads: c.num_attention_heads,
                head_width: g.head_width,
                attention_scale: (g.head_width as f32).sqrt().recip(),
                qkv: QkvWeights::Fused {
                    projection: roles.linear(
                        &path("attn.Wqkv"),
                        g.qkv_rows,
                        hidden,
                        attention_bias,
                    )?,
                    widths: [hidden; 3],
                    output_biases: None,
                },
                qk_norm: EncoderQkNorm::None,
                attn_out: roles.linear(&path("attn.Wo"), hidden, hidden, attention_bias)?,
                positional: EncoderPosEncoding::Rotary {
                    base: if local { g.local_base } else { g.global_base },
                    scale: 1.,
                    layout: RotaryLayout::SplitHalves,
                    rotary_width: g.head_width,
                    factors: RotaryFactors::None,
                    cos_sin_scale: 1.,
                    yarn: None,
                },
                symmetric_window: local.then_some(g.local_width),
                attn_norm: (index != 0)
                    .then(|| norm(&mut roles, &path("attn_norm")))
                    .transpose()?,
                attn_post_norm: None,
                attn_norm_2: None,
                ffn_norm: Some(norm(&mut roles, &path("mlp_norm"))?),
                ffn_post_norm: None,
                ffn_pre_dwconv: None,
                ffn: EncoderFfn::SplitGated {
                    projection: roles.linear(&path("mlp.Wi"), g.gate_up_rows, hidden, mlp_bias)?,
                    order: SplitGateOrder::GateUp,
                    down: roles.linear(&path("mlp.Wo"), hidden, c.intermediate_size, mlp_bias)?,
                    activation: g.ffn_activation,
                },
                per_layer_embed: None,
            }
            .into(),
        );
    }
    let head_geometry = MaskedLmGeometry {
        hidden,
        width: hidden,
        vocab: c.vocab_size,
        epsilon: g.epsilon,
        transform_bias: c.classifier_bias.unwrap_or(false),
        norm_bias,
        norm_names: Default::default(),
        decoder_bias: c.decoder_bias.unwrap_or(true),
    };
    let head = if task == EncoderTask::MaskedLanguage {
        HEAD.bind(
            &mut roles,
            source,
            head_geometry,
            &embedding,
            c.tie_word_embeddings.unwrap_or(true),
            g.head_activation,
        )?
    } else if let Some((kind, labels)) = g.classification {
        if task == EncoderTask::Features {
            HEAD.omit_transform(&mut roles, head_geometry)?;
            roles.omit("classifier.weight", &[labels, hidden])?;
            roles.omit("classifier.bias", &[labels])?;
            hidden_states_head(hidden)
        } else {
            EncoderHead::Classification(Box::new(ClassificationHead {
                task: kind,
                transform: Some(HEAD.bind_transform(
                    &mut roles,
                    head_geometry,
                    g.head_activation,
                )?),
                output: roles.linear("classifier", labels, hidden, true)?,
            }))
        }
    } else {
        if head == CheckpointHead::MaskedLanguage {
            HEAD.omit(&mut roles, head_geometry)?;
        }
        hidden_states_head(hidden)
    };
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected ModernBERT tensor {name:?}; restore the original encoder and declared task head"
        );
    }
    Ok(EncoderDefinition {
        arch: "modernbert".into(),
        hidden,
        context: c.max_position_embeddings,
        input_vocab: c.vocab_size,
        embedding,
        embedding_scale: 1.,
        token_embd_proj: None,
        token_types: None,
        position_embedding: None,
        embedding_norm: Some(embedding_norm),
        mask_embeddings: false,
        norm_placement: EncoderNormPlacement::PreNorm,
        per_layer_input: None,
        layers,
        first_layer_convolution: None,
        final_norm: Some(final_norm),
        head,
        pooling: EncoderPooling::None,
        t5_decoder: None,
        tensors: roles.bindings,
    })
}
