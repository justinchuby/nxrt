use super::{
    CheckpointHead, EncoderTask, PreparedEncoder,
    absolute::{hidden_states_head, omit, qualified},
    checkpoint_head,
    classification::{ClassifierRoles, span_prediction, task_labels, token_classifier},
    masked_lm::{MaskedLmGeometry, MaskedLmRoles},
};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        dense::{NormalizationKind, QkvWeights, RotaryFactors, RotaryLayout},
        encoder::{
            EncoderActivation, EncoderDefinition, EncoderFfn, EncoderLayerDefinition,
            EncoderNormPlacement, EncoderPooling, EncoderPosEncoding, EncoderPositions,
            EncoderQkNorm, NormSpec, SplitGateOrder,
        },
    },
    nn::Activation,
};
use serde::Deserialize;
use std::collections::BTreeMap;

pub(crate) const GTE: FamilyRegistration = FamilyRegistration::new("gte")
    .with_encoder(|bytes, task| prepare(bytes, task, &GTE_PROFILE), true);
pub(crate) const JINA: FamilyRegistration = FamilyRegistration::new("jina_embeddings_v3")
    .with_encoder(|bytes, task| prepare(bytes, task, &JINA_PROFILE), true);
pub(crate) const NOMIC: FamilyRegistration = FamilyRegistration::new("nomic_bert")
    .with_encoder(|bytes, task| prepare(bytes, task, &NOMIC_PROFILE), true);

const GTE_PROFILE: Profile = Profile {
    name: "gte",
    stem: "Gte",
    prefix: "gte",
    theta: 160_000.,
    epsilon: 1e-12,
    segments: 1,
    allow_no_segments: true,
    attention_bias: true,
    ffn: Ffn::Gated { down_bias: true },
    legacy: Legacy {
        layer: "encoder.layer",
        embedding_norm: "embeddings.LayerNorm",
        qkv: "attention.qkv_proj",
        output: "attention.o_proj",
        attention_norm: "attn_ln",
        ffn_norm: "mlp_ln",
        ffn: Ffn::FusedUpGate,
        mlm_norm: Some("lm_head.norm"),
        extra_prefix: Some("new"),
    },
    activation: "gelu",
    mlm: GTE_MLM,
    mlm_uses_hidden_act: false,
    qa: false,
    sequence: POOLER,
};
const JINA_PROFILE: Profile = Profile {
    name: "jina_embeddings_v3",
    stem: "JinaEmbeddingsV3",
    prefix: "roberta",
    theta: 20_000.,
    epsilon: 1e-5,
    segments: 1,
    allow_no_segments: false,
    attention_bias: true,
    ffn: Ffn::Plain,
    legacy: Legacy {
        layer: "encoder.layers",
        embedding_norm: "emb_ln",
        qkv: "mixer.Wqkv",
        output: "mixer.out_proj",
        attention_norm: "norm1",
        ffn_norm: "norm2",
        ffn: Ffn::Plain,
        mlm_norm: None,
        extra_prefix: None,
    },
    activation: "gelu",
    mlm: ROBERTA_MLM,
    mlm_uses_hidden_act: false,
    qa: true,
    sequence: ROBERTA_CLASSIFIER,
};
const NOMIC_PROFILE: Profile = Profile {
    name: "nomic_bert",
    stem: "NomicBert",
    prefix: "nomic_bert",
    theta: 1_000.,
    epsilon: 1e-12,
    segments: 2,
    allow_no_segments: false,
    attention_bias: false,
    ffn: Ffn::Gated { down_bias: false },
    legacy: Legacy {
        layer: "encoder.layers",
        embedding_norm: "emb_ln",
        qkv: "attn.Wqkv",
        output: "attn.out_proj",
        attention_norm: "norm1",
        ffn_norm: "norm2",
        ffn: Ffn::LegacyGated,
        mlm_norm: None,
        extra_prefix: None,
    },
    activation: "silu",
    mlm: NOMIC_MLM,
    mlm_uses_hidden_act: true,
    qa: false,
    sequence: POOLER,
};

const GTE_MLM: MaskedLmRoles = MaskedLmRoles {
    transform: "lm_head.dense",
    norm: "lm_head.layer_norm",
    decoder_weight: "lm_head.decoder.weight",
    decoder_biases: &["lm_head.decoder.bias"],
};
const ROBERTA_MLM: MaskedLmRoles = MaskedLmRoles {
    decoder_biases: &["lm_head.bias", "lm_head.decoder.bias"],
    ..GTE_MLM
};
const NOMIC_MLM: MaskedLmRoles = MaskedLmRoles {
    transform: "cls.predictions.transform.dense",
    norm: "cls.predictions.transform.layer_norm",
    decoder_weight: "cls.predictions.decoder.weight",
    decoder_biases: &["cls.predictions.bias", "cls.predictions.decoder.bias"],
};
const POOLER: ClassifierRoles = ClassifierRoles {
    transform: "pooler.dense",
    output: "classifier",
    activation: EncoderActivation::Tanh,
};
const ROBERTA_CLASSIFIER: ClassifierRoles = ClassifierRoles {
    transform: "classifier.dense",
    output: "classifier.out_proj",
    activation: EncoderActivation::Tanh,
};

#[derive(Clone, Copy)]
enum Ffn {
    Gated { down_bias: bool },
    Plain,
    FusedUpGate,
    LegacyGated,
}

struct Legacy {
    layer: &'static str,
    embedding_norm: &'static str,
    qkv: &'static str,
    output: &'static str,
    attention_norm: &'static str,
    ffn_norm: &'static str,
    ffn: Ffn,
    mlm_norm: Option<&'static str>,
    extra_prefix: Option<&'static str>,
}

struct Profile {
    name: &'static str,
    stem: &'static str,
    prefix: &'static str,
    theta: f64,
    epsilon: f32,
    segments: usize,
    allow_no_segments: bool,
    attention_bias: bool,
    ffn: Ffn,
    legacy: Legacy,
    activation: &'static str,
    mlm: MaskedLmRoles,
    mlm_uses_hidden_act: bool,
    qa: bool,
    sequence: ClassifierRoles,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    factor: Option<f32>,
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: Option<usize>,
    vocab_size: usize,
    max_position_embeddings: usize,
    type_vocab_size: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<Rope>,
    rope_theta: Option<f64>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    position_embedding_type: Option<String>,
    tie_word_embeddings: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
}

struct Geometry {
    width: usize,
    rows: usize,
    segments: usize,
    epsilon: f32,
    base: f64,
    scale: f32,
    activation: Activation,
    labels: Option<usize>,
}

fn rotary(c: &Config, profile: &Profile) -> Result<(f64, f32)> {
    ensure!(
        c.rope_parameters.is_none() || c.rope_scaling.is_none(),
        "{} config defines both rope_parameters and rope_scaling; keep one original declaration",
        profile.name
    );
    let rope = c.rope_parameters.as_ref().or(c.rope_scaling.as_ref());
    let declared_base = rope.and_then(|r| r.rope_theta);
    ensure!(
        declared_base.zip(c.rope_theta).is_none_or(|(a, b)| a == b),
        "{} rope_theta conflicts with the nested declaration; restore the original base",
        profile.name
    );
    let base = declared_base.or(c.rope_theta).unwrap_or(profile.theta);
    ensure!(
        base.is_finite() && base >= 1.,
        "{} rotary base {base} is invalid; supply a finite base at least one",
        profile.name
    );
    let factor = rope.and_then(|r| r.factor);
    let scale = match rope
        .and_then(|r| r.rope_type.as_deref())
        .unwrap_or("default")
    {
        "default" if factor.is_none() => 1.,
        "linear" => factor.filter(|x| x.is_finite() && *x >= 1.).context(
            "linear RoPE requires a finite factor at least one; restore the source factor",
        )?,
        other => anyhow::bail!(
            "{} unsupported RoPE declaration {other:?} with factor {factor:?}; use default or linear RoPE",
            profile.name
        ),
    };
    Ok((base, scale))
}

fn prepare(bytes: &[u8], task: EncoderTask, profile: &'static Profile) -> Result<PreparedEncoder> {
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!(
            "read {} config.json; supply the original Transformers config",
            profile.name
        )
    })?;
    ensure!(
        c.model_type == profile.name
            && !c.is_decoder.unwrap_or(false)
            && !c.add_cross_attention.unwrap_or(false),
        "{} requires its original bidirectional encoder config",
        profile.name
    );
    ensure!(
        c.position_embedding_type
            .as_deref()
            .is_none_or(|p| matches!(p, "rope" | "rotary")),
        "{} position_embedding_type {:?} is not rotary; supply the upstream rotary architecture",
        profile.name,
        c.position_embedding_type
    );
    let head = checkpoint_head(c.architectures.as_deref(), profile.stem)?;
    ensure!(
        profile.qa || head != CheckpointHead::QuestionAnswering,
        "{} does not define a question-answering checkpoint head",
        profile.name
    );
    task.validate_checkpoint(head, profile.name)?;
    let labels = task_labels(head, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
    for (field, value) in [
        ("hidden_size", c.hidden_size),
        ("intermediate_size", c.intermediate_size),
        ("num_hidden_layers", c.num_hidden_layers),
        ("num_attention_heads", c.num_attention_heads),
        ("vocab_size", c.vocab_size),
        ("max_position_embeddings", c.max_position_embeddings),
    ] {
        ensure!(
            value > 0 && i64::try_from(value).is_ok(),
            "{} {field}={value} must be a positive ONNX Int64 dimension",
            profile.name
        );
    }
    ensure!(
        c.num_hidden_layers <= 512,
        "{} num_hidden_layers exceeds the importer limit of 512",
        profile.name
    );
    let width = match c.head_dim {
        Some(width) => width,
        None => {
            ensure!(
                c.hidden_size.is_multiple_of(c.num_attention_heads),
                "{} hidden_size={} must divide across {} attention heads or explicitly declare head_dim",
                profile.name,
                c.hidden_size,
                c.num_attention_heads
            );
            c.hidden_size / c.num_attention_heads
        }
    };
    ensure!(
        width > 0 && width.is_multiple_of(2),
        "{} rotary head_dim={width} must be positive and even",
        profile.name
    );
    let rows = width
        .checked_mul(c.num_attention_heads)
        .filter(|n| i64::try_from(*n).is_ok())
        .context(
            "attention projection rows overflow ONNX Int64; restore the checkpoint geometry",
        )?;
    let epsilon = c.layer_norm_eps.unwrap_or(profile.epsilon);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{} layer_norm_eps={epsilon} must be finite and positive",
        profile.name
    );
    let segments = c.type_vocab_size.unwrap_or(profile.segments);
    ensure!(
        (segments != 0 || profile.allow_no_segments) && i64::try_from(segments).is_ok(),
        "{} type_vocab_size={segments} is invalid; restore the original segment vocabulary size",
        profile.name
    );
    let activation = match c.hidden_act.as_deref().unwrap_or(profile.activation) {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "silu" | "swish" => Activation::Silu,
        "relu" => Activation::Relu,
        other => anyhow::bail!(
            "{} hidden_act={other:?} is unsupported; restore a supported source activation",
            profile.name
        ),
    };
    let (base, scale) = rotary(&c, profile)?;
    let g = Geometry {
        width,
        rows,
        segments,
        epsilon,
        base,
        scale,
        activation,
        labels,
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "{} needs explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors",
        profile.name
    );
    Ok(Box::new(move |source| {
        definition(c, g, dtype, profile, head, task, source)
            .map(|d| (d, EncoderPositions::SequenceOrder))
    }))
}

fn definition(
    c: Config,
    g: Geometry,
    dtype: Option<DataType>,
    profile: &Profile,
    head: CheckpointHead,
    task: EncoderTask,
    source: &AdmittedSafeTensors,
) -> Result<EncoderDefinition> {
    const WORDS: &str = "embeddings.word_embeddings.weight";
    ensure!(
        source.tensors().count() <= 16_384,
        "{} checkpoint exceeds the 16384-tensor import limit; supply the original dense encoder and task head",
        profile.name
    );
    let has = |key: &str| source.tensors().any(|(name, _)| name == key);
    let mut prefixes = ["", profile.prefix]
        .into_iter()
        .chain(profile.legacy.extra_prefix)
        .filter(|prefix| has(&qualified(prefix, WORDS)));
    let (Some(prefix), None) = (prefixes.next(), prefixes.next()) else {
        anyhow::bail!(
            "{} needs exactly one original {WORDS} namespace (bare, {:?}, or {:?}); restore an unambiguous checkpoint",
            profile.name,
            profile.prefix,
            profile.legacy.extra_prefix
        );
    };
    let key = |role: &str| qualified(prefix, role);
    let fused_key = key(&format!(
        "{}.0.{}.weight",
        profile.legacy.layer, profile.legacy.qkv
    ));
    let separate_key = key("layers.0.self_attn.q_proj.weight");
    let fused = has(&fused_key);
    ensure!(
        fused != has(&separate_key),
        "{} needs exactly one original QKV layout ({fused_key} or {separate_key}); restore an unambiguous checkpoint",
        profile.name,
    );
    let legacy = fused.then_some(&profile.legacy);
    let mut roles = Roles::new(source, &key(WORDS), dtype)?;
    let hidden = c.hidden_size;
    let inner = c.intermediate_size;
    let norm = |roles: &mut Roles<'_>, stem: &str| -> Result<_> {
        Ok(NormSpec {
            kind: NormalizationKind::Layer,
            weight: roles.take(&format!("{stem}.weight"), &[hidden])?,
            bias: Some(roles.take(&format!("{stem}.bias"), &[hidden])?),
            epsilon: g.epsilon,
        })
    };
    let embedding = roles.take(&key(WORDS), &[c.vocab_size, hidden])?;
    let token_types = (g.segments != 0)
        .then(|| {
            roles.take(
                &key("embeddings.token_type_embeddings.weight"),
                &[g.segments, hidden],
            )
        })
        .transpose()?;
    let embedding_norm = norm(
        &mut roles,
        &key(legacy.map_or("embeddings.LayerNorm", |l| l.embedding_norm)),
    )?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for index in 0..c.num_hidden_layers {
        let root = legacy.map_or("layers", |l| l.layer);
        let path = |role: &str| key(&format!("{root}.{index}.{role}"));
        let ffn = match legacy.map_or(profile.ffn, |l| l.ffn) {
            Ffn::Gated { down_bias } => EncoderFfn::Gated {
                gate: roles.linear(&path("mlp.gate_proj"), inner, hidden, false)?,
                up: roles.linear(&path("mlp.up_proj"), inner, hidden, false)?,
                down: roles.linear(&path("mlp.down_proj"), hidden, inner, down_bias)?,
                activation: g.activation,
            },
            Ffn::Plain => EncoderFfn::Plain {
                up: roles.linear(&path("mlp.fc1"), inner, hidden, true)?,
                down: roles.linear(&path("mlp.fc2"), hidden, inner, true)?,
                activation: g.activation,
            },
            Ffn::LegacyGated => EncoderFfn::Gated {
                gate: roles.linear(&path("mlp.fc12"), inner, hidden, false)?,
                up: roles.linear(&path("mlp.fc11"), inner, hidden, false)?,
                down: roles.linear(&path("mlp.fc2"), hidden, inner, false)?,
                activation: g.activation,
            },
            Ffn::FusedUpGate => {
                let width = inner.checked_mul(2).filter(|w| i64::try_from(*w).is_ok())
                    .context("fused encoder FFN width exceeds ONNX Int64; restore the original intermediate_size")?;
                EncoderFfn::SplitGated {
                    projection: roles.linear(&path("mlp.up_gate_proj"), width, hidden, false)?,
                    order: SplitGateOrder::UpGate,
                    down: roles.linear(&path("mlp.down_proj"), hidden, inner, true)?,
                    activation: g.activation,
                }
            }
        };
        let b = profile.attention_bias;
        let qkv = if let Some(l) = legacy {
            let width = g.rows.checked_mul(3).filter(|w| i64::try_from(*w).is_ok())
                .context("fused encoder QKV width exceeds ONNX Int64; restore the original head geometry")?;
            QkvWeights::Fused {
                projection: roles.linear(&path(l.qkv), width, hidden, b)?,
                widths: [g.rows; 3],
                output_biases: None,
            }
        } else {
            QkvWeights::Separate {
                query: roles.linear(&path("self_attn.q_proj"), g.rows, hidden, b)?,
                key: roles.linear(&path("self_attn.k_proj"), g.rows, hidden, b)?,
                value: roles.linear(&path("self_attn.v_proj"), g.rows, hidden, b)?,
            }
        };
        layers.push(
            EncoderLayerDefinition {
                heads: c.num_attention_heads,
                kv_heads: c.num_attention_heads,
                head_width: g.width,
                attention_scale: (g.width as f32).sqrt().recip(),
                qkv,
                qk_norm: EncoderQkNorm::None,
                attn_out: roles.linear(
                    &path(legacy.map_or("self_attn.o_proj", |l| l.output)),
                    hidden,
                    g.rows,
                    b,
                )?,
                positional: EncoderPosEncoding::Rotary {
                    base: g.base,
                    scale: g.scale,
                    layout: RotaryLayout::SplitHalves,
                    rotary_width: g.width,
                    factors: RotaryFactors::None,
                    cos_sin_scale: 1.,
                    yarn: None,
                },
                symmetric_window: None,
                attn_norm: None,
                attn_post_norm: Some(norm(
                    &mut roles,
                    &path(legacy.map_or("post_attention_layernorm", |l| l.attention_norm)),
                )?),
                attn_norm_2: None,
                ffn_norm: None,
                ffn_post_norm: Some(norm(
                    &mut roles,
                    &path(legacy.map_or("post_mlp_layernorm", |l| l.ffn_norm)),
                )?),
                ffn_pre_dwconv: None,
                ffn,
                per_layer_embed: None,
            }
            .into(),
        );
    }
    let geometry = MaskedLmGeometry {
        hidden,
        width: hidden,
        vocab: c.vocab_size,
        epsilon: g.epsilon,
        transform_bias: true,
        norm_bias: true,
        norm_names: Default::default(),
        decoder_bias: true,
    };
    let pooler = key("pooler.dense");
    let classifier = &profile.sequence;
    let (transform, uses_pooler) = if classifier.transform == POOLER.transform {
        (pooler.as_str(), true)
    } else {
        (classifier.transform, false)
    };
    if head != CheckpointHead::SequenceClassification || !uses_pooler {
        omit(&mut roles, &format!("{pooler}.weight"), &[hidden, hidden])?;
        omit(&mut roles, &format!("{pooler}.bias"), &[hidden])?;
    }
    let mlm = MaskedLmRoles {
        norm: legacy.and_then(|l| l.mlm_norm).unwrap_or(profile.mlm.norm),
        ..profile.mlm
    };
    let output = match head {
        CheckpointHead::MaskedLanguage if task == EncoderTask::MaskedLanguage => mlm.bind(
            &mut roles,
            source,
            geometry,
            &embedding,
            c.tie_word_embeddings.unwrap_or(true),
            if profile.mlm_uses_hidden_act {
                g.activation
            } else {
                Activation::GeluErf
            },
        )?,
        CheckpointHead::MaskedLanguage => {
            mlm.omit(&mut roles, geometry)?;
            hidden_states_head(hidden)
        }
        CheckpointHead::SequenceClassification => {
            let labels = g
                .labels
                .context("sequence classification must have label geometry")?;
            if task == EncoderTask::SequenceClassification {
                classifier.bind(&mut roles, transform, hidden, labels)?
            } else {
                classifier.omit(&mut roles, transform, hidden, labels)?;
                hidden_states_head(hidden)
            }
        }
        CheckpointHead::TokenClassification => token_classifier(
            &mut roles,
            hidden,
            g.labels
                .context("token classification must have label geometry")?,
            task,
        )?,
        CheckpointHead::QuestionAnswering => span_prediction(&mut roles, hidden, task)?,
        CheckpointHead::Base => hidden_states_head(hidden),
    };
    ensure!(
        roles.source.is_empty(),
        "{} unexpected checkpoint tensor {:?}; supply the original registered source layout without adapters",
        profile.name,
        roles.source.keys().next()
    );
    Ok(EncoderDefinition {
        arch: profile.name.into(),
        hidden,
        context: c.max_position_embeddings,
        input_vocab: c.vocab_size,
        embedding,
        embedding_scale: 1.,
        token_embd_proj: None,
        token_types,
        position_embedding: None,
        embedding_norm: Some(embedding_norm),
        mask_embeddings: false,
        norm_placement: EncoderNormPlacement::PostNorm,
        per_layer_input: None,
        layers,
        first_layer_convolution: None,
        final_norm: None,
        head: output,
        pooling: EncoderPooling::None,
        t5_decoder: None,
        tensors: roles.bindings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_optional_gte_segments_but_not_jina_segments() {
        let gte = br#"{"model_type":"gte","dtype":"float32","hidden_size":8,"intermediate_size":12,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":16,"max_position_embeddings":32,"type_vocab_size":0}"#;
        assert!(prepare(gte, EncoderTask::Features, &GTE_PROFILE).is_ok());
        let jina = String::from_utf8_lossy(gte).replace("\"gte\"", "\"jina_embeddings_v3\"");
        let err = prepare(jina.as_bytes(), EncoderTask::Features, &JINA_PROFILE)
            .err()
            .unwrap();
        assert!(err.to_string().contains("type_vocab_size=0"));
    }

    #[test]
    fn keeps_default_rope_unscaled_and_resolves_linear_frequency_scaling() {
        let c: Config = serde_json::from_str(r#"{"model_type":"nomic_bert","hidden_size":8,"intermediate_size":12,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":16,"max_position_embeddings":32,"rope_scaling":{"type":"linear","factor":4}}"#).unwrap();
        assert_eq!(rotary(&c, &NOMIC_PROFILE).unwrap(), (1000., 4.));
        let mut c = c;
        c.rope_scaling = None;
        assert_eq!(rotary(&c, &NOMIC_PROFILE).unwrap(), (1000., 1.));
    }
}
