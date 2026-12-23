//! Original SigLIP classification as defined at Transformers
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.
//!
//! The pixel extent is fixed to the checkpoint's training size: both ordinary
//! and opt-in position interpolation select the original table at that size.
use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, layer_norm};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::{
        clip::{
            AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition, FfnWeights,
            LayerWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
        },
        sigmoid_vision_classifier::FixedGridClassifier,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("siglip")
    .with_vision(prepare)
    .with_explicit_component("import_siglip_text_checkpoint");

const MODEL: &str = "SiglipForImageClassification";
const PATCH: &str = "vision_model.embeddings.patch_embedding";
const POSITIONS: &str = "vision_model.embeddings.position_embedding.weight";
const MAX_TENSORS: usize = 16_384;
const MAX_SCORE_CELLS: usize = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: Option<VisionConfig>,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    #[serde(rename = "text_config")]
    _text_config: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct VisionConfig {
    model_type: Option<String>,
    // The pinned implementation uses scalar floor division to size its table.
    image_size: usize,
    patch_size: usize,
    num_channels: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    attention_dropout: f32,
    vision_use_head: bool,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: None,
            image_size: 224,
            patch_size: 16,
            num_channels: 3,
            hidden_size: 768,
            intermediate_size: 3072,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            hidden_act: "gelu_pytorch_tanh".into(),
            layer_norm_eps: 1e-6,
            attention_dropout: 0.,
            vision_use_head: true,
            dtype: None,
            torch_dtype: None,
            _name_or_path: None,
        }
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "{MODEL} imports raw classification logits only; use the image classification route"
    );
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {MODEL} config.json; supply the original classifier config")
    })?;
    ensure!(
        c.model_type == "siglip"
            && matches!(c.architectures.as_deref(), Some([arch]) if arch == MODEL),
        "SigLIP classification requires architectures=[{MODEL:?}] and model_type=\"siglip\"; got {:?} and {:?} (paired SiglipModel is not supported on this route)",
        c.architectures,
        c.model_type
    );
    ensure!(
        !c.output_hidden_states.unwrap_or(false) && !c.output_attentions.unwrap_or(false),
        "{MODEL} classification exposes only raw logits; disable output_hidden_states and output_attentions"
    );
    let v = c.vision_config.unwrap_or_default();
    ensure!(
        v.model_type
            .as_deref()
            .is_none_or(|family| family == "siglip_vision_model"),
        "{MODEL} got vision_config.model_type={:?}; restore the original SigLIP vision config",
        v.model_type
    );
    let outer_dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let vision_dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?;
    // The shared fixed-grid transformer computes in Float32, unlike PyTorch
    // with half-precision parameters. Do not silently widen that model.
    ensure!(
        outer_dtype.or(vision_dtype) == Some(DataType::Float32)
            && outer_dtype.zip(vision_dtype).is_none_or(|(a, b)| a == b),
        "{MODEL} requires original Float32 weights with a matching dtype declaration; got root {outer_dtype:?}, vision_config {vision_dtype:?}"
    );
    ensure!(
        v.num_channels == 3
            && v.patch_size > 0
            && v.image_size >= v.patch_size
            && i64::try_from(v.image_size).is_ok(),
        "{MODEL} requires a square RGB input with at least one complete patch; got image_size={}, patch_size={}, num_channels={}",
        v.image_size,
        v.patch_size,
        v.num_channels
    );
    ensure!(
        (1..=512).contains(&v.num_hidden_layers)
            && v.hidden_size > 0
            && v.num_attention_heads > 0
            && v.hidden_size.is_multiple_of(v.num_attention_heads)
            && v.hidden_size
                .checked_mul(3)
                .is_some_and(|n| i64::try_from(n).is_ok())
            && v.intermediate_size > 0
            && i64::try_from(v.intermediate_size).is_ok(),
        "{MODEL} requires a head-divisible positive hidden size, positive MLP width and 1..=512 layers; got hidden={}, heads={}, intermediate={}, layers={}",
        v.hidden_size,
        v.num_attention_heads,
        v.intermediate_size,
        v.num_hidden_layers
    );
    let positions = (v.image_size / v.patch_size)
        .checked_pow(2)
        .filter(|&n| {
            n.checked_mul(n)
                .and_then(|cells| cells.checked_mul(v.num_attention_heads))
                .is_some_and(|cells| cells <= MAX_SCORE_CELLS)
        })
        .with_context(|| {
            format!(
                "{MODEL} image_size={}, patch_size={}, num_attention_heads={} exceed the {MAX_SCORE_CELLS}-element attention score bound; select a smaller original profile",
                v.image_size, v.patch_size, v.num_attention_heads
            )
        })?;
    ensure!(
        v.layer_norm_eps.is_finite() && v.layer_norm_eps > 0.,
        "{MODEL} layer_norm_eps={} must be finite and positive; restore the original epsilon",
        v.layer_norm_eps
    );
    ensure!(
        (0. ..=1.).contains(&v.attention_dropout),
        "{MODEL} attention_dropout={} must be in [0, 1]; inference disables this training-only dropout",
        v.attention_dropout
    );
    let activation = match v.hidden_act.as_str() {
        "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        act => anyhow::bail!(
            "{MODEL} vision_config.hidden_act={act:?} is unsupported; supply an original GELU classifier"
        ),
    };
    let labels = label_rows(
        MODEL,
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    Ok(Box::new(move |source| {
        let transformer = definition(v, positions, labels, activation, source)?;
        let model = FixedGridClassifier { transformer };
        Ok(VisionDefinition::from_builder(move |limits| {
            let side = model.pixel_size();
            let (graph, labels) = model.build(limits, 512, 16_384)?;
            Ok(super::VisionGeometry::projected(
                graph,
                (side, side),
                None,
                labels,
            ))
        }))
    }))
}

fn definition(
    v: VisionConfig,
    positions: usize,
    labels: usize,
    activation: Activation,
    source: &AdmittedSafeTensors,
) -> Result<ClipDefinition> {
    ensure!(
        source.tensors().count() <= MAX_TENSORS,
        "{MODEL} checkpoint exceeds the {MAX_TENSORS}-tensor limit; supply one original classifier"
    );
    let hidden = v.hidden_size;
    let patch = v.patch_size;
    let mlp = v.intermediate_size;
    let patch_key = format!("{PATCH}.weight");
    let mut roles = Roles::new(source, &patch_key, Some(DataType::Float32))?;
    let patch_weight = roles.take(&patch_key, &[hidden, 3, patch, patch])?;
    let patch_bias = roles.take(&format!("{PATCH}.bias"), &[hidden])?;
    let positions = roles.take(POSITIONS, &[positions, hidden])?;
    let post_norm = layer_norm(&mut roles, "vision_model.post_layernorm", hidden)?;
    let projection = roles.linear("classifier", labels, hidden, true)?;
    let mut layers = Vec::with_capacity(v.num_hidden_layers);
    for i in 0..v.num_hidden_layers {
        let key = |role: &str| format!("vision_model.encoder.layers.{i}.{role}");
        layers.push(LayerWeights {
            norm1: layer_norm(&mut roles, &key("layer_norm1"), hidden)?,
            attention: AttentionWeights::Separate {
                query: roles.linear(&key("self_attn.q_proj"), hidden, hidden, true)?,
                key: roles.linear(&key("self_attn.k_proj"), hidden, hidden, true)?,
                value: roles.linear(&key("self_attn.v_proj"), hidden, hidden, true)?,
            },
            q_norm: None,
            k_norm: None,
            attention_output: roles.linear(&key("self_attn.out_proj"), hidden, hidden, true)?,
            attention_post_norm: None,
            ffn_post_norm: None,
            ls1: None,
            norm2: layer_norm(&mut roles, &key("layer_norm2"), hidden)?,
            ffn: FfnWeights::TwoLayer {
                up: roles.linear(&key("mlp.fc1"), mlp, hidden, true)?,
                down: roles.linear(&key("mlp.fc2"), hidden, mlp, true)?,
                activation,
            },
            ls2: None,
        });
    }
    if v.vision_use_head {
        omit_unobserved_pooler(&mut roles, hidden, mlp)?;
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {MODEL} tensor {name:?}; restore the original classifier weights and vision_use_head setting (not a paired model)"
        );
    }
    Ok(ClipDefinition {
        bounds: BTreeMap::new(),
        normalize_values: false,
        image_size: v.image_size,
        patch_size: patch,
        hidden,
        heads: v.num_attention_heads,
        feed_forward: mlp,
        epsilon: v.layer_norm_eps,
        projector_epsilon: v.layer_norm_eps,
        input_scale_bias: None,
        kq_scale: None,
        feature_tap: None,
        feature_layers: vec![],
        patch_weight,
        patch_weight_temporal: None,
        patch_bias: Some(patch_bias),
        class_token: ClassTokenPlacement::None,
        positions: PositionEmbeddingKind::Table1D {
            key: positions,
            resize_2d: false,
        },
        rotary: VisionRotary::None,
        pre_norm: None,
        post_norm: Some(post_norm),
        layers,
        projector: VisionProjector::Classifier {
            pooling: ClassifierPooling::MeanPatches,
            projection,
        },
        declared_projection: Some(labels),
        tensors: roles.bindings,
        allowed_extra_prefixes: vec![],
        row_break: None,
    })
}

fn omit_unobserved_pooler(roles: &mut Roles<'_>, hidden: usize, mlp: usize) -> Result<()> {
    // The classifier consumes only last_hidden_state. The optional probe
    // attention head computes a distinct, unobserved pooler_output.
    for (role, shape) in [
        ("probe", &[1, 1, hidden][..]),
        ("attention.in_proj_weight", &[3 * hidden, hidden]),
        ("attention.in_proj_bias", &[3 * hidden]),
        ("attention.out_proj.weight", &[hidden, hidden]),
        ("attention.out_proj.bias", &[hidden]),
        ("layernorm.weight", &[hidden]),
        ("layernorm.bias", &[hidden]),
        ("mlp.fc1.weight", &[mlp, hidden]),
        ("mlp.fc1.bias", &[mlp]),
        ("mlp.fc2.weight", &[hidden, mlp]),
        ("mlp.fc2.bias", &[hidden]),
    ] {
        let name = roles.take(&format!("vision_model.head.{role}"), shape)?;
        roles.bindings.remove(&name);
    }
    Ok(())
}
