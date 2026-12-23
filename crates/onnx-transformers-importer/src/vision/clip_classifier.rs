//! CLIPForImageClassification at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{
    PreparedVision, Size, VisionDefinition, VisionKind, label_rows, layer_norm, square_patch_grid,
};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::clip::{
        AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition, FfnWeights,
        LayerWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::collections::BTreeMap;

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("clip").with_vision(prepare);

const MODEL: &str = "CLIPForImageClassification";
const PATCH: &str = "vision_model.embeddings.patch_embedding.weight";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    vision_config: VisionConfig,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    // Text, contrastive projection, initialization and loss settings are not
    // read by the classifier's logits path.
    #[serde(rename = "text_config")]
    _text_config: Option<IgnoredAny>,
    #[serde(rename = "projection_dim")]
    _projection_dim: Option<IgnoredAny>,
    #[serde(rename = "logit_scale_init_value")]
    _logit_scale_init_value: Option<IgnoredAny>,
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
#[serde(deny_unknown_fields)]
struct VisionConfig {
    model_type: Option<String>,
    #[serde(default, deserialize_with = "present_value")]
    image_size: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    patch_size: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    num_channels: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    hidden_size: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    intermediate_size: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    num_hidden_layers: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    num_attention_heads: Option<usize>,
    #[serde(default, deserialize_with = "present_value")]
    hidden_act: Option<String>,
    #[serde(default, deserialize_with = "present_value")]
    layer_norm_eps: Option<f32>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "projection_dim")]
    _projection_dim: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "architectures")]
    _architectures: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

fn present_value<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

struct Geometry {
    image: usize,
    patch: usize,
    positions: usize,
    hidden: usize,
    intermediate: usize,
    heads: usize,
    layers: usize,
    labels: usize,
    epsilon: f32,
    activation: Activation,
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "{MODEL} only exposes logits; use import_image_classification_checkpoint"
    );
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {MODEL} config.json; supply the original data-only classifier config with scalar image and patch sizes")
    })?;
    ensure!(
        c.model_type == "clip"
            && matches!(c.architectures.as_deref(), Some([name]) if name == MODEL),
        "CLIP vision classification requires model_type \"clip\" and architectures [\"{MODEL}\"]; got {:?} and {:?}. Joint CLIPModel is not supported",
        c.model_type,
        c.architectures
    );
    let v = c.vision_config;
    ensure!(
        v.model_type
            .as_deref()
            .is_none_or(|t| t == "clip_vision_model"),
        "{MODEL} vision_config.model_type must be \"clip_vision_model\"; restore the original CLIP tower"
    );
    ensure!(
        c.output_attentions != Some(true)
            && c.output_hidden_states != Some(true)
            && v.output_attentions != Some(true)
            && v.output_hidden_states != Some(true),
        "{MODEL} exports logits only; disable output_attentions and output_hidden_states"
    );
    let outer_dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())
        .context("resolve CLIP classifier dtype")?;
    let tower_dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())
        .context("resolve CLIP vision_config dtype")?;
    // Mobius's vision tower computes in F32; do not substitute that arithmetic
    // for the original reduced-precision forward path.
    ensure!(
        outer_dtype.or(tower_dtype) == Some(DataType::Float32)
            && tower_dtype.is_none_or(|d| d == DataType::Float32),
        "{MODEL} supports original, explicitly declared float32 storage and compute only; got config dtype {outer_dtype:?}, vision_config dtype {tower_dtype:?}"
    );
    let (image, patch, positions) = square_patch_grid(
        MODEL,
        &Size::Scalar(v.image_size.unwrap_or(224)),
        &Size::Scalar(v.patch_size.unwrap_or(32)),
        v.num_channels,
        1,
    )?;
    let hidden = v.hidden_size.unwrap_or(768);
    let intermediate = v.intermediate_size.unwrap_or(3072);
    let heads = v.num_attention_heads.unwrap_or(12);
    let layers = v.num_hidden_layers.unwrap_or(12);
    ensure!(
        (1..=512).contains(&layers)
            && hidden > 0
            && heads > 0
            && hidden.is_multiple_of(heads)
            && intermediate > 0
            && i64::try_from(hidden).is_ok()
            && i64::try_from(intermediate).is_ok(),
        "invalid {MODEL} geometry: hidden {hidden}, heads {heads}, MLP {intermediate}, layers {layers}; restore positive head-divisible dimensions with at most 512 layers"
    );
    let labels = label_rows(
        MODEL,
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    let epsilon = v.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{MODEL} vision_config.layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let activation = match v.hidden_act.as_deref().unwrap_or("quick_gelu") {
        "quick_gelu" => Activation::QuickGelu,
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "{MODEL} vision_config.hidden_act={other:?} is unsupported; supply a tower using QuickGELU, GELU, ReLU or SiLU"
        ),
    };
    let g = Geometry {
        image,
        patch,
        positions,
        hidden,
        intermediate,
        heads,
        layers,
        labels,
        epsilon,
        activation,
    };
    Ok(Box::new(move |source| {
        definition(g, source).map(|d| VisionDefinition::Transformer(Box::new(d)))
    }))
}

fn definition(g: Geometry, source: &AdmittedSafeTensors) -> Result<ClipDefinition> {
    ensure!(
        source.tensors().count() <= 16_384,
        "{MODEL} checkpoint exceeds the 16384-tensor construction limit; select a smaller original classifier"
    );
    let mut roles = Roles::new(source, PATCH, Some(DataType::Float32))
        .context("bind CLIP classifier patch convolution and original float32 storage")?;
    let patch_weight = roles.take(PATCH, &[g.hidden, 3, g.patch, g.patch])?;
    let class_token = roles.take("vision_model.embeddings.class_embedding", &[g.hidden])?;
    let positions = roles.take(
        "vision_model.embeddings.position_embedding.weight",
        &[g.positions, g.hidden],
    )?;
    roles.omit_position_ids(source, "vision_model.embeddings.position_ids", g.positions)?;
    let pre_norm = layer_norm(&mut roles, "vision_model.pre_layrnorm", g.hidden)?;
    // The pinned classifier reads last_hidden_state, not pooler_output.
    // post_layernorm only normalizes the unused CLS pooler output.
    for key in [
        "vision_model.post_layernorm.weight",
        "vision_model.post_layernorm.bias",
    ] {
        let binding = roles.take(key, &[g.hidden])?;
        roles.bindings.remove(&binding);
    }

    let mut layers = Vec::with_capacity(g.layers);
    for i in 0..g.layers {
        let path = |name| format!("vision_model.encoder.layers.{i}.{name}");
        layers.push(LayerWeights {
            norm1: layer_norm(&mut roles, &path("layer_norm1"), g.hidden)?,
            attention: AttentionWeights::Separate {
                query: roles.linear(&path("self_attn.q_proj"), g.hidden, g.hidden, true)?,
                key: roles.linear(&path("self_attn.k_proj"), g.hidden, g.hidden, true)?,
                value: roles.linear(&path("self_attn.v_proj"), g.hidden, g.hidden, true)?,
            },
            q_norm: None,
            k_norm: None,
            attention_output: roles.linear(
                &path("self_attn.out_proj"),
                g.hidden,
                g.hidden,
                true,
            )?,
            attention_post_norm: None,
            ffn_post_norm: None,
            ls1: None,
            norm2: layer_norm(&mut roles, &path("layer_norm2"), g.hidden)?,
            ffn: FfnWeights::TwoLayer {
                up: roles.linear(&path("mlp.fc1"), g.intermediate, g.hidden, true)?,
                down: roles.linear(&path("mlp.fc2"), g.hidden, g.intermediate, true)?,
                activation: g.activation,
            },
            ls2: None,
        });
    }
    let projection = roles.linear("classifier", g.labels, g.hidden, true)?;
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected {MODEL} tensor {name:?}; supply original classifier SafeTensors without retrieval or text tower weights"
        );
    }
    Ok(ClipDefinition {
        bounds: BTreeMap::new(),
        normalize_values: false,
        image_size: g.image,
        patch_size: g.patch,
        hidden: g.hidden,
        heads: g.heads,
        feed_forward: g.intermediate,
        epsilon: g.epsilon,
        projector_epsilon: g.epsilon,
        input_scale_bias: None,
        kq_scale: None,
        feature_tap: None,
        feature_layers: vec![],
        patch_weight,
        patch_weight_temporal: None,
        patch_bias: None,
        class_token: ClassTokenPlacement::Prefix(class_token),
        positions: PositionEmbeddingKind::Table1D {
            key: positions,
            resize_2d: false,
        },
        rotary: VisionRotary::None,
        pre_norm: Some(pre_norm),
        post_norm: None,
        layers,
        projector: VisionProjector::Classifier {
            pooling: ClassifierPooling::MeanPatches,
            projection,
        },
        declared_projection: Some(g.labels),
        tensors: roles.bindings,
        allowed_extra_prefixes: vec![],
        row_break: None,
    })
}
