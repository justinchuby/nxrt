//! CLIP vision profiles at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.

use super::{
    PreparedVision, Size, VisionDefinition, VisionKind, label_rows, layer_norm, square_patch_grid,
};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component,
    config::{checkpoint_metadata_field, declared_dtype},
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::clip::{
        self, AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition, ClipModel,
        FfnWeights, LayerWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
        pooled::PooledVisionTower,
    },
    nn::{Activation, LayerNorm, Linear},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("clip_vision_model")
    .with_explicit_component("import_clip_vision_checkpoint");
pub(crate) const CHINESE: FamilyRegistration = FamilyRegistration::new("chinese_clip_vision_model")
    .with_explicit_component("import_clip_vision_checkpoint");

const MODEL: &str = "CLIPForImageClassification";
const PATCH: &str = "embeddings.patch_embedding.weight";
const CLS_NORM: &str = "post_layernorm";

pub struct ImportedClipVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub projected_width: Option<usize>,
}

/// Import standalone CLIP or ChineseCLIP vision features, or the vision tower
/// of a paired CLIP checkpoint. `pixel_values` is normalized Float32
/// `[batch, 3, size, size]`.
/// The vision backbone emits the full, unnormalized token sequence. A separate
/// CLS-only LayerNorm and optional projection produce the pooled output.
pub fn import_clip_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedClipVision> {
    ensure!(
        options.context_limit.is_none(),
        "CLIP vision does not take a text context_limit; supply the checkpoint image size"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let profile = TowerProfile::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let tower = profile.bind(&source)?;
    let graph = tower
        .build(options.graph_limits)
        .context("build the standard ONNX CLIP vision tower")?;
    let (artifact, weights) = bind_component(
        "clip_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedClipVision {
        graph: artifact.into_parts().0,
        weights,
        image_size: profile.geometry.image,
        projected_width: profile.projected_width,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PairedConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Vec<String>,
    vision_config: VisionConfig,
    projection_dim: Option<usize>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    vision_config_dict: Option<IgnoredAny>,
    #[serde(rename = "text_config")]
    _text_config: IgnoredAny,
    #[serde(rename = "text_config_dict")]
    _text_config_dict: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "logit_scale_init_value")]
    _logit_scale_init_value: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
}

/// Bind a projected CLIPVisionModel nested under `vision_model` in a
/// composite checkpoint. The caller validates the outer model identity,
/// projection width and every explicitly listed sibling tensor. No new
/// files are opened and all parameter names retain their original prefix.
/// The dtype describes homogeneous storage. Nested vision computes in FP32.
pub fn bind_nested_clip_vision(
    config: &serde_json::Value,
    dtype: DataType,
    projected_width: usize,
    source: &AdmittedSafeTensors,
    siblings: &[&str],
) -> Result<PooledVisionTower> {
    ensure!(
        projected_width > 0
            && siblings.iter().all(|key| !key.starts_with("vision_model.")
                && *key != "visual_projection.weight"
                && source.tensor_bytes(key).is_some()),
        "expected a positive projection width and existing non-vision sibling parameters"
    );
    let config: VisionConfig =
        serde_json::from_value(config.clone()).context("read nested CLIP vision configuration")?;
    let profile = TowerProfile {
        geometry: geometry(config, Some(DataType::Float32), "nested CLIP vision")?,
        projected_width: Some(projected_width),
        paired: false,
    };
    profile.bind_at(source, "vision_model.vision_model.", siblings, dtype)
}

pub(crate) struct TowerProfile {
    geometry: Geometry,
    projected_width: Option<usize>,
    paired: bool,
}

impl TowerProfile {
    pub(crate) fn read(bytes: &[u8]) -> Result<Self> {
        let identity = checkpoint_identity(bytes)?;
        let (geometry, projected_width, paired) = match identity.model_type.as_str() {
            "clip" => {
                let c: PairedConfig = serde_json::from_slice(bytes).context(
                    "read joint CLIP config.json; supply the original paired checkpoint",
                )?;
                ensure!(
                    c.architectures.as_slice() == ["CLIPModel"] && c.vision_config_dict.is_none(),
                    "paired CLIP vision extraction requires CLIPModel without vision_config_dict overrides"
                );
                let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
                (
                    geometry(c.vision_config, dtype, "CLIPModel")?,
                    Some(c.projection_dim.unwrap_or(512)),
                    true,
                )
            }
            "clip_vision_model" => {
                let c: VisionConfig = serde_json::from_slice(bytes).context(
                    "read CLIP vision config.json; supply the original standalone vision config",
                )?;
                let (model, projected_width) = match c.architectures.as_deref() {
                    None => ("CLIPVisionModel", None),
                    Some([name]) if name == "CLIPVisionModel" => ("CLIPVisionModel", None),
                    Some([name]) if name == "CLIPVisionModelWithProjection" => (
                        "CLIPVisionModelWithProjection",
                        Some(c.projection_dim.unwrap_or(512)),
                    ),
                    other => anyhow::bail!(
                        "unsupported CLIP vision architectures {other:?}; supply an original CLIPVisionModel or CLIPVisionModelWithProjection checkpoint"
                    ),
                };
                (geometry(c, None, model)?, projected_width, false)
            }
            "chinese_clip_vision_model" => {
                let c: VisionConfig = serde_json::from_slice(bytes)
                    .context("read standalone ChineseCLIPVisionModel config.json")?;
                ensure!(
                    c.architectures
                        .as_deref()
                        .is_none_or(|names| names == ["ChineseCLIPVisionModel"]),
                    "chinese_clip_vision_model requires ChineseCLIPVisionModel, not a paired retrieval checkpoint"
                );
                (
                    geometry_for(
                        c,
                        None,
                        "ChineseCLIPVisionModel",
                        "chinese_clip_vision_model",
                    )?,
                    None,
                    false,
                )
            }
            model => anyhow::bail!(
                "CLIP vision model_type={model:?} is unsupported; supply an original standalone CLIP or ChineseCLIP vision tower or paired CLIPModel"
            ),
        };
        ensure!(
            projected_width.is_none_or(|n| n > 0 && i64::try_from(n).is_ok()),
            "CLIP vision projection_dim={projected_width:?} must be positive and fit ONNX Int64"
        );
        Ok(Self {
            geometry,
            projected_width,
            paired,
        })
    }

    pub(crate) fn image_size(&self) -> usize {
        self.geometry.image
    }

    pub(crate) fn bind(&self, source: &AdmittedSafeTensors) -> Result<PooledVisionTower> {
        let prefixed = format!("vision_model.{PATCH}");
        let prefix = match (
            source.tensor_bytes(PATCH).is_some(),
            source.tensor_bytes(&prefixed).is_some(),
        ) {
            (true, false) if self.projected_width.is_none() => "",
            (false, true) => "vision_model.",
            _ => anyhow::bail!(
                "CLIP vision must contain one original vision namespace; projected checkpoints require vision_model. keys"
            ),
        };
        self.bind_at(source, prefix, &[], DataType::Float32)
    }

    fn bind_at(
        &self,
        source: &AdmittedSafeTensors,
        prefix: &str,
        siblings: &[&str],
        storage: DataType,
    ) -> Result<PooledVisionTower> {
        let g = &self.geometry;
        let (mut definition, mut roles) = backbone(g, source, prefix, storage)?;
        let scale = roles.take_parameter(&format!("{prefix}{CLS_NORM}.weight"), &[g.hidden])?;
        let bias = roles.take_parameter(&format!("{prefix}{CLS_NORM}.bias"), &[g.hidden])?;
        let norm = LayerNorm::new(scale, Some(bias), g.epsilon, DataType::Float32)?;
        let projection = self
            .projected_width
            .map(|width| {
                let weight =
                    roles.take_parameter("visual_projection.weight", &[width, g.hidden])?;
                Ok::<_, anyhow::Error>(Linear::new(weight, None, DataType::Float32)?)
            })
            .transpose()?;
        if let Some(extra) = roles.source.keys().find(|key| {
            !siblings.contains(key)
                && (!self.paired
                    || !(key.starts_with("text_model.")
                        || **key == "text_projection.weight"
                        || **key == "logit_scale"))
        }) {
            anyhow::bail!(
                "unexpected CLIP vision tensor {extra:?}; restore the original vision tower layout"
            );
        }
        definition.tensors = roles.bindings;
        let model = ClipModel::new(clip::resolve(definition, 512, 16_384)?)?;
        Ok(PooledVisionTower::new(model, norm, projection)?)
    }
}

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
    projection_dim: Option<usize>,
    architectures: Option<Vec<String>>,
    add_cross_attention: Option<bool>,
    is_encoder_decoder: Option<bool>,
    is_decoder: Option<bool>,
    use_bfloat16: Option<bool>,
    pruned_heads: Option<BTreeMap<usize, Vec<usize>>>,
    chunk_size_feed_forward: Option<usize>,
    #[serde(rename = "_attn_implementation")]
    attention_implementation: Option<String>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    // Legacy serialization includes generation and training metadata even on vision towers.
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<u32>,
    #[serde(rename = "tf_legacy_loss")]
    _tf_legacy_loss: Option<bool>,
    #[serde(rename = "typical_p")]
    _typical_p: Option<f32>,
    #[serde(rename = "exponential_decay_length_penalty")]
    _exponential_decay_length_penalty: Option<IgnoredAny>,
    #[serde(flatten)]
    metadata: BTreeMap<String, IgnoredAny>,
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
        "CLIP vision classification requires model_type \"clip\" and architectures [\"{MODEL}\"]; got {:?} and {:?}. Use import_clip_checkpoint for paired CLIPModel scoring",
        c.model_type,
        c.architectures
    );
    ensure!(
        c.output_attentions != Some(true) && c.output_hidden_states != Some(true),
        "{MODEL} exports logits only; disable output_attentions and output_hidden_states"
    );
    let outer_dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let g = geometry(c.vision_config, outer_dtype, MODEL)?;
    let labels = label_rows(
        MODEL,
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    Ok(Box::new(move |source| {
        let (mut definition, mut roles) = backbone(&g, source, "vision_model.", DataType::Float32)?;
        // Classification reads patch tokens, not the normalized CLS pooler.
        for key in [
            "vision_model.post_layernorm.weight",
            "vision_model.post_layernorm.bias",
        ] {
            let binding = roles.take(key, &[g.hidden])?;
            roles.bindings.remove(&binding);
        }
        let projection = roles.linear("classifier", labels, g.hidden, true)?;
        ensure!(
            roles.source.is_empty(),
            "unexpected {MODEL} tensor {:?}; supply original classifier SafeTensors without retrieval or text tower weights",
            roles.source.keys().next()
        );
        definition.projector = VisionProjector::Classifier {
            pooling: ClassifierPooling::MeanPatches,
            projection,
        };
        definition.declared_projection = Some(labels);
        definition.tensors = roles.bindings;
        Ok(VisionDefinition::Transformer(Box::new(definition)))
    }))
}

fn geometry(v: VisionConfig, outer_dtype: Option<DataType>, model: &str) -> Result<Geometry> {
    geometry_for(v, outer_dtype, model, "clip_vision_model")
}

fn geometry_for(
    v: VisionConfig,
    outer_dtype: Option<DataType>,
    model: &str,
    expected_model_type: &str,
) -> Result<Geometry> {
    if let Some(key) = v
        .metadata
        .keys()
        .find(|key| !checkpoint_metadata_field(key))
    {
        anyhow::bail!(
            "CLIP vision config field {key:?} is unsupported; supply an original config without custom execution overrides"
        );
    }
    ensure!(
        v.model_type
            .as_deref()
            .is_none_or(|t| t == expected_model_type),
        "{model} vision model_type must be {expected_model_type:?}; restore the original vision tower"
    );
    ensure!(
        v.output_attentions != Some(true)
            && v.output_hidden_states != Some(true)
            && v.add_cross_attention != Some(true)
            && v.is_encoder_decoder != Some(true)
            && v.is_decoder != Some(true)
            && v.use_bfloat16 != Some(true)
            && v.pruned_heads.as_ref().is_none_or(BTreeMap::is_empty)
            && v.chunk_size_feed_forward.unwrap_or(0) == 0
            && v.attention_implementation
                .as_deref()
                .is_none_or(|name| name == "eager"),
        "{model} requires an original unpruned eager vision tower without auxiliary outputs or execution overrides"
    );
    let tower_dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())
        .context("resolve CLIP vision_config dtype")?;
    // Mobius's vision tower computes in F32; do not substitute that arithmetic
    // for the original reduced-precision forward path.
    ensure!(
        outer_dtype.or(tower_dtype) == Some(DataType::Float32)
            && tower_dtype.is_none_or(|d| d == DataType::Float32)
            && outer_dtype.is_none_or(|d| d == DataType::Float32),
        "{model} supports original, explicitly declared float32 storage and compute only; got config dtype {outer_dtype:?}, vision_config dtype {tower_dtype:?}"
    );
    let (image, patch, positions) = square_patch_grid(
        model,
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
        "invalid {model} geometry: hidden {hidden}, heads {heads}, MLP {intermediate}, layers {layers}; restore positive head-divisible dimensions with at most 512 layers"
    );
    let epsilon = v.layer_norm_eps.unwrap_or(1e-5);
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{model} layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let activation = match v.hidden_act.as_deref().unwrap_or("quick_gelu") {
        "quick_gelu" => Activation::QuickGelu,
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        "silu" | "swish" => Activation::Silu,
        other => anyhow::bail!(
            "{model} hidden_act={other:?} is unsupported; supply a tower using QuickGELU, GELU, ReLU or SiLU"
        ),
    };
    Ok(Geometry {
        image,
        patch,
        positions,
        hidden,
        intermediate,
        heads,
        layers,
        epsilon,
        activation,
    })
}

fn backbone<'a>(
    g: &Geometry,
    source: &'a AdmittedSafeTensors,
    prefix: &str,
    storage: DataType,
) -> Result<(ClipDefinition, Roles<'a>)> {
    ensure!(
        source.tensors().count() <= 16_384,
        "CLIP checkpoint exceeds the 16384-tensor construction limit; select a smaller original model"
    );
    let name = |role: &str| format!("{prefix}{role}");
    let mut roles = Roles::new(source, &name(PATCH), Some(storage))
        .context("bind CLIP vision patch convolution and original storage")?;
    let patch_weight = roles.take(&name(PATCH), &[g.hidden, 3, g.patch, g.patch])?;
    let class_token = roles.take(&name("embeddings.class_embedding"), &[g.hidden])?;
    let positions = roles.take(
        &name("embeddings.position_embedding.weight"),
        &[g.positions, g.hidden],
    )?;
    roles.omit_position_ids(source, &name("embeddings.position_ids"), g.positions)?;
    let pre_norm = layer_norm(&mut roles, &name("pre_layrnorm"), g.hidden)?;

    let mut layers = Vec::with_capacity(g.layers);
    for i in 0..g.layers {
        let path = |role| name(&format!("encoder.layers.{i}.{role}"));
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
    let definition = ClipDefinition {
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
        projector: VisionProjector::EncoderTokens,
        declared_projection: Some(g.hidden),
        tensors: BTreeMap::new(),
        allowed_extra_prefixes: vec![],
        row_break: None,
    };
    Ok((definition, roles))
}
