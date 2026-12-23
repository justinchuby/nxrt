//! Original SigLIP vision profiles as defined at Transformers
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.
//!
//! The pixel extent is fixed to the checkpoint's training size: both ordinary
//! and opt-in position interpolation select the original table at that size.
use super::{PreparedVision, VisionDefinition, VisionKind, label_rows, layer_norm};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::{
            AttentionWeights, ClassTokenPlacement, ClassifierPooling, ClipDefinition, FfnWeights,
            LayerWeights, PositionEmbeddingKind, VisionProjector, VisionRotary,
            probe::{ProbePool, ProbeVisionTower},
        },
        sigmoid_vision_classifier::FixedGridClassifier,
    },
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("siglip_vision_model")
    .with_explicit_component("import_siglip_vision_checkpoint");

const CLASSIFIER: &str = "SiglipForImageClassification";
const PATCH: &str = "embeddings.patch_embedding";
const POSITIONS: &str = "embeddings.position_embedding.weight";
const MAX_TENSORS: usize = 16_384;
const MAX_SCORE_CELLS: usize = 64 * 1024 * 1024;
const FLOAT: DataType = DataType::Float32;

pub struct ImportedSiglipVision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_size: usize,
    pub hidden_size: usize,
}

/// Import normalized Float32 RGB `pixel_values` at the checkpoint image size.
/// Standalone and paired SigLIP vision towers return `last_hidden_state` after
/// final LayerNorm and, if enabled, `pooler_output` from the learned probe head.
pub fn import_siglip_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSiglipVision> {
    ensure!(
        options.context_limit.is_none(),
        "SigLIP vision does not take a text context_limit; supply the checkpoint image size"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (vision, paired) = VisionProfile::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = vision
        .bind(&source, paired)?
        .build(options.graph_limits)
        .context("build the standard ONNX SigLIP vision tower")?;
    let (artifact, weights) = bind_component(
        "siglip_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglipVision {
        graph: artifact.into_parts().0,
        weights,
        image_size: vision.image_size(),
        hidden_size: vision.config.hidden_size,
    })
}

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
    architectures: Option<Vec<String>>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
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
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: None,
            architectures: None,
            output_hidden_states: None,
            output_attentions: None,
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
            _transformers_version: None,
        }
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    ensure!(
        kind == VisionKind::Classification,
        "{CLASSIFIER} imports raw classification logits only; use import_siglip_vision_checkpoint for standalone or paired vision features"
    );
    let c: Config = serde_json::from_slice(bytes).with_context(|| {
        format!("read {CLASSIFIER} config.json; supply the original classifier config")
    })?;
    ensure!(
        c.model_type == "siglip"
            && matches!(c.architectures.as_deref(), Some([arch]) if arch == CLASSIFIER),
        "SigLIP classification requires architectures=[{CLASSIFIER:?}] and model_type=\"siglip\"; got {:?} and {:?} (paired SiglipModel is not supported on this route)",
        c.architectures,
        c.model_type
    );
    ensure!(
        !c.output_hidden_states.unwrap_or(false) && !c.output_attentions.unwrap_or(false),
        "{CLASSIFIER} classification exposes only raw logits; disable output_hidden_states and output_attentions"
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let vision = VisionProfile::new(c.vision_config.unwrap_or_default(), dtype, CLASSIFIER)?;
    let labels = label_rows(
        CLASSIFIER,
        c.num_labels,
        c.id2label.as_ref(),
        c.label2id.as_ref(),
    )?;
    Ok(Box::new(move |source| {
        let prefix = "vision_model.";
        let (mut transformer, mut roles) = vision.bind_backbone(source, prefix)?;
        let projection = roles.linear("classifier", labels, vision.config.hidden_size, true)?;
        // The classifier consumes only the patch sequence. Validate the
        // unobserved head without placing its parameters in the graph.
        vision.bind_pooler(&mut roles, prefix)?;
        if let Some(extra) = roles.source.keys().next() {
            anyhow::bail!(
                "unexpected {CLASSIFIER} tensor {extra:?}; restore the original classifier weights and vision_use_head setting (not a paired model)"
            );
        }
        transformer.projector = VisionProjector::Classifier {
            pooling: ClassifierPooling::MeanPatches,
            projection,
        };
        transformer.declared_projection = Some(labels);
        transformer.tensors = roles.bindings;
        let model = FixedGridClassifier { transformer };
        Ok(VisionDefinition::from_builder(move |limits| {
            let side = model.pixel_size();
            let (graph, labels) = model.build(limits, 512, MAX_TENSORS)?;
            Ok(super::VisionGeometry::projected(
                graph,
                (side, side),
                None,
                labels,
            ))
        }))
    }))
}

pub(crate) struct VisionProfile {
    config: VisionConfig,
    positions: usize,
    activation: Activation,
}

impl VisionProfile {
    pub(crate) fn read(bytes: &[u8]) -> Result<(Self, bool)> {
        let identity = checkpoint_identity(bytes)?;
        let (config, dtype, paired) = match identity.model_type.as_str() {
            "siglip" => {
                let c: Config = serde_json::from_slice(bytes)
                    .context("read SigLIP config.json; supply the original paired checkpoint")?;
                ensure!(
                    matches!(c.architectures.as_deref(), Some([arch]) if arch == "SiglipModel")
                        && c.output_hidden_states != Some(true)
                        && c.output_attentions != Some(true),
                    "paired SigLIP vision extraction requires SiglipModel without auxiliary outputs; got {:?}",
                    c.architectures
                );
                let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
                (c.vision_config.unwrap_or_default(), dtype, true)
            }
            "siglip_vision_model" => (
                serde_json::from_slice(bytes).context(
                    "read SigLIP vision config.json; supply the original standalone checkpoint",
                )?,
                None,
                false,
            ),
            model => anyhow::bail!(
                "SigLIP vision does not support model_type={model:?}; supply SiglipVisionModel or paired SiglipModel"
            ),
        };
        Ok((Self::new(config, dtype, "SiglipVisionModel")?, paired))
    }

    pub(crate) fn image_size(&self) -> usize {
        self.config.image_size
    }

    pub(crate) fn has_pooler(&self) -> bool {
        self.config.vision_use_head
    }

    pub(crate) fn bind(
        &self,
        source: &AdmittedSafeTensors,
        paired: bool,
    ) -> Result<ProbeVisionTower> {
        let key = format!("{PATCH}.weight");
        let prefixed = format!("vision_model.{key}");
        let prefix = match (
            source.tensor_bytes(&key).is_some(),
            source.tensor_bytes(&prefixed).is_some(),
        ) {
            (true, false) if !paired => "",
            (false, true) => "vision_model.",
            _ => anyhow::bail!(
                "SigLIP vision requires one original patch embedding namespace; paired checkpoints require vision_model. keys"
            ),
        };
        let (mut definition, mut roles) = self.bind_backbone(source, prefix)?;
        let pooler = self.bind_pooler(&mut roles, prefix)?;
        if let Some(extra) = roles.source.keys().find(|key| {
            !paired
                || !(key.starts_with("text_model.")
                    || matches!(**key, "logit_scale" | "logit_bias"))
        }) {
            anyhow::bail!(
                "unexpected SigLIP vision tensor {extra:?}; restore the original vision tower layout"
            );
        }
        definition.tensors = roles.bindings;
        Ok(ProbeVisionTower::new(definition, pooler, 512, MAX_TENSORS)?)
    }

    fn new(v: VisionConfig, outer_dtype: Option<DataType>, model: &str) -> Result<Self> {
        ensure!(
            v.model_type
                .as_deref()
                .is_none_or(|family| family == "siglip_vision_model")
                && v.architectures
                    .as_deref()
                    .is_none_or(|a| a == ["SiglipVisionModel"])
                && v.output_attentions != Some(true)
                && v.output_hidden_states != Some(true),
            "{model} requires the original SiglipVisionModel config without auxiliary outputs; got model_type={:?}, architectures={:?}",
            v.model_type,
            v.architectures
        );
        let vision_dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?;
        // The shared fixed-grid transformer computes in Float32, unlike PyTorch
        // with half-precision parameters. Do not silently widen that model.
        ensure!(
            outer_dtype.or(vision_dtype) == Some(DataType::Float32)
                && outer_dtype.zip(vision_dtype).is_none_or(|(a, b)| a == b),
            "{model} requires original Float32 weights with a matching dtype declaration; got root {outer_dtype:?}, vision_config {vision_dtype:?}"
        );
        ensure!(
            v.num_channels == 3
                && v.patch_size > 0
                && v.image_size >= v.patch_size
                && i64::try_from(v.image_size).is_ok(),
            "{model} requires a square RGB input with at least one complete patch; got image_size={}, patch_size={}, num_channels={}",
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
            "{model} requires a head-divisible positive hidden size, positive MLP width and 1..=512 layers; got hidden={}, heads={}, intermediate={}, layers={}",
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
                "{model} image_size={}, patch_size={}, num_attention_heads={} exceed the {MAX_SCORE_CELLS}-element attention score bound; select a smaller original profile",
                v.image_size, v.patch_size, v.num_attention_heads
            )
        })?;
        ensure!(
            v.layer_norm_eps.is_finite() && v.layer_norm_eps > 0.,
            "{model} layer_norm_eps={} must be finite and positive; restore the original epsilon",
            v.layer_norm_eps
        );
        ensure!(
            (0. ..=1.).contains(&v.attention_dropout),
            "{model} attention_dropout={} must be in [0, 1]; inference disables this training-only dropout",
            v.attention_dropout
        );
        let activation = match v.hidden_act.as_str() {
            "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
            "gelu" => Activation::GeluErf,
            act => anyhow::bail!(
                "{model} vision_config.hidden_act={act:?} is unsupported; supply an original GELU checkpoint"
            ),
        };
        Ok(Self {
            config: v,
            positions,
            activation,
        })
    }

    fn bind_backbone<'a>(
        &self,
        source: &'a AdmittedSafeTensors,
        prefix: &str,
    ) -> Result<(ClipDefinition, Roles<'a>)> {
        ensure!(
            source.tensors().count() <= MAX_TENSORS,
            "SigLIP checkpoint exceeds the {MAX_TENSORS}-tensor limit; supply a smaller original checkpoint"
        );
        let v = &self.config;
        let hidden = v.hidden_size;
        let patch = v.patch_size;
        let mlp = v.intermediate_size;
        let patch_key = format!("{prefix}{PATCH}.weight");
        let mut roles = Roles::new(source, &patch_key, Some(FLOAT))?;
        let patch_weight = roles.take(&patch_key, &[hidden, 3, patch, patch])?;
        let patch_bias = roles.take(&format!("{prefix}{PATCH}.bias"), &[hidden])?;
        let positions = roles.take(&format!("{prefix}{POSITIONS}"), &[self.positions, hidden])?;
        let post_norm = layer_norm(&mut roles, &format!("{prefix}post_layernorm"), hidden)?;
        let mut layers = Vec::with_capacity(v.num_hidden_layers);
        for i in 0..v.num_hidden_layers {
            let key = |role: &str| format!("{prefix}encoder.layers.{i}.{role}");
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
                    activation: self.activation,
                },
                ls2: None,
            });
        }
        Ok((
            ClipDefinition {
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
                projector: VisionProjector::EncoderTokens,
                declared_projection: None,
                tensors: BTreeMap::new(),
                allowed_extra_prefixes: vec![],
                row_break: None,
            },
            roles,
        ))
    }

    fn bind_pooler(&self, roles: &mut Roles<'_>, prefix: &str) -> Result<Option<ProbePool>> {
        if !self.config.vision_use_head {
            return Ok(None);
        }
        Ok(Some(bind_probe_pooler(
            roles,
            prefix,
            self.config.hidden_size,
            self.config.intermediate_size,
            self.config.num_attention_heads,
            self.config.layer_norm_eps,
            self.activation,
        )?))
    }
}

pub(super) fn bind_probe_pooler(
    roles: &mut Roles<'_>,
    prefix: &str,
    hidden: usize,
    mlp: usize,
    heads: usize,
    epsilon: f32,
    activation: Activation,
) -> Result<ProbePool> {
    let mut parameter =
        |role: &str, shape: &[usize]| roles.take_parameter(&format!("{prefix}head.{role}"), shape);
    let probe = parameter("probe", &[1, 1, hidden])?;
    let weight = parameter("attention.in_proj_weight", &[3 * hidden, hidden])?;
    let bias = parameter("attention.in_proj_bias", &[3 * hidden])?;
    let out = Linear::new(
        parameter("attention.out_proj.weight", &[hidden, hidden])?,
        Some(parameter("attention.out_proj.bias", &[hidden])?),
        FLOAT,
    )?;
    let norm = LayerNorm::new(
        parameter("layernorm.weight", &[hidden])?,
        Some(parameter("layernorm.bias", &[hidden])?),
        epsilon,
        FLOAT,
    )?;
    let expand = Linear::new(
        parameter("mlp.fc1.weight", &[mlp, hidden])?,
        Some(parameter("mlp.fc1.bias", &[mlp])?),
        FLOAT,
    )?;
    let contract = Linear::new(
        parameter("mlp.fc2.weight", &[hidden, mlp])?,
        Some(parameter("mlp.fc2.bias", &[hidden])?),
        FLOAT,
    )?;
    Ok(ProbePool::new(
        probe,
        weight,
        bias,
        out,
        norm,
        Mlp::new(expand, contract, activation)?,
        heads,
    )?)
}
