//! SigLIP2 NaFlex vision at Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
use super::{label_rows, siglip_vision::bind_probe_pooler};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, absolute_seq2seq::norm, bind_component,
    config::declared_dtype, encoder::contrastive_stack::bind_pre_norm_layers,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::{
        absolute_seq2seq::{AbsoluteSequence, StackNormalization},
        clip::packed_patches::PackedPatchTower,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

const PATCH: &str = "embeddings.patch_embedding";
const FLOAT: DataType = DataType::Float32;
const CLASSIFIER: &str = "Siglip2ForImageClassification";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("siglip2_vision_model")
    .with_explicit_component("import_siglip2_vision_checkpoint");

pub struct ImportedSiglip2Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub patch_size: usize,
    pub position_grid_side: usize,
    pub hidden_size: usize,
}

pub struct ImportedSiglip2ImageClassifier {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub patch_size: usize,
    pub position_grid_side: usize,
    /// Zero means the source classifier is an identity and returns pooled patch features.
    pub num_labels: usize,
}

/// Import standalone or paired NaFlex vision features from original Float32 weights.
///
/// Pass the processor's normalized flattened RGB `pixel_values` as
/// `[images, patches, 3 * patch_size * patch_size]`, Int64 binary
/// `pixel_attention_mask` as `[images, patches]`, and Int64 `spatial_shapes`
/// as `[images, 2]` in height/width order. Each grid must have positive
/// dimensions and fit the supplied patch sequence, with at least one visible key.
/// Outputs are `last_hidden_state` and the optional `pooler_output`.
pub fn import_siglip2_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSiglip2Vision> {
    ensure!(
        options.context_limit.is_none(),
        "SigLIP2 vision does not take a text context_limit; supply the processor's padded patch sequence"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let profile = Profile::read(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = profile
        .bind(&source)?
        .build(options.graph_limits)
        .context("build the standard ONNX SigLIP2 NaFlex vision tower")?;
    let (artifact, weights) = bind_component(
        "siglip2_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglip2Vision {
        graph: artifact.into_parts().0,
        weights,
        patch_size: profile.patch_size(),
        position_grid_side: profile.position_grid_side(),
        hidden_size: profile.config.hidden_size,
    })
}

/// Import NaFlex classification with the same packed inputs as the vision
/// tower. The graph returns raw `logits` from the mean of visible rows,
/// without running the learned probe head. Pass a mask with at least one
/// visible patch per image.
pub fn import_siglip2_image_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSiglip2ImageClassifier> {
    ensure!(
        options.context_limit.is_none(),
        "SigLIP2 classification does not take a text context_limit; supply the processor's padded patch sequence"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = checkpoint_identity(&bytes)?;
    ensure!(
        identity.model_type == "siglip2",
        "NaFlex classification requires model_type=\"siglip2\" and {CLASSIFIER}; got {:?}",
        identity.model_type
    );
    let c = CompositeConfig::read(&bytes, CLASSIFIER)?;
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    let labels = c.classifier_labels()?;
    let profile = Profile::new(c.vision_config, dtype, true)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (tower, classifier) = profile.bind_readout(&source, Readout::Classifier(labels))?;
    let graph = tower
        .build_classifier(classifier.as_ref(), options.graph_limits)
        .context(
            "build the standard ONNX SigLIP2 NaFlex classifier; check the patch and label geometry",
        )?;
    let (artifact, weights) = bind_component(
        "siglip2_classification",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSiglip2ImageClassifier {
        graph: artifact.into_parts().0,
        weights,
        patch_size: profile.patch_size(),
        position_grid_side: profile.position_grid_side(),
        num_labels: labels,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositeConfig {
    #[serde(rename = "model_type")]
    _model_type: String,
    architectures: Vec<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    vision_config: VisionConfig,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "text_config")]
    _text_config: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "initializer_factor")]
    _initializer_factor: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
}

impl CompositeConfig {
    fn read(bytes: &[u8], architecture: &str) -> Result<Self> {
        let c: Self = serde_json::from_slice(bytes).with_context(|| {
            format!("read {architecture} config.json; supply the original NaFlex config")
        })?;
        ensure!(
            c.architectures.as_slice() == [architecture]
                && c.output_hidden_states != Some(true)
                && c.output_attentions != Some(true),
            "NaFlex requires {architecture} without auxiliary outputs; got {:?}; use the matching classifier or tower importer",
            c.architectures
        );
        Ok(c)
    }

    fn classifier_labels(&self) -> Result<usize> {
        let labels = self
            .num_labels
            .or_else(|| self.id2label.as_ref().map(BTreeMap::len));
        if labels == Some(0) {
            ensure!(
                self.id2label.as_ref().is_none_or(BTreeMap::is_empty)
                    && self.label2id.as_ref().is_none_or(BTreeMap::is_empty),
                "{CLASSIFIER} with an identity classifier must have empty label maps; restore the original label metadata"
            );
            Ok(0)
        } else {
            label_rows(
                CLASSIFIER,
                labels,
                self.id2label.as_ref(),
                self.label2id.as_ref(),
            )
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct VisionConfig {
    model_type: Option<String>,
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_patches: usize,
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
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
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
            dtype: None,
            torch_dtype: None,
            num_patches: 256,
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
            output_hidden_states: None,
            output_attentions: None,
            _name_or_path: None,
            _transformers_version: None,
        }
    }
}

pub(crate) struct Profile {
    config: VisionConfig,
    patch_width: usize,
    activation: Activation,
    paired: bool,
}

#[derive(Clone, Copy)]
enum Readout {
    Tower,
    Classifier(usize),
}

impl Profile {
    pub(crate) fn read(bytes: &[u8]) -> Result<Self> {
        let identity = checkpoint_identity(bytes)?;
        let (config, root_dtype, paired) = match identity.model_type.as_str() {
            "siglip2" => {
                let c = CompositeConfig::read(bytes, "Siglip2Model")?;
                let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
                (c.vision_config, dtype, true)
            }
            "siglip2_vision_model" => (
                serde_json::from_slice(bytes).context(
                    "read SigLIP2 vision config.json; supply the original standalone NaFlex config",
                )?,
                None,
                false,
            ),
            model => anyhow::bail!(
                "NaFlex vision does not support model_type={model:?}; supply Siglip2VisionModel or paired Siglip2Model"
            ),
        };
        Self::new(config, root_dtype, paired)
    }

    fn new(config: VisionConfig, root_dtype: Option<DataType>, paired: bool) -> Result<Self> {
        ensure!(
            config
                .model_type
                .as_deref()
                .is_none_or(|t| t == "siglip2_vision_model")
                && config
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["Siglip2VisionModel"])
                && config.output_attentions != Some(true)
                && config.output_hidden_states != Some(true),
            "NaFlex requires an original Siglip2VisionModel config without auxiliary outputs; got model_type={:?}, architectures={:?}",
            config.model_type,
            config.architectures
        );
        let dtype = declared_dtype(config.dtype.as_deref(), config.torch_dtype.as_deref())?;
        ensure!(
            root_dtype.or(dtype) == Some(FLOAT)
                && root_dtype.zip(dtype).is_none_or(|(a, b)| a == b),
            "NaFlex requires explicitly declared original Float32 weights; got root {root_dtype:?}, vision {dtype:?}"
        );
        let patch_width = config.patch_size.checked_pow(2).and_then(|n| n.checked_mul(3))
            .filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .filter(|_| config.num_channels == 3)
            .with_context(|| format!("NaFlex requires positive Int64-representable RGB patch geometry; got patch_size={}, channels={}", config.patch_size, config.num_channels))?;
        let rows = config.num_patches;
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        ensure!(
            rows > 0
                && rows.isqrt().pow(2) == rows
                && i64::try_from(rows).is_ok()
                && hidden
                    .checked_mul(3)
                    .is_some_and(|n| n > 0 && i64::try_from(n).is_ok())
                && heads > 0
                && hidden.is_multiple_of(heads)
                && config.intermediate_size > 0
                && i64::try_from(config.intermediate_size).is_ok()
                && (1..=512).contains(&config.num_hidden_layers),
            "invalid NaFlex vision geometry: positions={rows}, hidden={hidden}, heads={heads}, MLP={}, layers={}; restore the square position table and original positive head-divisible dimensions",
            config.intermediate_size,
            config.num_hidden_layers
        );
        ensure!(
            config.layer_norm_eps.is_finite()
                && config.layer_norm_eps > 0.
                && (0. ..=1.).contains(&config.attention_dropout),
            "NaFlex requires positive finite epsilon and attention_dropout in [0, 1]; got {} and {}",
            config.layer_norm_eps,
            config.attention_dropout
        );
        let activation = match config.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            act => anyhow::bail!(
                "unsupported NaFlex hidden_act={act:?}; supply the original GELU config"
            ),
        };
        Ok(Self {
            config,
            patch_width,
            activation,
            paired,
        })
    }

    pub(crate) fn patch_size(&self) -> usize {
        self.config.patch_size
    }

    pub(crate) fn position_grid_side(&self) -> usize {
        self.config.num_patches.isqrt()
    }

    pub(crate) fn has_pooler(&self) -> bool {
        self.config.vision_use_head
    }

    pub(crate) fn bind(&self, source: &AdmittedSafeTensors) -> Result<PackedPatchTower> {
        self.bind_readout(source, Readout::Tower)
            .map(|(tower, _)| tower)
    }

    fn bind_readout(
        &self,
        source: &AdmittedSafeTensors,
        readout: Readout,
    ) -> Result<(PackedPatchTower, Option<LinearWeights>)> {
        ensure!(
            source.tensors().count() <= 16_384,
            "NaFlex checkpoint exceeds the 16384-tensor limit; select a smaller original model"
        );
        let key = format!("{PATCH}.weight");
        let prefixed = format!("vision_model.{key}");
        let prefix = match (
            source.tensor_bytes(&key).is_some(),
            source.tensor_bytes(&prefixed).is_some(),
        ) {
            (true, false) if !self.paired => "",
            (false, true) => "vision_model.",
            _ => anyhow::bail!(
                "NaFlex requires one original patch embedding namespace; composite checkpoints require vision_model. keys"
            ),
        };
        let v = &self.config;
        let hidden = v.hidden_size;
        let mut roles = Roles::new(source, &format!("{prefix}{key}"), Some(FLOAT))?;
        let patches = roles.linear(&format!("{prefix}{PATCH}"), hidden, self.patch_width, true)?;
        let positions = roles.take(
            &format!("{prefix}embeddings.position_embedding.weight"),
            &[v.num_patches, hidden],
        )?;
        let norm = StackNormalization::PreResidual {
            output: norm(&mut roles, &format!("{prefix}post_layernorm"), hidden)?,
        };
        let layers = bind_pre_norm_layers(
            &mut roles,
            prefix,
            v.num_hidden_layers,
            hidden,
            v.intermediate_size,
        )?;
        let pooler = v
            .vision_use_head
            .then(|| {
                bind_probe_pooler(
                    &mut roles,
                    prefix,
                    hidden,
                    v.intermediate_size,
                    v.num_attention_heads,
                    v.layer_norm_eps,
                    self.activation,
                )
            })
            .transpose()?;
        let (pooler, classifier) = match readout {
            Readout::Tower => (pooler, None),
            Readout::Classifier(labels) => (
                None,
                (labels > 0)
                    .then(|| roles.linear("classifier", labels, hidden, true))
                    .transpose()?,
            ),
        };
        if let Some(extra) = roles.source.keys().find(|key| {
            !matches!(readout, Readout::Tower)
                || !self.paired
                || !(key.starts_with("text_model.")
                    || matches!(**key, "logit_scale" | "logit_bias"))
        }) {
            anyhow::bail!(
                "unexpected NaFlex vision tensor {extra:?}; restore the original checkpoint matching the selected task"
            );
        }
        Ok((
            PackedPatchTower {
                encoder: AbsoluteSequence {
                    hidden,
                    embedding_scale: 1.,
                    norm_epsilon: v.layer_norm_eps,
                    activation: self.activation,
                    tensors: roles.bindings,
                },
                layers,
                norm,
                heads: v.num_attention_heads,
                patches,
                positions,
                pooler,
            },
            classifier,
        ))
    }
}
