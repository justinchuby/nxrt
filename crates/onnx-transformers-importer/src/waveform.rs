//! Evaluation-only waveform models from Transformers
//! 7c10499824af65dad91c0f7e0122ab6282d5994c.
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component,
    config::{declared_dtype, label_rows},
    open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    component::LinearWeights,
    models::waveform_transformer_encoder::{
        AffineNorm, EncoderNormalization, FrameOutput, GatedRelativePosition, Ports, PositionConv,
        PositionConvLayer, PositionEmbedding, RelativeGate, StemConv, StemNorm, TransformerLayer,
        WaveformTransformerEncoder,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub use nxrt_mobius::models::waveform_transformer_encoder::WaveformGeometry;

pub(crate) const WAV2VEC2: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("wav2vec2")
        .with_explicit_component("import_wav2vec2_checkpoint");
pub(crate) const HUBERT: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("hubert")
        .with_explicit_component("import_hubert_checkpoint");
pub(crate) const DATA2VEC_AUDIO: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("data2vec-audio")
        .with_explicit_component("import_data2vec_audio_checkpoint");
pub(crate) const WAVLM: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new("wavlm")
        .with_explicit_component("import_wavlm_checkpoint");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveformMask {
    /// Omit the mask input. All input samples and resulting frames participate.
    Unmasked,
    /// Require Int64 `attention_mask` with the same `[batch, samples]` shape
    /// as `input_values`. Rows are a prefix of ones followed by zeros and must
    /// have at least `geometry.receptive_field()` ones.
    RightPadded,
}

/// Float32 mono waveform input `[batch, samples]`, after checkpoint-appropriate
/// audio preprocessing. Batch is nonempty and the input width must be at least
/// `geometry.minimum_samples(batch)`. Mask mode selects the graph input schema.
///
/// Output `last_hidden_state` is Float32 `[batch, frames, hidden_size]`.
/// Wav2Vec2, Data2Vec Audio, and WavLM also return normalized `extract_features` before projection.
/// Outputs have `geometry.frames(samples)` frames, including padded queries.
pub struct ImportedWaveformFeatures {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: WaveformGeometry,
}

pub struct ImportedWaveformCtc {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: WaveformGeometry,
    pub vocab_size: usize,
    pub blank_token_id: usize,
}

pub struct ImportedWaveformClassifier {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: WaveformGeometry,
    pub num_labels: usize,
    /// True for `[batch, frames, labels]`, false for `[batch, labels]`.
    pub per_frame: bool,
}

/// Import the original local SafeTensors for an eval-mode `Wav2Vec2Model`.
/// Audio resampling, input normalization, and validation of the documented
/// waveform and padding geometry are the caller's responsibility. The waveform
/// padding mask is distinct from training/SpecAugment `mask_time_indices`,
/// which this component does not take.
pub fn import_wav2vec2_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, Family::Wav2Vec2)
}

/// Import the original local SafeTensors for an eval-mode `HubertModel`.
/// Input preprocessing and optional right-padding follow the waveform feature contract.
pub fn import_hubert_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, Family::Hubert)
}

/// Import the original local SafeTensors for an eval-mode `Data2VecAudioModel`.
pub fn import_data2vec_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, Family::Data2VecAudio)
}

/// Import the original local SafeTensors for an eval-mode `WavLMModel`.
pub fn import_wavlm_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, Family::WavLm)
}

/// Import raw Float32 frame `logits` for adapter-free waveform CTC models.
/// The caller supplies waveform preprocessing, crops to valid frames using
/// the same input lengths, and performs CTC collapse or beam search.
pub fn import_waveform_ctc_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformCtc> {
    let (definition, source) = open_waveform(directory, &admission, options, Task::Ctc)?;
    let Output::Ctc {
        head,
        vocab_size,
        blank_token_id,
    } = definition.output
    else {
        anyhow::bail!("waveform CTC import must select a frame-projection head");
    };
    let (graph, geometry) = definition.encoder.build(
        options.graph_limits,
        ports(
            mask,
            FrameOutput::Logits {
                name: "logits",
                classifier: &head,
                pooled_projection: None,
                layer_weights: None,
            },
        ),
    )?;
    let (artifact, weights) = bind_component(
        "waveform_ctc",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWaveformCtc {
        graph: artifact.into_parts().0,
        weights,
        geometry,
        vocab_size,
        blank_token_id,
    })
}

/// Import a supported Float32 waveform sequence or frame classifier.
/// For sequence logits a right-padding mask excludes invalid frames from the
/// mean; frame logits retain the full frame width, including padded queries.
pub fn import_waveform_classification_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformClassifier> {
    let (definition, source) = open_waveform(directory, &admission, options, Task::Classification)?;
    let Output::Classification {
        classifier,
        projector,
        layer_weights,
        num_labels,
    } = definition.output
    else {
        anyhow::bail!("waveform classification import must select a classifier head");
    };
    let (graph, geometry) = definition.encoder.build(
        options.graph_limits,
        ports(
            mask,
            FrameOutput::Logits {
                name: "logits",
                classifier: &classifier,
                pooled_projection: projector.as_ref(),
                layer_weights: layer_weights.as_deref(),
            },
        ),
    )?;
    let (artifact, weights) = bind_component(
        "waveform_classifier",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWaveformClassifier {
        graph: artifact.into_parts().0,
        weights,
        geometry,
        num_labels,
        per_frame: projector.is_none(),
    })
}

fn import_features(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
    family: Family,
) -> Result<ImportedWaveformFeatures> {
    let (definition, source) =
        open_waveform(directory, &admission, options, Task::Features(family))?;
    let (graph, geometry) = definition.encoder.build(
        options.graph_limits,
        ports(
            mask,
            FrameOutput::Features {
                hidden: "last_hidden_state",
                extracted: (family != Family::Hubert).then_some("extract_features"),
            },
        ),
    )?;
    let (component, weights) = bind_component(
        "waveform_features",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWaveformFeatures {
        graph: component.into_parts().0,
        weights,
        geometry,
    })
}

fn ports(mask: WaveformMask, output: FrameOutput<'_>) -> Ports<'_> {
    Ports {
        waveform: "input_values",
        attention_mask: (mask == WaveformMask::RightPadded).then_some("attention_mask"),
        output,
    }
}

fn open_waveform(
    directory: &Path,
    admission: &Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    task: Task,
) -> Result<(Definition, AdmittedSafeTensors)> {
    ensure!(
        options.context_limit.is_none(),
        "waveform import does not take a text context_limit; omit that option"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let define = prepare(&bytes, task)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "waveform checkpoint exceeds the 16384-tensor limit; select a smaller original model"
    );
    Ok((define(&source)?, source))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Wav2Vec2,
    Hubert,
    Data2VecAudio,
    WavLm,
}

impl Family {
    fn for_type(model_type: &str) -> Result<Self> {
        match model_type {
            "wav2vec2" => Ok(Self::Wav2Vec2),
            "hubert" => Ok(Self::Hubert),
            "data2vec-audio" => Ok(Self::Data2VecAudio),
            "wavlm" => Ok(Self::WavLm),
            _ => anyhow::bail!(
                "waveform model_type {model_type:?} is unsupported; supply Wav2Vec2, HuBERT, Data2Vec Audio, or WavLM"
            ),
        }
    }

    fn architecture(self, ctc: bool) -> &'static str {
        match (self, ctc) {
            (Self::Wav2Vec2, false) => "Wav2Vec2Model",
            (Self::Wav2Vec2, true) => "Wav2Vec2ForCTC",
            (Self::Hubert, false) => "HubertModel",
            (Self::Hubert, true) => "HubertForCTC",
            (Self::Data2VecAudio, false) => "Data2VecAudioModel",
            (Self::Data2VecAudio, true) => "Data2VecAudioForCTC",
            (Self::WavLm, false) => "WavLMModel",
            (Self::WavLm, true) => "WavLMForCTC",
        }
    }
}

#[derive(Clone, Copy)]
enum Task {
    Features(Family),
    Ctc,
    Classification,
}

enum Output {
    Features,
    Ctc {
        head: LinearWeights,
        vocab_size: usize,
        blank_token_id: usize,
    },
    Classification {
        classifier: LinearWeights,
        projector: Option<LinearWeights>,
        layer_weights: Option<String>,
        num_labels: usize,
    },
}

struct Definition {
    encoder: WaveformTransformerEncoder,
    output: Output,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    hidden_size: Option<usize>,
    num_hidden_layers: Option<usize>,
    num_attention_heads: Option<usize>,
    intermediate_size: Option<usize>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    feat_extract_norm: Option<String>,
    feat_extract_activation: Option<String>,
    feat_proj_layer_norm: Option<bool>,
    conv_pos_batch_norm: Option<bool>,
    conv_dim: Option<Vec<usize>>,
    conv_stride: Option<Vec<usize>>,
    conv_kernel: Option<Vec<usize>>,
    conv_bias: Option<bool>,
    num_feat_extract_layers: Option<usize>,
    num_conv_pos_embeddings: Option<usize>,
    num_buckets: Option<usize>,
    max_bucket_distance: Option<usize>,
    conv_pos_kernel_size: Option<usize>,
    num_conv_pos_embedding_groups: Option<usize>,
    do_stable_layer_norm: Option<bool>,
    add_adapter: Option<bool>,
    adapter_attn_dim: Option<usize>,
    output_hidden_states: Option<bool>,
    output_attentions: Option<bool>,
    is_decoder: Option<bool>,
    is_encoder_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    mask_time_prob: Option<f32>,
    mask_feature_prob: Option<f32>,
    #[serde(default = "default_vocab")]
    vocab_size: Option<usize>,
    #[serde(default = "default_blank")]
    pad_token_id: Option<usize>,
    // Training-only, inactive heads, and metadata do not affect base eval.
    #[serde(rename = "activation_dropout")]
    _activation_dropout: Option<IgnoredAny>,
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout_prob: Option<IgnoredAny>,
    #[serde(rename = "feat_extract_dropout")]
    _feat_extract_dropout: Option<IgnoredAny>,
    #[serde(rename = "gradient_checkpointing")]
    _gradient_checkpointing: Option<IgnoredAny>,
    #[serde(rename = "feat_proj_dropout")]
    _feat_proj_dropout: Option<IgnoredAny>,
    #[serde(rename = "feat_quantizer_dropout")]
    _feat_quantizer_dropout: Option<IgnoredAny>,
    #[serde(rename = "final_dropout")]
    _final_dropout: Option<IgnoredAny>,
    #[serde(rename = "layerdrop")]
    _layerdrop: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "apply_spec_augment")]
    _apply_spec_augment: Option<IgnoredAny>,
    #[serde(rename = "mask_time_length")]
    _mask_time_length: Option<IgnoredAny>,
    #[serde(rename = "mask_time_min_masks")]
    _mask_time_min_masks: Option<IgnoredAny>,
    #[serde(rename = "mask_feature_length")]
    _mask_feature_length: Option<IgnoredAny>,
    #[serde(rename = "mask_feature_min_masks")]
    _mask_feature_min_masks: Option<IgnoredAny>,
    #[serde(rename = "freeze_feat_extract_train")]
    _freeze_feat_extract_train: Option<IgnoredAny>,
    #[serde(rename = "mask_channel_length")]
    _mask_channel_length: Option<IgnoredAny>,
    #[serde(rename = "mask_channel_min_space")]
    _mask_channel_min_space: Option<IgnoredAny>,
    #[serde(rename = "mask_channel_other")]
    _mask_channel_other: Option<IgnoredAny>,
    #[serde(rename = "mask_channel_prob")]
    _mask_channel_prob: Option<IgnoredAny>,
    #[serde(rename = "mask_channel_selection")]
    _mask_channel_selection: Option<IgnoredAny>,
    #[serde(rename = "mask_time_min_space")]
    _mask_time_min_space: Option<IgnoredAny>,
    #[serde(rename = "mask_time_other")]
    _mask_time_other: Option<IgnoredAny>,
    #[serde(rename = "mask_time_selection")]
    _mask_time_selection: Option<IgnoredAny>,
    #[serde(rename = "no_mask_channel_overlap")]
    _no_mask_channel_overlap: Option<IgnoredAny>,
    #[serde(rename = "no_mask_time_overlap")]
    _no_mask_time_overlap: Option<IgnoredAny>,
    #[serde(rename = "num_ctc_classes")]
    _legacy_num_ctc_classes: Option<IgnoredAny>,
    #[serde(rename = "replace_prob")]
    _replace_prob: Option<IgnoredAny>,
    #[serde(rename = "num_codevectors_per_group")]
    _num_codevectors_per_group: Option<IgnoredAny>,
    #[serde(rename = "num_codevector_groups")]
    _num_codevector_groups: Option<IgnoredAny>,
    #[serde(rename = "contrastive_logits_temperature")]
    _contrastive_logits_temperature: Option<IgnoredAny>,
    #[serde(rename = "num_negatives")]
    _num_negatives: Option<IgnoredAny>,
    #[serde(rename = "codevector_dim")]
    _codevector_dim: Option<IgnoredAny>,
    #[serde(rename = "proj_codevector_dim")]
    _proj_codevector_dim: Option<IgnoredAny>,
    #[serde(rename = "diversity_loss_weight")]
    _diversity_loss_weight: Option<IgnoredAny>,
    #[serde(rename = "ctc_loss_reduction")]
    _ctc_loss_reduction: Option<IgnoredAny>,
    #[serde(rename = "ctc_zero_infinity")]
    _ctc_zero_infinity: Option<IgnoredAny>,
    use_weighted_layer_sum: Option<bool>,
    classifier_proj_size: Option<usize>,
    num_labels: Option<usize>,
    #[serde(rename = "tdnn_dim")]
    _tdnn_dim: Option<IgnoredAny>,
    #[serde(rename = "tdnn_kernel")]
    _tdnn_kernel: Option<IgnoredAny>,
    #[serde(rename = "tdnn_dilation")]
    _tdnn_dilation: Option<IgnoredAny>,
    #[serde(rename = "xvector_output_dim")]
    _xvector_output_dim: Option<IgnoredAny>,
    #[serde(rename = "adapter_kernel_size")]
    _adapter_kernel_size: Option<IgnoredAny>,
    #[serde(rename = "adapter_stride")]
    _adapter_stride: Option<IgnoredAny>,
    #[serde(rename = "num_adapter_layers")]
    _num_adapter_layers: Option<IgnoredAny>,
    #[serde(rename = "output_hidden_size")]
    _output_hidden_size: Option<IgnoredAny>,
    #[serde(rename = "bos_token_id")]
    _bos_token_id: Option<IgnoredAny>,
    #[serde(rename = "eos_token_id")]
    _eos_token_id: Option<IgnoredAny>,
    #[serde(rename = "tokenizer_class")]
    _tokenizer_class: Option<IgnoredAny>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

fn default_vocab() -> Option<usize> {
    Some(32)
}

fn default_blank() -> Option<usize> {
    Some(0)
}

fn activation(class: &str, field: &str, value: Option<&str>) -> Result<Activation> {
    Ok(match value.unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        value => anyhow::bail!(
            "{class} {field}={value:?} is unsupported; supply original GELU or ReLU configuration"
        ),
    })
}

fn prepare(
    bytes: &[u8],
    task: Task,
) -> Result<impl FnOnce(&AdmittedSafeTensors) -> Result<Definition>> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read waveform config.json; supply the original data-only model config")?;
    let family = Family::for_type(&c.model_type)?;
    let ctc = matches!(task, Task::Ctc);
    let (class, pooled_classification) = if matches!(task, Task::Classification) {
        match (family, c.architectures.as_slice()) {
            (Family::Wav2Vec2, [name]) if name == "Wav2Vec2ForSequenceClassification" => {
                ("Wav2Vec2ForSequenceClassification", Some(true))
            }
            (Family::Hubert, [name]) if name == "HubertForSequenceClassification" => {
                ("HubertForSequenceClassification", Some(true))
            }
            (Family::Wav2Vec2, [name]) if name == "Wav2Vec2ForAudioFrameClassification" => {
                ("Wav2Vec2ForAudioFrameClassification", Some(false))
            }
            (Family::Data2VecAudio, [name]) if name == "Data2VecAudioForSequenceClassification" => {
                ("Data2VecAudioForSequenceClassification", Some(true))
            }
            (Family::Data2VecAudio, [name])
                if name == "Data2VecAudioForAudioFrameClassification" =>
            {
                ("Data2VecAudioForAudioFrameClassification", Some(false))
            }
            (Family::WavLm, [name]) if name == "WavLMForSequenceClassification" => {
                ("WavLMForSequenceClassification", Some(true))
            }
            (Family::WavLm, [name]) if name == "WavLMForAudioFrameClassification" => {
                ("WavLMForAudioFrameClassification", Some(false))
            }
            _ => anyhow::bail!(
                "waveform classification cannot use architectures={:?} for model_type={:?}; supply an original Wav2Vec2, HuBERT, Data2Vec Audio, or WavLM sequence classifier, or a supported frame classifier",
                c.architectures,
                c.model_type
            ),
        }
    } else {
        (family.architecture(ctc), None)
    };
    ensure!(
        !matches!(task, Task::Features(expected) if family != expected)
            && c.architectures.as_slice() == [class],
        "waveform route requires architectures=[{class}] in its matching family; got {:?} {:?}. Use the matching feature or CTC importer",
        c.model_type,
        c.architectures
    );
    for (field, enabled) in [
        ("add_adapter", c.add_adapter),
        ("conv_pos_batch_norm", c.conv_pos_batch_norm),
        ("is_decoder", c.is_decoder),
        ("is_encoder_decoder", c.is_encoder_decoder),
        ("add_cross_attention", c.add_cross_attention),
        ("output_hidden_states", c.output_hidden_states),
        ("output_attentions", c.output_attentions),
    ] {
        ensure!(
            enabled != Some(true),
            "{class} {field}=true is unsupported; use the original adapter-free evaluation profile with weight-normalized positional convolution and no auxiliary outputs"
        );
    }
    ensure!(
        c.adapter_attn_dim.is_none(),
        "{class} adapter_attn_dim={:?} is unsupported; use adapter-free base weights",
        c.adapter_attn_dim
    );
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "{class} checkpoint dtype {dtype:?} is unsupported; supply original Float32 weights with an explicit dtype declaration, without retyping them"
    );
    let stem_activation = activation(
        class,
        "feat_extract_activation",
        c.feat_extract_activation.as_deref(),
    )?;
    let ffn_activation = activation(class, "hidden_act", c.hidden_act.as_deref())?;
    let stacked_positions = family == Family::Data2VecAudio;
    let default_stem = if stacked_positions { "layer" } else { "group" };
    let all_layer_norm = match c.feat_extract_norm.as_deref().unwrap_or(default_stem) {
        "group" => false,
        "layer" => true,
        norm => anyhow::bail!(
            "{class} feat_extract_norm={norm:?} is unsupported; supply original group or layer normalization"
        ),
    };
    ensure!(
        !stacked_positions || (all_layer_norm && c.do_stable_layer_norm != Some(true)),
        "{class} requires a layer-normalized stem and post-residual encoder; restore feat_extract_norm and do_stable_layer_norm"
    );
    let hidden = c.hidden_size.unwrap_or(768);
    let heads = c.num_attention_heads.unwrap_or(12);
    let intermediate = c.intermediate_size.unwrap_or(3072);
    let layer_count = c.num_hidden_layers.unwrap_or(12);
    let epsilon = c.layer_norm_eps.unwrap_or(1e-5);
    let conv_dim = c.conv_dim.unwrap_or_else(|| vec![512; 7]);
    let conv_stride = c.conv_stride.unwrap_or_else(|| vec![5, 2, 2, 2, 2, 2, 2]);
    let conv_kernel = c.conv_kernel.unwrap_or_else(|| vec![10, 3, 3, 3, 3, 2, 2]);
    let conv_bias = c.conv_bias.unwrap_or(false);
    let (pos_kernel, pos_layers) = if stacked_positions {
        let layers = c.num_conv_pos_embeddings.unwrap_or(5);
        ensure!(
            (1..=128).contains(&layers),
            "{class} num_conv_pos_embeddings={layers} must describe 1 to 128 positional convolution layers"
        );
        (c.conv_pos_kernel_size.unwrap_or(19), Some(layers))
    } else {
        ensure!(
            c.conv_pos_kernel_size.is_none(),
            "{class} uses num_conv_pos_embeddings for the positional convolution kernel; remove the incompatible conv_pos_kernel_size override"
        );
        (c.num_conv_pos_embeddings.unwrap_or(128), None)
    };
    let pos_groups = c.num_conv_pos_embedding_groups.unwrap_or(16);
    let positive_i64 = |n: usize| n > 0 && i64::try_from(n).is_ok();
    let relative_geometry = if family == Family::WavLm {
        let buckets = c.num_buckets.unwrap_or(320);
        let distance = c.max_bucket_distance.unwrap_or(800);
        ensure!(
            (4..=16_384).contains(&buckets)
                && buckets.is_multiple_of(2)
                && positive_i64(distance)
                && distance > buckets / 4,
            "{class} num_buckets={buckets} must be even in 4..=16384 and max_bucket_distance={distance} must fit Int64 and exceed the exact span {}; restore the original relative position geometry",
            buckets / 4
        );
        Some((buckets, distance))
    } else {
        ensure!(
            c.num_buckets.is_none() && c.max_bucket_distance.is_none(),
            "{class} does not use num_buckets or max_bucket_distance; remove the incompatible relative position settings"
        );
        None
    };
    let ctc_labels = if ctc {
        let vocab = c.vocab_size.filter(|&n| positive_i64(n)).with_context(|| {
            format!(
                "{class} needs a positive Int64 vocab_size; restore the original CTC label count"
            )
        })?;
        let blank = c.pad_token_id.filter(|&n| n < vocab).with_context(|| {
            format!(
                "{class} pad_token_id={:?} must identify the CTC blank in 0..{vocab}",
                c.pad_token_id
            )
        })?;
        Some((vocab, blank))
    } else {
        None
    };
    let classifier = pooled_classification
        .map(|pooled| -> Result<_> {
            let labels = label_rows(class, c.num_labels, c.id2label.as_ref(), c.label2id.as_ref())?;
            let projector = pooled.then(|| c.classifier_proj_size.unwrap_or(256));
            ensure!(
                projector.is_none_or(positive_i64),
                "{class} classifier_proj_size={projector:?} must be positive and fit ONNX Int64; restore the original projection width"
            );
            Ok((labels, projector, c.use_weighted_layer_sum.unwrap_or(false)))
        })
        .transpose()?;
    ensure!(
        family == Family::Hubert || c.feat_proj_layer_norm != Some(false),
        "{class} requires the original feature projection LayerNorm; feat_proj_layer_norm=false is unsupported"
    );
    ensure!(
        (1..=32).contains(&conv_dim.len())
            && conv_dim.len() == conv_stride.len()
            && conv_dim.len() == conv_kernel.len()
            && c.num_feat_extract_layers
                .is_none_or(|n| n == conv_dim.len())
            && conv_dim
                .iter()
                .chain(&conv_stride)
                .chain(&conv_kernel)
                .copied()
                .all(positive_i64),
        "{class} conv_dim={conv_dim:?}, conv_stride={conv_stride:?}, conv_kernel={conv_kernel:?}, num_feat_extract_layers={:?} must describe 1 to 32 matching convolutions with positive Int64 geometry",
        c.num_feat_extract_layers
    );
    ensure!(
        positive_i64(hidden)
            && positive_i64(intermediate)
            && (1..=128).contains(&layer_count)
            && heads > 0
            && hidden.is_multiple_of(heads)
            && positive_i64(pos_kernel)
            && pos_groups > 0
            && hidden.is_multiple_of(pos_groups),
        "{class} invalid encoder dimensions: hidden_size={hidden}, num_attention_heads={heads}, intermediate_size={intermediate}, num_hidden_layers={layer_count}, positional kernel={pos_kernel}, num_conv_pos_embedding_groups={pos_groups}; supply positive Int64 geometry with dividing head/group counts and 1 to 128 Transformer layers"
    );
    ensure!(
        epsilon.is_finite() && epsilon > 0.,
        "{class} layer_norm_eps={epsilon} must be finite and positive; restore the original epsilon"
    );
    let mask_time = c.mask_time_prob.unwrap_or(0.05);
    let mask_feature = c.mask_feature_prob.unwrap_or(0.);
    ensure!(
        (0. ..=1.).contains(&mask_time) && (0. ..=1.).contains(&mask_feature),
        "{class} mask_time_prob={mask_time}, mask_feature_prob={mask_feature} must be valid probabilities"
    );
    let prefix = match (family, task) {
        (_, Task::Features(_)) => "",
        (Family::Wav2Vec2, _) => "wav2vec2.",
        (Family::Hubert, _) => "hubert.",
        (Family::Data2VecAudio, _) => "data2vec_audio.",
        (Family::WavLm, _) => "wavlm.",
    };
    let feature_layer_norm = c.feat_proj_layer_norm.unwrap_or(true);
    let pre_norm = c.do_stable_layer_norm.unwrap_or(false);
    Ok(move |set: &AdmittedSafeTensors| {
        let mut roles = Roles {
            source: set.tensors().collect(),
            bindings: Default::default(),
            dtype: DataType::Float32,
        };
        let mut stem = Vec::with_capacity(conv_dim.len());
        let mut channels = 1;
        for (i, ((output, kernel), stride)) in conv_dim
            .into_iter()
            .zip(conv_kernel)
            .zip(conv_stride)
            .enumerate()
        {
            let root = format!("{prefix}feature_extractor.conv_layers.{i}");
            let weight = roles.take(&format!("{root}.conv.weight"), &[output, channels, kernel])?;
            let bias = conv_bias
                .then(|| roles.take(&format!("{root}.conv.bias"), &[output]))
                .transpose()?;
            // The individual extractor norms use the PyTorch module default,
            // not the configurable feature-projection/encoder epsilon.
            let path = format!("{root}.layer_norm");
            let norm = if all_layer_norm {
                StemNorm::AcrossChannels(norm(&mut roles, &path, output, 1e-5)?)
            } else if i == 0 {
                StemNorm::AcrossTime(norm(&mut roles, &path, output, 1e-5)?)
            } else {
                StemNorm::None
            };
            stem.push(StemConv {
                weight,
                bias,
                stride,
                norm,
            });
            channels = output;
        }
        let feature_norm = feature_layer_norm
            .then(|| {
                norm(
                    &mut roles,
                    &format!("{prefix}feature_projection.layer_norm"),
                    channels,
                    epsilon,
                )
            })
            .transpose()?;
        let feature_projection = roles.linear(
            &format!("{prefix}feature_projection.projection"),
            hidden,
            channels,
            true,
        )?;
        let position_root = format!("{prefix}encoder.pos_conv_embed");
        let position = if let Some(depth) = pos_layers {
            let layers = (0..depth)
                .map(|i| {
                    let stem = format!("{position_root}.layers.{i}.conv");
                    Ok(PositionConvLayer {
                        weight: roles.take(
                            &format!("{stem}.weight"),
                            &[hidden, hidden / pos_groups, pos_kernel],
                        )?,
                        bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
                    })
                })
                .collect::<Result<_>>()?;
            PositionEmbedding::LayerNormalizedStack {
                layers,
                groups: pos_groups,
                epsilon: 1e-5,
            }
        } else {
            let stem = format!("{position_root}.conv");
            let modern = [
                format!("{stem}.parametrizations.weight.original0"),
                format!("{stem}.parametrizations.weight.original1"),
            ];
            let legacy = [format!("{stem}.weight_g"), format!("{stem}.weight_v")];
            let present = |names: &[String; 2]| {
                names
                    .iter()
                    .any(|key| roles.source.contains_key(key.as_str()))
            };
            let [magnitude, direction] = match (present(&modern), present(&legacy)) {
                (true, false) => modern,
                (false, true) => legacy,
                _ => anyhow::bail!(
                    "{class} {stem} requires one original weight-normalized pair (parametrizations.weight.original0/original1 or weight_g/weight_v), not a mixed or folded convolution"
                ),
            };
            PositionEmbedding::WeightNormalized(PositionConv {
                magnitude: roles.take(&magnitude, &[1, 1, pos_kernel])?,
                direction: roles.take(&direction, &[hidden, hidden / pos_groups, pos_kernel])?,
                bias: roles.take(&format!("{stem}.bias"), &[hidden])?,
                groups: pos_groups,
            })
        };
        let stack_norm = norm(
            &mut roles,
            &format!("{prefix}encoder.layer_norm"),
            hidden,
            epsilon,
        )?;
        let normalization = if pre_norm {
            EncoderNormalization::PreResidual { output: stack_norm }
        } else {
            EncoderNormalization::PostResidual { input: stack_norm }
        };
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let path = |role| format!("{prefix}encoder.layers.{i}.{role}");
            layers.push(TransformerLayer {
                query: roles.linear(&path("attention.q_proj"), hidden, hidden, true)?,
                key: roles.linear(&path("attention.k_proj"), hidden, hidden, true)?,
                value: roles.linear(&path("attention.v_proj"), hidden, hidden, true)?,
                output: roles.linear(&path("attention.out_proj"), hidden, hidden, true)?,
                attention_norm: norm(&mut roles, &path("layer_norm"), hidden, epsilon)?,
                expand: roles.linear(
                    &path("feed_forward.intermediate_dense"),
                    intermediate,
                    hidden,
                    true,
                )?,
                contract: roles.linear(
                    &path("feed_forward.output_dense"),
                    hidden,
                    intermediate,
                    true,
                )?,
                output_norm: norm(&mut roles, &path("final_layer_norm"), hidden, epsilon)?,
            });
        }
        let relative_position = relative_geometry
            .map(|(buckets, max_distance)| -> Result<_> {
                let table = roles.take(
                    &format!("{prefix}encoder.layers.0.attention.rel_attn_embed.weight"),
                    &[buckets, heads],
                )?;
                let gates = (0..layer_count)
                    .map(|i| {
                        let stem = format!("{prefix}encoder.layers.{i}.attention.gru_rel_pos");
                        Ok(RelativeGate {
                            projection: roles.linear(
                                &format!("{stem}_linear"),
                                8,
                                hidden / heads,
                                true,
                            )?,
                            scale: roles.take(&format!("{stem}_const"), &[1, heads, 1, 1])?,
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(GatedRelativePosition {
                    table,
                    buckets,
                    max_distance,
                    gates,
                })
            })
            .transpose()?;
        // The base source creates this parameter when either probability is
        // positive. Eval without explicitly supplied mask_time_indices never reads it.
        if mask_time > 0. || mask_feature > 0. {
            let key = format!("{prefix}masked_spec_embed");
            roles.take(&key, &[hidden])?;
            roles.bindings.remove(&key);
        }
        let output = if let Some((vocab_size, blank_token_id)) = ctc_labels {
            Output::Ctc {
                head: roles.linear("lm_head", vocab_size, hidden, true)?,
                vocab_size,
                blank_token_id,
            }
        } else if let Some((num_labels, width, weighted)) = classifier {
            let projector = width
                .map(|w| roles.linear("projector", w, hidden, true))
                .transpose()?;
            Output::Classification {
                classifier: roles.linear(
                    "classifier",
                    num_labels,
                    width.unwrap_or(hidden),
                    true,
                )?,
                projector,
                layer_weights: weighted
                    .then(|| roles.take("layer_weights", &[layer_count + 1]))
                    .transpose()?,
                num_labels,
            }
        } else {
            Output::Features
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected {class} checkpoint tensor {:?}; supply only original parameters for that architecture",
            roles.source.keys().next()
        );
        Ok(Definition {
            encoder: WaveformTransformerEncoder {
                stem,
                stem_activation,
                feature_norm,
                feature_projection,
                position,
                relative_position,
                normalization,
                heads,
                layers,
                ffn_activation,
                tensors: roles.bindings,
            },
            output,
        })
    })
}

fn norm(roles: &mut Roles<'_>, path: &str, width: usize, epsilon: f32) -> Result<AffineNorm> {
    Ok(AffineNorm {
        scale: roles.take(&format!("{path}.weight"), &[width])?,
        bias: roles.take(&format!("{path}.bias"), &[width])?,
        epsilon,
    })
}
