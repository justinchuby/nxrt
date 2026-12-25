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
    builder::Limits,
    component::LinearWeights,
    models::encoder::EncoderActivation,
    models::waveform_transformer_encoder::{
        AffineNorm, DisentangledWaveformPosition, EncoderNormalization, FrameOutput,
        GatedRelativePosition, Ports, PositionConv, PositionConvLayer, PositionEmbedding,
        RelativeGate, StemConv, StemNorm, TdnnLayer, TemporalSqueeze, TransformerLayer,
        WaveformFirstLayerConvolution, WaveformPositionProjection, WaveformRelativePosition,
        WaveformTransformerEncoder, XVectorHead,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, num::NonZeroUsize, path::Path, sync::Arc};

pub use nxrt_mobius::models::waveform_transformer_encoder::{
    WaveformGeometry, XVectorSampleRequirements,
};

pub(crate) const WAV2VEC2: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(WAV2VEC2_PROFILE.key)
        .with_explicit_component("import_wav2vec2_checkpoint");
pub(crate) const HUBERT: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(HUBERT_PROFILE.key)
        .with_explicit_component("import_hubert_checkpoint");
pub(crate) const DATA2VEC_AUDIO: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(DATA2VEC_AUDIO_PROFILE.key)
        .with_explicit_component("import_data2vec_audio_checkpoint");
pub(crate) const WAVLM: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(WAVLM_PROFILE.key)
        .with_explicit_component("import_wavlm_checkpoint");
pub(crate) const UNISPEECH: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(UNISPEECH_PROFILE.key)
        .with_explicit_component("import_unispeech_checkpoint");
pub(crate) const UNISPEECH_SAT: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(UNISPEECH_SAT_PROFILE.key)
        .with_explicit_component("import_unispeech_sat_checkpoint");
pub(crate) const SEW: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(SEW_PROFILE.key)
        .with_explicit_component("import_sew_checkpoint");
pub(crate) const SEW_D: crate::family_registry::FamilyRegistration =
    crate::family_registry::FamilyRegistration::new(SEW_D_PROFILE.key)
        .with_explicit_component("import_sew_d_checkpoint");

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
/// All supported feature profiles except HuBERT, SEW and SEW-D also return normalized
/// `extract_features` before projection.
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

pub struct ImportedWaveformXVector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub geometry: WaveformGeometry,
    pub samples: XVectorSampleRequirements,
    pub embedding_size: usize,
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
    import_features(directory, admission, options, mask, &WAV2VEC2_PROFILE)
}

/// Import the original local SafeTensors for an eval-mode `HubertModel`.
/// Input preprocessing and optional right-padding follow the waveform feature contract.
pub fn import_hubert_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &HUBERT_PROFILE)
}

/// Import the original local SafeTensors for an eval-mode `Data2VecAudioModel`.
pub fn import_data2vec_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &DATA2VEC_AUDIO_PROFILE)
}

/// Import the original local SafeTensors for an eval-mode `WavLMModel`.
pub fn import_wavlm_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &WAVLM_PROFILE)
}

/// Import the original local SafeTensors for an adapter-free eval-mode `UniSpeechModel`.
pub fn import_unispeech_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &UNISPEECH_PROFILE)
}

/// Import original local SafeTensors for an adapter-free eval-mode `UniSpeechSatModel`.
pub fn import_unispeech_sat_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &UNISPEECH_SAT_PROFILE)
}

/// Import original Float32 `SEWModel` features at the restored stem frame rate.
/// The waveform width must fit at least one complete squeeze window as reported
/// by `geometry.minimum_samples(batch)`.
pub fn import_sew_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &SEW_PROFILE)
}

/// Import original Float32 `SEWDModel` features with disentangled relative attention.
pub fn import_sew_d_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformFeatures> {
    import_features(directory, admission, options, mask, &SEW_D_PROFILE)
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
    family: &'static Family,
) -> Result<ImportedWaveformFeatures> {
    let (definition, source) =
        open_waveform(directory, &admission, options, Task::Features(family))?;
    let (graph, geometry) = definition.encoder.build(
        options.graph_limits,
        ports(
            mask,
            FrameOutput::Features {
                hidden: "last_hidden_state",
                extracted: family.extracted.then_some("extract_features"),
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

/// Import original Float32 XVector logits and speaker embeddings. Both outputs
/// have `embedding_size` channels; the class-count-specific objective applies
/// only during training and is not part of this graph.
///
/// The waveform must meet `samples.total_samples`. In right-padded mode each
/// visible prefix must also meet `samples.valid_samples`, so the sample standard
/// deviation is computed over at least two rows.
pub fn import_waveform_xvector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    mask: WaveformMask,
) -> Result<ImportedWaveformXVector> {
    let (definition, source) = open_waveform(directory, &admission, options, Task::XVector)?;
    let Output::XVector {
        head,
        layer_weights,
        embedding_size,
    } = definition.output
    else {
        anyhow::bail!("waveform XVector import must select the original TDNN and statistics head");
    };
    let (graph, geometry) = definition.encoder.build(
        options.graph_limits,
        ports(
            mask,
            FrameOutput::XVector {
                head: &head,
                layer_weights: layer_weights.as_deref(),
            },
        ),
    )?;
    let samples = head.sample_requirements(geometry)?;
    let (artifact, weights) = bind_component(
        "waveform_xvector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedWaveformXVector {
        graph: artifact.into_parts().0,
        weights,
        geometry,
        samples,
        embedding_size,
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
    let define = prepare(&bytes, task, "")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    ensure!(
        source.tensors().count() <= 16_384,
        "waveform checkpoint exceeds the 16384-tensor limit; select a smaller original model"
    );
    Ok((define(&source)?, source))
}

pub(crate) fn nested_hubert_taps(
    config: &[u8],
    source: &AdmittedSafeTensors,
    namespace: &str,
    limits: Limits,
) -> Result<(Graph, WaveformGeometry)> {
    let define = prepare(config, Task::Features(&HUBERT_PROFILE), namespace)?;
    Ok(define(source)?.encoder.build(
        limits,
        ports(
            WaveformMask::Unmasked,
            FrameOutput::Stack {
                name: "hidden_states",
            },
        ),
    )?)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PositionProfile {
    WeightNormalized,
    LayerNormalizedStack,
    GatedRelative,
    Disentangled,
}

struct Family {
    key: &'static str,
    prefix: &'static str,
    features: &'static str,
    ctc: &'static str,
    sequence: &'static str,
    frame: Option<&'static str>,
    xvector: Option<&'static str>,
    position: PositionProfile,
    extracted: bool,
    optional_feature_norm: bool,
    always_spec_embedding: bool,
    squeezed: bool,
}

impl Family {
    const fn standard(
        key: &'static str,
        prefix: &'static str,
        features: &'static str,
        ctc: &'static str,
        sequence: &'static str,
        frame: Option<&'static str>,
    ) -> Self {
        Self {
            key,
            prefix,
            features,
            ctc,
            sequence,
            frame,
            xvector: None,
            position: PositionProfile::WeightNormalized,
            extracted: true,
            optional_feature_norm: false,
            always_spec_embedding: false,
            squeezed: false,
        }
    }

    fn for_type(model_type: &str) -> Result<&'static Self> {
        [&WAV2VEC2_PROFILE, &HUBERT_PROFILE, &DATA2VEC_AUDIO_PROFILE, &WAVLM_PROFILE,
            &UNISPEECH_PROFILE, &UNISPEECH_SAT_PROFILE, &SEW_PROFILE, &SEW_D_PROFILE]
            .into_iter().find(|f| f.key == model_type).with_context(|| {
                format!("waveform model_type {model_type:?} is unsupported; supply a documented waveform checkpoint")
            })
    }
}

static WAV2VEC2_PROFILE: Family = Family {
    xvector: Some("Wav2Vec2ForXVector"),
    ..Family::standard(
        "wav2vec2",
        "wav2vec2.",
        "Wav2Vec2Model",
        "Wav2Vec2ForCTC",
        "Wav2Vec2ForSequenceClassification",
        Some("Wav2Vec2ForAudioFrameClassification"),
    )
};
static HUBERT_PROFILE: Family = Family {
    extracted: false,
    optional_feature_norm: true,
    ..Family::standard(
        "hubert",
        "hubert.",
        "HubertModel",
        "HubertForCTC",
        "HubertForSequenceClassification",
        None,
    )
};
static DATA2VEC_AUDIO_PROFILE: Family = Family {
    xvector: Some("Data2VecAudioForXVector"),
    position: PositionProfile::LayerNormalizedStack,
    ..Family::standard(
        "data2vec-audio",
        "data2vec_audio.",
        "Data2VecAudioModel",
        "Data2VecAudioForCTC",
        "Data2VecAudioForSequenceClassification",
        Some("Data2VecAudioForAudioFrameClassification"),
    )
};
static WAVLM_PROFILE: Family = Family {
    xvector: Some("WavLMForXVector"),
    position: PositionProfile::GatedRelative,
    ..Family::standard(
        "wavlm",
        "wavlm.",
        "WavLMModel",
        "WavLMForCTC",
        "WavLMForSequenceClassification",
        Some("WavLMForAudioFrameClassification"),
    )
};
static UNISPEECH_PROFILE: Family = Family::standard(
    "unispeech",
    "unispeech.",
    "UniSpeechModel",
    "UniSpeechForCTC",
    "UniSpeechForSequenceClassification",
    None,
);
static UNISPEECH_SAT_PROFILE: Family = Family {
    xvector: Some("UniSpeechSatForXVector"),
    always_spec_embedding: true,
    ..Family::standard(
        "unispeech-sat",
        "unispeech_sat.",
        "UniSpeechSatModel",
        "UniSpeechSatForCTC",
        "UniSpeechSatForSequenceClassification",
        Some("UniSpeechSatForAudioFrameClassification"),
    )
};

static SEW_PROFILE: Family = Family {
    extracted: false,
    squeezed: true,
    ..Family::standard(
        "sew",
        "sew.",
        "SEWModel",
        "SEWForCTC",
        "SEWForSequenceClassification",
        None,
    )
};

static SEW_D_PROFILE: Family = Family {
    extracted: false,
    squeezed: true,
    position: PositionProfile::Disentangled,
    ..Family::standard(
        "sew-d",
        "sew_d.",
        "SEWDModel",
        "SEWDForCTC",
        "SEWDForSequenceClassification",
        None,
    )
};

#[derive(Clone, Copy)]
enum Task {
    Features(&'static Family),
    Ctc,
    Classification,
    XVector,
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
    XVector {
        head: XVectorHead,
        layer_weights: Option<String>,
        embedding_size: usize,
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
    feature_layer_norm_eps: Option<f32>,
    attention_head_size: Option<usize>,
    max_position_embeddings: Option<i64>,
    max_relative_positions: Option<i64>,
    position_buckets: Option<i64>,
    pos_att_type: Option<Vec<String>>,
    relative_attention: Option<bool>,
    share_att_key: Option<bool>,
    norm_rel_ebd: Option<String>,
    position_biased_input: Option<bool>,
    conv_kernel_size: Option<usize>,
    conv_groups: Option<usize>,
    conv_act: Option<String>,
    feat_extract_norm: Option<String>,
    feat_extract_activation: Option<String>,
    feat_proj_layer_norm: Option<bool>,
    squeeze_factor: Option<usize>,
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
    #[serde(rename = "num_clusters")]
    _num_clusters: Option<IgnoredAny>,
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
    tdnn_dim: Option<Vec<usize>>,
    tdnn_kernel: Option<Vec<usize>>,
    tdnn_dilation: Option<Vec<usize>>,
    xvector_output_dim: Option<usize>,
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
    #[serde(rename = "feature_extractor_type")]
    _feature_extractor_type: Option<IgnoredAny>,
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
        "gelu" | "gelu_python" => Activation::GeluErf,
        "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        value => anyhow::bail!(
            "{class} {field}={value:?} is unsupported; supply original GELU or ReLU configuration"
        ),
    })
}

fn prepare<'a>(
    bytes: &[u8],
    task: Task,
    namespace: &'a str,
) -> Result<impl FnOnce(&AdmittedSafeTensors) -> Result<Definition> + 'a> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read waveform config.json; supply the original data-only model config")?;
    let family = Family::for_type(&c.model_type)?;
    let ctc = matches!(task, Task::Ctc);
    let (class, pooled_classification) = if matches!(task, Task::Classification) {
        if c.architectures.as_slice() == [family.sequence] {
            (family.sequence, Some(true))
        } else if let Some(frame) = family
            .frame
            .filter(|&class| c.architectures.as_slice() == [class])
        {
            (frame, Some(false))
        } else {
            anyhow::bail!(
                "waveform classification cannot use architectures={:?} for model_type={:?}; supply the original sequence architecture {:?} or supported frame architecture {:?}",
                c.architectures,
                c.model_type,
                family.sequence,
                family.frame
            );
        }
    } else if matches!(task, Task::XVector) {
        let class = family.xvector.with_context(|| {
            format!("model_type {:?} has no supported waveform XVector head; supply Wav2Vec2, Data2Vec Audio, WavLM or UniSpeech-SAT", c.model_type)
        })?;
        (class, None)
    } else {
        (if ctc { family.ctc } else { family.features }, None)
    };
    ensure!(
        !matches!(task, Task::Features(expected) if family.key != expected.key)
            && c.architectures.as_slice() == [class],
        "waveform route requires architectures=[{class}] in its matching family; got {:?} {:?}. Use the importer for the checkpoint's declared task",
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
    let stacked_positions = family.position == PositionProfile::LayerNormalizedStack;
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
    let disentangled = family.position == PositionProfile::Disentangled;
    let epsilon = c
        .layer_norm_eps
        .unwrap_or(if disentangled { 1e-7 } else { 1e-5 });
    let feature_epsilon = if disentangled {
        c.feature_layer_norm_eps.unwrap_or(1e-5)
    } else {
        epsilon
    };
    let disentangled = disentangled
        .then(|| SewdRelativeLayout::read(&c, class, hidden, heads))
        .transpose()?;
    let xvector = matches!(task, Task::XVector)
        .then(|| XVectorLayout::from_config(&c, class))
        .transpose()?;
    let squeeze = if family.squeezed {
        let value = c.squeeze_factor.unwrap_or(2);
        ensure!(
            c.do_stable_layer_norm != Some(true),
            "{class} uses post-residual encoder normalization; remove do_stable_layer_norm"
        );
        Some(
            NonZeroUsize::new(value)
                .filter(|n| i64::try_from(n.get()).is_ok())
                .with_context(|| {
                    format!("{class} squeeze_factor={value} must be positive and fit ONNX Int64")
                })?,
        )
    } else {
        ensure!(
            c.squeeze_factor.is_none(),
            "{class} does not use temporal squeeze; remove the incompatible squeeze_factor setting"
        );
        None
    };
    let (dims, strides, kernels): (&[usize], &[usize], &[usize]) = if family.squeezed {
        (
            &[
                64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512,
            ],
            &[5, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
            &[10, 3, 1, 3, 1, 3, 1, 3, 1, 2, 1, 2, 1],
        )
    } else {
        (&[512; 7], &[5, 2, 2, 2, 2, 2, 2], &[10, 3, 3, 3, 3, 2, 2])
    };
    let conv_dim = c.conv_dim.unwrap_or_else(|| dims.to_vec());
    let conv_stride = c.conv_stride.unwrap_or_else(|| strides.to_vec());
    let conv_kernel = c.conv_kernel.unwrap_or_else(|| kernels.to_vec());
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
    let relative_geometry = if family.position == PositionProfile::GatedRelative {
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
        family.optional_feature_norm || c.feat_proj_layer_norm != Some(false),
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
        epsilon.is_finite() && epsilon > 0. && feature_epsilon.is_finite() && feature_epsilon > 0.,
        "{class} layer_norm_eps={epsilon} and feature projection epsilon {feature_epsilon} must be finite and positive; restore the original epsilons"
    );
    let mask_time = c.mask_time_prob.unwrap_or(0.05);
    let mask_feature = c.mask_feature_prob.unwrap_or(0.);
    ensure!(
        (0. ..=1.).contains(&mask_time) && (0. ..=1.).contains(&mask_feature),
        "{class} mask_time_prob={mask_time}, mask_feature_prob={mask_feature} must be valid probabilities"
    );
    let prefix = if matches!(task, Task::Features(_)) {
        ""
    } else {
        family.prefix
    };
    let feature_layer_norm = c.feat_proj_layer_norm.unwrap_or(true);
    let pre_norm = c.do_stable_layer_norm.unwrap_or(false);
    Ok(move |set: &AdmittedSafeTensors| {
        let mut roles = if namespace.is_empty() {
            Roles {
                source: set.tensors().collect(),
                bindings: Default::default(),
                dtype: DataType::Float32,
                namespace: "",
            }
        } else {
            Roles::in_namespace(
                set,
                namespace,
                "feature_extractor.conv_layers.0.conv.weight",
                dtype,
            )?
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
                let path = if family.squeezed {
                    "layer_norm"
                } else {
                    "feature_projection.layer_norm"
                };
                norm(
                    &mut roles,
                    &format!("{prefix}{path}"),
                    channels,
                    feature_epsilon,
                )
            })
            .transpose()?;
        let feature_projection = (!family.squeezed || hidden != channels)
            .then(|| {
                let path = if family.squeezed {
                    "feature_projection"
                } else {
                    "feature_projection.projection"
                };
                roles.linear(&format!("{prefix}{path}"), hidden, channels, true)
            })
            .transpose()?;
        let squeeze = squeeze.map(|factor| {
            let width = hidden.checked_mul(factor.get()).filter(|&n| i64::try_from(n).is_ok())
                .with_context(|| format!("{class} hidden_size={hidden} times squeeze_factor={factor} exceeds ONNX Int64 channels"))?;
            Ok::<_, anyhow::Error>(TemporalSqueeze {
                factor,
                upsample: roles.linear(&format!("{prefix}encoder.upsample.projection"), width, hidden, true)?,
            })
        }).transpose()?;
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
        let normalization = if disentangled.is_some() {
            EncoderNormalization::PostResidual { input: None }
        } else {
            let stack_norm = norm(
                &mut roles,
                &format!("{prefix}encoder.layer_norm"),
                hidden,
                epsilon,
            )?;
            if pre_norm {
                EncoderNormalization::PreResidual { output: stack_norm }
            } else {
                EncoderNormalization::PostResidual {
                    input: Some(stack_norm),
                }
            }
        };
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            if disentangled.is_some() {
                let path = |role: &str| format!("{prefix}encoder.encoder.layer.{i}.{role}");
                layers.push(TransformerLayer {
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
                    output: roles.linear(&path("attention.output.dense"), hidden, hidden, true)?,
                    attention_norm: norm(
                        &mut roles,
                        &path("attention.output.LayerNorm"),
                        hidden,
                        epsilon,
                    )?,
                    expand: roles.linear(
                        &path("intermediate.dense"),
                        intermediate,
                        hidden,
                        true,
                    )?,
                    contract: roles.linear(&path("output.dense"), hidden, intermediate, true)?,
                    output_norm: norm(&mut roles, &path("output.LayerNorm"), hidden, epsilon)?,
                });
                continue;
            }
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
        let gated_position = relative_geometry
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
                Ok(WaveformRelativePosition::Gated(GatedRelativePosition {
                    table,
                    buckets,
                    max_distance,
                    gates,
                }))
            })
            .transpose()?;
        let (relative_position, first_layer_conv) = if let Some(layout) = disentangled {
            let first_layer_conv = layout
                .convolution
                .map(|spec| spec.bind(&mut roles, prefix, hidden, epsilon))
                .transpose()?;
            (
                Some(WaveformRelativePosition::Disentangled(layout.bind(
                    &mut roles,
                    prefix,
                    hidden,
                    epsilon,
                    layer_count,
                )?)),
                first_layer_conv,
            )
        } else {
            (gated_position, None)
        };
        // Eval without explicit mask_time_indices never reads this parameter.
        if family.always_spec_embedding || mask_time > 0. || mask_feature > 0. {
            let key = format!("{prefix}masked_spec_embed");
            let original = roles.take(&key, &[hidden])?;
            roles.bindings.remove(&original);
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
        } else if let Some(layout) = xvector {
            layout.bind(&mut roles, hidden, layer_count)?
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
                squeeze,
                relative_position,
                first_layer_conv,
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

struct SewdRelativeLayout {
    max_distance: usize,
    buckets: Option<usize>,
    norm: bool,
    content_to_position: bool,
    position_to_content: bool,
    shared: bool,
    convolution: Option<SewdConvolutionLayout>,
}

#[derive(Clone, Copy)]
struct SewdConvolutionLayout {
    kernel: usize,
    groups: usize,
    activation: EncoderActivation,
}

impl SewdConvolutionLayout {
    fn read(c: &Config, class: &str, hidden: usize) -> Result<Option<Self>> {
        let kernel = c.conv_kernel_size.unwrap_or(0);
        if kernel == 0 {
            return Ok(None);
        }
        let groups = c.conv_groups.unwrap_or(1);
        ensure!(
            !kernel.is_multiple_of(2)
                && i64::try_from(kernel).is_ok()
                && groups > 0
                && hidden.is_multiple_of(groups),
            "{class} requires an odd first-layer convolution kernel and groups dividing hidden width {hidden}; got conv_kernel_size={kernel}, conv_groups={groups}"
        );
        let act = match c.conv_act.as_deref().unwrap_or("tanh") {
            "tanh" => EncoderActivation::Tanh,
            "silu" | "swish" => EncoderActivation::Elementwise(Activation::Silu),
            value => EncoderActivation::Elementwise(activation(class, "conv_act", Some(value))?),
        };
        Ok(Some(Self {
            kernel,
            groups,
            activation: act,
        }))
    }

    fn bind(
        self,
        roles: &mut Roles<'_>,
        prefix: &str,
        hidden: usize,
        epsilon: f32,
    ) -> Result<WaveformFirstLayerConvolution> {
        let stem = format!("{prefix}encoder.encoder.conv");
        Ok(WaveformFirstLayerConvolution {
            weight: roles.take(
                &format!("{stem}.conv.weight"),
                &[hidden, hidden / self.groups, self.kernel],
            )?,
            bias: roles.take(&format!("{stem}.conv.bias"), &[hidden])?,
            groups: self.groups,
            activation: self.activation,
            norm: norm(roles, &format!("{stem}.LayerNorm"), hidden, epsilon)?,
        })
    }
}

impl SewdRelativeLayout {
    fn read(c: &Config, class: &str, hidden: usize, heads: usize) -> Result<Self> {
        ensure!(
            c.relative_attention != Some(false)
                && c.position_biased_input != Some(true)
                && c.attention_head_size
                    .is_none_or(|n| heads != 0 && n == hidden / heads),
            "{class} requires disentangled projections with equal hidden/head geometry and no absolute input bias; restore the original relative-position config"
        );
        let distance = c
            .max_relative_positions
            .filter(|&n| n > 0)
            .unwrap_or(c.max_position_embeddings.unwrap_or(512));
        let max_distance = usize::try_from(distance)
            .ok()
            .filter(|&n| n > 0)
            .with_context(|| {
                format!("{class} requires positive relative position distance, got {distance}")
            })?;
        let bucket_count = c.position_buckets.unwrap_or(256);
        let buckets = (bucket_count > 0)
            .then(|| usize::try_from(bucket_count))
            .transpose()
            .with_context(|| {
                format!("{class} position_buckets={bucket_count} does not fit host indices")
            })?;
        ensure!(
            buckets.is_none_or(|n| (4..=16_384).contains(&n)
                && n.is_multiple_of(2)
                && max_distance > n / 2 + 1)
                && buckets
                    .unwrap_or(max_distance)
                    .checked_mul(2)
                    .is_some_and(|n| i64::try_from(n).is_ok()),
            "{class} requires a positive relative table span; logarithmic buckets must be even, 4..=16384, with distance above the midpoint; got buckets={buckets:?}, distance={max_distance}"
        );
        let terms = c.pos_att_type.as_deref();
        let content_to_position = terms.is_none_or(|xs| xs.iter().any(|x| x == "c2p"));
        let position_to_content = terms.is_none_or(|xs| xs.iter().any(|x| x == "p2c"));
        ensure!(
            (content_to_position || position_to_content)
                && terms.is_none_or(|xs| xs.len()
                    == usize::from(content_to_position) + usize::from(position_to_content)
                    && xs.iter().all(|term| matches!(term.as_str(), "c2p" | "p2c"))),
            "{class} pos_att_type={terms:?} must contain distinct c2p and/or p2c terms"
        );
        let norm_mode = c
            .norm_rel_ebd
            .as_deref()
            .unwrap_or("layer_norm")
            .to_ascii_lowercase();
        ensure!(
            norm_mode
                .split('|')
                .all(|part| matches!(part.trim(), "none" | "layer_norm")),
            "{class} norm_rel_ebd={norm_mode:?} must use none or layer_norm"
        );
        Ok(Self {
            max_distance,
            buckets,
            norm: norm_mode.split('|').any(|part| part.trim() == "layer_norm"),
            content_to_position,
            position_to_content,
            shared: c.share_att_key.unwrap_or(true),
            convolution: SewdConvolutionLayout::read(c, class, hidden)?,
        })
    }

    fn bind(
        self,
        roles: &mut Roles<'_>,
        prefix: &str,
        hidden: usize,
        epsilon: f32,
        layer_count: usize,
    ) -> Result<DisentangledWaveformPosition> {
        let rows = 2 * self.buckets.unwrap_or(self.max_distance);
        let table = roles.take(
            &format!("{prefix}encoder.encoder.rel_embeddings.weight"),
            &[rows, hidden],
        )?;
        let norm = self
            .norm
            .then(|| {
                norm(
                    roles,
                    &format!("{prefix}encoder.encoder.LayerNorm"),
                    hidden,
                    epsilon,
                )
            })
            .transpose()?;
        let mut projection = |enabled: bool, stem: &str| -> Result<_> {
            if !enabled {
                return Ok(None);
            }
            if self.shared {
                return Ok(Some(WaveformPositionProjection::Shared));
            }
            let layers = (0..layer_count)
                .map(|i| {
                    roles.linear(
                        &format!("{prefix}encoder.encoder.layer.{i}.attention.self.{stem}"),
                        hidden,
                        hidden,
                        true,
                    )
                })
                .collect::<Result<_>>()?;
            Ok(Some(WaveformPositionProjection::Separate(layers)))
        };
        Ok(DisentangledWaveformPosition {
            table,
            norm,
            max_distance: self.max_distance,
            buckets: self.buckets,
            content_to_position: projection(self.content_to_position, "pos_key_proj")?,
            position_to_content: projection(self.position_to_content, "pos_query_proj")?,
        })
    }
}

struct XVectorLayout {
    layers: Vec<(usize, usize, usize)>,
    embedding_size: usize,
    num_labels: usize,
    weighted: bool,
}

impl XVectorLayout {
    fn from_config(c: &Config, class: &str) -> Result<Self> {
        let widths = c.tdnn_dim.as_deref().unwrap_or(&[512, 512, 512, 512, 1500]);
        let kernels = c.tdnn_kernel.as_deref().unwrap_or(&[5, 3, 3, 1, 1]);
        let dilations = c.tdnn_dilation.as_deref().unwrap_or(&[1, 2, 3, 1, 1]);
        let embedding_size = c.xvector_output_dim.unwrap_or(512);
        ensure!(
            (1..=128).contains(&widths.len())
                && widths.len() == kernels.len()
                && widths.len() == dilations.len()
                && widths
                    .iter()
                    .chain(kernels)
                    .chain(dilations)
                    .copied()
                    .chain([embedding_size])
                    .all(|n| n > 0 && i64::try_from(n).is_ok()),
            "{class} requires matching positive TDNN widths, kernels and dilations and embedding width; got {widths:?}, {kernels:?}, {dilations:?}, {embedding_size}"
        );
        Ok(Self {
            layers: widths
                .iter()
                .copied()
                .zip(kernels.iter().copied())
                .zip(dilations.iter().copied())
                .map(|((w, k), d)| (w, k, d))
                .collect(),
            embedding_size,
            num_labels: label_rows(
                class,
                c.num_labels,
                c.id2label.as_ref(),
                c.label2id.as_ref(),
            )?,
            weighted: c.use_weighted_layer_sum.unwrap_or(false),
        })
    }

    fn bind(self, roles: &mut Roles<'_>, hidden: usize, layers: usize) -> Result<Output> {
        let mut channels = self.layers[0].0;
        let projector = roles.linear("projector", channels, hidden, true)?;
        let mut tdnn = Vec::with_capacity(self.layers.len());
        for (i, (out, kernel, dilation)) in self.layers.into_iter().enumerate() {
            let width = channels.checked_mul(kernel).filter(|&n| i64::try_from(n).is_ok()).with_context(|| {
                format!("XVector TDNN layer {i} has too many input channels ({channels} * {kernel}); restore the original TDNN geometry")
            })?;
            tdnn.push(TdnnLayer {
                weight: roles.take(&format!("tdnn.{i}.kernel.weight"), &[out, width])?,
                bias: roles.take(&format!("tdnn.{i}.kernel.bias"), &[out])?,
                kernel_size: kernel,
                dilation,
            });
            channels = out;
        }
        let statistics = channels
            .checked_mul(2)
            .filter(|&n| i64::try_from(n).is_ok())
            .context(
                "XVector statistics exceed Int64 channel width; restore the original TDNN geometry",
            )?;
        let width = self.embedding_size;
        let embedding = roles.linear("feature_extractor", width, statistics, true)?;
        let classifier = roles.linear("classifier", width, width, true)?;
        let objective = roles.take("objective.weight", &[width, self.num_labels])?;
        roles.bindings.remove(&objective);
        let layer_weights = self
            .weighted
            .then(|| roles.take("layer_weights", &[layers + 1]))
            .transpose()?;
        Ok(Output::XVector {
            head: XVectorHead {
                projector,
                tdnn,
                embedding,
                classifier,
            },
            layer_weights,
            embedding_size: width,
        })
    }
}

fn norm(roles: &mut Roles<'_>, path: &str, width: usize, epsilon: f32) -> Result<AffineNorm> {
    Ok(AffineNorm {
        scale: roles.take(&format!("{path}.weight"), &[width])?,
        bias: roles.take(&format!("{path}.bias"), &[width])?,
        epsilon,
    })
}
