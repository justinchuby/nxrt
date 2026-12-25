use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{models::speaker_fusion::SpeakerFusion, nn::LayerNorm};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const AUDIO: &str = "nemotron3_5_transcribe_audio";
const CANONICAL_SPEAKER: &str = "speaker_norm";
pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new(AUDIO)
    .with_explicit_component("import_nemotron_speaker_fusion_checkpoint");

#[derive(Deserialize)]
struct Header {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Parent {
    #[serde(flatten)]
    header: Header,
    audio_config: Config,
    spk_kernel_scale: Option<f32>,
}

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    header: Header,
    model_type: String,
    asr_config: Option<TowerConfig>,
    diarization_config: Option<DiarizationConfig>,
    speaker_activity_threshold: Option<f32>,
}

#[derive(Deserialize)]
struct TowerConfig {
    model_type: Option<String>,
    hidden_size: Option<usize>,
    subsampling_factor: Option<usize>,
}

#[derive(Deserialize)]
struct DiarizationConfig {
    model_type: Option<String>,
    audio_config: Option<TowerConfig>,
    head_config: Option<SpeakerConfig>,
}

#[derive(Deserialize)]
struct SpeakerConfig {
    num_speakers: Option<usize>,
    subsampling_factor: Option<usize>,
}

struct Geometry {
    hidden: usize,
    factor: usize,
    speakers: usize,
    threshold: f32,
}

impl Config {
    fn geometry(&self) -> Result<Geometry> {
        ensure!(
            self.model_type == AUDIO
                && self
                    .header
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["Nemotron3_5TranscribeAudioModel"]),
            "speaker fusion requires {AUDIO} / Nemotron3_5TranscribeAudioModel; restore the original audio config"
        );
        let asr = self.asr_config.as_ref();
        let diar = self.diarization_config.as_ref();
        let audio = diar.and_then(|d| d.audio_config.as_ref());
        let head = diar.and_then(|d| d.head_config.as_ref());
        ensure!(
            asr.and_then(|s| s.model_type.as_deref())
                .is_none_or(|t| t == "nemotron3_5_transcribe_asr_audio")
                && diar
                    .and_then(|d| d.model_type.as_deref())
                    .is_none_or(|t| t == "nemotron3_diarization")
                && audio
                    .and_then(|d| d.model_type.as_deref())
                    .is_none_or(|t| t == "nemotron3_diarization_audio"),
            "speaker fusion needs the original Nemotron ASR and diarization types; restore the checkpoint subconfigs"
        );
        let hidden = asr.and_then(|a| a.hidden_size).unwrap_or(1280);
        let factor = asr.and_then(|a| a.subsampling_factor).unwrap_or(8);
        let diar_factor = audio.and_then(|a| a.subsampling_factor).unwrap_or(8);
        let head_factor = head.and_then(|a| a.subsampling_factor).unwrap_or(8);
        let speakers = head.and_then(|a| a.num_speakers).unwrap_or(8);
        let threshold = self.speaker_activity_threshold.unwrap_or(0.5);
        ensure!(
            factor == diar_factor && factor == head_factor,
            "speaker fusion frame ratios differ (ASR {factor}, diarization {diar_factor}, head {head_factor}); restore matching subsampling_factor values"
        );
        ensure!(
            [hidden, factor, speakers]
                .into_iter()
                .all(|n| n > 0 && i64::try_from(n).is_ok())
                && hidden.is_multiple_of(2)
                && (0.0..=1.0).contains(&threshold),
            "speaker fusion requires even positive ASR width, positive rate and speaker count, and threshold in [0, 1]; got width {hidden}, rate {factor}, speakers {speakers}, threshold {threshold}"
        );
        Ok(Geometry {
            hidden,
            factor,
            speakers,
            threshold,
        })
    }
}

pub struct ImportedNemotronSpeakerFusion {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub frames_per_feature: usize,
    pub dtype: DataType,
}

/// Import only speaker fusion, from a standalone audio model or a released parent.
/// Feed assembled ASR states and full-rate diarization logits in the returned dtype.
/// Each ASR feature must have exactly `frames_per_feature` consecutive score rows.
pub fn import_nemotron_speaker_fusion_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedNemotronSpeakerFusion> {
    ensure!(
        options.context_limit.is_none(),
        "Nemotron speaker fusion does not take a language context_limit; provide aligned acoustic states and diarization logits"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let identity = resolver::checkpoint_identity(&bytes)?;
    let (config, inherited, layouts): (Config, Option<DataType>, &[(&str, &str)]) = match identity
        .model_type
        .as_str()
    {
        AUDIO => (
            serde_json::from_slice(&bytes).context("read standalone Nemotron audio config")?,
            None,
            &[("", CANONICAL_SPEAKER)],
        ),
        "nemo_speechlm" => {
            let parent: Parent = serde_json::from_slice(&bytes)
                .context("read Nemotron parent audio_config; restore the original nested config")?;
            ensure!(
                parent.spk_kernel_scale.is_none_or(|scale| scale == 1.),
                "unsupported Nemotron spk_kernel_scale {:?}; supply the original unit-scale speaker basis",
                parent.spk_kernel_scale
            );
            let arch = parent.header.architectures.as_deref();
            let layouts: &[(&str, &str)] = match arch {
                None => &[
                    ("audio_tower.", CANONICAL_SPEAKER),
                    ("model.audio_tower.", CANONICAL_SPEAKER),
                    ("perception.encoder.", "diar_norm"),
                ],
                Some([name]) if name == "Nemotron3_5TranscribeModel" => {
                    &[("audio_tower.", CANONICAL_SPEAKER)]
                }
                Some([name]) if name == "Nemotron3_5TranscribeForConditionalGeneration" => &[
                    ("model.audio_tower.", CANONICAL_SPEAKER),
                    ("perception.encoder.", "diar_norm"),
                ],
                _ => bail!(
                    "unsupported Nemotron speaker fusion parent {arch:?}; use the original Nemotron 3.5 Transcribe checkpoint"
                ),
            };
            let inherited = declared_dtype(
                parent.header.dtype.as_deref(),
                parent.header.torch_dtype.as_deref(),
            )?;
            (parent.audio_config, inherited, layouts)
        }
        other => bail!(
            "speaker fusion does not support model_type {other:?}; supply {AUDIO} or the Nemotron 3.5 Transcribe parent"
        ),
    };
    let g = config.geometry()?;
    let declared = declared_dtype(
        config.header.dtype.as_deref(),
        config.header.torch_dtype.as_deref(),
    )?
    .or(inherited);
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let matching: Vec<_> = layouts
        .iter()
        .copied()
        .filter(|(prefix, _)| {
            let key = format!("{prefix}asr_norm.weight");
            source.tensors().any(|(name, _)| name == key)
        })
        .collect();
    let [(prefix, speaker_stem)] = matching.as_slice() else {
        bail!(
            "expected one original Nemotron fusion layout from {layouts:?}, found {matching:?}; restore the ASR and speaker norm weights"
        );
    };
    let mut roles = Roles::new(&source, &format!("{prefix}asr_norm.weight"), declared)?;
    let dtype = roles.dtype;
    let mut bind_norm = |stem, width| {
        Ok::<_, anyhow::Error>(LayerNorm::new(
            roles.take_parameter(&format!("{prefix}{stem}.weight"), &[width])?,
            Some(roles.take_parameter(&format!("{prefix}{stem}.bias"), &[width])?),
            1e-5,
            dtype,
        )?)
    };
    let graph = SpeakerFusion {
        hidden: g.hidden,
        speakers: g.speakers,
        frames_per_feature: g.factor,
        threshold: g.threshold,
        dtype,
        acoustic_norm: bind_norm("asr_norm", g.hidden)?,
        speaker_norm: bind_norm(*speaker_stem, g.speakers)?,
    }
    .build(options.graph_limits)
    .context("build the Nemotron speaker fusion graph with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "nemotron_speaker_fusion",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedNemotronSpeakerFusion {
        graph: artifact.into_parts().0,
        weights,
        frames_per_feature: g.factor,
        dtype,
    })
}
