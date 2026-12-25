use super::{EncoderGeometry, INPUT, OUTPUT};
use crate::{
    CONFIG, INDEX, ImportOptions, ShardIndex, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Arc};

pub(crate) mod projector;
pub(crate) mod text;

const AUDIO: &str = "moss_transcribe_diarize_audio";
const PARENT_TYPE: &str = "moss_transcribe_diarize";
const ENTRY: &str = "import_moss_transcribe_diarize_audio_checkpoint";
const RELEASE_MAP: [(&str, &str); 4] = [
    (
        "AutoConfig",
        "configuration_moss_transcribe_diarize.MossTranscribeDiarizeConfig",
    ),
    (
        "AutoModel",
        "modeling_moss_transcribe_diarize.MossTranscribeDiarizeModel",
    ),
    (
        "AutoModelForCausalLM",
        "modeling_moss_transcribe_diarize.MossTranscribeDiarizeForConditionalGeneration",
    ),
    (
        "AutoProcessor",
        "processing_moss_transcribe_diarize.MossTranscribeDiarizeProcessor",
    ),
];

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(AUDIO).with_explicit_component(ENTRY);
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new(PARENT_TYPE).with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Envelope {
    #[serde(flatten)]
    audio: Config,
    audio_config: Option<Config>,
    auto_map: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    #[serde(default = "hidden", alias = "d_model")]
    hidden_size: usize,
    #[serde(default = "layers", alias = "encoder_layers")]
    num_hidden_layers: usize,
    #[serde(default = "heads", alias = "encoder_attention_heads")]
    num_attention_heads: usize,
    #[serde(default = "intermediate", alias = "encoder_ffn_dim")]
    intermediate_size: usize,
    #[serde(default = "mel_bins")]
    num_mel_bins: usize,
    #[serde(default = "positions")]
    max_source_positions: usize,
    activation_function: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
}

const fn hidden() -> usize {
    1024
}
const fn layers() -> usize {
    24
}
const fn heads() -> usize {
    16
}
const fn intermediate() -> usize {
    4096
}
const fn mel_bins() -> usize {
    80
}
const fn positions() -> usize {
    1500
}

impl Envelope {
    fn audio_config(self) -> Result<(Config, Option<DataType>, &'static [&'static str])> {
        let outer = self.audio;
        let declared = declared_dtype(outer.dtype.as_deref(), outer.torch_dtype.as_deref())?;
        match outer.model_type.as_str() {
            AUDIO => {
                ensure!(
                    self.auto_map.is_none() && self.audio_config.is_none(),
                    "standalone MOSS audio config must not specify auto_map or nested audio_config; use the original tower metadata"
                );
                Ok((outer, declared, &[""]))
            }
            PARENT_TYPE => {
                let arch = outer.architectures.as_deref();
                let prefixes: &'static [&'static str] = match arch {
                    Some([name]) if name == "MossTranscribeDiarizeModel" => &["audio_tower."],
                    None => &[
                        "audio_tower.",
                        "model.audio_tower.",
                        "model.whisper_encoder.",
                    ],
                    Some([name]) if name == "MossTranscribeDiarizeForConditionalGeneration" => {
                        &["model.audio_tower.", "model.whisper_encoder."]
                    }
                    _ => bail!(
                        "MOSS audio does not recognize parent architectures {arch:?}; use the original MOSS model configuration"
                    ),
                };
                ensure!(
                    self.auto_map
                        .as_ref()
                        .is_none_or(|map| map.len() == RELEASE_MAP.len()
                            && RELEASE_MAP
                                .iter()
                                .all(|&(key, value)| map.get(key).is_some_and(|v| v == value))),
                    "MOSS auto_map differs from the published release metadata; use the original checkpoint or built-in config without custom code mapping"
                );
                let audio = self.audio_config.context("MOSS parent config is missing audio_config; restore the original nested tower configuration")?;
                let dtype = declared_dtype(audio.dtype.as_deref(), audio.torch_dtype.as_deref())?
                    .or(declared);
                Ok((audio, dtype, prefixes))
            }
            other => bail!(
                "MOSS log-mel import requires {AUDIO} or {PARENT_TYPE}, got {other:?}; use the original tower or parent checkpoint"
            ),
        }
    }
}

pub struct ImportedMossAudio {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub mel_bins: usize,
    pub mel_frames: usize,
    pub dtype: DataType,
}

fn open_component<'a>(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    candidates: &'a [(&'a str, &'a str)],
) -> Result<(AdmittedSafeTensors, &'a str)> {
    let select = |has: &dyn Fn(&str) -> bool| -> Result<&'a str> {
        let mut present = candidates
            .iter()
            .filter(|(prefix, anchor)| has(&format!("{prefix}{anchor}")));
        match (present.next(), present.next()) {
            (Some((prefix, _)), None) => Ok(prefix),
            _ => bail!(
                "MOSS requires exactly one original tensor namespace from {candidates:?}; restore the checkpoint's canonical or published keys"
            ),
        }
    };
    if directory
        .join(INDEX)
        .try_exists()
        .context("inspect MOSS SafeTensors shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original MOSS SafeTensors index")?;
        let prefix = select(&|key| index.weight_map.contains_key(key))?;
        let names: Vec<_> = index
            .weight_map
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect();
        let source = index
            .open_selected(directory, names.iter().map(String::as_str), admission)
            .context("admit the original MOSS component shard files")?;
        Ok((source, prefix))
    } else {
        let source = open_checkpoint_weights(directory, admission)?;
        let prefix = select(&|key| source.tensors().any(|(name, _)| name == key))?;
        Ok((source, prefix))
    }
}

/// Import an unmasked MOSS log-mel tower from standalone or parent weights.
/// Input is `[batch, mel_bins, mel_frames]` in the original tower dtype.
/// `last_hidden_state` is the tower output before frame merge and projection.
pub fn import_moss_transcribe_diarize_audio_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMossAudio> {
    ensure!(
        options.context_limit.is_none(),
        "MOSS audio does not take a language context_limit; provide a full checkpoint-sized mel window"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let file: Envelope = serde_json::from_slice(&bytes)
        .context("read MOSS config.json; use the original audio tower or parent configuration")?;
    let (config, declared, prefixes) = file.audio_config()?;
    ensure!(
        config.model_type == AUDIO
            && config
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["MossTranscribeDiarizeAudioModel"]),
        "MOSS audio requires {AUDIO} / MossTranscribeDiarizeAudioModel; restore the original audio_config"
    );
    ensure!(
        config.activation_function.as_deref().unwrap_or("gelu") == "gelu",
        "MOSS audio activation_function {:?} is unsupported; use the original exact GELU tower",
        config.activation_function
    );
    ensure!(
        config.output_attentions != Some(true) && config.output_hidden_states != Some(true),
        "MOSS audio exports only last_hidden_state; disable auxiliary output requests"
    );
    let geometry = EncoderGeometry {
        hidden: config.hidden_size,
        heads: config.num_attention_heads,
        layers: config.num_hidden_layers,
        width: config.intermediate_size,
        mel_bins: config.num_mel_bins,
        positions: config.max_source_positions,
    };
    geometry.validate("MOSS")?;
    let candidates: Vec<_> = prefixes
        .iter()
        .map(|&prefix| (prefix, "conv1.weight"))
        .collect();
    let (source, prefix) = open_component(directory, admission.clone(), &candidates)?;
    let tensors: BTreeMap<_, _> = source.tensors().collect();
    let encoder = geometry.bind(tensors, prefix, declared, "MOSS")?;
    let artifact = encoder
        .build(INPUT, OUTPUT, options.graph_limits)
        .context("build the MOSS log-mel tower with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component("moss_audio", artifact, &source, admission)?;
    Ok(ImportedMossAudio {
        graph: artifact.into_parts().0,
        weights,
        mel_bins: encoder.mel_bins,
        mel_frames: encoder.mel_frames,
        dtype: encoder.dtype,
    })
}
