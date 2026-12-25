use super::{EncoderGeometry, INPUT, OUTPUT};
use crate::{
    CONFIG, INDEX, ImportOptions, ShardIndex, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
    resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use serde::Deserialize;
use std::{path::Path, sync::Arc};

const MODEL: &str = "audioflamingo3_encoder";
const ENTRY: &str = "import_audioflamingo3_encoder_checkpoint";
pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(MODEL).with_explicit_component(ENTRY);
pub(crate) const PARENT: FamilyRegistration =
    FamilyRegistration::new("audioflamingo3").with_explicit_component(ENTRY);

#[derive(Deserialize)]
struct Header {
    architectures: Option<Vec<String>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Header {
    fn dtype(&self) -> Result<Option<DataType>> {
        declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())
    }
}

#[derive(Deserialize)]
struct Parent {
    #[serde(flatten)]
    header: Header,
    audio_config: Config,
}

impl Parent {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.header
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["AudioFlamingo3ForConditionalGeneration"]
                    || a == ["AudioFlamingo3Model"]),
            "unsupported AudioFlamingo3 parent architecture; restore the original config"
        );
        Ok(())
    }
}

pub(crate) mod projector;
pub(crate) mod text;

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    header: Header,
    model_type: String,
    num_mel_bins: Option<usize>,
    #[serde(alias = "d_model")]
    hidden_size: Option<usize>,
    #[serde(alias = "encoder_layers")]
    num_hidden_layers: Option<usize>,
    #[serde(alias = "encoder_attention_heads")]
    num_attention_heads: Option<usize>,
    #[serde(alias = "encoder_ffn_dim")]
    intermediate_size: Option<usize>,
    max_source_positions: Option<usize>,
    activation_function: Option<String>,
    is_decoder: Option<bool>,
    add_cross_attention: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
}

fn namespace(
    prefixes: &[&'static str],
    mut contains: impl FnMut(&str) -> bool,
) -> Result<&'static str> {
    let mut found = prefixes
        .iter()
        .copied()
        .filter(|p| contains(&format!("{p}conv1.weight")));
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!(
            "AudioFlamingo3 expected one tower namespace in {prefixes:?}; restore the original acoustic weights"
        );
    };
    Ok(prefix)
}

pub struct ImportedAudioFlamingo3Encoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub mel_bins: usize,
    pub mel_frames: usize,
    pub output_frames: usize,
    pub dtype: DataType,
}

/// Import a standalone or parent AudioFlamingo3 acoustic tower.
/// Pass checkpoint-dtype log-mel windows and Int64 binary prefix masks with a
/// nonempty valid region per example. Outputs include the padded pooled rows.
pub fn import_audioflamingo3_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedAudioFlamingo3Encoder> {
    ensure!(
        options.context_limit.is_none(),
        "AudioFlamingo3 requires full mel windows, not a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let model = resolver::checkpoint_identity(&bytes)?.model_type;
    let (cfg, prefixes, parent_dtype): (Config, &[&str], _) = match model.as_str() {
        MODEL => (
            serde_json::from_slice(&bytes)
                .context("read standalone AudioFlamingo3 audio config")?,
            &[""],
            None,
        ),
        "audioflamingo3" => {
            let parent: Parent = serde_json::from_slice(&bytes)
                .context("read AudioFlamingo3 parent audio_config")?;
            parent.validate()?;
            let dtype = parent.header.dtype()?;
            (
                parent.audio_config,
                &["audio_tower.", "model.audio_tower."],
                dtype,
            )
        }
        _ => bail!(
            "AudioFlamingo3 encoder does not support model_type {model:?}; supply the original tower or parent config"
        ),
    };
    ensure!(
        cfg.model_type == MODEL
            && cfg
                .header
                .architectures
                .as_deref()
                .is_none_or(|a| a == ["AudioFlamingo3Encoder"])
            && cfg
                .activation_function
                .as_deref()
                .is_none_or(|a| a == "gelu")
            && [
                cfg.is_decoder,
                cfg.add_cross_attention,
                cfg.output_attentions,
                cfg.output_hidden_states
            ]
            .into_iter()
            .all(|flag| flag != Some(true)),
        "AudioFlamingo3 requires the original exact-GELU acoustic encoder without auxiliary outputs"
    );
    let geometry = EncoderGeometry {
        hidden: cfg.hidden_size.unwrap_or(1280),
        heads: cfg.num_attention_heads.unwrap_or(20),
        layers: cfg.num_hidden_layers.unwrap_or(32),
        width: cfg.intermediate_size.unwrap_or(5120),
        mel_bins: cfg.num_mel_bins.unwrap_or(128),
        positions: cfg.max_source_positions.unwrap_or(1500),
    };
    geometry.validate("AudioFlamingo3")?;
    ensure!(
        geometry.positions >= 2,
        "AudioFlamingo3 needs at least two encoded positions for pooling"
    );
    let (source, prefix) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect AudioFlamingo3 shard index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read original AudioFlamingo3 SafeTensors index")?;
        let prefix = namespace(prefixes, |key| index.weight_map.contains_key(key))?;
        let names: Vec<_> = index
            .weight_map
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect();
        let source = index
            .open_selected(
                directory,
                names.iter().map(String::as_str),
                admission.clone(),
            )
            .context("admit the original AudioFlamingo3 acoustic shard files")?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = namespace(prefixes, |key| {
            source.tensors().any(|(name, _)| name == key)
        })?;
        (source, prefix)
    };
    let tensors: std::collections::BTreeMap<_, _> = source.tensors().collect();
    let key = format!("{prefix}conv1.weight");
    let storage = tensors
        .get(key.as_str())
        .context("missing AudioFlamingo3 convolution weight; restore the original acoustic stem")?
        .dtype;
    // The published wrapper advertises Float32 but stores the complete tower in BF16.
    // An explicit nested declaration is authoritative; the parent only authorizes F32.
    let declared = cfg
        .header
        .dtype()?
        .or(parent_dtype.filter(|d| *d == storage));
    let encoder = geometry.bind(tensors, prefix, declared, "AudioFlamingo3")?;
    let artifact = encoder
        .build_with_pooled_mask(INPUT, OUTPUT, "input_features_mask", options.graph_limits)
        .context("build the AudioFlamingo3 masked, pooled encoder with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(MODEL, artifact, &source, admission)?;
    Ok(ImportedAudioFlamingo3Encoder {
        graph: artifact.into_parts().0,
        weights,
        mel_bins: encoder.mel_bins,
        mel_frames: encoder.mel_frames,
        output_frames: geometry.positions / 2,
        dtype: encoder.dtype,
    })
}
