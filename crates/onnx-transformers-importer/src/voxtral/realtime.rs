use super::{PROJECTION_KEYS, bind_projector, projector_activation, projector_prefix};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    config::declared_dtype, open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::models::{
    mel_transformer_encoder::projector::build_grouped_frame_projector,
    streaming_mel_stem::{StreamingMelConvolution, build_streaming_mel_stem},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

mod encoder;
mod features;
mod padding;
mod streaming;
mod text;
pub use encoder::{
    import_voxtral_realtime_audio_checkpoint, import_voxtral_realtime_encoder_checkpoint,
};
pub use features::{VoxtralRealtimeInputProfile, import_voxtral_realtime_input_profile};
pub use padding::{
    VoxtralRealtimeOfflinePlan, VoxtralRealtimePadding, import_voxtral_realtime_padding,
};
pub use streaming::{VoxtralRealtimeStreamEnd, VoxtralRealtimeStreamingPlan};
pub use text::import_voxtral_realtime_text_checkpoint;

const STEM_KEYS: [&str; 4] = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"];
const STEM_STRIDE: usize = 2;

#[derive(Deserialize)]
struct Config {
    architectures: Option<Vec<String>>,
    audio_config: Geometry,
    text_config: Geometry,
    downsample_factor: Option<NonZeroUsize>,
    projector_hidden_act: Option<String>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
struct Geometry {
    model_type: String,
    hidden_size: NonZeroUsize,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    num_mel_bins: Option<NonZeroUsize>,
}

impl Config {
    fn read(directory: &Path) -> Result<Self> {
        let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            resolver::checkpoint_identity(bytes)?.model_type == "voxtral_realtime",
            "Voxtral Realtime requires the original voxtral_realtime parent"
        );
        let cfg: Self = serde_json::from_slice(bytes)
            .context("read Voxtral Realtime's original audio and text geometry")?;
        ensure!(
            cfg.audio_config.model_type == "voxtral_realtime_encoder"
                && cfg.text_config.model_type == "voxtral_realtime_text"
                && cfg
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["VoxtralRealtimeForConditionalGeneration"]
                        || a == ["VoxtralRealtimeModel"]),
            "Voxtral Realtime requires the original realtime encoder and text configs"
        );
        Ok(cfg)
    }

    fn dtype(&self) -> Result<Option<DataType>> {
        Ok(declared_dtype(
            self.audio_config.dtype.as_deref(),
            self.audio_config.torch_dtype.as_deref(),
        )?
        .or(declared_dtype(
            self.dtype.as_deref(),
            self.torch_dtype.as_deref(),
        )?))
    }

    fn mel_bins(&self) -> usize {
        self.audio_config
            .num_mel_bins
            .map_or(128, NonZeroUsize::get)
    }

    fn projector_geometry(&self) -> Result<(NonZeroUsize, usize, usize)> {
        let group = self
            .downsample_factor
            .unwrap_or(NonZeroUsize::new(4).unwrap());
        let inner = self
            .audio_config
            .hidden_size
            .get()
            .checked_mul(group.get())
            .filter(|&w| i64::try_from(w).is_ok())
            .context("Voxtral Realtime hidden_size times downsample_factor must fit Int64")?;
        let output = self.text_config.hidden_size.get();
        ensure!(
            i64::try_from(output).is_ok(),
            "Voxtral Realtime text width must fit Int64"
        );
        Ok((group, inner, output))
    }

    fn validate_projector_dtype(&self, dtype: DataType) -> Result<()> {
        let text_dtype = declared_dtype(
            self.text_config.dtype.as_deref(),
            self.text_config.torch_dtype.as_deref(),
        )?;
        ensure!(
            text_dtype.is_none_or(|text| text == dtype),
            "Voxtral Realtime projector {dtype:?} disagrees with text dtype {text_dtype:?}; restore matching original configs"
        );
        Ok(())
    }
}

/// Import Realtime's two causal stem convolutions with typed history feedback.
/// Feed checkpoint-dtype `input_features` shaped `[1, mel_bins, pairs, 2]`.
/// The output excludes the streaming Transformer and projector.
pub fn import_voxtral_realtime_stem_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral Realtime stem does not take a text context_limit"
    );
    let cfg = Config::read(directory)?;
    let prefix = |has: &mut dyn FnMut(&str) -> bool| -> Result<&'static str> {
        let mut found = ["audio_tower.embedder.", "model.audio_tower.embedder."]
            .into_iter()
            .filter(|p| has(&format!("{p}conv1.weight")));
        match (found.next(), found.next()) {
            (Some(p), None) => Ok(p),
            _ => anyhow::bail!(
                "Voxtral Realtime stem needs exactly one original audio embedder namespace"
            ),
        }
    };
    let (source, name) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Voxtral Realtime SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Voxtral Realtime SafeTensors index")?;
        let name = prefix(&mut |key| index.weight_map.contains_key(key))?;
        let keys = STEM_KEYS.map(|key| format!("{name}{key}"));
        (
            index.open_selected(
                directory,
                keys.iter().map(String::as_str),
                admission.clone(),
            )?,
            name,
        )
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let name = prefix(&mut |key| source.tensors().any(|(name, _)| name == key))?;
        (source, name)
    };
    let (stages, dtype) = bind_stem(&source, name, cfg.dtype()?, &cfg)?;
    let artifact = build_streaming_mel_stem(&stages, dtype, options.graph_limits)
        .context("build the Voxtral Realtime causal mel stem with typed history")?;
    bind_component("voxtral_realtime_stem", artifact, &source, admission)
}

fn bind_stem(
    source: &AdmittedSafeTensors,
    name: &str,
    declared: Option<DataType>,
    cfg: &Config,
) -> Result<(Vec<StreamingMelConvolution>, DataType)> {
    let mut roles = Roles::in_namespace(source, name, STEM_KEYS[0], declared)?;
    let dtype = roles.dtype;
    let hidden = cfg.audio_config.hidden_size.get();
    let stages = [(1, cfg.mel_bins()), (STEM_STRIDE, hidden)]
        .into_iter()
        .map(|(i, input)| {
            Ok(StreamingMelConvolution {
                weight: roles.take_parameter(&format!("conv{i}.weight"), &[hidden, input, 3])?,
                bias: roles.take_parameter(&format!("conv{i}.bias"), &[hidden])?,
                stride: i,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Voxtral Realtime stem tensor {:?}; restore the original convolutions",
        roles.source.keys().next()
    );
    Ok((stages, dtype))
}

pub struct ImportedVoxtralRealtimeProjector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub frames_per_token: NonZeroUsize,
}

/// Import Realtime's batch-preserving projection of complete frame groups.
/// Feed checkpoint-dtype `audio_hidden_states` in
/// `[streams, audio_tokens, frames_per_token, hidden]` order. This component
/// consumes already encoded frames and has no streaming cache of its own.
pub fn import_voxtral_realtime_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVoxtralRealtimeProjector> {
    ensure!(
        options.context_limit.is_none(),
        "Voxtral Realtime projector does not take a text context_limit"
    );
    let cfg = Config::read(directory)?;
    let (group, inner, output) = cfg.projector_geometry()?;
    let hidden = cfg.audio_config.hidden_size;
    let dtype = cfg.dtype()?;
    let (source, prefix) = if directory
        .join(INDEX)
        .try_exists()
        .context("inspect Voxtral Realtime SafeTensors index")?
    {
        let index: ShardIndex = serde_json::from_slice(&read_checkpoint_metadata(
            directory,
            INDEX,
            64 * 1024 * 1024,
        )?)
        .context("read the original Voxtral Realtime SafeTensors index")?;
        let prefix = projector_prefix(|key| index.weight_map.contains_key(key))?;
        let keys = PROJECTION_KEYS.map(|key| format!("{prefix}{key}"));
        let source = index.open_selected(
            directory,
            keys.iter().map(String::as_str),
            admission.clone(),
        )?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = projector_prefix(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefix)
    };
    let (up, down, dtype) = bind_projector(&source, prefix, dtype, inner, output)?;
    cfg.validate_projector_dtype(dtype)?;
    let graph = build_grouped_frame_projector(
        up,
        down,
        projector_activation(cfg.projector_hidden_act.as_deref())?,
        hidden,
        dtype,
        options.graph_limits,
    )
    .context("build the batch-preserving Voxtral Realtime projector with ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "voxtral_realtime_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedVoxtralRealtimeProjector {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        frames_per_token: group,
    })
}
