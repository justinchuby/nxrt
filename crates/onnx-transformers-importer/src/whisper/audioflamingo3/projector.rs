use super::{MODEL, Parent};
use crate::{
    CONFIG, ComponentArtifact, INDEX, ImportOptions, Roles, ShardIndex, bind_component,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::mel_transformer_encoder::projector::{MaskedAudioProjector, ReadoutFrames},
    nn::{Activation, Linear},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    parent: Parent,
    text_config: Text,
    projector_bias: Option<bool>,
    projector_hidden_act: Option<String>,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: NonZeroUsize,
}

fn projector_prefix(mut has: impl FnMut(&str) -> bool) -> Result<&'static str> {
    let mut found = ["multi_modal_projector.", "model.multi_modal_projector."]
        .into_iter()
        .filter(|p| has(&format!("{p}linear_1.weight")));
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!(
            "AudioFlamingo3 requires exactly one original multimodal projector namespace; restore its Linear weights"
        );
    };
    Ok(prefix)
}

pub struct ImportedAudioFlamingo3Projector {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub mel_frames: usize,
    pub dtype: DataType,
}

/// Import the original AudioFlamingo3 adapter from the parent checkpoint.
/// Feed pooled acoustic `audio_features` and the encoder's original Int64
/// `input_features_mask`. `projected_features` contains only valid rows,
/// packed in batch order.
pub fn import_audioflamingo3_projector_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedAudioFlamingo3Projector> {
    ensure!(
        options.context_limit.is_none(),
        "AudioFlamingo3 projector does not take a text context_limit; provide a pooled acoustic window and its original mel mask"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "audioflamingo3",
        "AudioFlamingo3 projector requires the original parent config, not standalone encoder metadata"
    );
    let cfg: Config = serde_json::from_slice(&bytes)
        .context("read AudioFlamingo3 projector dimensions from the parent config")?;
    cfg.parent.validate()?;
    let audio = &cfg.parent.audio_config;
    ensure!(
        audio.model_type == MODEL
            && cfg
                .projector_hidden_act
                .as_deref()
                .is_none_or(|a| a == "gelu"),
        "AudioFlamingo3 projector requires the original acoustic encoder and exact GELU"
    );
    let positions = audio.max_source_positions.unwrap_or(1500);
    let mel_frames = positions.checked_mul(2).and_then(NonZeroUsize::new)
        .filter(|n| n.get() >= 4 && i64::try_from(n.get()).is_ok())
        .context("AudioFlamingo3 max_source_positions must be at least two with doubled length fitting Int64")?;
    let audio_width = audio.hidden_size.unwrap_or(1280);
    let text_width = cfg.text_config.hidden_size.get();
    ensure!(
        audio_width > 0 && i64::try_from(audio_width).is_ok() && i64::try_from(text_width).is_ok(),
        "AudioFlamingo3 projector input width {audio_width} and output width {text_width} must be positive Int64 extents"
    );
    let bias = cfg.projector_bias.unwrap_or(true);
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
        let prefix = projector_prefix(|key| index.weight_map.contains_key(key))?;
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
            .context("admit the original AudioFlamingo3 projector shards")?;
        (source, prefix)
    } else {
        let source = open_checkpoint_weights(directory, admission.clone())?;
        let prefix = projector_prefix(|key| source.tensors().any(|(name, _)| name == key))?;
        (source, prefix)
    };
    let anchor = format!("{prefix}linear_1.weight");
    let storage = source
        .tensors()
        .find_map(|(key, meta)| (key == anchor).then_some(meta.dtype))
        .context("missing AudioFlamingo3 linear_1.weight; restore the original projector")?;
    let declared = cfg.parent.header.dtype()?.filter(|d| *d == storage);
    let mut roles = Roles::new(&source, &anchor, declared)?;
    let dtype = roles.dtype;
    let mut bind = |stem, width| -> Result<Linear> {
        let stem = format!("{prefix}{stem}");
        Ok(Linear::new(
            roles.take_parameter(&format!("{stem}.weight"), &[text_width, width])?,
            bias.then(|| roles.take_parameter(&format!("{stem}.bias"), &[text_width]))
                .transpose()?,
            dtype,
        )?)
    };
    let graph = MaskedAudioProjector {
        mel_frames,
        frames: ReadoutFrames::PooledPairs,
        dtype,
        up: bind("linear_1", audio_width)?,
        down: bind("linear_2", text_width)?,
        activation: Activation::GeluErf,
        norm: None,
    }
    .build(options.graph_limits)
    .context(
        "build the AudioFlamingo3 adapter and valid-row packing with standard ONNX opset 29",
    )?;
    ensure!(
        !roles.source.keys().any(|name| name.starts_with(prefix)),
        "AudioFlamingo3 projector contains unused tensors in {prefix}; restore matching projector_bias and original Linear weights"
    );
    let (artifact, weights) = bind_component(
        "audioflamingo3_projector",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedAudioFlamingo3Projector {
        graph: artifact.into_parts().0,
        weights,
        mel_frames: mel_frames.get(),
        dtype,
    })
}
